// Standalone GPU numerical equivalence proof & microbenchmark for DSGB10_PF_ACOMB
// (Prefill FFN fused moe_down atomic FP32 accumulation vs reference moe_down + moe_combine).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"

namespace {

constexpr int kDim = 5120, kInter = 576, kTopK = 6, kE = 384;

static uint16_t f32_to_bf16_bits(float x) {
  __nv_bfloat16 b = __float2bfloat16_rn(x);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}

static int bf16_ulp_diff(uint16_t a, uint16_t b) {
  if (a == b) return 0;
  // Ordered integer representation for finite sign-magnitude bf16
  auto ord = [](uint16_t u) -> int32_t {
    return (u & 0x8000u) ? -(int32_t)(u & 0x7fffu) : (int32_t)(u & 0x7fffu);
  };
  return std::abs(ord(a) - ord(b));
}

struct Stats {
  double cos_sim;
  double rel_l2;
  double max_abs;
  double max_ref_abs;
  size_t bf16_diff_cnt;
  size_t total;
  int max_bf16_ulp;
  int nans;
};

static Stats compare_all(const std::vector<float>& ref, const std::vector<float>& got) {
  double dot = 0, na = 0, nb = 0, err2 = 0, max_abs = 0, max_ref = 0;
  size_t diff_cnt = 0;
  int max_ulp = 0, nans = 0;
  const size_t n = ref.size();
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i])) {
      ++nans;
      continue;
    }
    const double a = ref[i], b = got[i];
    dot += a * b;
    na += a * a;
    nb += b * b;
    const double d = std::fabs(a - b);
    err2 += d * d;
    if (d > max_abs) max_abs = d;
    if (std::fabs(a) > max_ref) max_ref = std::fabs(a);
    const uint16_t ua = f32_to_bf16_bits(ref[i]);
    const uint16_t ub = f32_to_bf16_bits(got[i]);
    if (ua != ub) {
      ++diff_cnt;
      const int u = bf16_ulp_diff(ua, ub);
      if (u > max_ulp) max_ulp = u;
    }
  }
  const double cos_sim = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
  const double rel_l2 = na > 0 ? std::sqrt(err2 / na) : std::sqrt(err2);
  return {cos_sim, rel_l2, max_abs, max_ref, diff_cnt, n, max_ulp, nans};
}

template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

static float median_ms(std::vector<float>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

__global__ void k_discard_l2(float* p, size_t nbytes) {
  const size_t nlines = nbytes >> 7;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nlines; i += (size_t)gridDim.x * blockDim.x)
    asm volatile("discard.global.L2 [%0], 128;" ::"l"(reinterpret_cast<uint8_t*>(p) + (i << 7)) : "memory");
}

}  // namespace

int main() {
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  std::mt19937 rng(42);
  std::uniform_int_distribution<int> u_byte(0, 255);
  std::uniform_int_distribution<int> u_sc(120, 121);  // realistic folded MXFP4 ue8m0 bytes

  std::printf("Allocating realistic E=%d MXFP4 MoE weights (matching DeepSeek-V4.1-Flash per-rank shape)...\n", kE);
  const size_t w13_bytes = (size_t)kE * kInter * (kDim / 2);
  const size_t s13_bytes = (size_t)kE * kInter * (kDim / 32);
  const size_t w2_bytes = (size_t)kE * kDim * (kInter / 2);
  const size_t s2_bytes = (size_t)kE * kDim * (kInter / 32);
  const size_t sh13_w = (size_t)kInter * kDim, sh13_s = (size_t)kInter / 32 * (kDim / 32);
  const size_t sh2_w = (size_t)kDim * kInter, sh2_s = (size_t)kDim / 32 * (kInter / 32);

  dsk::MoeWeights w{};
  uint8_t* w1_d = dalloc<uint8_t>(w13_bytes);
  uint8_t* s1_d = dalloc<uint8_t>(s13_bytes);
  uint8_t* w3_d = dalloc<uint8_t>(w13_bytes);
  uint8_t* s3_d = dalloc<uint8_t>(s13_bytes);
  uint8_t* w2_d = dalloc<uint8_t>(w2_bytes);
  uint8_t* s2_d = dalloc<uint8_t>(s2_bytes);
  uint8_t* sh_w1_d = dalloc<uint8_t>(sh13_w);
  uint8_t* sh_s1_d = dalloc<uint8_t>(sh13_s);
  uint8_t* sh_w3_d = dalloc<uint8_t>(sh13_w);
  uint8_t* sh_s3_d = dalloc<uint8_t>(sh13_s);
  uint8_t* sh_w2_d = dalloc<uint8_t>(sh2_w);
  uint8_t* sh_s2_d = dalloc<uint8_t>(sh2_s);

  // Fill with realistic finite weights: FP4 nibbles (all 256 byte values finite), FP8 e4m3 (finite), ue8m0 scales (120..121)
  auto fill_pattern = [&](uint8_t* dst, size_t n, int kind) {  // 0=fp4, 1=ue8m0, 2=fp8_e4m3
    const size_t chunk = 4 * 1024 * 1024;
    std::vector<uint8_t> h(std::min(n, chunk));
    for (size_t i = 0; i < h.size(); ++i) {
      if (kind == 1) {
        // 98% in {120, 121} (1-bit coded), 2% in {119, 122} (raw-flag fallback) to test both CS paths!
        const int r = u_byte(rng);
        h[i] = (uint8_t)(r < 5 ? (r & 1 ? 122 : 119) : u_sc(rng));
      } else if (kind == 2) {
        // Finite e4m3 with moderate exponent (exp 2..8 => magnitude ~0.03..3.5, no NaN/overflow)
        const uint8_t sign = (uint8_t)((u_byte(rng) & 1) << 7);
        const uint8_t exp = (uint8_t)(2 + (u_byte(rng) % 7));
        const uint8_t mant = (uint8_t)(u_byte(rng) & 7);
        h[i] = (uint8_t)(sign | (exp << 3) | mant);
      } else {
        h[i] = (uint8_t)u_byte(rng);
      }
    }
    for (size_t off = 0; off < n; off += h.size()) {
      const size_t c = std::min(h.size(), n - off);
      CUDA_CHECK(cudaMemcpy(dst + off, h.data(), c, cudaMemcpyHostToDevice));
    }
  };
  fill_pattern(w1_d, w13_bytes, 0);
  fill_pattern(s1_d, s13_bytes, 1);
  fill_pattern(w3_d, w13_bytes, 0);
  fill_pattern(s3_d, s13_bytes, 1);
  fill_pattern(w2_d, w2_bytes, 0);
  fill_pattern(s2_d, s2_bytes, 1);
  fill_pattern(sh_w1_d, sh13_w, 2);
  fill_pattern(sh_s1_d, sh13_s, 1);
  fill_pattern(sh_w3_d, sh13_w, 2);
  fill_pattern(sh_s3_d, sh13_s, 1);
  fill_pattern(sh_w2_d, sh2_w, 2);
  fill_pattern(sh_s2_d, sh2_s, 1);

  w.w1 = w1_d; w.s1 = s1_d; w.w3 = w3_d; w.s3 = s3_d; w.w2 = w2_d; w.s2 = s2_d;
  w.sh_w1 = sh_w1_d; w.sh_s1 = sh_s1_d; w.sh_w3 = sh_w3_d; w.sh_s3 = sh_s3_d; w.sh_w2 = sh_w2_d; w.sh_s2 = sh_s2_d;

  // Build 1-bit ScaleCode c2 for w2 scales (tests both coded and raw-fallback groups)
  uint32_t* c2_d = dalloc<uint32_t>(dsk::scale_code_words(kE, kDim, kInter / 32));
  int c2_base = 0;
  const double c2_cov = dsk::scale_code(s2_d, kE, kDim, kInter / 32, c2_d, &c2_base, st);
  w.c2 = {c2_d, (uint32_t)c2_base * 0x01010101u};
  std::printf("Built 1-bit scale_code c2: base=%d coverage=%.2f%%\n", c2_base, 100.0 * c2_cov);

  const int M_list[2] = {4096, 8192};
  for (int M : M_list) {
    std::printf("\n================ M = %d (P = %d picks, Zipfian skewed routing) ================\n", M, M * kTopK);
    std::vector<__nv_bfloat16> hx((size_t)M * kDim);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16_rn(nd(rng));

    // Zipfian skewed routing (6 distinct experts per row, realistic hot/cold expert distribution)
    std::vector<double> probs(kE);
    for (int e = 0; e < kE; ++e) probs[e] = 1.0 / std::pow((double)(e + 8), 0.65);
    std::discrete_distribution<int> e_dist(probs.begin(), probs.end());
    std::uniform_real_distribution<float> w_dist(0.05f, 0.35f);

    std::vector<int> hidx((size_t)M * kTopK);
    std::vector<float> hwts((size_t)M * kTopK);
    for (int m = 0; m < M; ++m) {
      int chosen[kTopK];
      float sumw = 0.f;
      for (int k = 0; k < kTopK; ++k) {
        int e;
        bool dup;
        do {
          e = e_dist(rng);
          dup = false;
          for (int j = 0; j < k; ++j)
            if (chosen[j] == e) dup = true;
        } while (dup);
        chosen[k] = e;
        hidx[m * kTopK + k] = e;
        hwts[m * kTopK + k] = w_dist(rng);
        sumw += hwts[m * kTopK + k];
      }
      for (int k = 0; k < kTopK; ++k) hwts[m * kTopK + k] /= sumw;
    }

    __nv_bfloat16* x_d = dalloc<__nv_bfloat16>((size_t)M * kDim);
    uint8_t* xq_d = dalloc<uint8_t>((size_t)M * kDim);
    uint8_t* xs_d = dalloc<uint8_t>((size_t)M * (kDim / 32));
    int* idx_d = dalloc<int>((size_t)M * kTopK);
    float* wts_d = dalloc<float>((size_t)M * kTopK);
    float* y_ref_d = dalloc<float>((size_t)M * kDim);
    uint8_t* ws_d = dalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(M, kE));

    CUDA_CHECK(cudaMemcpy(x_d, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(idx_d, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(wts_d, hwts.data(), hwts.size() * 4, cudaMemcpyHostToDevice));
    dsk::act_quant(x_d, M, kDim, xq_d, xs_d, st);

    // Match production DSGB10_PF_TUNE=down (dgrp=10, tord=1)
    dsk::PrefillTuning tune{};
    tune.down_m = 4096;
    tune.tord = 1;
    tune.dgrp = 10;
    dsk::prefill_tuning(tune);

    // Phase 1 | 2 | 4 once
    {
      dsk::MoePCfg mc;
      mc.phases = 1 | 2 | 4;
      dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
    }

    // Reference: 4 column groups, phases = 8 | 16 (acomb = false)
    for (int c = 0; c < 4; ++c) {
      dsk::MoePCfg mc;
      mc.phases = 8 | 16;
      mc.col0 = c * 1280;
      mc.cols = 1280;
      dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<float> y_ref((size_t)M * kDim);
    CUDA_CHECK(cudaMemcpy(y_ref.data(), y_ref_d, y_ref.size() * 4, cudaMemcpyDeviceToHost));

    // Verify bit-for-bit exactness of moe_shared_rows (row-partitioned) + k_moe_down_g<CS=true>
    {
      setenv("DSGB10_PF_DOWN_CS", "1", 1);
      // Re-run shared expert in 3 disjoint row slices (simulating DSGB10_PF_OVERLAP=1)
      const int r0 = M / 4, n_own = M / 4;
      dsk::moe_shared_rows(xq_d, xs_d, M, kE, r0, n_own, w, ws_d, st);
      dsk::moe_shared_rows(xq_d, xs_d, M, kE, 0, r0, w, ws_d, st);
      dsk::moe_shared_rows(xq_d, xs_d, M, kE, r0 + n_own, M - (r0 + n_own), w, ws_d, st);
      float* y_cs_d = dalloc<float>((size_t)M * kDim);
      for (int c = 0; c < 4; ++c) {
        dsk::MoePCfg mc;
        mc.phases = 8 | 16;
        mc.col0 = c * 1280;
        mc.cols = 1280;
        dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_cs_d, st, mc);
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> y_cs((size_t)M * kDim);
      CUDA_CHECK(cudaMemcpy(y_cs.data(), y_cs_d, y_cs.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaFree(y_cs_d));
      size_t bit_diffs = 0;
      for (size_t i = 0; i < y_ref.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &y_ref[i], 4);
        std::memcpy(&b, &y_cs[i], 4);
        if (a != b) ++bit_diffs;
      }
      std::printf("[Bit-Exactness Check: moe_shared_rows(3 slices) + k_moe_down_g<CS=true>] FP32 bit_diffs = %zu / %zu\n",
                  bit_diffs, y_ref.size());
      if (bit_diffs != 0) {
        std::fprintf(stderr, "FAIL: expected 0 bit_diffs for moe_shared_rows + CS=true!\n");
        return 1;
      }
    }

    // 1. Numerical equivalence across G in {4, 5, 8, 10, 20} and dgrp in {10, 0}
    std::printf("\n[Numerical Equivalence vs Reference (k_moe_down_g + k_moe_combine)]\n");
    std::printf("%-14s | %-12s | %-10s | %-10s | %-12s | %-10s | %-8s\n",
                "Config", "cos_sim", "rel_L2", "max_abs", "bf16_exact%", "diff_elems", "max_ULP");
    std::printf("---------------+--------------+------------+------------+--------------+------------+---------\n");

    const int G_list[] = {4, 5, 8, 10, 20};
    for (int dgrp : {10, 0}) {
      tune.dgrp = dgrp;
      dsk::prefill_tuning(tune);
      for (int G : G_list) {
        if (dgrp == 0 && G != 8) continue;  // verify k_moe_down_p<ACOMB> at G=8
        const int gcols = kDim / G;
        for (int c = 0; c < G; ++c) {
          dsk::MoePCfg mc;
          mc.phases = 8;
          mc.col0 = c * gcols;
          mc.cols = gcols;
          mc.acomb = true;
          mc.acomb_slot = c;
          dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
        }
        CUDA_CHECK(cudaStreamSynchronize(st));

        // Gather all G slices back into [M][kDim]
        std::vector<float> y_got((size_t)M * kDim);
        std::vector<float> slice((size_t)M * gcols);
        for (int c = 0; c < G; ++c) {
          float* ptr = dsk::moe_acomb_buf(ws_d, M, kE, gcols, c);
          CUDA_CHECK(cudaMemcpy(slice.data(), ptr, slice.size() * 4, cudaMemcpyDeviceToHost));
          for (int m = 0; m < M; ++m)
            std::memcpy(&y_got[(size_t)m * kDim + c * gcols], &slice[(size_t)m * gcols], gcols * 4);
        }
        Stats s = compare_all(y_ref, y_got);
        const double exact_pct = 100.0 * (double)(s.total - s.bf16_diff_cnt) / (double)s.total;
        char label[32];
        std::snprintf(label, sizeof label, "G=%-2d dgrp=%-2d", G, dgrp);
        std::printf("%-14s | %.10f | %.3e | %.3e | %11.6f%% | %10zu | %8d (nan=%d)\n",
                    label, s.cos_sim, s.rel_l2, s.max_abs, exact_pct, s.bf16_diff_cnt, s.max_bf16_ulp, s.nans);
        if (s.nans > 0 || s.rel_l2 > 1e-6 || s.max_abs > 1e-4) {
          std::fprintf(stderr, "FAIL: equivalence bound violated for %s!\n", label);
          return 1;
        }
      }
    }

    // 2. Microbenchmark (isolated GPU wall-clock ms, median of 10 runs after 3 warmups)
    std::printf("\n[Standalone GPU Microbenchmark (median of 10 runs, M = %d)]\n", M);
    auto bench = [&](const char* name, auto fn) {
      for (int i = 0; i < 3; ++i) fn();
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> ts(10);
      for (int i = 0; i < 10; ++i) {
        CUDA_CHECK(cudaEventRecord(ev0, st));
        fn();
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ts[i], ev0, ev1));
      }
      const float med = median_ms(ts);
      std::printf("  %-38s : %7.3f ms\n", name, med);
      return med;
    };

    tune.dgrp = 10;
    dsk::prefill_tuning(tune);
    const float t_base_down = bench("Baseline: 4x down(dgrp=10) only", [&]() {
      for (int c = 0; c < 4; ++c) {
        dsk::MoePCfg mc; mc.phases = 8; mc.col0 = c * 1280; mc.cols = 1280;
        dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
      }
    });
    const float t_base_dc = bench("Baseline: 4x down(dgrp=10) + combine", [&]() {
      for (int c = 0; c < 4; ++c) {
        dsk::MoePCfg mc; mc.phases = 8 | 16; mc.col0 = c * 1280; mc.cols = 1280;
        dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
      }
    });
    tune.dgrp = 0;
    dsk::prefill_tuning(tune);
    bench("Baseline: 4x down(dgrp=0,CS) + combine", [&]() {
      for (int c = 0; c < 4; ++c) {
        dsk::MoePCfg mc; mc.phases = 8 | 16; mc.col0 = c * 1280; mc.cols = 1280;
        dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
      }
    });

    for (int G : {4, 5, 8, 10, 20, 40}) {
      const int gcols = kDim / G;
      tune.dgrp = 10;
      dsk::prefill_tuning(tune);
      char label[64];
      std::snprintf(label, sizeof label, "ACOMB G=%-2d (acc=%2d MiB) dgrp=10", G, (int)((size_t)M * gcols * 4 >> 20));
      const float t = bench(label, [&]() {
        for (int c = 0; c < G; ++c) {
          dsk::MoePCfg mc; mc.phases = 8; mc.col0 = c * gcols; mc.cols = gcols; mc.acomb = true; mc.acomb_slot = c;
          dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
        }
      });
      std::snprintf(label, sizeof label, "ACOMB G=%-2d +L2discard (sim RS)", G);
      const float td = bench(label, [&]() {
        for (int c = 0; c < G; ++c) {
          dsk::MoePCfg mc; mc.phases = 8; mc.col0 = c * gcols; mc.cols = gcols; mc.acomb = true; mc.acomb_slot = c;
          dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
          k_discard_l2<<<48, 256, 0, st>>>(dsk::moe_acomb_buf(ws_d, M, kE, gcols, c), (size_t)M * gcols * 4);
        }
      });
      std::printf("    -> no-disc vs base(d+c): %+.3f ms (%+.1f%%) | +disc vs base(d+c): %+.3f ms (%+.1f%%)\n",
                  t - t_base_dc, 100.0 * (t_base_dc - t) / t_base_dc,
                  td - t_base_dc, 100.0 * (t_base_dc - td) / t_base_dc);
    }

    // Test GB10 hardware persisting L2 cache window (maxPersistingL2CacheSize = 18 MiB)
    if (M == 8192) {
      CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 18u << 20));
      for (int G : {10, 20}) {
        const int gcols = kDim / G;
        const size_t acc_bytes = (size_t)M * gcols * 4;
        tune.dgrp = 10;
        dsk::prefill_tuning(tune);
        char label[64];
        std::snprintf(label, sizeof label, "ACOMB G=%-2d +PersistL2 (%2zu MiB) +disc", G, acc_bytes >> 20);
        const float tp = bench(label, [&]() {
          for (int c = 0; c < G; ++c) {
            float* ptr = dsk::moe_acomb_buf(ws_d, M, kE, gcols, c);
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = ptr;
            attr.accessPolicyWindow.num_bytes = acc_bytes;
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            CUDA_CHECK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr));
            dsk::MoePCfg mc; mc.phases = 8; mc.col0 = c * gcols; mc.cols = gcols; mc.acomb = true; mc.acomb_slot = c;
            dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
            k_discard_l2<<<48, 256, 0, st>>>(ptr, acc_bytes);
          }
          cudaStreamAttrValue reset{};
          reset.accessPolicyWindow.num_bytes = 0;
          CUDA_CHECK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &reset));
        });
        std::printf("    -> +PersistL2+disc vs base(d+c): %+.3f ms (%+.1f%%) | vs base(down only): %+.3f ms\n",
                    tp - t_base_dc, 100.0 * (t_base_dc - tp) / t_base_dc, tp - t_base_down);
      }
      // Also test reusing slot 0 (same 16 MiB virtual address across all G groups -> single persisting window!)
      for (int G : {10, 20}) {
        const int gcols = kDim / G;
        const size_t acc_bytes = (size_t)M * gcols * 4;
        float* ptr0 = dsk::moe_acomb_buf(ws_d, M, kE, gcols, 0);
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.base_ptr = ptr0;
        attr.accessPolicyWindow.num_bytes = acc_bytes;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        CUDA_CHECK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr));
        char label[64];
        std::snprintf(label, sizeof label, "ACOMB G=%-2d +PersistL2 slot0 (%2zu MiB)", G, acc_bytes >> 20);
        const float tp = bench(label, [&]() {
          for (int c = 0; c < G; ++c) {
            dsk::MoePCfg mc; mc.phases = 8; mc.col0 = c * gcols; mc.cols = gcols; mc.acomb = true; mc.acomb_slot = 0;
            dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
          }
        });
        cudaStreamAttrValue reset{};
        reset.accessPolicyWindow.num_bytes = 0;
        CUDA_CHECK(cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &reset));
        std::printf("    -> +PersistL2 slot0 vs base(d+c): %+.3f ms (%+.1f%%) | vs base(down only): %+.3f ms\n",
                    tp - t_base_dc, 100.0 * (t_base_dc - tp) / t_base_dc, tp - t_base_down);
      }
      CUDA_CHECK(cudaCtxResetPersistingL2Cache());
      CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    }

    // Also test G=4 with dgrp=5 (2 L2-resident subgroups of 20 MiB) and G=8 with dgrp=0
    tune.dgrp = 5;
    dsk::prefill_tuning(tune);
    bench("ACOMB G=4  (2x20 MiB subgrp) dgrp=5", [&]() {
      for (int c = 0; c < 4; ++c) {
        dsk::MoePCfg mc; mc.phases = 8; mc.col0 = c * 1280; mc.cols = 1280; mc.acomb = true; mc.acomb_slot = c;
        dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
      }
    });
    tune.dgrp = 0;
    dsk::prefill_tuning(tune);
    bench("ACOMB G=8  (20 MiB) dgrp=0 (down_p)", [&]() {
      for (int c = 0; c < 8; ++c) {
        dsk::MoePCfg mc; mc.phases = 8; mc.col0 = c * 640; mc.cols = 640; mc.acomb = true; mc.acomb_slot = c;
        dsk::moe_prefill(xq_d, xs_d, M, idx_d, wts_d, kE, w, ws_d, y_ref_d, st, mc);
      }
    });

    CUDA_CHECK(cudaFree(x_d));
    CUDA_CHECK(cudaFree(xq_d));
    CUDA_CHECK(cudaFree(xs_d));
    CUDA_CHECK(cudaFree(idx_d));
    CUDA_CHECK(cudaFree(wts_d));
    CUDA_CHECK(cudaFree(y_ref_d));
    CUDA_CHECK(cudaFree(ws_d));
  }

  std::printf("\nALL EQUIVALENCE CHECKS PASSED!\n");
  return 0;
}
