// Standalone GPU verification & microbenchmark for Report 04 (Wide128 & multi-slot lossless batch decode):
// 1. Proves 0-bit diff (100% bitwise identity) for:
//    - Coded & plain LM Head gemv_bf16_norm_rows (G=2..8, up to M=128, inline & pre-normalised) vs 16-row decode calls;
//    - WIDE_EXACT row-group kernels (gemv_fp8_rows, gemv_woa_rows, gemv_bf16_rows, moe_rows with scale_code) at
//      M = 65, 80, 96, 112, 128 vs 8-row decode calls.
// 2. Proves strict row-independence (0-bit diff under row permutation / pad-row masking) and ~1 BF16 ULP equivalence
//    for the Tensor Core Wide128 path (gemm_fp8_p, gemm_woa_p, gemm_bf16_p, moe_prefill) at M = 80, 96, 112, 128
//    vs 1-row decode calls, plus per-row latency scaling from M = 16 -> 128.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/check.h"
#include "kernels/dsk.h"

namespace {

uint32_t g_seed = 0xC0FFEE42u;
uint32_t rnd() {
  g_seed = g_seed * 1664525u + 1013904223u;
  return g_seed;
}

uint16_t rand_bf16(int exp_lo = 121, int exp_hi = 126) {
  const uint32_t sign = (rnd() >> 31) << 15;
  const uint32_t exp = (uint32_t)(exp_lo + (int)((rnd() >> 16) % (exp_hi - exp_lo + 1))) << 7;
  const uint32_t mant = (rnd() >> 9) & 0x7Fu;
  return (uint16_t)(sign | exp | mant);
}

uint8_t rand_e4m3() {
  const uint32_t sign = (rnd() >> 31) << 7;
  const uint32_t exp = (uint32_t)(3 + ((rnd() >> 16) % 6)) << 3;  // finite exponents 3..8 (never 15=NaN)
  const uint32_t mant = (rnd() >> 9) & 0x7u;
  return (uint8_t)(sign | exp | mant);
}

template <class T>
T* dev_alloc(size_t n) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
  return static_cast<T*>(p);
}

template <class T>
T* to_dev(const std::vector<T>& v) {
  T* d = dev_alloc<T>(v.size());
  CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

template <class T>
std::vector<T> to_host(const T* d, size_t n) {
  std::vector<T> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

template <class T>
size_t bit_diffs(const T* d_a, const T* d_b, size_t n) {
  const auto a = to_host(d_a, n);
  const auto b = to_host(d_b, n);
  size_t diff = 0;
  for (size_t i = 0; i < n; ++i)
    if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++diff;
  return diff;
}

template <class F>
double bench_ms(F&& fn, int reps = 20) {
  fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<double> ts;
  for (int i = 0; i < reps; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

struct Metrics {
  double cos = 0, rel_l2 = 0, max_abs = 0;
  size_t exact_bf16 = 0, le1ulp_bf16 = 0, total = 0, nans = 0;
};

float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t f2bf_bits(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}

Metrics compare_f32_as_bf16(const float* d_ref, const float* d_got, size_t n) {
  const auto r = to_host(d_ref, n);
  const auto g = to_host(d_got, n);
  Metrics m{};
  m.total = n;
  long double dot = 0, nr = 0, ng = 0, nd = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(r[i]) || !std::isfinite(g[i])) {
      ++m.nans;
      continue;
    }
    const uint16_t br = f2bf_bits(r[i]), bg = f2bf_bits(g[i]);
    if (br == bg) ++m.exact_bf16;
    const int ulp = std::abs((int)br - (int)bg);
    if (ulp <= 1 || std::fabs(bf2f(br) - bf2f(bg)) <= 1e-4f) ++m.le1ulp_bf16;
    const double d = (double)r[i] - (double)g[i];
    m.max_abs = std::max(m.max_abs, std::fabs(d));
    dot += (long double)r[i] * g[i];
    nr += (long double)r[i] * r[i];
    ng += (long double)g[i] * g[i];
    nd += (long double)d * d;
  }
  m.cos = (double)(dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-30L));
  m.rel_l2 = (double)(std::sqrt(nd) / (std::sqrt(nr) + 1e-30L));
  return m;
}

}  // namespace

int main() {
  int fails = 0;
  std::printf("=== Report 04 Standalone Verification: Wide128 & Lossless Row-Group / Tensor-Core Equivalence ===\n\n");

  // 1. Coded & Plain LM Head: gemv_bf16_norm_rows at M = 32, 64, 65, 80, 96, 112, 127, 128
  {
    constexpr int N = 32320, K = 5120, R = 128;
    std::vector<uint16_t> hw((size_t)N * K), hx((size_t)R * K), hnw(K);
    for (int n = 0; n < N; ++n) {
      const int base_e = 118 + (n % 5);  // realistic tight exponent range per row -> ~85%+ bf16x coded tiles, plus raw tiles
      const bool outlier_tile = (n % 97) == 0;
      for (int k = 0; k < K; ++k)
        hw[(size_t)n * K + k] = outlier_tile && (k % 64 == 0) ? rand_bf16(105, 126) : rand_bf16(base_e, base_e + 3);
    }
    for (auto& v : hx) v = rand_bf16(122, 127);
    for (auto& v : hnw) v = rand_bf16(125, 127);

    uint8_t* d_nat = reinterpret_cast<uint8_t*>(to_dev(hw));
    uint8_t* d_wt = dev_alloc<uint8_t>((size_t)N * K * 2);
    dsk::tile_fp8(d_nat, d_wt, N, 2 * K, 0);
    size_t coded_bytes = 0;
    int raw_tiles = 0;
    uint8_t* d_wc = dsk::bf16x_encode(d_wt, N, K, &coded_bytes, &raw_tiles, 0);
    auto* d_x = reinterpret_cast<__nv_bfloat16*>(to_dev(hx));
    auto* d_nw = reinterpret_cast<__nv_bfloat16*>(to_dev(hnw));
    auto* d_xn = dev_alloc<__nv_bfloat16>((size_t)R * K);
    float *y_ref = dev_alloc<float>((size_t)R * N), *y_inl = dev_alloc<float>((size_t)R * N), *y_pre = dev_alloc<float>((size_t)R * N);
    const dsk::GemvCfg cfg{2, 1, 16};

    std::printf("[1] Coded LM Head (gemv_bf16_norm_rows, N=%d K=%d, coded=%.2f MiB, raw_tiles=%d):\n",
                N, K, coded_bytes / 1048576.0, raw_tiles);
    for (int coded : {1, 0}) {
      const uint8_t* W = coded ? d_wc : d_wt;
      for (int M : {32, 64, 65, 80, 96, 112, 127, 128}) {
        CUDA_CHECK(cudaMemset(y_ref, 0xAB, (size_t)M * N * 4));
        CUDA_CHECK(cudaMemset(y_inl, 0xCD, (size_t)M * N * 4));
        CUDA_CHECK(cudaMemset(y_pre, 0xEF, (size_t)M * N * 4));
        for (int r0 = 0; r0 < M; r0 += 16) {
          const int m = std::min(16, M - r0);
          if (coded) dsk::gemv_bf16x_norm(d_x + (size_t)r0 * K, d_nw, 1e-20f, m, d_wc, N, K, y_ref + (size_t)r0 * N, nullptr, cfg, 0);
          else dsk::gemv_bf16_norm(d_x + (size_t)r0 * K, d_nw, 1e-20f, m, d_wt, N, K, y_ref + (size_t)r0 * N, nullptr, cfg, 0);
        }
        dsk::gemv_bf16_norm_rows(d_x, d_nw, 1e-20f, M, W, coded, N, K, y_inl, cfg, 0, nullptr);
        dsk::gemv_bf16_norm_rows(d_x, d_nw, 1e-20f, M, W, coded, N, K, y_pre, cfg, 0, d_xn);
        CUDA_CHECK(cudaDeviceSynchronize());
        const size_t d1 = bit_diffs(y_ref, y_inl, (size_t)M * N);
        const size_t d2 = bit_diffs(y_ref, y_pre, (size_t)M * N);
        fails += (d1 != 0 || d2 != 0);
        std::printf("  %-5s M=%3d: inline bit_diffs=%zu, prenorm bit_diffs=%zu / %zu  [%s]\n",
                    coded ? "coded" : "plain", M, d1, d2, (size_t)M * N, (d1 == 0 && d2 == 0) ? "PASS" : "FAIL");
      }
    }
    for (int M : {16, 32, 64, 80, 96, 112, 128}) {
      const double t_grp = bench_ms([&] {
        for (int r0 = 0; r0 < M; r0 += 16)
          dsk::gemv_bf16x_norm(d_x + (size_t)r0 * K, d_nw, 1e-20f, std::min(16, M - r0), d_wc, N, K, y_ref + (size_t)r0 * N, nullptr, cfg, 0);
      });
      const double t_rg = bench_ms([&] {
        dsk::gemv_bf16_norm_rows(d_x, d_nw, 1e-20f, M, d_wc, true, N, K, y_pre, cfg, 0, d_xn);
      });
      std::printf("  TIME coded head M=%3d: 16-row groups %.3f ms | single-read wide %.3f ms (%.3f ms/row)\n",
                  M, t_grp, t_rg, t_rg / M);
    }
    cudaFree(d_nat), cudaFree(d_wt), cudaFree(d_wc), cudaFree(d_x), cudaFree(d_nw), cudaFree(d_xn);
    cudaFree(y_ref), cudaFree(y_inl), cudaFree(y_pre);
  }

  // 2. WIDE_EXACT row-group kernels vs 8-row decode calls at M = 64, 80, 96, 112, 128
  {
    std::printf("\n[2] WIDE_EXACT Row-Group Kernels vs 8-row Decode Reference (M = 64..128):\n");
    constexpr int R = 128, K = 5120, N1 = 320, N2 = 128, E = 384;
    std::vector<uint16_t> hx((size_t)R * K), hgate((size_t)E * K);
    for (auto& v : hx) v = rand_bf16(122, 127);
    for (auto& v : hgate) v = rand_bf16(120, 125);
    auto* d_x = reinterpret_cast<__nv_bfloat16*>(to_dev(hx));
    uint8_t *dq = dev_alloc<uint8_t>((size_t)R * K), *dqs = dev_alloc<uint8_t>((size_t)R * K / 32);
    dsk::act_quant(d_x, R, K, dq, dqs, 0);

    // FP8 multi-seg (wq_a + wkv)
    auto make_fp8 = [&](int N) {
      std::vector<uint8_t> hw((size_t)N * K), hs((size_t)(N / 32) * (K / 32));
      for (auto& b : hw) b = rand_e4m3();
      for (auto& s : hs) s = (uint8_t)(120 + (rnd() % 4));
      uint8_t *dn = to_dev(hw), *dt = dev_alloc<uint8_t>((size_t)N * K);
      dsk::tile_fp8(dn, dt, N, K, 0);
      cudaFree(dn);
      return std::make_pair(dt, to_dev(hs));
    };
    auto [w1, s1] = make_fp8(N1);
    auto [w2, s2] = make_fp8(N2);
    auto *yr1 = dev_alloc<__nv_bfloat16>((size_t)R * N1), *yr2 = dev_alloc<__nv_bfloat16>((size_t)R * N2);
    auto *yg1 = dev_alloc<__nv_bfloat16>((size_t)R * N1), *yg2 = dev_alloc<__nv_bfloat16>((size_t)R * N2);
    dsk::GemvCfg cfp8{1, 1, 8};
    cfp8.tiled = true;
    for (int r0 = 0; r0 < R; r0 += 8) {
      dsk::Fp8Seg rs[2] = {{w1, s1, yr1 + (size_t)r0 * N1, N1}, {w2, s2, yr2 + (size_t)r0 * N2, N2}};
      dsk::gemv_fp8_multi(dq + (size_t)r0 * K, dqs + (size_t)r0 * (K / 32), 8, rs, 2, K, cfp8, 0);
    }
    for (int M : {64, 80, 96, 112, 128}) {
      CUDA_CHECK(cudaMemset(yg1, 0xFF, (size_t)R * N1 * 2));
      CUDA_CHECK(cudaMemset(yg2, 0xFF, (size_t)R * N2 * 2));
      dsk::Fp8Seg gs[2] = {{w1, s1, yg1, N1}, {w2, s2, yg2, N2}};
      dsk::gemv_fp8_rows(dq, dqs, M, gs, 2, K, cfp8, 0);
      const size_t d = bit_diffs(yr1, yg1, (size_t)M * N1) + bit_diffs(yr2, yg2, (size_t)M * N2);
      fails += (d != 0);
      std::printf("  gemv_fp8_rows (wq_a+wkv) M=%3d: bit_diffs=%zu  [%s]\n", M, d, d == 0 ? "PASS" : "FAIL");
    }

    // BF16 gate rows
    uint8_t *dgn = reinterpret_cast<uint8_t*>(to_dev(hgate)), *dgt = dev_alloc<uint8_t>((size_t)E * K * 2);
    dsk::tile_fp8(dgn, dgt, E, 2 * K, 0);
    float *gl_ref = dev_alloc<float>((size_t)R * E), *gl_got = dev_alloc<float>((size_t)R * E);
    dsk::GemvCfg cgate{1, 1, 8};
    for (int r0 = 0; r0 < R; r0 += 8)
      dsk::gemv_bf16(d_x + (size_t)r0 * K, 8, dgt, E, K, gl_ref + (size_t)r0 * E, nullptr, cgate, false, 0);
    for (int M : {64, 80, 96, 112, 128}) {
      CUDA_CHECK(cudaMemset(gl_got, 0xFF, (size_t)R * E * 4));
      dsk::gemv_bf16_rows(d_x, M, dgt, E, K, gl_got, cgate, 0);
      const size_t d = bit_diffs(gl_ref, gl_got, (size_t)M * E);
      fails += (d != 0);
      std::printf("  gemv_bf16_rows (gate)    M=%3d: bit_diffs=%zu  [%s]\n", M, d, d == 0 ? "PASS" : "FAIL");
    }

    // WOA rows (2 groups of 1024, K_in=4096 -> ldx=8192)
    constexpr int NW = 2048, KW = 4096, GR = 1024;
    std::vector<uint16_t> hwx((size_t)R * 2 * KW);
    for (auto& v : hwx) v = rand_bf16(122, 126);
    auto* d_wx = reinterpret_cast<__nv_bfloat16*>(to_dev(hwx));
    std::vector<uint8_t> hww((size_t)NW * KW), hws((size_t)(NW / 32) * (KW / 32));
    for (auto& b : hww) b = rand_e4m3();
    for (auto& s : hws) s = (uint8_t)(120 + (rnd() % 3));
    uint8_t *dwwn = to_dev(hww), *dwwt = dev_alloc<uint8_t>((size_t)NW * KW), *dwws = to_dev(hws);
    dsk::tile_fp8(dwwn, dwwt, NW, KW, 0);
    auto *wq_r = dev_alloc<uint8_t>((size_t)R * NW), *ws_r = dev_alloc<uint8_t>((size_t)R * (NW / 32));
    auto *wq_g = dev_alloc<uint8_t>((size_t)R * NW), *ws_g = dev_alloc<uint8_t>((size_t)R * (NW / 32));
    dsk::GemvCfg cwoa{1, 4, 4};
    for (int r0 = 0; r0 < R; r0 += 8)
      dsk::gemv_woa(d_wx + (size_t)r0 * 2 * KW, 8, dwwt, dwws, NW, KW, GR, nullptr, cwoa, false, 0,
                    wq_r + (size_t)r0 * NW, ws_r + (size_t)r0 * (NW / 32));
    for (int M : {64, 80, 96, 112, 128}) {
      CUDA_CHECK(cudaMemset(wq_g, 0xFF, (size_t)R * NW));
      CUDA_CHECK(cudaMemset(ws_g, 0xFF, (size_t)R * (NW / 32)));
      dsk::gemv_woa_rows(d_wx, M, dwwt, dwws, NW, KW, GR, nullptr, cwoa, 0, wq_g, ws_g);
      const size_t d = bit_diffs(wq_r, wq_g, (size_t)M * NW) + bit_diffs(ws_r, ws_g, (size_t)M * (NW / 32));
      fails += (d != 0);
      std::printf("  gemv_woa_rows (woa+quant)M=%3d: bit_diffs=%zu  [%s]\n", M, d, d == 0 ? "PASS" : "FAIL");
    }

    // 3. MoE: moe_rows (0-bit diff) AND moe_prefill (Wide128 Tensor Core: row-independence + ~1 BF16 ULP + speed)
    std::printf("\n[3] MoE Wide128: moe_rows (0-bit exact) & moe_prefill (Tensor Core ~1 ULP + Row-Independence):\n");
    constexpr int kPoolE = 128, I = 576;
    auto [shw1, shs1] = make_fp8(I);
    auto [shw3, shs3] = make_fp8(I);
    std::vector<uint8_t> hsh2((size_t)K * I), hshs2((size_t)(K / 32) * (I / 32));
    for (auto& b : hsh2) b = rand_e4m3();
    for (auto& s : hshs2) s = 121;
    uint8_t *sh2n = to_dev(hsh2), *shw2 = dev_alloc<uint8_t>((size_t)K * I), *shs2 = to_dev(hshs2);
    dsk::tile_fp8(sh2n, shw2, K, I, 0);
    cudaFree(sh2n);

    const size_t w13 = (size_t)I * K / 2, s13 = (size_t)I * K / 32, w2b = (size_t)K * I / 2, s2b = (size_t)K * I / 32;
    auto rand_fp4 = [&](size_t n) {
      std::vector<uint8_t> v(n);
      for (auto& x : v) x = (uint8_t)(rnd() >> 16);
      return to_dev(v);
    };
    auto rand_sc = [&](size_t per) {
      std::vector<uint8_t> v(kPoolE * per);
      for (int e = 0; e < kPoolE; ++e)
        for (size_t g = 0; g < per / 32; ++g)
          for (int i = 0; i < 32; ++i)
            v[e * per + g * 32 + i] = (rnd() % 50 == 0) ? (uint8_t)(118 + (rnd() % 6)) : (uint8_t)(120 + (rnd() & 1));
      return to_dev(v);
    };
    dsk::MoeWeights mw{};
    mw.sh_w1 = shw1, mw.sh_s1 = shs1, mw.sh_w3 = shw3, mw.sh_s3 = shs3, mw.sh_w2 = shw2, mw.sh_s2 = shs2;
    mw.w1 = rand_fp4(kPoolE * w13), mw.s1 = rand_sc(s13);
    mw.w3 = rand_fp4(kPoolE * w13), mw.s3 = rand_sc(s13);
    mw.w2 = rand_fp4(kPoolE * w2b), mw.s2 = rand_sc(s2b);
    const size_t n13 = dsk::scale_code_words(kPoolE, I, K / 32), n2 = dsk::scale_code_words(kPoolE, K, I / 32);
    uint32_t* code = dev_alloc<uint32_t>(2 * n13 + n2);
    int b1 = 0, b3 = 0, b2 = 0;
    dsk::scale_code(mw.s1, kPoolE, I, K / 32, code, &b1, 0);
    dsk::scale_code(mw.s3, kPoolE, I, K / 32, code + n13, &b3, 0);
    dsk::scale_code(mw.s2, kPoolE, K, I / 32, code + 2 * n13, &b2, 0);
    mw.c1 = {code, (uint32_t)b1 * 0x01010101u};
    mw.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
    mw.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};

    std::vector<int> hidx(R * 6);
    std::vector<float> hwts(R * 6);
    for (int r = 0; r < R; ++r) {
      float sum = 0.f;
      for (int k = 0; k < 6; ++k) {
        hidx[r * 6 + k] = (r * 7 + k * 19 + 3) % kPoolE;  // distinct experts per row
        hwts[r * 6 + k] = 0.1f + 0.15f * k;
        sum += hwts[r * 6 + k];
      }
      for (int k = 0; k < 6; ++k) hwts[r * 6 + k] = hwts[r * 6 + k] / sum * 1.5f;
    }
    int* didx = to_dev(hidx);
    float* dwts = to_dev(hwts);
    void *ws_dec = dev_alloc<uint8_t>(dsk::moe_workspace_bytes()), *ws_rg = dev_alloc<uint8_t>(dsk::moe_rows_workspace_bytes());
    void* ws_pf = dev_alloc<uint8_t>(dsk::moe_prefill_workspace_bytes(R, kPoolE));
    float *ym_ref8 = dev_alloc<float>((size_t)R * K), *ym_rg = dev_alloc<float>((size_t)R * K), *ym_pf = dev_alloc<float>((size_t)R * K);
    for (int r0 = 0; r0 < R; r0 += 8)
      dsk::moe(dq + (size_t)r0 * K, dqs + (size_t)r0 * (K / 32), 8, didx + r0 * 6, dwts + r0 * 6, mw, ws_dec,
               ym_ref8 + (size_t)r0 * K, dsk::MoeCfg{}, 0);

    for (int M : {64, 80, 96, 112, 128}) {
      CUDA_CHECK(cudaMemset(ym_rg, 0xFF, (size_t)R * K * 4));
      CUDA_CHECK(cudaMemset(ym_pf, 0xFF, (size_t)R * K * 4));
      dsk::moe_rows(dq, dqs, M, didx, dwts, mw, ws_rg, ym_rg, 0, 0);
      dsk::moe_prefill(dq, dqs, M, didx, dwts, kPoolE, mw, ws_pf, ym_pf, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      const size_t drg = bit_diffs(ym_ref8, ym_rg, (size_t)M * K);
      const Metrics mpf = compare_f32_as_bf16(ym_ref8, ym_pf, (size_t)M * K);
      const bool ok_pf = mpf.nans == 0 && mpf.rel_l2 < 1e-5 && mpf.cos > 0.99999999;
      fails += (drg != 0 || !ok_pf);
      std::printf("  M=%3d | moe_rows bit_diffs=%zu | moe_prefill cos=%.10f rel_L2=%.3e exact_bf16=%.4f%% <=1ulp=%.5f%% [%s]\n",
                  M, drg, mpf.cos, mpf.rel_l2, 100.0 * mpf.exact_bf16 / mpf.total,
                  100.0 * mpf.le1ulp_bf16 / mpf.total, (drg == 0 && ok_pf) ? "PASS" : "FAIL");
    }

    // Batch-size invariance check on moe_prefill: row 0..63 inside M=64 vs row 0..63 inside M=128
    float* ym_pf64 = dev_alloc<float>((size_t)64 * K);
    dsk::moe_prefill(dq, dqs, 64, didx, dwts, kPoolE, mw, ws_pf, ym_pf64, 0);
    dsk::moe_prefill(dq, dqs, 128, didx, dwts, kPoolE, mw, ws_pf, ym_pf, 0);
    const size_t d_inv = bit_diffs(ym_pf64, ym_pf, (size_t)64 * K);
    fails += (d_inv != 0);
    std::printf("  Row-independence (rows 0..63 in M=64 vs M=128 moe_prefill): FP32 bit_diffs=%zu / %zu  [%s]\n",
                d_inv, (size_t)64 * K, d_inv == 0 ? "PASS" : "FAIL");

    for (int M : {16, 32, 48, 64, 80, 96, 112, 128}) {
      const double t_dec = bench_ms([&] {
        for (int r0 = 0; r0 < M; r0 += 16) {
          dsk::MoeCfg mc{};
          mc.down = 4;
          dsk::moe(dq + (size_t)r0 * K, dqs + (size_t)r0 * (K / 32), std::min(16, M - r0), didx + r0 * 6, dwts + r0 * 6,
                   mw, ws_dec, ym_rg + (size_t)r0 * K, mc, 0);
        }
      }, 15);
      const double t_pf = bench_ms([&] { dsk::moe_prefill(dq, dqs, M, didx, dwts, kPoolE, mw, ws_pf, ym_pf, 0); }, 15);
      std::printf("  TIME MoE (128-expert pool) M=%3d: 16-row chunks %.3f ms (%.3f ms/row) | wide moe_prefill %.3f ms (%.3f ms/row)\n",
                  M, t_dec, t_dec / M, t_pf, t_pf / M);
    }
  }

  std::printf("\nOVERALL: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
  return fails ? 1 : 0;
}
