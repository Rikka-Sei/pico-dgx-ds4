// Unit & microbenchmark tests for Report 05:
// 1. gemv_fp4w_woa vs gemv_woa on MXFP4-rounded weights (M = 1..16, fused act_quant): 0 bit diffs + latency.
// 2. gemv_fp4x vs gemv_fp8 on MXFP4-rounded weights across main_proj, wq_b, wo_b (M = 1..16): <= 1 BF16 ULP,
//    0 bit diffs across repeated/cross-stream launches (strict determinism), + latency.
// 3. Minimum-MSE ue8m0 scale selection (mse=true) vs max-abs scale (mse=false) on heavy-tailed FP8 weights.
// 4. gemv_bf16x_norm_masked at M = 5..16 (DSGB10_CERT_BATCH=1) vs gemv_bf16x_norm: 0 bit diffs on active CTAs.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "common/check.h"
#include "dspark/dspark.h"
#include "kernels/dsk.h"

namespace {

template <class T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

template <class Fn>
double bench_ms(cudaStream_t st, int warmup, int reps, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0, st));
  for (int i = 0; i < reps; ++i) fn();
  CUDA_CHECK(cudaEventRecord(e1, st));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return (double)ms / reps;
}

uint8_t f_to_fp8(float v) {
  float c = std::fmin(std::fmax(v, -448.f), 448.f);
  return (uint8_t)__nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3);
}

}  // namespace

int main() {
  cudaStream_t st, st2;
  CUDA_CHECK(cudaStreamCreate(&st));
  CUDA_CHECK(cudaStreamCreate(&st2));
  std::mt19937 rng(20261206);
  std::normal_distribution<float> ndist(0.0f, 1.0f);
  int fails = 0;

  std::printf("=== Report 05 Unit & Microbenchmark Suite (MXFP4 DSpark Blocks & Batch Cert Head) ===\n\n");

  // ---------------------------------------------------------------------------
  // 1. gemv_fp4w_woa vs gemv_woa (N = 2048, K = 4096, group_rows = 1024, M = 1..16)
  // ---------------------------------------------------------------------------
  {
    std::printf("[1] gemv_fp4w_woa vs gemv_woa (N=2048, K=4096, group=1024, fused act_quant):\n");
    const int N = 2048, K = 4096, grp = 1024, ldx = K * (N / grp);
    std::vector<uint8_t> hw((size_t)N * K), hs((size_t)(N / 32) * (K / 32));
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = f_to_fp8(ndist(rng) * 32.0f);
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = (uint8_t)(115 + (rng() % 5));  // real DSpark block scale range

    uint8_t *dw_raw = dalloc<uint8_t>(hw.size()), *dw_l1 = dalloc<uint8_t>(hw.size()), *ds = dalloc<uint8_t>(hs.size());
    CUDA_CHECK(cudaMemcpy(dw_raw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    dsk::tile_fp8(dw_raw, dw_l1, N, K, st);
    // Round dw_l1 in-place to exact MXFP4 values so gemv_woa and gemv_fp4w_woa see identical weight values
    dspark::sim_fp4(dw_l1, ds, N, K, true, st);

    uint8_t *w4 = dalloc<uint8_t>((size_t)N * K / 2), *s4 = dalloc<uint8_t>((size_t)N * K / 32);
    dspark::fp4_tiles_w(dw_l1, ds, w4, s4, N, K, true, false, st);

    std::vector<__nv_bfloat16> hx((size_t)16 * ldx);
    for (auto& v : hx) v = __float2bfloat16_rn(ndist(rng) * 0.5f);
    __nv_bfloat16* dx = dalloc<__nv_bfloat16>(hx.size());
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

    __nv_bfloat16 *y_ref = dalloc<__nv_bfloat16>(16 * N), *y_tst = dalloc<__nv_bfloat16>(16 * N);
    uint8_t *q_ref = dalloc<uint8_t>(16 * N), *q_tst = dalloc<uint8_t>(16 * N);
    uint8_t *qs_ref = dalloc<uint8_t>(16 * (N / 32)), *qs_tst = dalloc<uint8_t>(16 * (N / 32));
    dsk::GemvCfg cw{1, 4, 4};

    for (int M : {1, 5, 7, 8, 12, 15, 16}) {
      dsk::gemv_woa(dx, M, dw_l1, ds, N, K, grp, y_ref, cw, false, st, q_ref, qs_ref);
      dsk::gemv_fp4w_woa(dx, M, w4, s4, N, K, grp, y_tst, cw, st, q_tst, qs_tst);
      CUDA_CHECK(cudaStreamSynchronize(st));

      std::vector<uint16_t> hy1(M * N), hy2(M * N);
      std::vector<uint8_t> hq1(M * N), hq2(M * N), hqs1(M * (N / 32)), hqs2(M * (N / 32));
      CUDA_CHECK(cudaMemcpy(hy1.data(), y_ref, hy1.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hy2.data(), y_tst, hy2.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hq1.data(), q_ref, hq1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hq2.data(), q_tst, hq2.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hqs1.data(), qs_ref, hqs1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(hqs2.data(), qs_tst, hqs2.size(), cudaMemcpyDeviceToHost));

      size_t bd_y = 0, bd_q = 0, bd_qs = 0;
      for (size_t i = 0; i < hy1.size(); ++i) bd_y += (hy1[i] != hy2[i]);
      for (size_t i = 0; i < hq1.size(); ++i) bd_q += (hq1[i] != hq2[i]);
      for (size_t i = 0; i < hqs1.size(); ++i) bd_qs += (hqs1[i] != hqs2[i]);
      std::printf("  M=%2d: bf16_bit_diffs=%zu/%zu  q_bit_diffs=%zu/%zu  qs_bit_diffs=%zu/%zu\n",
                  M, bd_y, hy1.size(), bd_q, hq1.size(), bd_qs, hqs1.size());
      if (bd_y || bd_q || bd_qs) ++fails;
    }

    const double t8_m5 = bench_ms(st, 20, 200, [&] { dsk::gemv_woa(dx, 5, dw_l1, ds, N, K, grp, nullptr, cw, false, st, q_ref, qs_ref); });
    const double t4_m5 = bench_ms(st, 20, 200, [&] { dsk::gemv_fp4w_woa(dx, 5, w4, s4, N, K, grp, nullptr, cw, st, q_tst, qs_tst); });
    const double t8_m15 = bench_ms(st, 20, 200, [&] { dsk::gemv_woa(dx, 15, dw_l1, ds, N, K, grp, nullptr, cw, false, st, q_ref, qs_ref); });
    const double t4_m15 = bench_ms(st, 20, 200, [&] { dsk::gemv_fp4w_woa(dx, 15, w4, s4, N, K, grp, nullptr, cw, st, q_tst, qs_tst); });
    std::printf("  3x wo_a latency (M=5):  FP8=%.4f ms -> MXFP4=%.4f ms (%.2fx, delta=%+.4f ms)\n",
                3 * t8_m5, 3 * t4_m5, t8_m5 / t4_m5, 3 * (t4_m5 - t8_m5));
    std::printf("  3x wo_a latency (M=15): FP8=%.4f ms -> MXFP4=%.4f ms (%.2fx, delta=%+.4f ms)\n\n",
                3 * t8_m15, 3 * t4_m15, t8_m15 / t4_m15, 3 * (t4_m15 - t8_m15));

    cudaFree(dw_raw); cudaFree(dw_l1); cudaFree(ds); cudaFree(w4); cudaFree(s4);
    cudaFree(dx); cudaFree(y_ref); cudaFree(y_tst); cudaFree(q_ref); cudaFree(q_tst); cudaFree(qs_ref); cudaFree(qs_tst);
  }

  // ---------------------------------------------------------------------------
  // 2. gemv_fp4x vs gemv_fp8 on main_proj, wq_b, wo_b (M = 1..16)
  // ---------------------------------------------------------------------------
  {
    std::printf("[2] gemv_fp4x vs gemv_fp8 (main_proj, wq_b, wo_b; M = 1..16):\n");
    struct Site { const char* name; int N, K, mult; dsk::GemvCfg cfg; int m_bench; };
    const Site sites[3] = {
        {"main_proj", 1280, 15360, 1, dsk::GemvCfg{1, 1, 16, true, true}, 8},
        {"wq_b",      8192,  1280, 3, dsk::GemvCfg{2, 1,  8, true, true}, 5},
        {"wo_b",      5120,  2048, 3, dsk::GemvCfg{2, 1, 16, true, true}, 5},
    };
    double tot_fp8 = 0, tot_fp4 = 0;
    for (const Site& s : sites) {
      std::vector<uint8_t> hw((size_t)s.N * s.K), hs((size_t)(s.N / 32) * (s.K / 32));
      for (size_t i = 0; i < hw.size(); ++i) hw[i] = f_to_fp8(ndist(rng) * 32.0f);
      for (size_t i = 0; i < hs.size(); ++i) hs[i] = (uint8_t)(115 + (rng() % 5));
      uint8_t *dw_raw = dalloc<uint8_t>(hw.size()), *dw_l1 = dalloc<uint8_t>(hw.size()), *ds = dalloc<uint8_t>(hs.size());
      CUDA_CHECK(cudaMemcpy(dw_raw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
      dsk::tile_fp8(dw_raw, dw_l1, s.N, s.K, st);
      dspark::sim_fp4(dw_l1, ds, s.N, s.K, true, st);

      uint8_t *w4 = dalloc<uint8_t>((size_t)s.N * s.K / 2), *s4 = dalloc<uint8_t>((size_t)s.N * s.K / 32);
      dspark::fp4_tiles_x(dw_l1, ds, w4, s4, s.N, s.K, true, false, st);

      std::vector<__nv_bfloat16> hx((size_t)16 * s.K);
      for (auto& v : hx) v = __float2bfloat16_rn(ndist(rng) * 0.5f);
      __nv_bfloat16* dx = dalloc<__nv_bfloat16>(hx.size());
      uint8_t *xq = dalloc<uint8_t>(hx.size()), *xs = dalloc<uint8_t>(16 * (s.K / 32));
      CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
      dsk::act_quant(dx, 16, s.K, xq, xs, st);

      __nv_bfloat16 *y_ref = dalloc<__nv_bfloat16>(16 * s.N), *y_tst = dalloc<__nv_bfloat16>(16 * s.N), *y_det = dalloc<__nv_bfloat16>(16 * s.N);
      size_t tot_elem = 0, ulp1 = 0, ulp_gt1 = 0, det_diff = 0;
      for (int M : {1, 5, 7, 8, 12, 15, 16}) {
        dsk::gemv_fp8(xq, xs, M, dw_l1, ds, s.N, s.K, y_ref, s.cfg, st);
        dsk::gemv_fp4x(xq, xs, M, w4, s4, s.N, s.K, y_tst, s.cfg, st);
        dsk::gemv_fp4x(xq, xs, M, w4, s4, s.N, s.K, y_det, s.cfg, st2);
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaStreamSynchronize(st2));

        std::vector<uint16_t> h1(M * s.N), h2(M * s.N), hd(M * s.N);
        CUDA_CHECK(cudaMemcpy(h1.data(), y_ref, h1.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h2.data(), y_tst, h2.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hd.data(), y_det, hd.size() * 2, cudaMemcpyDeviceToHost));
        tot_elem += h1.size();
        for (size_t i = 0; i < h1.size(); ++i) {
          if (hd[i] != h2[i]) ++det_diff;
          int diff = std::abs((int)h1[i] - (int)h2[i]);
          if (diff == 1) ++ulp1;
          else if (diff > 1) ++ulp_gt1;
        }
      }
      const double t8 = bench_ms(st, 20, 200, [&] { dsk::gemv_fp8(xq, xs, s.m_bench, dw_l1, ds, s.N, s.K, y_ref, s.cfg, st); });
      const double t4 = bench_ms(st, 20, 200, [&] { dsk::gemv_fp4x(xq, xs, s.m_bench, w4, s4, s.N, s.K, y_tst, s.cfg, st); });
      tot_fp8 += s.mult * t8;
      tot_fp4 += s.mult * t4;
      std::printf("  %-10s (%dx M=%d): exact=%zu/%zu  1_ulp=%zu (%.2e)  >1_ulp=%zu  det_diff=%zu | FP8=%.4f ms -> MXFP4=%.4f ms (%.2fx)\n",
                  s.name, s.mult, s.m_bench, tot_elem - ulp1 - ulp_gt1, tot_elem, ulp1, (double)ulp1 / tot_elem,
                  ulp_gt1, det_diff, s.mult * t8, s.mult * t4, t8 / t4);
      if (ulp_gt1 > 0 || det_diff > 0 || (double)ulp1 / tot_elem > 2e-4) ++fails;

      cudaFree(dw_raw); cudaFree(dw_l1); cudaFree(ds); cudaFree(w4); cudaFree(s4);
      cudaFree(dx); cudaFree(xq); cudaFree(xs); cudaFree(y_ref); cudaFree(y_tst); cudaFree(y_det);
    }
    std::printf("  Combined main_proj + 3*(wq_b + wo_b): FP8=%.4f ms -> MXFP4=%.4f ms (delta=%+.4f ms)\n\n",
                tot_fp8, tot_fp4, tot_fp4 - tot_fp8);
  }

  // ---------------------------------------------------------------------------
  // 3. Minimum-MSE ue8m0 scale selection (mse=true) vs max-abs (mse=false)
  // ---------------------------------------------------------------------------
  {
    std::printf("[3] Minimum-MSE ue8m0 Scale Selection vs Max-Abs Scale (Outlier-Bearing FP8 Weights):\n");
    const int N = 1024, K = 1280;
    std::vector<uint8_t> hw((size_t)N * K), hs((size_t)(N / 32) * (K / 32), 118);
    for (size_t i = 0; i < hw.size(); ++i) {
      // Realistic projection weight distribution: Gaussian bulk + 3% heavy tail outliers
      float z = ndist(rng) * ((rng() % 100 < 3) ? 4.2f : 1.0f) * 28.0f;
      hw[i] = f_to_fp8(z);
    }
    std::vector<__nv_bfloat16> hx((size_t)8 * K);
    for (auto& v : hx) v = __float2bfloat16_rn(ndist(rng) * 0.5f);

    uint8_t *dw_raw = dalloc<uint8_t>(hw.size()), *dw_l1 = dalloc<uint8_t>(hw.size()), *ds = dalloc<uint8_t>(hs.size());
    CUDA_CHECK(cudaMemcpy(dw_raw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    dsk::tile_fp8(dw_raw, dw_l1, N, K, st);

    uint8_t *w4_amax = dalloc<uint8_t>((size_t)N * K / 2), *s4_amax = dalloc<uint8_t>((size_t)N * K / 32);
    uint8_t *w4_mse  = dalloc<uint8_t>((size_t)N * K / 2), *s4_mse  = dalloc<uint8_t>((size_t)N * K / 32);
    dspark::fp4_tiles_x(dw_l1, ds, w4_amax, s4_amax, N, K, true, false, st);
    dspark::fp4_tiles_x(dw_l1, ds, w4_mse,  s4_mse,  N, K, true, true,  st);

    __nv_bfloat16* dx = dalloc<__nv_bfloat16>(hx.size());
    uint8_t *xq = dalloc<uint8_t>(hx.size()), *xs = dalloc<uint8_t>(8 * (K / 32));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    dsk::act_quant(dx, 8, K, xq, xs, st);

    __nv_bfloat16 *y_fp8 = dalloc<__nv_bfloat16>(8 * N), *y_amax = dalloc<__nv_bfloat16>(8 * N), *y_mse = dalloc<__nv_bfloat16>(8 * N);
    dsk::GemvCfg cfg{2, 1, 8, true, true};
    dsk::gemv_fp8(xq, xs, 8, dw_l1, ds, N, K, y_fp8, cfg, st);
    dsk::gemv_fp4x(xq, xs, 8, w4_amax, s4_amax, N, K, y_amax, cfg, st);
    dsk::gemv_fp4x(xq, xs, 8, w4_mse,  s4_mse,  N, K, y_mse,  cfg, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<__nv_bfloat16> hf(8 * N), ha(8 * N), hm(8 * N);
    CUDA_CHECK(cudaMemcpy(hf.data(), y_fp8,  hf.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ha.data(), y_amax, ha.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hm.data(), y_mse,  hm.size() * 2, cudaMemcpyDeviceToHost));
    double ref2 = 0, err_amax = 0, err_mse = 0;
    for (size_t i = 0; i < hf.size(); ++i) {
      double r = __bfloat162float(hf[i]), a = __bfloat162float(ha[i]), m = __bfloat162float(hm[i]);
      ref2 += r * r;
      err_amax += (r - a) * (r - a);
      err_mse  += (r - m) * (r - m);
    }
    std::printf("  Output rel_L2 vs original FP8: amax=%.5f  min-MSE=%.5f (MSE reduced by %.1f%%)\n\n",
                std::sqrt(err_amax / ref2), std::sqrt(err_mse / ref2), 100.0 * (1.0 - err_mse / err_amax));
    if (!(err_mse <= err_amax)) ++fails;

    cudaFree(dw_raw); cudaFree(dw_l1); cudaFree(ds); cudaFree(w4_amax); cudaFree(s4_amax); cudaFree(w4_mse); cudaFree(s4_mse);
    cudaFree(dx); cudaFree(xq); cudaFree(xs); cudaFree(y_fp8); cudaFree(y_amax); cudaFree(y_mse);
  }

  // ---------------------------------------------------------------------------
  // 4. gemv_bf16x_norm_masked at M = 5, 8, 9, 12, 16 (DSGB10_CERT_BATCH=1)
  // ---------------------------------------------------------------------------
  {
    std::printf("[4] gemv_bf16x_norm_masked vs gemv_bf16x_norm (M = 5..16, N = 32320, K = 5120):\n");
    const int N = 32320, K = 5120, n_ctas = N / 16;
    std::vector<__nv_bfloat16> hw((size_t)N * K), hnw(K), hx((size_t)16 * K);
    for (auto& v : hw) v = __float2bfloat16_rn(ndist(rng) * 0.04f);
    for (auto& v : hnw) v = __float2bfloat16_rn(0.8f + 0.4f * std::fabs(ndist(rng)));
    for (auto& v : hx) v = __float2bfloat16_rn(ndist(rng) * 0.5f);

    uint8_t *dw_raw = dalloc<uint8_t>(hw.size() * 2), *dw_tiled = dalloc<uint8_t>(hw.size() * 2);
    CUDA_CHECK(cudaMemcpy(dw_raw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    dsk::tile_fp8(dw_raw, dw_tiled, N, 2 * K, st);
    size_t cbytes = 0;
    int raw_tiles = 0;
    uint8_t* dw_coded = dsk::bf16x_encode(dw_tiled, N, K, &cbytes, &raw_tiles, st);

    __nv_bfloat16 *dnw = dalloc<__nv_bfloat16>(K), *dx = dalloc<__nv_bfloat16>(hx.size());
    CUDA_CHECK(cudaMemcpy(dnw, hnw.data(), K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));

    std::vector<uint8_t> hmask(n_ctas, 0);
    for (int i = 0; i < n_ctas; i += 33) hmask[i] = 1;  // ~3% surviving CTAs
    uint8_t* dmask = dalloc<uint8_t>(n_ctas);
    CUDA_CHECK(cudaMemcpy(dmask, hmask.data(), n_ctas, cudaMemcpyHostToDevice));

    float *y_ref = dalloc<float>((size_t)16 * N), *y_tst = dalloc<float>((size_t)16 * N);
    dsk::GemvCfg chead{2, 1, 16};
    for (int M : {5, 8, 9, 12, 16}) {
      CUDA_CHECK(cudaMemsetAsync(y_tst, 0, (size_t)M * N * 4, st));
      dsk::gemv_bf16x_norm(dx, dnw, 1e-6f, M, dw_coded, N, K, y_ref, nullptr, chead, st);
      dsk::gemv_bf16x_norm_masked(dx, dnw, 1e-6f, M, dw_coded, N, K, y_tst, chead, dmask, st);
      CUDA_CHECK(cudaStreamSynchronize(st));

      std::vector<uint32_t> h1((size_t)M * N), h2((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(h1.data(), y_ref, h1.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h2.data(), y_tst, h2.size() * 4, cudaMemcpyDeviceToHost));
      size_t active_diffs = 0, masked_nonzero = 0;
      for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
          const size_t idx = (size_t)m * N + n;
          if (hmask[n / 16]) active_diffs += (h1[idx] != h2[idx]);
          else masked_nonzero += (h2[idx] != 0u);
        }
      }
      std::printf("  M=%2d: active_FP32_bit_diffs=%zu  masked_untouched_errors=%zu\n", M, active_diffs, masked_nonzero);
      if (active_diffs || masked_nonzero) ++fails;
    }
    const double t_full = bench_ms(st, 10, 100, [&] { dsk::gemv_bf16x_norm(dx, dnw, 1e-6f, 16, dw_coded, N, K, y_ref, nullptr, chead, st); });
    const double t_mask = bench_ms(st, 10, 100, [&] { dsk::gemv_bf16x_norm_masked(dx, dnw, 1e-6f, 16, dw_coded, N, K, y_tst, chead, dmask, st); });
    std::printf("  M=16 coded head latency: full=%.3f ms vs 3%% masked=%.3f ms (%.2fx)\n\n", t_full, t_mask, t_full / t_mask);

    cudaFree(dw_raw); cudaFree(dw_tiled); cudaFree(dw_coded); cudaFree(dnw); cudaFree(dx);
    cudaFree(dmask); cudaFree(y_ref); cudaFree(y_tst);
  }

  CUDA_CHECK(cudaStreamDestroy(st));
  CUDA_CHECK(cudaStreamDestroy(st2));
  std::printf("OVERALL: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
  return fails == 0 ? 0 : 1;
}
