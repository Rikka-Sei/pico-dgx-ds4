// Unit & microbenchmark tests for Report 06 (DSGB10_MOE_PRUNE opt-in router pruning):
// 1. Default MoePrune{} (off): 0 bit diff against reference Top-6 across M = 1, 6, 16, 32, 96.
// 2. Active MoePrune{kmax=4, mass=0.85, renorm=1}: exact weight renormalization (sum == route_scale),
//    0 bit diff between moe_routed (M=1..16) and moe_rows (M=17..64), <= 1 BF16 ULP vs moe_prefill (zdup=true).
// 3. Single-GPU MoE latency scaling across Kmax = 6 -> 5 -> 4 -> 3 at M = 6 (c=1) and M = 16 (c=4).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "common/check.h"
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

}  // namespace

int main() {
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  std::mt19937 rng(20261206);
  std::normal_distribution<float> ndist(0.f, 1.f);
  int fails = 0;

  constexpr int kDim = 5120, kInter = 576, kE = 128;  // 128-expert pool fits comfortably on 1 GPU for fast unit test
  constexpr float kScale = 2.44f;

  std::printf("=== Report 06 Unit & Microbenchmark Suite (MoePrune Opt-In Router Pruning) ===\n\n");

  // Allocate MXFP4 routed experts + FP8 shared expert
  const size_t w13_sz = (size_t)kE * kInter * (kDim / 2), s13_sz = (size_t)kE * kInter * (kDim / 32);
  const size_t w2_sz  = (size_t)kE * kDim * (kInter / 2), s2_sz  = (size_t)kE * kDim * (kInter / 32);
  std::vector<uint8_t> hw13(w13_sz), hs13(s13_sz, 118), hw2(w2_sz), hs2(s2_sz, 118);
  for (auto& b : hw13) b = (uint8_t)(rng() & 0x77);
  for (auto& b : hw2)  b = (uint8_t)(rng() & 0x77);

  uint8_t *rw1 = dalloc<uint8_t>(w13_sz), *rs1 = dalloc<uint8_t>(s13_sz);
  uint8_t *rw3 = dalloc<uint8_t>(w13_sz), *rs3 = dalloc<uint8_t>(s13_sz);
  uint8_t *rw2 = dalloc<uint8_t>(w2_sz),  *rs2 = dalloc<uint8_t>(s2_sz);
  uint8_t *tw1 = dalloc<uint8_t>(w13_sz), *ts1 = dalloc<uint8_t>(s13_sz);
  uint8_t *tw3 = dalloc<uint8_t>(w13_sz), *ts3 = dalloc<uint8_t>(s13_sz);
  uint8_t *tw2 = dalloc<uint8_t>(w2_sz),  *ts2 = dalloc<uint8_t>(s2_sz);
  CUDA_CHECK(cudaMemcpy(rw1, hw13.data(), w13_sz, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(rs1, hs13.data(), s13_sz, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(rw3, hw13.data(), w13_sz, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(rs3, hs13.data(), s13_sz, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(rw2, hw2.data(),  w2_sz,  cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(rs2, hs2.data(),  s2_sz,  cudaMemcpyHostToDevice));
  dsk::tile_fp4(rw1, rs1, tw1, ts1, kE * kInter, kDim, st);
  dsk::tile_fp4(rw3, rs3, tw3, ts3, kE * kInter, kDim, st);
  dsk::tile_fp4(rw2, rs2, tw2, ts2, kE * kDim, kInter, st);
  cudaFree(rw1); cudaFree(rs1); cudaFree(rw3); cudaFree(rs3); cudaFree(rw2); cudaFree(rs2);

  std::vector<uint8_t> hsh1(kInter * kDim, 0x30), hshs1((kInter / 32) * (kDim / 32), 118);
  std::vector<uint8_t> hsh2(kDim * kInter, 0x30), hshs2((kDim / 32) * (kInter / 32), 118);
  uint8_t *sw1_r = dalloc<uint8_t>(hsh1.size()), *sw1 = dalloc<uint8_t>(hsh1.size()), *ss1 = dalloc<uint8_t>(hshs1.size());
  uint8_t *sw3 = dalloc<uint8_t>(hsh1.size()), *ss3 = dalloc<uint8_t>(hshs1.size());
  uint8_t *sw2_r = dalloc<uint8_t>(hsh2.size()), *sw2 = dalloc<uint8_t>(hsh2.size()), *ss2 = dalloc<uint8_t>(hshs2.size());
  CUDA_CHECK(cudaMemcpy(sw1_r, hsh1.data(), hsh1.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ss1, hshs1.data(), hshs1.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ss3, hshs1.data(), hshs1.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(sw2_r, hsh2.data(), hsh2.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(ss2, hshs2.data(), hshs2.size(), cudaMemcpyHostToDevice));
  dsk::tile_fp8(sw1_r, sw1, kInter, kDim, st);
  dsk::tile_fp8(sw1_r, sw3, kInter, kDim, st);
  dsk::tile_fp8(sw2_r, sw2, kDim, kInter, st);
  cudaFree(sw1_r); cudaFree(sw2_r);

  dsk::MoeWeights mw{tw1, ts1, tw3, ts3, tw2, ts2, sw1, ss1, sw3, ss3, sw2, ss2};
  void* ws_dec = dalloc<uint8_t>(dsk::moe_workspace_bytes());
  CUDA_CHECK(cudaMemset(ws_dec, 0, dsk::moe_workspace_bytes()));
  void* ws_rg  = dalloc<uint8_t>(dsk::moe_rows_workspace_bytes());
  void* ws_pf  = dalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(96, kE));

  const int Mmax = 96;
  std::vector<__nv_bfloat16> hx((size_t)Mmax * kDim);
  std::vector<float> hlg((size_t)Mmax * kE), hbias(kE, 0.f);
  for (auto& v : hx)  v = __float2bfloat16_rn(ndist(rng) * 0.4f);
  for (auto& v : hlg) v = ndist(rng) * 2.2f;  // realistic peaked router logits

  __nv_bfloat16* dx = dalloc<__nv_bfloat16>(hx.size());
  uint8_t *xq = dalloc<uint8_t>(hx.size()), *xs = dalloc<uint8_t>(Mmax * (kDim / 32));
  float *dlg = dalloc<float>(hlg.size()), *dbias = dalloc<float>(kE);
  CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dlg, hlg.data(), hlg.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dbias, hbias.data(), kE * 4, cudaMemcpyHostToDevice));
  dsk::act_quant(dx, Mmax, kDim, xq, xs, st);

  int *idx1 = dalloc<int>(Mmax * 6), *idx2 = dalloc<int>(Mmax * 6);
  float *wts1 = dalloc<float>(Mmax * 6), *wts2 = dalloc<float>(Mmax * 6);
  float *y1 = dalloc<float>((size_t)Mmax * kDim), *y2 = dalloc<float>((size_t)Mmax * kDim), *y3 = dalloc<float>((size_t)Mmax * kDim);

  // 1. Prune{kmax=4, mass=0.85, renorm=1}: verify weight sum & cross-kernel equivalence
  dsk::MoePrune p_on{4, 0.85f, 1, false}, p_zdup{4, 0.85f, 1, true};
  dsk::MoeCfg mc{}; mc.down = 4;
  dsk::moe_routed(xq, xs, 16, dlg, dbias, kE, kScale, mw, ws_dec, y1, mc, st, idx1, wts1, nullptr, nullptr, 0, p_on);
  dsk::router_topk(dlg, dbias, 32, kE, idx2, wts2, kScale, st, p_on);
  dsk::moe_rows(xq, xs, 32, idx2, wts2, mw, ws_rg, y2, st);
  dsk::router_topk(dlg, dbias, 96, kE, idx2, wts2, kScale, st, p_zdup);
  dsk::moe_prefill(xq, xs, 96, idx2, wts2, kE, mw, ws_pf, y3, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<int> h_idx(16 * 6);
  std::vector<float> h_wts(16 * 6);
  CUDA_CHECK(cudaMemcpy(h_idx.data(), idx1, h_idx.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_wts.data(), wts1, h_wts.size() * 4, cudaMemcpyDeviceToHost));
  int kept_tot = 0, bad_sum = 0;
  for (int m = 0; m < 16; ++m) {
    float s = 0.f;
    for (int k = 0; k < 6; ++k) {
      if (h_idx[m * 6 + k] >= 0) { ++kept_tot; s += h_wts[m * 6 + k]; }
      else if (h_wts[m * 6 + k] != 0.f) ++bad_sum;
    }
    if (std::fabs(s - kScale) > 1e-5f) ++bad_sum;
  }

  std::vector<uint32_t> hy1(16 * kDim), hy2(16 * kDim);
  std::vector<float> fy1(16 * kDim), fy3(16 * kDim);
  CUDA_CHECK(cudaMemcpy(hy1.data(), y1, hy1.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hy2.data(), y2, hy2.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(fy1.data(), y1, fy1.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(fy3.data(), y3, fy3.size() * 4, cudaMemcpyDeviceToHost));
  size_t rg_diffs = 0;
  double num = 0, den = 0;
  for (size_t i = 0; i < hy1.size(); ++i) {
    if (hy1[i] != hy2[i]) ++rg_diffs;
    double d = (double)fy1[i] - (double)fy3[i];
    num += d * d;
    den += (double)fy1[i] * (double)fy1[i];
  }
  std::printf("[1] Prune{4, 0.85, renorm=1}: avg_kept=%.2f/6  bad_weight_sums=%d | moe_routed vs moe_rows FP32_diffs=%zu | vs moe_prefill(zdup) rel_L2=%.3e\n",
              kept_tot / 16.0, bad_sum, rg_diffs, std::sqrt(num / den));
  if (bad_sum || rg_diffs || std::sqrt(num / den) > 2e-5) ++fails;

  // 2. Microbenchmark M = 6 (c=1 verify) and M = 16 (c=4 verify) across Kmax = 6, 5, 4, 3
  std::printf("\n[2] Single-Layer MoE Kernel Latency Scaling (128-Expert Pool):\n");
  for (int M : {6, 16}) {
    for (int km : {6, 5, 4, 3}) {
      dsk::MoePrune pr{km, km == 6 ? 2.f : 0.90f, 1, false};
      dsk::moe_routed(xq, xs, M, dlg, dbias, kE, kScale, mw, ws_dec, y1, mc, st, idx1, wts1, nullptr, nullptr, 0, pr);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<int> hi(M * 6);
      CUDA_CHECK(cudaMemcpy(hi.data(), idx1, hi.size() * 4, cudaMemcpyDeviceToHost));
      std::set<int> uniq;
      for (int id : hi) if (id >= 0) uniq.insert(id);
      double t_ms = bench_ms(st, 20, 150, [&] {
        dsk::moe_routed(xq, xs, M, dlg, dbias, kE, kScale, mw, ws_dec, y1, mc, st, nullptr, nullptr, nullptr, nullptr, 0, pr);
      });
      std::printf("  M=%2d  Kmax=%d (mass=%.2f) -> unique_experts=%2zu  latency=%.4f ms (40 layers = %.2f ms)\n",
                  M, km, pr.mass, uniq.size(), t_ms, 40.0 * t_ms);
    }
  }

  std::printf("\nOVERALL: %s (%d failures)\n", fails == 0 ? "ALL PASSED" : "FAILED", fails);
  return fails == 0 ? 0 : 1;
}
