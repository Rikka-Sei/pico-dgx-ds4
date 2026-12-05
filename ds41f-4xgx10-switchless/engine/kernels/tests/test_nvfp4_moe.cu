// Unit test & micro-benchmark for NVFP4 routed MoE kernels across all row regimes:
//   - dsk::moe (M=1 down=2, M=5 down=4)
//   - dsk::moe r16 (M=12, M=16)
//   - dsk::moe_rows exact wide (M=32)
//   - dsk::moe_prefill fused (M=64), unfused (M=128), and dgrp=4 (M=128)
// Compares every path against an exact CPU FP32 reference AND cross-checks consistency between paths.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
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

constexpr int kDim = 5120, kInter = 576, kTopK = 6;

static float e2m1_h(uint8_t c) {
  static const float t[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (c & 8) ? -t[c & 7] : t[c & 7];
}
static float ue4m3_h(uint8_t u) {
  u &= 0x7Fu;
  int e = (u >> 3) & 15, m = u & 7;
  return (e == 0) ? std::ldexp((float)m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
}
static float e4m3_h(uint8_t u) {
  float sign = (u & 0x80u) ? -1.f : 1.f;
  return sign * ue4m3_h(u);
}
static float ue8m0_h(uint8_t e) { return std::ldexp(1.0f, (int)e - 127); }
static float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

struct Metrics {
  double cos_sim;
  double rel_l2;
  double max_abs;
  int nans;
};

static Metrics compare(const std::vector<float>& ref, const std::vector<float>& got, int rows) {
  double dot = 0, na = 0, nb = 0, err2 = 0, max_abs = 0;
  int nans = 0;
  const size_t n = (size_t)rows * kDim;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(got[i])) {
      ++nans;
      continue;
    }
    double a = ref[i], b = got[i];
    dot += a * b;
    na += a * a;
    nb += b * b;
    double d = a - b;
    err2 += d * d;
    max_abs = std::max(max_abs, std::fabs(d));
  }
  double cos_sim = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : (na == 0 && nb == 0 ? 1.0 : 0.0);
  double rel_l2 = na > 0 ? std::sqrt(err2 / na) : std::sqrt(err2);
  return {cos_sim, rel_l2, max_abs, nans};
}

static uint8_t f32_to_ue4m3_h(float x) {
  float c = std::min(std::max(x, 0.0f), 448.0f);
  __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3);
  return (uint8_t)(s & 0x7Fu);
}
static float q_e2m1_h(float x) {
  float ax = std::fabs(x);
  float mag;
  if (ax < 0.25f) mag = 0.f;
  else if (ax < 0.75f) mag = 0.5f;
  else if (ax < 1.25f) mag = 1.0f;
  else if (ax < 1.75f) mag = 1.5f;
  else if (ax < 2.5f) mag = 2.0f;
  else if (ax < 3.5f) mag = 3.0f;
  else if (ax < 5.0f) mag = 4.0f;
  else mag = 6.0f;
  // round-to-nearest-even ties (exact match to hardware cvt.rn.satfinite.e2m1x2.f32)
  if (ax == 0.25f) mag = 0.f;
  else if (ax == 0.75f) mag = 1.0f;
  else if (ax == 1.25f) mag = 1.0f;
  else if (ax == 1.75f) mag = 2.0f;
  else if (ax == 2.5f) mag = 2.0f;
  else if (ax == 3.5f) mag = 4.0f;
  else if (ax == 5.0f) mag = 4.0f;
  return x < 0.f ? -mag : mag;
}

// Exact CPU W4A4 reference matching GPU NVFP4 quantization (fp8 act -> dynamic per-row NVFP4, h -> g_h=1/24 NVFP4)
static void cpu_ref_w4a4_row(int m, const std::vector<uint8_t>& hXq, const std::vector<uint8_t>& hXs,
                             const std::vector<int>& hIdx, const std::vector<float>& hWts,
                             const std::vector<uint8_t>& w1, const std::vector<uint8_t>& s1,
                             const std::vector<float>& ws2_1, const std::vector<uint8_t>& w3,
                             const std::vector<uint8_t>& s3, const std::vector<float>& ws2_3,
                             const std::vector<uint8_t>& w2, const std::vector<uint8_t>& s2,
                             const std::vector<float>& ws2_2, const std::vector<uint8_t>& sh_w1,
                             const std::vector<uint8_t>& sh_s1, const std::vector<uint8_t>& sh_w3,
                             const std::vector<uint8_t>& sh_s3, const std::vector<uint8_t>& sh_w2,
                             const std::vector<uint8_t>& sh_s2, float* out) {
  std::vector<float> xf8(kDim), xf4(kDim);
  float rmax = 0.f;
  for (int k = 0; k < kDim; ++k) {
    float v = e4m3_h(hXq[(size_t)m * kDim + k]) * ue8m0_h(hXs[(size_t)m * (kDim / 32) + (k / 32)]);
    xf8[k] = v;
    rmax = std::max(rmax, std::fabs(v));
  }
  float gs = std::max(rmax, 1e-6f) / (6.0f * 448.0f);
  for (int b = 0; b < kDim / 16; ++b) {
    float amax = 0.f;
    for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(xf8[b * 16 + j]));
    uint8_t sf = f32_to_ue4m3_h(amax / (6.0f * gs));
    float sv = ue4m3_h(sf);
    float inv = sv > 0.f ? (1.0f / (sv * gs)) : 0.f;
    for (int j = 0; j < 16; ++j) xf4[b * 16 + j] = q_e2m1_h(xf8[b * 16 + j] * inv) * sv * gs;
  }

  std::fill(out, out + kDim, 0.f);
  std::vector<std::pair<int, float>> picks;
  for (int k = 0; k < kTopK; ++k) picks.emplace_back(hIdx[m * kTopK + k], hWts[m * kTopK + k]);
  std::sort(picks.begin(), picks.end());

  const size_t w13_b = (size_t)kInter * (kDim / 2), s13_b = (size_t)kInter * (kDim / 16);
  const size_t w2_b = (size_t)kDim * (kInter / 2), s2_b = (size_t)kDim * (kInter / 16);
  std::vector<float> h(kInter);

  for (auto [e, rw] : picks) {
    const uint8_t* ew1 = w1.data() + (size_t)e * w13_b;
    const uint8_t* es1 = s1.data() + (size_t)e * s13_b;
    const uint8_t* ew3 = w3.data() + (size_t)e * w13_b;
    const uint8_t* es3 = s3.data() + (size_t)e * s13_b;
    for (int n = 0; n < kInter; ++n) {
      double g = 0.0, u = 0.0;
      for (int k = 0; k < kDim; ++k) {
        uint8_t b1 = ew1[(size_t)n * (kDim / 2) + (k >> 1)];
        uint8_t b3 = ew3[(size_t)n * (kDim / 2) + (k >> 1)];
        uint8_t n1 = (k & 1) ? (b1 >> 4) : (b1 & 15);
        uint8_t n3 = (k & 1) ? (b3 >> 4) : (b3 & 15);
        float sv1 = ue4m3_h(es1[(size_t)n * (kDim / 16) + (k >> 4)]) * ws2_1[e];
        float sv3 = ue4m3_h(es3[(size_t)n * (kDim / 16) + (k >> 4)]) * ws2_3[e];
        g += (double)xf4[k] * (double)(e2m1_h(n1) * sv1);
        u += (double)xf4[k] * (double)(e2m1_h(n3) * sv3);
      }
      float gt = bf16_round((float)g), up = bf16_round((float)u);
      up = std::min(std::max(up, -10.f), 10.f);
      gt = std::min(gt, 10.f);
      h[n] = bf16_round(gt / (1.0f + std::exp(-gt)) * up);
    }
    // Quantize h with g_h = 1/24
    for (int b = 0; b < kInter / 16; ++b) {
      float amax = 0.f;
      for (int j = 0; j < 16; ++j) amax = std::max(amax, std::fabs(h[b * 16 + j]));
      uint8_t sf = f32_to_ue4m3_h(amax * 4.0f);
      float sv = ue4m3_h(sf);
      float inv = sv > 0.f ? (24.0f / sv) : 0.f;
      for (int j = 0; j < 16; ++j) h[b * 16 + j] = q_e2m1_h(h[b * 16 + j] * inv) * sv * (1.0f / 24.0f);
    }
    const uint8_t* ew2 = w2.data() + (size_t)e * w2_b;
    const uint8_t* es2 = s2.data() + (size_t)e * s2_b;
    for (int n = 0; n < kDim; ++n) {
      double acc = 0.0;
      for (int k = 0; k < kInter; ++k) {
        uint8_t b2 = ew2[(size_t)n * (kInter / 2) + (k >> 1)];
        uint8_t n2 = (k & 1) ? (b2 >> 4) : (b2 & 15);
        float sv2 = ue4m3_h(es2[(size_t)n * (kInter / 16) + (k >> 4)]) * ws2_2[e];
        acc += (double)h[k] * (double)(e2m1_h(n2) * sv2);
      }
      out[n] += bf16_round((float)acc * rw);
    }
  }
  // Shared expert: FP8 act_quant on h before sh_w2 (matching GPU k_moe_up)
  for (int n = 0; n < kInter; ++n) {
    double g = 0.0, u = 0.0;
    for (int k = 0; k < kDim; ++k) {
      float sc1 = ue8m0_h(sh_s1[(size_t)(n / 32) * (kDim / 32) + (k / 32)]);
      float sc3 = ue8m0_h(sh_s3[(size_t)(n / 32) * (kDim / 32) + (k / 32)]);
      g += (double)xf8[k] * (double)(e4m3_h(sh_w1[(size_t)n * kDim + k]) * sc1);
      u += (double)xf8[k] * (double)(e4m3_h(sh_w3[(size_t)n * kDim + k]) * sc3);
    }
    float gt = bf16_round((float)g), up = bf16_round((float)u);
    up = std::min(std::max(up, -10.f), 10.f);
    gt = std::min(gt, 10.f);
    h[n] = bf16_round(gt / (1.0f + std::exp(-gt)) * up);
  }
  for (int b = 0; b < kInter / 32; ++b) {
    float amax = 0.f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(h[b * 32 + j]));
    float v = std::max(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    uint32_t e = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0);
    float sc = ue8m0_h((uint8_t)e);
    float inv = std::ldexp(1.0f, 127 - (int)e);
    for (int j = 0; j < 32; ++j) {
      float q = std::min(std::max(h[b * 32 + j] * inv, -448.0f), 448.0f);
      uint8_t fp8 = (uint8_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
      h[b * 32 + j] = e4m3_h(fp8) * sc;
    }
  }
  for (int n = 0; n < kDim; ++n) {
    double acc = 0.0;
    for (int k = 0; k < kInter; ++k) {
      float sc2 = ue8m0_h(sh_s2[(size_t)(n / 32) * (kInter / 32) + (k / 32)]);
      acc += (double)h[k] * (double)(e4m3_h(sh_w2[(size_t)n * kInter + k]) * sc2);
    }
    out[n] += bf16_round((float)acc);
  }
}

// Exact CPU FP32 reference for one row m: routed NVFP4 experts + FP8 shared expert
static void cpu_ref_row(int m, const std::vector<__nv_bfloat16>& hX, const std::vector<int>& hIdx,
                        const std::vector<float>& hWts, const std::vector<uint8_t>& w1, const std::vector<uint8_t>& s1,
                        const std::vector<float>& ws2_1, const std::vector<uint8_t>& w3, const std::vector<uint8_t>& s3,
                        const std::vector<float>& ws2_3, const std::vector<uint8_t>& w2, const std::vector<uint8_t>& s2,
                        const std::vector<float>& ws2_2, const std::vector<uint8_t>& sh_w1,
                        const std::vector<uint8_t>& sh_s1, const std::vector<uint8_t>& sh_w3,
                        const std::vector<uint8_t>& sh_s3, const std::vector<uint8_t>& sh_w2,
                        const std::vector<uint8_t>& sh_s2, float* out) {
  std::vector<float> xf(kDim);
  for (int k = 0; k < kDim; ++k) xf[k] = __bfloat162float(hX[(size_t)m * kDim + k]);
  std::fill(out, out + kDim, 0.f);

  // Sort picks by expert id (matching kernel fold order)
  std::vector<std::pair<int, float>> picks;
  for (int k = 0; k < kTopK; ++k) picks.emplace_back(hIdx[m * kTopK + k], hWts[m * kTopK + k]);
  std::sort(picks.begin(), picks.end());

  const size_t w13_b = (size_t)kInter * (kDim / 2), s13_b = (size_t)kInter * (kDim / 16);
  const size_t w2_b = (size_t)kDim * (kInter / 2), s2_b = (size_t)kDim * (kInter / 16);
  std::vector<float> h(kInter);

  for (auto [e, rw] : picks) {
    const uint8_t* ew1 = w1.data() + (size_t)e * w13_b;
    const uint8_t* es1 = s1.data() + (size_t)e * s13_b;
    const uint8_t* ew3 = w3.data() + (size_t)e * w13_b;
    const uint8_t* es3 = s3.data() + (size_t)e * s13_b;
    for (int n = 0; n < kInter; ++n) {
      double g = 0.0, u = 0.0;
      for (int k = 0; k < kDim; ++k) {
        uint8_t b1 = ew1[(size_t)n * (kDim / 2) + (k >> 1)];
        uint8_t b3 = ew3[(size_t)n * (kDim / 2) + (k >> 1)];
        uint8_t n1 = (k & 1) ? (b1 >> 4) : (b1 & 15);
        uint8_t n3 = (k & 1) ? (b3 >> 4) : (b3 & 15);
        float sv1 = ue4m3_h(es1[(size_t)n * (kDim / 16) + (k >> 4)]) * ws2_1[e];
        float sv3 = ue4m3_h(es3[(size_t)n * (kDim / 16) + (k >> 4)]) * ws2_3[e];
        g += (double)xf[k] * (double)(e2m1_h(n1) * sv1);
        u += (double)xf[k] * (double)(e2m1_h(n3) * sv3);
      }
      float gt = bf16_round((float)g);
      float up = bf16_round((float)u);
      up = std::min(std::max(up, -10.f), 10.f);
      gt = std::min(gt, 10.f);
      float sw = gt / (1.0f + std::exp(-gt)) * up;
      h[n] = bf16_round(rw * sw);
    }
    const uint8_t* ew2 = w2.data() + (size_t)e * w2_b;
    const uint8_t* es2 = s2.data() + (size_t)e * s2_b;
    for (int n = 0; n < kDim; ++n) {
      double acc = 0.0;
      for (int k = 0; k < kInter; ++k) {
        uint8_t b2 = ew2[(size_t)n * (kInter / 2) + (k >> 1)];
        uint8_t n2 = (k & 1) ? (b2 >> 4) : (b2 & 15);
        float sv2 = ue4m3_h(es2[(size_t)n * (kInter / 16) + (k >> 4)]) * ws2_2[e];
        acc += (double)h[k] * (double)(e2m1_h(n2) * sv2);
      }
      out[n] += bf16_round((float)acc);
    }
  }

  // Shared expert (FP8, 32x32 block scales)
  for (int n = 0; n < kInter; ++n) {
    double g = 0.0, u = 0.0;
    for (int k = 0; k < kDim; ++k) {
      float sc1 = ue8m0_h(sh_s1[(size_t)(n / 32) * (kDim / 32) + (k / 32)]);
      float sc3 = ue8m0_h(sh_s3[(size_t)(n / 32) * (kDim / 32) + (k / 32)]);
      g += (double)xf[k] * (double)(e4m3_h(sh_w1[(size_t)n * kDim + k]) * sc1);
      u += (double)xf[k] * (double)(e4m3_h(sh_w3[(size_t)n * kDim + k]) * sc3);
    }
    float gt = bf16_round((float)g);
    float up = bf16_round((float)u);
    up = std::min(std::max(up, -10.f), 10.f);
    gt = std::min(gt, 10.f);
    h[n] = bf16_round(gt / (1.0f + std::exp(-gt)) * up);
  }
  for (int n = 0; n < kDim; ++n) {
    double acc = 0.0;
    for (int k = 0; k < kInter; ++k) {
      float sc2 = ue8m0_h(sh_s2[(size_t)(n / 32) * (kInter / 32) + (k / 32)]);
      acc += (double)h[k] * (double)(e4m3_h(sh_w2[(size_t)n * kInter + k]) * sc2);
    }
    out[n] += bf16_round((float)acc);
  }
}

}  // namespace

int main() {
  const int E = 24;
  const int Mmax = 128;
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> ue4_dist(72, 112);   // realistic ue4m3 weight scales (~8..128)
  std::uniform_int_distribution<int> fp8_dist(0, 255);
  std::uniform_int_distribution<int> sh_sc_dist(110, 114);  // matched magnitude (~0.0001..0.001) to routed experts!
  std::normal_distribution<float> norm_dist(0.f, 0.5f);

  const size_t w13_b = (size_t)kInter * (kDim / 2), s13_b = (size_t)kInter * (kDim / 16);
  const size_t w2_b = (size_t)kDim * (kInter / 2), s2_b = (size_t)kDim * (kInter / 16);
  std::vector<uint8_t> hw1(E * w13_b), hs1(E * s13_b), hw3(E * w13_b), hs3(E * s13_b), hw2(E * w2_b), hs2(E * s2_b);
  std::vector<float> hws2_1(E), hws2_3(E), hws2_2(E);
  for (auto& x : hw1) x = (uint8_t)byte_dist(rng);
  for (auto& x : hw3) x = (uint8_t)byte_dist(rng);
  for (auto& x : hw2) x = (uint8_t)byte_dist(rng);
  for (auto& x : hs1) x = (uint8_t)ue4_dist(rng);
  for (auto& x : hs3) x = (uint8_t)ue4_dist(rng);
  for (auto& x : hs2) x = (uint8_t)ue4_dist(rng);
  for (int e = 0; e < E; ++e) {
    hws2_1[e] = 0.0001220703125f * (1.0f + (e % 3) * 0.5f);
    hws2_3[e] = 0.0001220703125f * (1.0f + ((e + 1) % 3) * 0.5f);
    hws2_2[e] = 0.000244140625f * (1.0f + ((e + 2) % 3) * 0.5f);
  }

  std::vector<uint8_t> hsh_w1((size_t)kInter * kDim), hsh_s1((size_t)(kInter / 32) * (kDim / 32));
  std::vector<uint8_t> hsh_w3((size_t)kInter * kDim), hsh_s3((size_t)(kInter / 32) * (kDim / 32));
  std::vector<uint8_t> hsh_w2((size_t)kDim * kInter), hsh_s2((size_t)(kDim / 32) * (kInter / 32));
  auto fill_fp8 = [&](std::vector<uint8_t>& v) {
    for (auto& x : v) {
      uint8_t b = (uint8_t)fp8_dist(rng);
      if ((b & 0x7Fu) == 0x7Fu) b &= 0xFEu;  // avoid NaN
      x = b;
    }
  };
  fill_fp8(hsh_w1);
  fill_fp8(hsh_w3);
  fill_fp8(hsh_w2);
  for (auto& x : hsh_s1) x = (uint8_t)sh_sc_dist(rng);
  for (auto& x : hsh_s3) x = (uint8_t)sh_sc_dist(rng);
  for (auto& x : hsh_s2) x = (uint8_t)sh_sc_dist(rng);

  // Input activations with edge cases: row 0 normal, row 1 tiny (1e-3), row 2 large (25.0), row 3 zero, rest normal
  std::vector<__nv_bfloat16> hX((size_t)Mmax * kDim);
  for (int m = 0; m < Mmax; ++m) {
    float scale = 1.0f;
    if (m == 1) scale = 1e-3f;
    else if (m == 2) scale = 25.0f;
    else if (m == 3) scale = 0.0f;
    for (int k = 0; k < kDim; ++k) hX[(size_t)m * kDim + k] = __float2bfloat16_rn(norm_dist(rng) * scale);
  }
  std::vector<int> hIdx((size_t)Mmax * kTopK);
  std::vector<float> hWts((size_t)Mmax * kTopK);
  for (int m = 0; m < Mmax; ++m) {
    std::vector<int> perm(E);
    for (int e = 0; e < E; ++e) perm[e] = e;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int k = 0; k < kTopK; ++k) {
      hIdx[m * kTopK + k] = perm[k];
      hWts[m * kTopK + k] = (m == 1 && k == 0) ? 0.002f : (0.15f + 0.35f * k);
    }
  }

  // Allocate & tile on GPU
  auto ddup = [](const auto& v) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
  };
  uint8_t *dw1 = ddup(hw1), *ds1 = ddup(hs1), *dw3 = ddup(hw3), *ds3 = ddup(hs3), *dw2 = ddup(hw2), *ds2 = ddup(hs2);
  uint8_t *tw1, *ts1, *tw3, *ts3, *tw2, *ts2, *dummy_s;
  CUDA_CHECK(cudaMalloc(&tw1, hw1.size()));
  CUDA_CHECK(cudaMalloc(&ts1, hs1.size()));
  CUDA_CHECK(cudaMalloc(&tw3, hw3.size()));
  CUDA_CHECK(cudaMalloc(&ts3, hs3.size()));
  CUDA_CHECK(cudaMalloc(&tw2, hw2.size()));
  CUDA_CHECK(cudaMalloc(&ts2, hs2.size()));
  CUDA_CHECK(cudaMalloc(&dummy_s, std::max(hs1.size(), hs2.size())));
  // Tile weights via tile_fp4 (using dummy_s for ignored MXFP4 scale output) and scales via tile_nvfp4_scales
  dsk::tile_fp4(dw1, dummy_s, tw1, dummy_s, E * kInter, kDim, 0);
  dsk::tile_fp4(dw3, dummy_s, tw3, dummy_s, E * kInter, kDim, 0);
  dsk::tile_fp4(dw2, dummy_s, tw2, dummy_s, E * kDim, kInter, 0);
  dsk::tile_nvfp4_scales(ds1, ts1, E * kInter, kDim, 0);
  dsk::tile_nvfp4_scales(ds3, ts3, E * kInter, kDim, 0);
  dsk::tile_nvfp4_scales(ds2, ts2, E * kDim, kInter, 0);

  uint8_t *dsh_w1 = ddup(hsh_w1), *dsh_s1 = ddup(hsh_s1), *dsh_w3 = ddup(hsh_w3), *dsh_s3 = ddup(hsh_s3),
          *dsh_w2 = ddup(hsh_w2), *dsh_s2 = ddup(hsh_s2);
  uint8_t *tsh_w1, *tsh_w3, *tsh_w2;
  CUDA_CHECK(cudaMalloc(&tsh_w1, hsh_w1.size()));
  CUDA_CHECK(cudaMalloc(&tsh_w3, hsh_w3.size()));
  CUDA_CHECK(cudaMalloc(&tsh_w2, hsh_w2.size()));
  dsk::tile_fp8(dsh_w1, tsh_w1, kInter, kDim, 0);
  dsk::tile_fp8(dsh_w3, tsh_w3, kInter, kDim, 0);
  dsk::tile_fp8(dsh_w2, tsh_w2, kDim, kInter, 0);

  dsk::MoeWeights mw{};
  mw.w1 = tw1, mw.s1 = ts1, mw.w3 = tw3, mw.s3 = ts3, mw.w2 = tw2, mw.s2 = ts2;
  mw.sh_w1 = tsh_w1, mw.sh_s1 = dsh_s1, mw.sh_w3 = tsh_w3, mw.sh_s3 = dsh_s3, mw.sh_w2 = tsh_w2, mw.sh_s2 = dsh_s2;
  mw.ws2_1 = ddup(hws2_1), mw.ws2_3 = ddup(hws2_3), mw.ws2_2 = ddup(hws2_2);

  __nv_bfloat16* dX = ddup(hX);
  uint8_t *dXq, *dXs;
  CUDA_CHECK(cudaMalloc(&dXq, (size_t)Mmax * kDim));
  CUDA_CHECK(cudaMalloc(&dXs, (size_t)Mmax * (kDim / 32)));
  dsk::act_quant(dX, Mmax, kDim, dXq, dXs, 0);
  int* dIdx = ddup(hIdx);
  float* dWts = ddup(hWts);
  float* dY;
  CUDA_CHECK(cudaMalloc(&dY, (size_t)Mmax * kDim * sizeof(float)));

  void *ws_dec, *ws_rows, *ws_pf;
  CUDA_CHECK(cudaMalloc(&ws_dec, dsk::moe_workspace_bytes()));
  CUDA_CHECK(cudaMemset(ws_dec, 0, dsk::moe_workspace_bytes()));
  CUDA_CHECK(cudaMalloc(&ws_rows, dsk::moe_rows_workspace_bytes()));
  CUDA_CHECK(cudaMalloc(&ws_pf, dsk::moe_prefill_workspace_bytes(Mmax, E)));
  CUDA_CHECK(cudaDeviceSynchronize());

  // Compute both exact CPU W4A4 reference (must match GPU ~1.000000!) and unquantized CPU FP32 reference
  std::vector<uint8_t> hXq((size_t)Mmax * kDim), hXs((size_t)Mmax * (kDim / 32));
  CUDA_CHECK(cudaMemcpy(hXq.data(), dXq, hXq.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hXs.data(), dXs, hXs.size(), cudaMemcpyDeviceToHost));

  const int kRefRows = 16;
  std::vector<float> ref((size_t)kRefRows * kDim), ref4((size_t)kRefRows * kDim);
  for (int m = 0; m < kRefRows; ++m) {
    cpu_ref_row(m, hX, hIdx, hWts, hw1, hs1, hws2_1, hw3, hs3, hws2_3, hw2, hs2, hws2_2, hsh_w1, hsh_s1, hsh_w3, hsh_s3,
                hsh_w2, hsh_s2, ref.data() + (size_t)m * kDim);
    cpu_ref_w4a4_row(m, hXq, hXs, hIdx, hWts, hw1, hs1, hws2_1, hw3, hs3, hws2_3, hw2, hs2, hws2_2, hsh_w1, hsh_s1,
                     hsh_w3, hsh_s3, hsh_w2, hsh_s2, ref4.data() + (size_t)m * kDim);
  }

  bool ok = true;
  auto fetch = [&](int M) {
    std::vector<float> out((size_t)M * kDim);
    CUDA_CHECK(cudaMemcpy(out.data(), dY, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
  };
  auto report = [&](const char* name, int M, const std::vector<float>& got, const std::vector<float>* peer = nullptr) {
    const int nchk = std::min(M, kRefRows);
    Metrics m4 = compare(ref4, got, nchk);
    Metrics mr = compare(ref, got, nchk);
    std::printf("%-26s M=%3d | vs W4A4 ref: cos=%.6f relL2=%.5f | vs FP32: cos=%.6f nans=%d", name, M, m4.cos_sim,
                m4.rel_l2, mr.cos_sim, m4.nans);
    if (peer) {
      Metrics mp = compare(*peer, got, nchk);
      std::printf(" | vs dec16: cos=%.6f max=%.5f", mp.cos_sim, mp.max_abs);
      if (mp.cos_sim < 0.999999 || mp.nans > 0) ok = false;
    }
    std::printf("\n");
    if (m4.cos_sim < 0.9999 || m4.nans > 0) ok = false;
  };

  // Phase A: Routed-ONLY isolation test (zero shared weights so routed NVFP4 math is 100% exposed!)
  {
    std::vector<uint8_t> z_w1(hsh_w1.size(), 0), z_s1(hsh_s1.size(), 127), z_w2(hsh_w2.size(), 0), z_s2(hsh_s2.size(), 127);
    uint8_t *dzw1 = ddup(z_w1), *dzs1 = ddup(z_s1), *dzw2 = ddup(z_w2), *dzs2 = ddup(z_s2);
    dsk::MoeWeights mw_routed = mw;
    mw_routed.sh_w1 = dzw1, mw_routed.sh_s1 = dzs1, mw_routed.sh_w3 = dzw1, mw_routed.sh_s3 = dzs1;
    mw_routed.sh_w2 = dzw2, mw_routed.sh_s2 = dzs2;
    std::vector<float> ref_r4((size_t)kRefRows * kDim), ref_rf((size_t)kRefRows * kDim);
    for (int m = 0; m < kRefRows; ++m) {
      cpu_ref_w4a4_row(m, hXq, hXs, hIdx, hWts, hw1, hs1, hws2_1, hw3, hs3, hws2_3, hw2, hs2, hws2_2, z_w1, z_s1, z_w1,
                       z_s1, z_w2, z_s2, ref_r4.data() + (size_t)m * kDim);
      cpu_ref_row(m, hX, hIdx, hWts, hw1, hs1, hws2_1, hw3, hs3, hws2_3, hw2, hs2, hws2_2, z_w1, z_s1, z_w1, z_s1, z_w2,
                  z_s2, ref_rf.data() + (size_t)m * kDim);
    }
    dsk::MoeCfg cfg{};
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)Mmax * kDim * 4));
    dsk::moe(dXq, dXs, 16, dIdx, dWts, mw_routed, ws_dec, dY, cfg, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto yr = fetch(16);
    Metrics m4 = compare(ref_r4, yr, kRefRows);
    Metrics mf = compare(ref_rf, yr, kRefRows);
    std::printf("ROUTED-ONLY moe16          M= 16 | vs W4A4 ref: cos=%.6f relL2=%.6f max=%.5f | vs FP32: cos=%.6f nans=%d\n",
                m4.cos_sim, m4.rel_l2, m4.max_abs, mf.cos_sim, m4.nans);
    if (m4.cos_sim < 0.99999 || m4.rel_l2 > 0.005 || m4.nans > 0) ok = false;
    CUDA_CHECK(cudaFree(dzw1));
    CUDA_CHECK(cudaFree(dzs1));
    CUDA_CHECK(cudaFree(dzw2));
    CUDA_CHECK(cudaFree(dzs2));
  }

  // 1. Decode M=1 (down=2)
  {
    dsk::MoeCfg cfg{};
    cfg.down = 2;
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)Mmax * kDim * 4));
    dsk::moe(dXq, dXs, 1, dIdx, dWts, mw, ws_dec, dY, cfg, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("moe (M=1, down=2)", 1, fetch(1));
  }
  // 2. Decode M=5 (down=4, includes tiny row 1, large row 2, zero row 3)
  {
    dsk::MoeCfg cfg{};
    cfg.down = 4;
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)Mmax * kDim * 4));
    dsk::moe(dXq, dXs, 5, dIdx, dWts, mw, ws_dec, dY, cfg, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto y5 = fetch(5);
    report("moe (M=5, down=4)", 5, y5);
    for (int m = 0; m < 5; ++m) {
      std::vector<float> r4(ref4.begin() + m * kDim, ref4.begin() + (m + 1) * kDim);
      std::vector<float> g1(y5.begin() + m * kDim, y5.begin() + (m + 1) * kDim);
      auto mm = compare(r4, g1, 1);
      std::printf("   row %d vs W4A4 ref: cos=%.6f relL2=%.5f max=%.5f nans=%d\n", m, mm.cos_sim, mm.rel_l2, mm.max_abs,
                  mm.nans);
      if (mm.cos_sim < 0.9999 || mm.nans > 0) ok = false;
    }
  }
  // 3. Decode r16 M=16 (reference GPU peer for consistency checks)
  std::vector<float> y16;
  {
    dsk::MoeCfg cfg{};
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)Mmax * kDim * 4));
    dsk::moe(dXq, dXs, 16, dIdx, dWts, mw, ws_dec, dY, cfg, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    y16 = fetch(16);
    report("moe r16 (M=16)", 16, y16);
  }
  // 4. Decode r16 M=12
  {
    dsk::MoeCfg cfg{};
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)Mmax * kDim * 4));
    dsk::moe(dXq, dXs, 12, dIdx, dWts, mw, ws_dec, dY, cfg, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("moe r16 (M=12)", 12, fetch(12), &y16);
  }
  // 5. Exact wide moe_rows M=32
  {
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)Mmax * kDim * 4));
    dsk::moe_rows(dXq, dXs, 32, dIdx, dWts, mw, ws_rows, dY, 0, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("moe_rows (M=32)", 32, fetch(32), &y16);
  }
  // 6. Prefill fused M=64
  {
    dsk::PrefillTuning pt{};
    pt.down = 2;
    dsk::prefill_tuning(pt);
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)Mmax * kDim * 4));
    dsk::moe_prefill(dXq, dXs, 64, dIdx, dWts, E, mw, ws_pf, dY, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("moe_prefill fused (M=64)", 64, fetch(64), &y16);
  }
  // 7. Prefill unfused M=128
  {
    dsk::PrefillTuning pt{};
    pt.down = 1;
    dsk::prefill_tuning(pt);
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)Mmax * kDim * 4));
    dsk::moe_prefill(dXq, dXs, 128, dIdx, dWts, E, mw, ws_pf, dY, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("moe_prefill unfused (M=128)", 128, fetch(128), &y16);
  }
  // 8. Prefill dgrp=4 fused M=128
  {
    dsk::PrefillTuning pt{};
    pt.down = 2;
    pt.dgrp = 4;
    dsk::prefill_tuning(pt);
    CUDA_CHECK(cudaMemset(dY, 0, (size_t)Mmax * kDim * 4));
    dsk::moe_prefill(dXq, dXs, 128, dIdx, dWts, E, mw, ws_pf, dY, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    report("moe_prefill dgrp=4 (M=128)", 128, fetch(128), &y16);
  }

  // Quick latency micro-benchmark on GB10 (E=24 warm experts; real 384-expert prefill tested next)
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  auto bench = [&](const char* label, int iters, auto&& fn) {
    for (int i = 0; i < 5; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    std::printf("BENCH %-28s: %.3f ms\n", label, ms / iters);
  };
  {
    dsk::MoeCfg c1{};
    c1.down = 2;
    bench("moe NVFP4 M=1 (6 exp)", 50, [&] { dsk::moe(dXq, dXs, 1, dIdx, dWts, mw, ws_dec, dY, c1, 0); });
    dsk::MoeCfg c6{};
    c6.down = 4;
    bench("moe NVFP4 M=6", 50, [&] { dsk::moe(dXq, dXs, 6, dIdx, dWts, mw, ws_dec, dY, c6, 0); });
    dsk::MoeCfg c16{};
    bench("moe NVFP4 M=16", 50, [&] { dsk::moe(dXq, dXs, 16, dIdx, dWts, mw, ws_dec, dY, c16, 0); });
    dsk::PrefillTuning pt{};
    pt.down = 2;
    dsk::prefill_tuning(pt);
    bench("moe_prefill NVFP4 M=128", 50, [&] { dsk::moe_prefill(dXq, dXs, 128, dIdx, dWts, E, mw, ws_pf, dY, 0); });
  }

  std::printf("\nRESULT: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
