// Targeted regression tests for comm::Flag DMA layout, ops::sample numerical edge cases,
// and MoE router NaN fallback bounds (runs on one box in loop-proxy mode without weights).
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "comm/ring.h"
#include "common/check.h"
#include "kernels/common.cuh"
#include "model/config.h"
#include "model/ops.h"
#include "server/prefix.h"

namespace {

int g_checks = 0, g_fails = 0;

void check(bool ok, const char* msg) {
  ++g_checks;
  if (ok) {
    std::printf("PASS: %s\n", msg);
  } else {
    ++g_fails;
    std::printf("FAIL: %s\n", msg);
  }
}

__global__ void k_test_router_nan(const float* logits, const float* bias, const uint32_t* cmask,
                                  int* out_std, int* out_oea) {
  int id_s = -1, id_o = -1;
  float w_s = 0.f, w_o = 0.f;
  dsk::router_row(logits, bias, 384, 1.f, id_s, w_s);
  dsk::router_row_oea(logits, bias, 384, 1.f, cmask, 4, 12, id_o, w_o);
  if (threadIdx.x < 6) {
    out_std[threadIdx.x] = id_s;
    out_oea[threadIdx.x] = id_o;
  }
}

void test_flag_dma_layout() {
  // IB/RoCEv2 responder DMA commits payload in increasing address order (bytes 0..7 then 8..15).
  // {nbytes, op} MUST precede seq so proxy_loop's load_acquire(&f->seq) never sees new seq with stale {nbytes, op}.
  const size_t off_nb = offsetof(comm::Flag, nbytes);
  const size_t off_op = offsetof(comm::Flag, op);
  const size_t off_seq = offsetof(comm::Flag, seq);
  std::printf("  Flag offsets: nbytes=%zu op=%zu seq=%zu sizeof=%zu\n", off_nb, off_op, off_seq, sizeof(comm::Flag));
  check(sizeof(comm::Flag) == 64 && off_nb < off_seq && off_op < off_seq && off_seq == 8,
        "comm::Flag places {nbytes, op} in bytes 0..7 before seq at bytes 8..15");
}

void test_sampler_and_router() {
  comm::Options co;
  co.mode = comm::Options::kLoopProxy;
  co.rank = 0;
  co.cap = 1u << 20;
  co.proxy_cpu = 7;
  comm::Ring ring(co);
  const comm::DevChannel ch = ring.dev();

  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  constexpr int VP = model::kVocabPart;
  float* d_logits = nullptr;
  model::ops::StepIn* d_in = nullptr;
  int32_t* d_fb = nullptr;
  uint32_t* d_ctr = nullptr;
  uint64_t* h_ctl = nullptr;
  model::ops::SampleOut* h_out = nullptr;

  CUDA_CHECK(cudaMalloc(&d_logits, VP * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(model::ops::StepIn)));
  CUDA_CHECK(cudaMalloc(&d_fb, model::kMaxRows * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(uint32_t)));
  CUDA_CHECK(cudaMallocHost(&h_ctl, 2 * sizeof(uint64_t)));
  CUDA_CHECK(cudaMallocHost(&h_out, model::ops::kOutSlots * sizeof(model::ops::SampleOut)));
  CUDA_CHECK(cudaMemsetAsync(d_ctr, 0, sizeof(uint32_t), st));
  h_ctl[0] = h_ctl[1] = 0;
  std::memset(h_out, 0, model::ops::kOutSlots * sizeof(model::ops::SampleOut));

  // Match sample.cu's exact RowCand layout at sb + 16 so peers 1..3 contribute empty -INFINITY partitions.
  struct RowCand {
    float m;
    int32_t mi;
    float z;
    float gv;
    int32_t gi;
    float gl;
    float t;
    int32_t n;
    float v[model::ops::kCand];
    int32_t id[model::ops::kCand];
    float dl;
    int32_t pad_[3];
  };
  auto fill_peer_empty = [&](uint64_t seq) {
    const int sl = (int)(seq % comm::kSlots);
    for (int r = 1; r < 4; ++r) {
      uint8_t* sb = ch.src[sl][r];
      std::memset(sb, 0, 16 + model::kDecodeRows * sizeof(RowCand));
      auto* rc = reinterpret_cast<RowCand*>(sb + 16);
      for (int b = 0; b < model::kDecodeRows; ++b) {
        rc[b].m = -INFINITY;
        rc[b].mi = INT_MAX;
        rc[b].z = 0.f;
        rc[b].gv = -INFINITY;
        rc[b].gi = INT_MAX;
        rc[b].gl = 0.f;
        rc[b].t = -INFINITY;
        rc[b].n = 0;
        rc[b].dl = -INFINITY;
      }
    }
  };

  uint64_t cseq = 1;
  uint32_t step = 0;

  // Test 1: Tiny positive temperature T = 1e-38f on truncated Gumbel path (top_p = 0.95f).
  // Token 5 has logit 4.0f; Token 42 has logit 25.0f (overwhelming winner).
  {
    std::vector<float> h_log(VP, -10.f);
    h_log[5] = 4.0f;
    h_log[42] = 25.0f;
    CUDA_CHECK(cudaMemcpyAsync(d_logits, h_log.data(), VP * sizeof(float), cudaMemcpyHostToDevice, st));

    model::ops::StepIn in{};
    in.rows = 1;
    in.nsess = 1;
    in.step = step;
    in.pos[0] = 10;
    in.sess[0] = 0;
    in.samp[0].temperature = 1e-38f;
    in.samp[0].top_p = 0.95f;
    in.samp[0].top_k = model::ops::kSampGumbel;
    in.samp[0].seed = 12345;
    CUDA_CHECK(cudaMemcpyAsync(d_in, &in, sizeof(in), cudaMemcpyHostToDevice, st));

    fill_peer_empty(cseq++);
    model::ops::sample(ch, d_logits, 0, d_in, h_ctl, h_out, d_fb, d_ctr, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const int tok = h_out[step % model::ops::kOutSlots].row[0].token;
    std::printf("  tiny-T (1e-38, top_p=0.95) picked token=%d (expected 42)\n", tok);
    check(tok == 42, "ops::sample with T=1e-38 picks argmax token 42 instead of overflowing 1/T to +Inf");
    ++step;
  }

  // Test 2: All-NaN logits (greedy T = 0.0f and sampled T = 1.0f) must never emit INT_MAX (2147483647).
  for (float temp : {0.0f, 1.0f}) {
    std::vector<float> h_log(VP, NAN);
    CUDA_CHECK(cudaMemcpyAsync(d_logits, h_log.data(), VP * sizeof(float), cudaMemcpyHostToDevice, st));

    model::ops::StepIn in{};
    in.rows = 1;
    in.nsess = 1;
    in.step = step;
    in.pos[0] = 11;
    in.sess[0] = 0;
    in.samp[0].temperature = temp;
    in.samp[0].top_p = 1.0f;
    in.samp[0].top_k = temp > 0.f ? model::ops::kSampGumbel : 0;
    in.samp[0].seed = 99;
    CUDA_CHECK(cudaMemcpyAsync(d_in, &in, sizeof(in), cudaMemcpyHostToDevice, st));

    fill_peer_empty(cseq++);
    model::ops::sample(ch, d_logits, 0, d_in, h_ctl, h_out, d_fb, d_ctr, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const int tok = h_out[step % model::ops::kOutSlots].row[0].token;
    std::printf("  NaN logits (temp=%.1f) picked token=%d (must be in [0, %d))\n", temp, tok, model::kVocab);
    check(tok >= 0 && tok < model::kVocab, "ops::sample clamps NaN fallback token into [0, kVocab)");
    ++step;
  }

  // Test 3: MoE router_row & router_row_oea on NaN logits must never emit (1 << 30) OOB expert ID.
  {
    float *d_rl = nullptr, *d_rb = nullptr;
    uint32_t* d_cm = nullptr;
    int *d_os = nullptr, *d_oo = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rl, 384 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rb, 384 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cm, 12 * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_os, 6 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_oo, 6 * sizeof(int)));
    std::vector<float> h_nan(384, NAN), h_zero(384, 0.f);
    CUDA_CHECK(cudaMemcpyAsync(d_rl, h_nan.data(), 384 * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_rb, h_zero.data(), 384 * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(d_cm, 0, 12 * sizeof(uint32_t), st));
    k_test_router_nan<<<1, 32, 0, st>>>(d_rl, d_rb, d_cm, d_os, d_oo);
    int h_os[6] = {}, h_oo[6] = {};
    CUDA_CHECK(cudaMemcpyAsync(h_os, d_os, sizeof(h_os), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_oo, d_oo, sizeof(h_oo), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    bool ok_s = true, ok_o = true;
    for (int i = 0; i < 6; ++i) {
      ok_s &= (h_os[i] >= 0 && h_os[i] < 384);
      ok_o &= (h_oo[i] >= 0 && h_oo[i] < 384);
    }
    std::printf("  router NaN std[0]=%d oea[0]=%d\n", h_os[0], h_oo[0]);
    check(ok_s && ok_o, "dsk::router_row and router_row_oea clamp NaN fallback expert IDs into [0, 384)");
    cudaFree(d_rl), cudaFree(d_rb), cudaFree(d_cm), cudaFree(d_os), cudaFree(d_oo);
  }

  cudaFreeHost(h_out);
  cudaFreeHost(h_ctl);
  cudaFree(d_ctr);
  cudaFree(d_fb);
  cudaFree(d_in);
  cudaFree(d_logits);
  cudaStreamDestroy(st);
}

}  // namespace

int main() {
  test_flag_dma_layout();
  test_sampler_and_router();
  {
    // Two prompts with identical 129264 token IDs across [10, 14) and text up to 50,
    // but different image content hashes: span_lcp must stop at 10, NOT reuse [10, 50)!
    std::vector<fe::ImageSpan> a{{10, 4, 0x1111ull}}, b{{10, 4, 0x2222ull}};
    const int p_diff = srv::span_lcp(50, a, b);
    check(p_diff == 10, "span_lcp stops before an image span whose content hash differs");

    // Matching image span [10, 14), followed by a second image span [30, 38) where token_lcp=34 lands mid-span:
    // span_lcp must preserve [10, 14) and clamp mid-span 34 back to 30.
    std::vector<fe::ImageSpan> c1{{10, 4, 0x1111ull}, {30, 8, 0x9999ull}};
    const int p_same = srv::span_lcp(50, c1, c1);
    const int p_mid = srv::span_lcp(34, c1, c1);
    check(p_same == 50 && p_mid == 30, "span_lcp keeps matching image spans and never splits a span mid-way");
  }
  std::printf("reliability_test: %d checks, %d failed\n", g_checks, g_fails);
  return g_fails ? 1 : 0;
}
