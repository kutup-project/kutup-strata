// Ported from jesdga95/basalt (MIT License) for kutup-strata gfx1201 HIP.
#pragma once

#include "attn_index_common.cuh"
#include "attn_index_score.cuh"
#include "attn_index_topk.cuh"
#include "attn_index_window.cuh"

#include "strata/deepseek41/attn_index.hpp"
#include "strata/deepseek41/prefill_index.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace strata::ds41 {
namespace {

constexpr int kGemmM = 16, kGemmN = 16, kGemmK = 32;

// Portable tiled FP32-accumulated BF16 GEMM: y[T][out] = x[T][in] . w[out][in]^T.
__global__ void __launch_bounds__(256) gemm_bf16_kernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                                                        int T, int in, int out, float* __restrict__ y) {
    __shared__ float xs[kGemmM][kGemmK + 1];
    __shared__ float ws[kGemmN][kGemmK + 1];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4; // 16x16 threads
    const int m = blockIdx.y * kGemmM + ty;
    const int n = blockIdx.x * kGemmN + tx;
    float acc = 0.f;
    for (int k0 = 0; k0 < in; k0 += kGemmK) {
        for (int s = 0; s < 2; ++s) {
            const int k = tx + s * 16;
            xs[ty][k] = (m < T && k0 + k < in) ? x[(size_t) m * in + k0 + k] : 0.f;
            ws[ty][k] = (blockIdx.x * kGemmN + ty < out && k0 + k < in)
                            ? bf16_to_f32(w[(size_t) (blockIdx.x * kGemmN + ty) * in + k0 + k])
                            : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kGemmK; ++k) acc = fmaf(xs[ty][k], ws[tx][k], acc);
        __syncthreads();
    }
    if (m < T && n < out) y[(size_t) m * out + n] = acc;
}

__global__ void window_copy_kernel(const uint4* __restrict__ ring, uint4* __restrict__ stage, int stage_cap, int64_t p_lo) {
    const int words = blockDim.x;
    const int64_t p = p_lo + blockIdx.x;
    stage[(size_t) (p % stage_cap) * words + threadIdx.x] = ring[(size_t) (p % kWindowSlots) * words + threadIdx.x];
}

__global__ void kv_window_stage_kernel(const float* __restrict__ raw, const float* __restrict__ norm_w,
                                       const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                                       uint8_t* __restrict__ stage, int stage_cap, uint8_t* __restrict__ ring,
                                       int ring_from, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int t = blockIdx.x, c = threadIdx.x;
    const float v = raw[(size_t) t * kLatent + c];
    const float ss = block_sum(v * v, red);
    const float r = 1.0f / sqrtf(ss / kLatent + eps);
    const float y = v * r * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int p = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * p], x1 = sh[kLatent - kRopeDim + 2 * p + 1];
        rotate_pair(x0, x1, (float) pos[t], freq[p]);
        o = (c & 1) ? x1 : x0;
    }
    put_win(o, c, stage, (size_t) (pos[t] % stage_cap), packed);
    if (t >= ring_from) put_win(o, c, ring, (size_t) (pos[t] % kWindowSlots), packed);
}

__global__ void compress_batch_kernel(const float* __restrict__ ckv, const float* __restrict__ csc,
                                      const int32_t* __restrict__ pos, int ratio, float eps,
                                      const float* __restrict__ norm_w, const float* __restrict__ freq,
                                      const float* __restrict__ state_kv, const float* __restrict__ state_score,
                                      uint8_t* __restrict__ comp_kv, float* __restrict__ comp_pre,
                                      int32_t* __restrict__ row_of, bool packed) {
    __shared__ float sh[kLatent];
    __shared__ float red[32];
    const int t = blockIdx.x, c = threadIdx.x;
    const int p = pos[t];
    const bool close = (p + 1) % ratio == 0;
    if (c == 0) row_of[t] = close ? p / ratio : kNoRow;
    if (!close) return;
    float kv[2] = {0.f, 0.f}, sc[2] = {0.f, 0.f};
    for (int j = 0; j < ratio; ++j) {
        const int tj = t - (ratio - 1 - j);
        if (tj >= 0) {
            kv[j] = ckv[(size_t) tj * kLatent + c];
            sc[j] = csc ? csc[(size_t) tj * kLatent + c] : 0.f;
        } else {
            kv[j] = state_kv[j * kLatent + c];
            sc[j] = state_score[j * kLatent + c];
        }
    }
    float m = sc[0];
    if (ratio > 1) m = fmaxf(m, sc[1]);
    float den = 0.f, num = 0.f;
    for (int j = 0; j < ratio; ++j) {
        const float e = expf(sc[j] - m);
        den += e;
        num += kv[j] * e;
    }
    const float comp = num / den;
    const float ss = block_sum(comp * comp, red);
    const float y = comp * (1.0f / sqrtf(ss / kLatent + eps)) * norm_w[c];
    comp_pre[(size_t) t * kLatent + c] = y;
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatent - kRopeDim) {
        const int pr = (c - (kLatent - kRopeDim)) >> 1;
        float x0 = sh[kLatent - kRopeDim + 2 * pr], x1 = sh[kLatent - kRopeDim + 2 * pr + 1];
        rotate_pair(x0, x1, (float) (p + 1 - ratio), freq[pr]);
        o = (c & 1) ? x1 : x0;
    }
    put_comp(o, c, comp_kv, (size_t) (p / ratio), packed);
}

__global__ void compress_state_kernel(const float* __restrict__ ckv, const float* __restrict__ csc,
                                      const int32_t* __restrict__ pos, int n_tokens, int ratio,
                                      float* __restrict__ state_kv, float* __restrict__ state_score) {
    const int c = threadIdx.x;
    for (int d = 0; d < ratio; ++d) {
        const int tj = n_tokens - 1 - d;
        if (tj < 0) break;
        const int slot = pos[tj] % ratio;
        state_kv[slot * kLatent + c] = ckv[(size_t) tj * kLatent + c];
        state_score[slot * kLatent + c] = csc ? csc[(size_t) tj * kLatent + c] : 0.f;
    }
}

}  // namespace
}  // namespace strata::ds41
