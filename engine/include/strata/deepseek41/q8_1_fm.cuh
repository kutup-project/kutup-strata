// Ported from jesdga95/basalt (MIT License) for kutup-strata gfx1201 HIP.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::ds41 {

struct Q81Fm {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float q8_1_finite(float x) {
    return isfinite(x) ? x : 0.0f;
}

__device__ __forceinline__ half2 q8_1_ds(float d, float sum) {
    return make_half2(__float2half(d), __float2half(sum));
}

__device__ __forceinline__ int8_t q8_1_code_fm(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float r = roundf(xi / d);
    return (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
}

__device__ __forceinline__ void q8_1_store_fm(float xi, Q81Fm* y, size_t ib, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(amax / 127.0f);
    y[ib].qs[lane] = q8_1_code_fm(xi, d, amax);
    if (lane == 0) y[ib].ds = q8_1_ds(d, sum);
}

}  // namespace strata::ds41
