// Ported from jesdga95/basalt (MIT License) for kutup-strata gfx1201 HIP.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::ds41::rows {

__device__ __forceinline__ float pow2_ceil(float x) {
    const uint32_t b = __float_as_uint(x);
    const int e = (int) ((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return __uint_as_float((uint32_t) (e + 127) << 23);
}

// Exact OCP E4M3FN encode (ties to even, saturated at +-448)
__device__ __forceinline__ uint32_t e4m3_code(float v) {
    uint32_t bits = __float_as_uint(v);
    uint32_t sign = (bits >> 24) & 0x80u;
    float av = fabsf(v);
    if (!(av > 0.0f)) return sign; // 0 or NaN -> +-0
    if (av >= 448.0f) return sign | 0x7eu;
    // subnormal in E4M3: < 2^-6 = 0.015625, step 2^-9 = 1/512
    if (av < 0.015625f) {
        // round to nearest even integer in [0..8]
        float scaled = av * 512.0f;
        uint32_t q = (uint32_t) __float2int_rn(scaled);
        if (q >= 8u) return sign | 0x08u; // 1.0 * 2^-6
        return sign | q;
    }
    uint32_t ab = __float_as_uint(av);
    int exp = (int) ((ab >> 23) & 0xffu) - 127;
    uint32_t mant = ab & 0x7fffffu;
    // round 23-bit mantissa to 3 bits (ties to even)
    uint32_t trunc = mant >> 20;
    uint32_t rem = mant & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (trunc & 1u))) {
        trunc += 1u;
        if (trunc == 8u) { trunc = 0u; exp += 1; }
    }
    int e4 = exp + 7;
    if (e4 >= 15 && trunc >= 7) return sign | 0x7eu;
    if (e4 > 15) return sign | 0x7eu;
    return sign | ((uint32_t) e4 << 3) | trunc;
}

__device__ __forceinline__ float e4m3_value(uint32_t q) {
    const uint32_t s = (q >> 7) & 1u;
    const uint32_t e = (q >> 3) & 0xfu;
    const uint32_t m = q & 0x7u;
    if (e == 15u && m == 7u) return 0.0f;
    float val;
    if (e == 0u) {
        val = (float) m * (1.0f / 512.0f);
    } else {
        val = __uint_as_float(((e + 120u) << 23) | (m << 20));
    }
    return s ? -val : val;
}

__device__ __forceinline__ uint32_t e2m1_code(float v) {
    const float a = fabsf(v);
    uint32_t m;
    if (a <= 0.25f) m = 0;
    else if (a < 0.75f) m = 1;
    else if (a <= 1.25f) m = 2;
    else if (a < 1.75f) m = 3;
    else if (a <= 2.5f) m = 4;
    else if (a < 3.5f) m = 5;
    else if (a <= 5.0f) m = 6;
    else m = 7;
    return m | ((__float_as_uint(v) >> 31) << 3);
}

__device__ __forceinline__ float e2m1_value14(uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short) (((c & 8u) << 12) | ((c & 7u) << 9))));
}

__device__ __forceinline__ float ue8m0_value(uint32_t b) { return __uint_as_float(b << 23); }

__device__ __forceinline__ float group_amax(float v, int group) {
    float a = fabsf(v);
    for (int o = group / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    return a;
}

__device__ __forceinline__ void put_fp8(float v, int c, int d, uint8_t* row) {
    const float s = pow2_ceil(fmaxf(group_amax(v, 32), 1e-4f) * (1.0f / 448.0f));
    row[c] = (uint8_t) e4m3_code(fminf(fmaxf(v / s, -448.0f), 448.0f));
    if ((c & 31) == 0) row[d + c / 32] = (uint8_t) (__float_as_uint(s) >> 23);
}

__device__ __forceinline__ void put_e2m1(uint32_t code, int c, uint8_t* row) {
    const uint32_t hi = __shfl_down_sync(0xffffffffu, code, 1);
    if ((c & 1) == 0) row[c / 2] = (uint8_t) (code | (hi << 4));
}

__device__ __forceinline__ void put_fp4(float v, int c, int d, uint8_t* row) {
    const uint32_t sc = e4m3_code(fmaxf(group_amax(v, 16), 6.0f * 0.001953125f) / 6.0f);
    const float s = e4m3_value(sc);
    put_e2m1(e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f)), c, row);
    if ((c & 15) == 0) row[d / 2 + c / 16] = (uint8_t) sc;
}

__device__ __forceinline__ float fp4p_scale(float v) {
    return pow2_ceil(fmaxf(group_amax(v, 32), 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
}

__device__ __forceinline__ void put_fp4p(float v, int c, int d, uint8_t* row) {
    const float s = fp4p_scale(v);
    put_e2m1(e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f)), c, row);
    if ((c & 31) == 0) row[d / 2 + c / 32] = (uint8_t) (__float_as_uint(s) >> 23);
}

__device__ __forceinline__ float round_fp4p(float v) {
    const float s = fp4p_scale(v);
    return e2m1_value14(e2m1_code(fminf(fmaxf(v / s, -6.0f), 6.0f))) * 16384.0f * s;
}

template <int n>
__device__ __forceinline__ void fp8_values(uint32_t codes, uint32_t scale, float* k) {
    const float s = ue8m0_value(scale);
#pragma unroll
    for (int i = 0; i < n; ++i) {
        k[i] = e4m3_value((codes >> (8 * i)) & 0xffu) * s;
    }
}

template <int n>
__device__ __forceinline__ void fp4_values(uint32_t codes, uint32_t scale, float* k) {
    const float s = e4m3_value(scale) * 16384.0f;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        k[i] = e2m1_value14((codes >> (4 * i)) & 0xfu) * s;
    }
}

template <int n>
__device__ __forceinline__ void fp4p_values(uint32_t codes, uint32_t scale, float* k) {
    const float s = ue8m0_value(scale) * 16384.0f;
#pragma unroll
    for (int i = 0; i < n; ++i) k[i] = e2m1_value14((codes >> (4 * i)) & 0xfu) * s;
}

}  // namespace strata::ds41::rows
