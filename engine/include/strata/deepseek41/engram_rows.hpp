// Ported from jesdga95/basalt (MIT License) for kutup-strata gfx1201 HIP.
#pragma once

#include "strata/artifact/dequant.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::ds41 {

inline constexpr int kEngramQ5K = 13, kEngramQ6K = 14, kEngramIq4Nl = 20, kEngramMxfp4 = 39, kEngramMxfp8 = 43;

struct EngramBlock {
    int values = 0;
    size_t bytes = 0;
};

inline EngramBlock engram_block(int type) {
    switch (type) {
        case kEngramQ5K: return {256, 176};
        case kEngramQ6K: return {256, 210};
        case kEngramIq4Nl: return {32, 18};
        case kEngramMxfp4: return {32, 17};
        case kEngramMxfp8: return {32, 33};
        default: return {0, 0};
    }
}

inline size_t engram_row_bytes(int type, int row_values) {
    const EngramBlock b = engram_block(type);
    if (b.values == 0 || row_values <= 0 || row_values % b.values) return 0;
    return (size_t) row_values / (size_t) b.values * b.bytes;
}

inline float ds41_ue8m0_to_fp32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f; // 2^-127
    if (e == 255) return 0.f;
    uint32_t bits = (uint32_t) e << 23;
    float f = 0.f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float ds41_e4m3_to_fp32(uint8_t v) {
    const uint32_t s = (v >> 7) & 1u;
    const uint32_t e = (v >> 3) & 0xfu;
    const uint32_t m = v & 0x7u;
    if (e == 15 && m == 7) return 0.f;
    float val = 0.f;
    if (e == 0) {
        val = (float) m * (1.f / 512.f);
    } else {
        uint32_t bits = ((e + 120u) << 23) | (m << 20);
        std::memcpy(&val, &bits, 4);
    }
    return s ? -val : val;
}

inline void dequantize_mxfp4_block(const uint8_t* block, float* out) {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const float sc = ds41_ue8m0_to_fp32(block[0]);
    const uint8_t* qs = block + 1;
    for (int j = 0; j < 16; ++j) {
        out[j] = kE2M1[qs[j] & 0xf] * sc;
        out[j + 16] = kE2M1[qs[j] >> 4] * sc;
    }
}

inline void dequantize_mxfp8_scaled(const uint8_t* block, float* out) {
    const float sc = ds41_ue8m0_to_fp32(block[0]);
    for (int j = 0; j < 32; ++j) out[j] = ds41_e4m3_to_fp32(block[1 + j]) * sc;
}

inline void engram_row_f32(int type, int n, const uint8_t* row, float* out) {
    const EngramBlock b = engram_block(type);
    if (b.values == 0) return;
    for (int i = 0; i < n / b.values; ++i) {
        const uint8_t* blk = row + (size_t) i * b.bytes;
        float* dst = out + (size_t) i * b.values;
        switch (type) {
            case kEngramQ5K: strata::dequantize_q5_K(blk, dst); break;
            case kEngramQ6K: strata::dequantize_q6_K(blk, dst); break;
            case kEngramIq4Nl: strata::dequantize_iq4_nl(blk, dst); break;
            case kEngramMxfp4: dequantize_mxfp4_block(blk, dst); break;
            case kEngramMxfp8: dequantize_mxfp8_scaled(blk, dst); break;
        }
    }
}

}  // namespace strata::ds41
