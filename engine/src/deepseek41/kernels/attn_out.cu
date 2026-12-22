// Ported from jesdga95/basalt (MIT License) for kutup-strata gfx1201 HIP.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/deepseek41/attn.hpp"
#include "attn_out_grouped.hpp"

#include <algorithm>
#include <stdexcept>

namespace strata::ds41 {

constexpr int kAttnOutWidth = kAttnGroups * kAttnOutRank;   // 8192

size_t attn_out_scratch_bytes(int n_tokens) {
    return std::max(strata::kernels::native_q8_1_bytes(kAttnHeads * kAttnHeadDim, n_tokens),
                    strata::kernels::native_q8_1_bytes(kAttnOutWidth, n_tokens));
}

size_t attn_out_scratch_floats(int n_tokens) { return (size_t) n_tokens * kAttnOutWidth; }

void attn_out_q8(const void* attn_q8, const AttnOutWeights& w, int n_tokens, void* xq_scratch, float* oa_scratch,
                 float* out, void* stream) {
    if (n_tokens < 1 || n_tokens > kAttnMaxRows) throw std::invalid_argument("attn_out: n_tokens");
    bool grouped = true;
    const size_t tile_q8 = strata::kernels::native_q8_1_bytes(kAttnHeads * kAttnHeadDim, 1);
    for (int t0 = 0; grouped && t0 < n_tokens; t0 += kAttnMaxTokens) {
        grouped = wo_a_grouped(w.wo_a_type, w.wo_a, (const char*) attn_q8 + (size_t) t0 * tile_q8,
                               oa_scratch + (size_t) t0 * kAttnOutWidth, std::min(kAttnMaxTokens, n_tokens - t0), stream);
    }
    if (!grouped) {
        const size_t col_q8 = strata::kernels::native_q8_1_bytes(kAttnGroupIn, 1);
        const size_t group_w = strata::kernels::native_mmvq_weight_bytes(w.wo_a_type, kAttnGroupIn, kAttnOutRank);
        for (int t = 0; t < n_tokens; ++t) {
            for (int g = 0; g < kAttnGroups; ++g) {
                strata::kernels::native_mmvq(w.wo_a_type, (const char*) w.wo_a + (size_t) g * group_w,
                                             (const char*) attn_q8 + (size_t) (t * kAttnGroups + g) * col_q8,
                                             oa_scratch + (size_t) t * kAttnOutWidth + (size_t) g * kAttnOutRank,
                                             kAttnGroupIn, kAttnOutRank, 1, stream);
            }
        }
    }
    strata::kernels::native_quantize_q8_1(oa_scratch, xq_scratch, kAttnOutWidth, n_tokens, stream);
    strata::kernels::native_mmvq(w.wo_b_type, w.wo_b, xq_scratch, out, kAttnOutWidth, kAttnEmbd, n_tokens, stream);
}

void attn_out(const float* attn, const AttnOutWeights& w, int n_tokens, void* xq_scratch, float* oa_scratch,
              float* out, void* stream) {
    if (n_tokens < 1 || n_tokens > kAttnMaxRows) throw std::invalid_argument("attn_out: n_tokens");
    strata::kernels::native_quantize_q8_1(attn, xq_scratch, kAttnHeads * kAttnHeadDim, n_tokens, stream);
    attn_out_q8(xq_scratch, w, n_tokens, xq_scratch, oa_scratch, out, stream);
}

}  // namespace strata::ds41
