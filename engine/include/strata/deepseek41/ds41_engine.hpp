#pragma once

#include "strata/deepseek41/attn.hpp"
#include "strata/deepseek41/attn_index.hpp"
#include "strata/deepseek41/kernels.hpp"
#include "strata/deepseek41/pack.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::ds41 {

constexpr int kMaxStepBatch = 8;
constexpr int kMaxPrefillBatch = 64;

struct Ds41Config {
    std::string model_path;
    std::vector<int> gpus = {0, 1};
    int max_context = 16384;
    CacheFormat kv_format = CacheFormat::Fp8;
    size_t vram_reserve_mib = 2048;
    size_t head_extra_reserve_mib = 0; // extra VRAM headroom on head card (e.g. for DSpark drafter)
    int cpu_threads = 0;         // 0 = auto (hardware_concurrency)
    bool load_engram_ram = true; // true = load full Engram into DDR5 RAM (0 NVMe runtime reads)
    std::string profile_path;    // optional deepseek41-40x384.prof for hot-expert VRAM placement
    std::string user_profile_path; // optional persistent session-learned routing profile (.prof)
};

struct Ds41Stats {
    double load_sec = 0.0;
    size_t vram_dense_bytes[2] = {0, 0};
    size_t vram_kv_bytes[2] = {0, 0};
    size_t vram_expert_bytes[2] = {0, 0};
    int vram_experts_per_layer[2] = {0, 0};
    size_t ram_expert_bytes = 0;
    size_t ram_engram_bytes = 0;
    size_t ram_embd_bytes = 0;
    uint64_t gpu_expert_hits = 0;
    uint64_t ram_expert_hits = 0;
    uint64_t dynamic_swaps = 0;
    double cpu_exp_sec = 0.0;
};

struct Ds41HeadRef {
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    int device = 0;
};

class Ds41Engine {
public:
    Ds41Engine();
    ~Ds41Engine();

    bool load(const Ds41Config& cfg, std::string& err);
    void reset();
    // Rewind KV/compressor/Engram history to a block-aligned prefix position (pos % lcm(compress_ratios) == 0).
    void rewind_to(int64_t pos);

    /// Single-token forward pass at position `pos`.
    bool step(int32_t token, int64_t pos, bool want_logits, int32_t* next_tok, float* logits_out, std::string& err) {
        return step_batch(&token, 1, pos, want_logits, next_tok, logits_out, err);
    }

    /// Batched forward pass of T consecutive tokens (1..kMaxStepBatch) at pos0..pos0+T-1.
    /// When T > 1, uses compress_window so rejected draft tails leave no trace; call commit_window(pos0 + accepted).
    /// If next_toks != nullptr, writes T greedy argmax tokens; if logits_out != nullptr, writes T * n_vocab floats.
    bool step_batch(const int32_t* tokens, int T, int64_t pos0, bool want_logits, int32_t* next_toks,
                    float* logits_out, std::string& err);

    /// Chunked prefill of T consecutive prompt tokens (1..kMaxPrefillBatch, up to 64) at pos0..pos0+T-1.
    /// Runs attention in 8-token tiles (committing compressor state in-order) and batches all routed MoE experts
    /// across the entire T-token chunk so DDR5 expert reads are amortized up to 8x.
    /// If want_last_logits is true, writes the last token's argmax to `last_tok` and/or logits to `last_logits`.
    bool prefill_chunk(const int32_t* tokens, int T, int64_t pos0, bool want_last_logits, int32_t* last_tok,
                       float* last_logits, std::string& err);

    /// Save the current session-learned per-layer hot-expert rankings in .prof format.
    bool save_user_profile(const std::string& path) const;

    /// Commit the first `next_pos - win_pos0` tokens of the last T > 1 window into compressor state.
    void commit_window(int64_t next_pos);

    /// Dequantize a single token embedding row from RAM into `out[n_embd]` (0 NVMe reads).
    bool embedding_row(int32_t token, float* out, std::string& err) const;

    /// Configure target layers whose mHC stream mean is captured during step_batch for DSpark.
    void set_feature_layers(const std::vector<int>& layers);
    /// Host pointer to captured features of the last step_batch: [T][n_target_layers * n_embd].
    const float* captured_features() const;
    int captured_feature_floats() const;

    Ds41HeadRef head_ref() const;
    int dspark_device() const;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const Ds41Stats& stats() const { return stats_; }
    int n_cards() const { return nc_; }
    int split_cut() const { return cut_; }

    bool read_section(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
        return pack_.file.read(name, out, err);
    }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Pack pack_;
    Ds41Config cfg_;
    Ds41Stats stats_;
    int nc_ = 1;
    int cut_ = 0;
};

}  // namespace strata::ds41
