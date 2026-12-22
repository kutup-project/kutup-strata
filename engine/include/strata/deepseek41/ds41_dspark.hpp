#pragma once

#include "strata/deepseek41/ds41_engine.hpp"
#include "strata/deepseek41/dspark_kernels.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::ds41 {

constexpr int kDsparkBlock = 5;
constexpr int kDsparkWindow = 128;
constexpr int kDsparkStages = 3;
constexpr int kDsparkExperts = 128;

struct Ds41DsparkDraft {
    int n = 0;
    int32_t token[kDsparkBlock] = {};
    float conf[kDsparkBlock] = {};
};

class Ds41Dspark {
public:
    Ds41Dspark();
    ~Ds41Dspark();

    /// Load DSpark drafter from `engine.pack().dspark` onto `engine.head_ref().device` (sharing output.weight).
    /// `keep_experts`: 0 or >=128 keeps all 128 experts/stage; otherwise trims using `ranking_prof` to top `keep_experts`.
    bool load(const Ds41Engine& engine, const std::string& ranking_prof, int keep_experts, std::string& err);

    const std::vector<int>& target_layers() const;
    int feature_floats() const;
    uint64_t vram_bytes() const;

    void reset();
    void forget_from(int64_t pos);

    /// Project `n_rows` target-layer feature rows [n_rows][feature_floats()] for positions pos0..pos0+n_rows-1
    /// into the 3 drafter stage window rings.
    bool inject(int64_t pos0, int n_rows, const float* features, std::string& err);

    /// Run 3-stage DSpark block pass + 5-step greedy Markov chain from `anchor` at `pos`.
    bool draft(const Ds41Engine& engine, int32_t anchor, int64_t pos, int n_out, Ds41DsparkDraft& out, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::ds41
