// strata-ds41: DeepSeek-V4.1-Flash-1214 HIP engine CLI, DSpark speculative runner & stdio server (zero-NVMe VRAM + DDR5).
#include "strata/deepseek41/ds41_dspark.hpp"
#include "strata/deepseek41/ds41_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::ds41;

static void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <pack.basalt> [options]\n"
                 "  --gpus 0,1               GPU device indices (default: 0,1)\n"
                 "  --max-context N          Max context length (default: 16384)\n"
                 "  --kv fp8|fp16            KV cache format (default: fp8)\n"
                 "  --vram-reserve-mib N     VRAM headroom per GPU in MiB (default: 2048)\n"
                 "  --threads N              CPU threads for DDR5 routed experts (default: auto)\n"
                 "  --profile PATH           Expert routing profile (.prof) for hot VRAM placement\n"
                 "  --user-profile PATH      Persistent session-learned routing profile (.prof)\n"
                 "  --dspark                 Enable DSpark 5-token block speculative drafter\n"
                 "  --dspark-profile PATH    DSpark expert ranking profile (.prof)\n"
                 "  --dspark-experts N       Experts/stage to keep in DSpark (default: 128; e.g. 64 saves ~3 GiB VRAM)\n"
                 "  --dspark-drafts N        Draft tokens per DSpark step (1..5, default: 5)\n"
                 "  --tokens 1,2,3           Comma-separated prompt token IDs\n"
                 "  --max-tokens N           Tokens to generate (default: 32)\n"
                 "  --serve-stdio            Run persistent JSON-line token server on stdin/stdout\n"
                 "  --info                   Open pack metadata & print layout without loading weights\n"
                 "  --extract-tokenizer DIR  Extract tokenizer/* sections from .basalt to DIR\n",
                 prog);
}

static std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

static int32_t sample_logits(const float* logits, int n_vocab, float temperature, float top_p, int top_k, std::mt19937& rng) {
    if (temperature <= 1e-5f) {
        return (int32_t) (std::max_element(logits, logits + n_vocab) - logits);
    }
    std::vector<int32_t> idx((size_t) n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    const int k = (top_k > 0 && top_k < n_vocab) ? top_k : std::min(n_vocab, 256);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    const float max_l = logits[idx[0]];
    std::vector<float> probs((size_t) k);
    float sum = 0.f;
    for (int i = 0; i < k; ++i) {
        probs[(size_t) i] = std::exp((logits[idx[(size_t) i]] - max_l) / temperature);
        sum += probs[(size_t) i];
    }
    for (float& p : probs) p /= sum;
    int cut = k;
    if (top_p > 0.f && top_p < 1.f) {
        float cum = 0.f;
        for (int i = 0; i < k; ++i) {
            cum += probs[(size_t) i];
            if (cum >= top_p) { cut = i + 1; break; }
        }
    }
    float csum = 0.f;
    for (int i = 0; i < cut; ++i) csum += probs[(size_t) i];
    std::uniform_real_distribution<float> u(0.f, csum);
    float r = u(rng);
    for (int i = 0; i < cut; ++i) {
        r -= probs[(size_t) i];
        if (r <= 0.f) return idx[(size_t) i];
    }
    return idx[(size_t) (cut - 1)];
}

// Exact speculative rejection test for a deterministic (greedy) drafter token against filtered target distribution.
// Returns true if `draft_tok` is accepted; otherwise returns false and writes the residual-sampled token to `out_tok`.
static bool speculative_verify_sample(const float* logits, int n_vocab, float temperature, float top_p, int top_k,
                                      int32_t draft_tok, std::mt19937& rng, int32_t& out_tok) {
    if (temperature <= 1e-5f) {
        out_tok = (int32_t) (std::max_element(logits, logits + n_vocab) - logits);
        return out_tok == draft_tok;
    }
    std::vector<int32_t> idx((size_t) n_vocab);
    std::iota(idx.begin(), idx.end(), 0);
    const int k = (top_k > 0 && top_k < n_vocab) ? top_k : std::min(n_vocab, 256);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    const float max_l = logits[idx[0]];
    std::vector<float> probs((size_t) k);
    float sum = 0.f;
    for (int i = 0; i < k; ++i) {
        probs[(size_t) i] = std::exp((logits[idx[(size_t) i]] - max_l) / temperature);
        sum += probs[(size_t) i];
    }
    for (float& p : probs) p /= sum;
    int cut = k;
    if (top_p > 0.f && top_p < 1.f) {
        float cum = 0.f;
        for (int i = 0; i < k; ++i) {
            cum += probs[(size_t) i];
            if (cum >= top_p) { cut = i + 1; break; }
        }
    }
    float csum = 0.f;
    int draft_pos = -1;
    for (int i = 0; i < cut; ++i) {
        csum += probs[(size_t) i];
        if (idx[(size_t) i] == draft_tok) draft_pos = i;
    }
    const float p_draft = (draft_pos >= 0 && csum > 0.f) ? (probs[(size_t) draft_pos] / csum) : 0.f;
    std::uniform_real_distribution<float> u01(0.f, 1.f);
    if (u01(rng) < p_draft) {
        out_tok = draft_tok;
        return true;
    }
    // Rejected: sample from residual p'(x) proportional to p(x) for x != draft_tok
    if (draft_pos >= 0) probs[(size_t) draft_pos] = 0.f;
    float rsum = 0.f;
    for (int i = 0; i < cut; ++i) rsum += probs[(size_t) i];
    if (rsum <= 0.f) {
        out_tok = idx[0];
        return false;
    }
    float r = u01(rng) * rsum;
    for (int i = 0; i < cut; ++i) {
        r -= probs[(size_t) i];
        if (r <= 0.f) { out_tok = idx[(size_t) i]; return false; }
    }
    out_tok = idx[(size_t) (cut - 1)];
    return false;
}

static std::vector<int32_t> json_int_array(const std::string& line, const char* key) {
    std::vector<int32_t> out;
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = line.find(needle);
    if (p == std::string::npos) return out;
    p = line.find('[', p);
    if (p == std::string::npos) return out;
    ++p;
    while (p < line.size()) {
        while (p < line.size() && (line[p] == ' ' || line[p] == ',' || line[p] == '\t')) ++p;
        if (p >= line.size() || line[p] == ']') break;
        char* end = nullptr;
        long long v = std::strtoll(line.c_str() + p, &end, 10);
        if (end == line.c_str() + p) break;
        out.push_back((int32_t) v);
        p = (size_t) (end - line.c_str());
    }
    return out;
}

static double json_num(const std::string& line, const char* key, double def_val) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = line.find(needle);
    if (p == std::string::npos) return def_val;
    p = line.find(':', p + needle.size());
    if (p == std::string::npos) return def_val;
    ++p;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    char* end = nullptr;
    double v = std::strtod(line.c_str() + p, &end);
    return end != line.c_str() + p ? v : def_val;
}

// Chunked prompt prefill (up to kMaxPrefillBatch = 64 tokens per pass) + DSpark feature injection
static bool prefill_tokens(Ds41Engine& engine, Ds41Dspark* dspark, const std::vector<int32_t>& prompt,
                           size_t start_pos, bool need_full_logits, int32_t& first_tok,
                           std::vector<float>& logits, std::vector<int32_t>& kv_tokens, std::string& err) {
    const int ff = engine.captured_feature_floats();
    for (size_t i = start_pos; i < prompt.size();) {
        const int T = (int) std::min<size_t>((size_t) kMaxPrefillBatch, prompt.size() - i);
        const bool last_chunk = (i + (size_t) T == prompt.size());
        if (!engine.prefill_chunk(prompt.data() + i, T, (int64_t) i, last_chunk,
                                  (last_chunk && !need_full_logits) ? &first_tok : nullptr,
                                  (last_chunk && need_full_logits) ? logits.data() : nullptr, err)) {
            return false;
        }
        if (dspark && engine.captured_features() && ff > 0) {
            const float* feats = engine.captured_features();
            for (int t0 = 0; t0 < T; t0 += kMaxStepBatch) {
                const int nt = std::min(kMaxStepBatch, T - t0);
                if (!dspark->inject((int64_t) i + t0, nt, feats + (size_t) t0 * ff, err)) return false;
            }
        }
        for (int t = 0; t < T; ++t) kv_tokens.push_back(prompt[i + (size_t) t]);
        i += (size_t) T;
    }
    return true;
}

static int run_stdio_server(Ds41Engine& engine, Ds41Dspark* dspark, int dspark_drafts, const Ds41Config& cfg) {
    const Geometry& g = engine.geo();
    std::vector<float> logits((size_t) kMaxStepBatch * g.n_vocab);
    std::vector<int32_t> kv_tokens;
    std::mt19937 rng(42);

    std::printf("{\"type\":\"ready\",\"vocab\":%d,\"max_context\":%d,\"layers\":%d,\"cards\":%d,\"dspark\":%s}\n",
                g.n_vocab, cfg.max_context, g.n_layers, engine.n_cards(), dspark ? "true" : "false");
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::vector<int32_t> prompt = json_int_array(line, "prompt_tokens");
        const int max_tokens = std::max(1, (int) json_num(line, "max_tokens", 256));
        const float temperature = (float) json_num(line, "temperature", 0.0);
        const float top_p = (float) json_num(line, "top_p", 0.95);
        const int top_k = (int) json_num(line, "top_k", 40);
        const std::vector<int32_t> stop_tokens = json_int_array(line, "stop_tokens");
        const int seed = (int) json_num(line, "seed", -1);
        if (seed >= 0) rng.seed((uint32_t) seed);

        if (prompt.empty()) {
            std::printf("{\"type\":\"error\",\"message\":\"empty prompt_tokens\"}\n");
            std::fflush(stdout);
            continue;
        }

        size_t kv_align = 1;
        for (int r : g.compress_ratio) {
            if (r > 1) {
                size_t a = kv_align, b = (size_t) r;
                while (b) { size_t t = a % b; a = b; b = t; }
                kv_align = (kv_align / a) * (size_t) r;
            }
        }
        size_t common = 0;
        const size_t max_common = std::min(kv_tokens.size(), prompt.size() > 0 ? prompt.size() - 1 : 0);
        while (common < max_common && kv_tokens[common] == prompt[common]) ++common;
        if (common < kv_tokens.size()) {
            common -= (common % kv_align);
            if (common == 0) {
                engine.reset();
                if (dspark) dspark->reset();
            } else {
                engine.rewind_to((int64_t) common);
                if (dspark) dspark->forget_from((int64_t) common);
            }
        }
        kv_tokens.resize(common);

        const auto t_pf0 = std::chrono::steady_clock::now();
        std::string err;
        int32_t cur_tok = 0;
        const bool greedy = (temperature <= 1e-5f);
        bool ok = prefill_tokens(engine, dspark, prompt, common, !greedy, cur_tok, logits, kv_tokens, err);
        if (ok && !greedy) cur_tok = sample_logits(logits.data(), g.n_vocab, temperature, top_p, top_k, rng);
        const double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
        if (!ok) {
            std::printf("{\"type\":\"error\",\"message\":\"%s\"}\n", err.c_str());
            std::fflush(stdout);
            engine.reset();
            if (dspark) dspark->reset();
            kv_tokens.clear();
            continue;
        }

        const auto is_stop = [&](int32_t id) {
            return std::find(stop_tokens.begin(), stop_tokens.end(), id) != stop_tokens.end();
        };

        const auto t_dec0 = std::chrono::steady_clock::now();
        int gen_count = 0;
        int64_t pos = (int64_t) prompt.size();
        const char* finish_reason = "length";

        // Emit first token from prefill
        if (is_stop(cur_tok)) {
            finish_reason = "stop";
        } else {
            std::printf("{\"type\":\"token\",\"id\":%d}\n", cur_tok);
            std::fflush(stdout);
            ++gen_count;
        }

        while (finish_reason[0] == 'l' && gen_count < max_tokens && pos < cfg.max_context - kDsparkBlock - 2) {
            if (dspark) {
                const int n_draft = std::min(dspark_drafts, max_tokens - gen_count);
                Ds41DsparkDraft dr;
                if (!dspark->draft(engine, cur_tok, pos, n_draft, dr, err)) { ok = false; break; }

                int32_t win[kDsparkBlock + 1];
                win[0] = cur_tok;
                for (int i = 0; i < dr.n; ++i) win[i + 1] = dr.token[i];
                const int T = dr.n + 1;
                int32_t verify[kDsparkBlock + 1] = {};
                if (!engine.step_batch(win, T, pos, true, greedy ? verify : nullptr, greedy ? nullptr : logits.data(), err)) {
                    ok = false;
                    break;
                }

                int accepted = 0;
                int32_t bonus = 0;
                if (greedy) {
                    while (accepted < dr.n && verify[accepted] == dr.token[accepted]) ++accepted;
                    bonus = verify[accepted];
                } else {
                    bool all_ok = true;
                    for (int i = 0; i < dr.n; ++i) {
                        int32_t rej_tok = 0;
                        if (speculative_verify_sample(logits.data() + (size_t) i * g.n_vocab, g.n_vocab,
                                                      temperature, top_p, top_k, dr.token[i], rng, rej_tok)) {
                            ++accepted;
                        } else {
                            bonus = rej_tok;
                            all_ok = false;
                            break;
                        }
                    }
                    if (all_ok) {
                        bonus = sample_logits(logits.data() + (size_t) dr.n * g.n_vocab, g.n_vocab,
                                              temperature, top_p, top_k, rng);
                    }
                }
                const int n_commit = accepted + 1; // anchor + accepted drafts
                engine.commit_window(pos + n_commit);
                if (engine.captured_features()) {
                    if (!dspark->inject(pos, n_commit, engine.captured_features(), err)) { ok = false; break; }
                }
                for (int i = 0; i < n_commit; ++i) kv_tokens.push_back(win[i]);

                // Emit accepted drafts + bonus token
                bool stopped = false;
                for (int i = 0; i < accepted && gen_count < max_tokens; ++i) {
                    if (is_stop(dr.token[i])) { finish_reason = "stop"; stopped = true; break; }
                    std::printf("{\"type\":\"token\",\"id\":%d}\n", dr.token[i]);
                    ++gen_count;
                }
                if (!stopped && gen_count < max_tokens) {
                    if (is_stop(bonus)) { finish_reason = "stop"; stopped = true; }
                    else {
                        std::printf("{\"type\":\"token\",\"id\":%d}\n", bonus);
                        ++gen_count;
                    }
                }
                std::fflush(stdout);
                pos += n_commit;
                cur_tok = bonus;
                if (stopped) break;
            } else {
                int32_t nxt = 0;
                if (!engine.step(cur_tok, pos, true, greedy ? &nxt : nullptr, greedy ? nullptr : logits.data(), err)) {
                    ok = false;
                    break;
                }
                if (dspark && engine.captured_features()) {
                    if (!dspark->inject(pos, 1, engine.captured_features(), err)) { ok = false; break; }
                }
                kv_tokens.push_back(cur_tok);
                ++pos;
                cur_tok = greedy ? nxt : sample_logits(logits.data(), g.n_vocab, temperature, top_p, top_k, rng);
                if (is_stop(cur_tok)) { finish_reason = "stop"; break; }
                std::printf("{\"type\":\"token\",\"id\":%d}\n", cur_tok);
                std::fflush(stdout);
                ++gen_count;
            }
        }
        const double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
        if (!ok) {
            std::printf("{\"type\":\"error\",\"message\":\"%s\"}\n", err.c_str());
            std::fflush(stdout);
            engine.reset();
            if (dspark) dspark->reset();
            kv_tokens.clear();
            continue;
        }
        const auto& st = engine.stats();
        const uint64_t tot_exp = st.gpu_expert_hits + st.ram_expert_hits;
        const double hit_pct = tot_exp > 0 ? 100.0 * st.gpu_expert_hits / (double) tot_exp : 0.0;
        std::printf("{\"type\":\"done\",\"finish_reason\":\"%s\",\"prompt_tokens\":%zu,\"cached_tokens\":%zu,"
                    "\"completion_tokens\":%d,\"prefill_sec\":%.4f,\"decode_sec\":%.4f,\"gpu_hit_pct\":%.1f}\n",
                    finish_reason, prompt.size(), common, gen_count, pf_sec, dec_sec, hit_pct);
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv) {
    Ds41Config cfg;
    std::vector<int32_t> prompt_tokens;
    int max_tokens = 32;
    bool info_only = false;
    bool serve_stdio = false;
    bool use_dspark = false;
    std::string dspark_profile;
    int dspark_experts = 128;
    int dspark_drafts = kDsparkBlock;
    std::string extract_tok_dir;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model" || a == "-m") cfg.model_path = next();
        else if (a == "--gpus") cfg.gpus = parse_int_list(next());
        else if (a == "--max-context") cfg.max_context = std::atoi(next().c_str());
        else if (a == "--kv") cfg.kv_format = (next() == "fp16") ? CacheFormat::Fp16 : CacheFormat::Fp8;
        else if (a == "--vram-reserve-mib") cfg.vram_reserve_mib = (size_t) std::atoll(next().c_str());
        else if (a == "--threads") cfg.cpu_threads = std::atoi(next().c_str());
        else if (a == "--profile") cfg.profile_path = next();
        else if (a == "--user-profile") cfg.user_profile_path = next();
        else if (a == "--dspark") use_dspark = true;
        else if (a == "--dspark-profile") dspark_profile = next();
        else if (a == "--dspark-experts") dspark_experts = std::atoi(next().c_str());
        else if (a == "--dspark-drafts") dspark_drafts = std::clamp(std::atoi(next().c_str()), 1, kDsparkBlock);
        else if (a == "--tokens") {
            for (int v : parse_int_list(next())) prompt_tokens.push_back((int32_t) v);
        } else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--serve-stdio") serve_stdio = true;
        else if (a == "--info") info_only = true;
        else if (a == "--extract-tokenizer") extract_tok_dir = next();
        else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (cfg.model_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    if (info_only || !extract_tok_dir.empty()) {
        Pack pack;
        std::string err;
        if (!open_pack(cfg.model_path, pack, err)) {
            std::fprintf(stderr, "Error: %s\n", err.c_str());
            return 1;
        }
        const Geometry& g = pack.geo;
        uint64_t dense_b = 0, exp_b = 0;
        for (const auto& [name, tr] : pack.tensors) {
            if (name != "per_layer_token_embd.weight") dense_b += tr.bytes;
        }
        for (const auto& el : pack.experts) exp_b += el.total_bytes(g.n_expert);
        std::printf("Pack: %s\n", cfg.model_path.c_str());
        std::printf("Geometry: layers=%d embd=%d vocab=%d heads=%d head_dim=%d experts=%d used=%d ff=%d ctx=%lld\n",
                    g.n_layers, g.n_embd, g.n_vocab, g.n_head, g.head_dim, g.n_expert, g.n_used, g.n_ff_exp,
                    (long long) g.context_length);
        std::printf("Sizes: dense=%.2f GiB, experts=%.2f GiB, engram=%.2f GiB (rows=%llu type=%d row_bytes=%u layers=%zu)\n",
                    dense_b / 1073741824.0, exp_b / 1073741824.0,
                    pack.engram.present ? (pack.engram.rows * (double) pack.engram.row_bytes) / 1073741824.0 : 0.0,
                    (unsigned long long) pack.engram.rows, pack.engram.type, pack.engram.row_bytes,
                    pack.engram.layers.size());
        std::printf("Optional sections: dspark=%.2f MiB, vision=%.2f MiB\n",
                    pack.dspark.bytes / 1048576.0, pack.vision.bytes / 1048576.0);
        if (!extract_tok_dir.empty()) {
            for (const auto& sec : pack.file.sections()) {
                if (sec.name.rfind("tokenizer/", 0) == 0) {
                    std::vector<uint8_t> data;
                    if (pack.file.read(sec.name, data, err)) {
                        const std::string out_path = extract_tok_dir + "/" + sec.name.substr(10);
                        std::ofstream ofs(out_path, std::ios::binary);
                        ofs.write((const char*) data.data(), (std::streamsize) data.size());
                        std::printf("Extracted %s -> %s (%zu bytes)\n", sec.name.c_str(), out_path.c_str(), data.size());
                    }
                }
            }
        }
        return 0;
    }

    if (use_dspark) {
        // Leave headroom on head card for DSpark weights + scratch (64 experts = ~4.57 GiB)
        cfg.head_extra_reserve_mib = (dspark_experts > 0 && dspark_experts <= 64) ? 4750 : 8300;
    }

    Ds41Engine engine;
    std::string err;
    if (!engine.load(cfg, err)) {
        std::fprintf(stderr, "Load error: %s\n", err.c_str());
        return 1;
    }

    std::unique_ptr<Ds41Dspark> dspark;
    if (use_dspark) {
        dspark = std::make_unique<Ds41Dspark>();
        if (!dspark->load(engine, dspark_profile, dspark_experts, err)) {
            std::fprintf(stderr, "DSpark load error: %s\n", err.c_str());
            return 1;
        }
        engine.set_feature_layers(dspark->target_layers());
    }

    if (serve_stdio) {
        return run_stdio_server(engine, dspark.get(), dspark_drafts, cfg);
    }

    if (prompt_tokens.empty()) prompt_tokens = {0};

    std::vector<float> dummy_logits;
    std::vector<int32_t> kv_tokens;
    int32_t cur_tok = 0;

    const auto t_pf0 = std::chrono::steady_clock::now();
    if (!prefill_tokens(engine, dspark.get(), prompt_tokens, 0, false, cur_tok, dummy_logits, kv_tokens, err)) {
        std::fprintf(stderr, "Prefill error: %s\n", err.c_str());
        return 1;
    }
    const double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();

    std::vector<int32_t> generated;
    generated.push_back(cur_tok);
    const auto t_dec0 = std::chrono::steady_clock::now();
    const double cpu_exp_before_dec = engine.stats().cpu_exp_sec;
    int64_t pos = (int64_t) prompt_tokens.size();
    int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
    double draft_sec = 0.0, verify_sec = 0.0, inject_sec = 0.0;

    while ((int) generated.size() < max_tokens) {
        if (dspark) {
            const int n_draft = std::min(dspark_drafts, max_tokens - (int) generated.size());
            Ds41DsparkDraft dr;
            const auto td0 = std::chrono::steady_clock::now();
            if (!dspark->draft(engine, cur_tok, pos, n_draft, dr, err)) {
                std::fprintf(stderr, "DSpark draft error: %s\n", err.c_str());
                return 1;
            }
            const auto td1 = std::chrono::steady_clock::now();
            draft_sec += std::chrono::duration<double>(td1 - td0).count();

            int32_t win[kDsparkBlock + 1];
            win[0] = cur_tok;
            for (int i = 0; i < dr.n; ++i) win[i + 1] = dr.token[i];
            int32_t verify[kDsparkBlock + 1] = {};
            if (!engine.step_batch(win, dr.n + 1, pos, true, verify, nullptr, err)) {
                std::fprintf(stderr, "Verify error: %s\n", err.c_str());
                return 1;
            }
            const auto td2 = std::chrono::steady_clock::now();
            verify_sec += std::chrono::duration<double>(td2 - td1).count();

            int accepted = 0;
            while (accepted < dr.n && verify[accepted] == dr.token[accepted]) ++accepted;
            ++spec_steps;
            spec_drafted += dr.n;
            spec_accepted += accepted;

            const int n_commit = accepted + 1;
            engine.commit_window(pos + n_commit);
            if (engine.captured_features()) {
                if (!dspark->inject(pos, n_commit, engine.captured_features(), err)) {
                    std::fprintf(stderr, "DSpark inject error: %s\n", err.c_str());
                    return 1;
                }
            }
            const auto td3 = std::chrono::steady_clock::now();
            inject_sec += std::chrono::duration<double>(td3 - td2).count();

            for (int i = 0; i < accepted && (int) generated.size() < max_tokens; ++i) generated.push_back(dr.token[i]);
            if ((int) generated.size() < max_tokens) generated.push_back(verify[accepted]);
            pos += n_commit;
            cur_tok = verify[accepted];
        } else {
            int32_t tok = 0;
            if (!engine.step(cur_tok, pos++, true, &tok, nullptr, err)) {
                std::fprintf(stderr, "Decode error: %s\n", err.c_str());
                return 1;
            }
            generated.push_back(tok);
            cur_tok = tok;
        }
    }
    const double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    const double cpu_exp_dec_sec = engine.stats().cpu_exp_sec - cpu_exp_before_dec;

    std::printf("Generated %zu tokens:", generated.size());
    for (int32_t id : generated) std::printf(" %d", id);
    std::printf("\n");
    const auto& st = engine.stats();
    const uint64_t tot_exp = st.gpu_expert_hits + st.ram_expert_hits;
    const int n_dec = std::max(0, (int) generated.size() - 1);
    std::printf("Prefill: %zu tok in %.2fs (%.2f tok/s) | Decode: %d tok in %.2fs (%.2f tok/s) | GPU hit: %.1f%% | CPU exp: %.2fs",
                prompt_tokens.size(), pf_sec, prompt_tokens.size() / std::max(pf_sec, 1e-6),
                n_dec, dec_sec, n_dec / std::max(dec_sec, 1e-6),
                tot_exp > 0 ? 100.0 * st.gpu_expert_hits / (double) tot_exp : 0.0,
                cpu_exp_dec_sec);
    if (spec_steps > 0) {
        std::printf(" | DSpark(d=%d): %.2f tok/step (%.1f%% accept, %d/%d) [draft %.1fms + verify %.1fms + inj %.1fms = %.1fms/step]",
                    dspark_drafts,
                    (double) (spec_accepted + spec_steps) / spec_steps,
                    spec_drafted > 0 ? 100.0 * spec_accepted / spec_drafted : 0.0,
                    spec_accepted, spec_drafted,
                    1000.0 * draft_sec / spec_steps,
                    1000.0 * verify_sec / spec_steps,
                    1000.0 * inject_sec / spec_steps,
                    1000.0 * dec_sec / spec_steps);
    }
    std::printf("\n");
    return 0;
}
