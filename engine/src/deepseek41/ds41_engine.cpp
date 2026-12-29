// DeepSeek-V4.1-Flash-1214 zero-NVMe-at-runtime HIP engine for 1x or 2x AMD R9700 + 256 GB DDR5.
// Supports T=1..8 batched prefill & DSpark verify windows, pinned host staging, and concurrent GPU/CPU expert overlap.
// Ported from jesdga95/basalt (MIT) & Niko1221/Strata (MIT).
#include "strata/deepseek41/ds41_engine.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/deepseek41/dspark_kernels.hpp"
#include "strata/deepseek41/engram_rows.hpp"
#include "strata/deepseek41/ops.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::ds41 {
namespace {

constexpr int kSplitCuts[] = {2, 8, 14, 20};
constexpr int kBT = kMaxStepBatch;    // 8
constexpr int kPF = kMaxPrefillBatch; // 64

inline int kv_source(int il) {
    int s = -1;
    for (int b : kSplitCuts)
        if (b <= il) s = b;
    return s;
}

inline int index_source(int il) {
    int s = -1;
    for (int c : {2, 8, 14, 20, 24, 28, 32, 36})
        if (c <= il) s = c;
    return s;
}

inline IndexMode index_mode(int il) {
    return il == 20 ? IndexMode::Level1 : (il > 20 ? IndexMode::Level2 : IndexMode::Full);
}

inline bool pread_full(int fd, void* dst, uint64_t n, uint64_t off) {
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, (uint8_t*) dst + done, (size_t) (n - done), (off_t) (off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        done += (uint64_t) r;
    }
    return true;
}

struct MmapSlab {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;

    bool alloc(size_t n, std::string& err) {
        free_mem();
        if (n == 0) return true;
        void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            err = "mmap failed for " + std::to_string(n >> 20) + " MiB";
            return false;
        }
#ifdef MADV_HUGEPAGE
        ::madvise(p, n, MADV_HUGEPAGE);
#endif
        ptr = static_cast<uint8_t*>(p);
        bytes = n;
        return true;
    }

    void free_mem() {
        if (ptr) {
            ::munmap(ptr, bytes);
            ptr = nullptr;
            bytes = 0;
        }
    }
    ~MmapSlab() { free_mem(); }
};

class CpuPool {
public:
    void start(int n_threads) {
        stop();
        if (n_threads <= 0) n_threads = (int) std::thread::hardware_concurrency();
        if (n_threads < 1) n_threads = 1;
        n_threads_ = n_threads;
        stop_ = false;
        const int n_bg = n_threads_ - 1;
        workers_.reserve((size_t) n_bg);
        for (int i = 0; i < n_bg; ++i) workers_.emplace_back([this, i]() { worker_loop(i); });
    }

    void stop() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : workers_)
            if (t.joinable()) t.join();
        workers_.clear();
    }

    void run(int n_tasks, const std::function<void(int)>& fn) {
        if (n_tasks <= 0) return;
        if (n_tasks == 1 || n_threads_ <= 1) {
            for (int i = 0; i < n_tasks; ++i) fn(i);
            return;
        }
        const int n_bg = (int) workers_.size();
        fn_ = &fn;
        n_tasks_ = n_tasks;
        next_task_.store(0, std::memory_order_relaxed);
        active_workers_.store(n_bg, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        if (sleeping_workers_.load(std::memory_order_acquire) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        // Main thread participates directly in work stealing
        while (true) {
            const int idx = next_task_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_tasks) break;
            fn(idx);
        }
        while (active_workers_.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#else
            std::this_thread::yield();
#endif
        }
    }

    int threads() const { return n_threads_; }
    ~CpuPool() { stop(); }

private:
    void worker_loop(int) {
        uint64_t my_gen = 0;
        while (true) {
            // Hybrid spin-wait (~80 us) avoids futex wakeup latency between layers while keeping idle CPU at 0%
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                for (int sp = 0; sp < 8000; ++sp) {
#if defined(__x86_64__) || defined(__i386__)
                    __builtin_ia32_pause();
#endif
                    g = gen_.load(std::memory_order_acquire);
                    if (g != my_gen) break;
                }
            }
            if (g == my_gen) {
                sleeping_workers_.fetch_add(1, std::memory_order_acq_rel);
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return gen_.load(std::memory_order_acquire) != my_gen || stop_; });
                sleeping_workers_.fetch_sub(1, std::memory_order_acq_rel);
                g = gen_.load(std::memory_order_acquire);
            }
            my_gen = g;
            if (stop_) return;
            const auto* fn = fn_;
            const int n = n_tasks_;

            while (true) {
                const int idx = next_task_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                (*fn)(idx);
            }
            active_workers_.fetch_sub(1, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> sleeping_workers_{0};
    bool stop_ = false;
    const std::function<void(int)>* fn_ = nullptr;
    int n_tasks_ = 0;
    std::atomic<int> next_task_{0};
    std::atomic<int> active_workers_{0};
};

bool dequant_row_f32(int type, const uint8_t* row, int n, float* out, std::string& err) {
    switch (type) {
        case 0:
            std::memcpy(out, row, (size_t) n * 4);
            return true;
        case 30:
            for (int i = 0; i < n; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, row + (size_t) i * 2, 2);
                uint32_t u = (uint32_t) b << 16;
                std::memcpy(&out[i], &u, 4);
            }
            return true;
        case 8:
            for (int i = 0; i < n / 32; ++i) {
                const uint8_t* blk = row + (size_t) i * 34;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const uint32_t s = (dh >> 15) & 1u, e = (dh >> 10) & 0x1fu, m = dh & 0x3ffu;
                float d = 0.f;
                if (e == 0) {
                    d = std::ldexp((float) m, -24);
                } else if (e < 31) {
                    uint32_t bits = (s << 31) | ((e + 112u) << 23) | (m << 13);
                    std::memcpy(&d, &bits, 4);
                }
                if (s && e == 0) d = -d;
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                for (int j = 0; j < 32; ++j) out[i * 32 + j] = (float) qs[j] * d;
            }
            return true;
        case 13:
            for (int i = 0; i < n / 256; ++i) strata::dequantize_q5_K(row + (size_t) i * 176, out + i * 256);
            return true;
        case 14:
            for (int i = 0; i < n / 256; ++i) strata::dequantize_q6_K(row + (size_t) i * 210, out + i * 256);
            return true;
        case 20:
            for (int i = 0; i < n / 32; ++i) strata::dequantize_iq4_nl(row + (size_t) i * 18, out + i * 32);
            return true;
        default:
            err = "ds41: unsupported token_embd type " + std::to_string(type);
            return false;
    }
}

struct DevTensor {
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    int card = 0;
};

struct CardState {
    int dev = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_route = nullptr;
    std::vector<void*> allocs;

    // Layer state / scratch (sized for kBT = 8 tokens!)
    float* x = nullptr;         // [kBT * 4 * n_embd]
    float* x2 = nullptr;        // [kBT * 4 * n_embd]
    float* cur = nullptr;       // [kBT * n_embd]
    float* normed = nullptr;    // [kBT * n_embd]
    float* attn_out = nullptr;  // [kBT * n_embd]
    float* moe_out = nullptr;   // [kBT * n_embd]
    float* sh_out = nullptr;    // [kBT * n_embd]
    float* ffn_sum = nullptr;   // [kBT * n_embd]
    float* coef_a = nullptr;    // [kBT * 24]
    float* coef_f[2] = {nullptr, nullptr}; // [kBT * 24]
    float* hc_ws = nullptr;
    float* rlogits = nullptr;   // [kBT * n_expert]
    int32_t* rids = nullptr;    // [kBT * 8]
    float* rw = nullptr;        // [kBT * 8]

    // Attention scratch (sized for kBT = 8)
    void* xq = nullptr;
    void* xq2 = nullptr;
    void* cws = nullptr;
    void* iws = nullptr;
    float* kvraw = nullptr;     // [kBT * 512]
    float* qr = nullptr;        // [kBT * 1280]
    float* q = nullptr;         // [kBT * 64 * 512]
    float* oa = nullptr;        // [kBT * 8192]
    float* mws = nullptr;       // sparse_mqa workspace
    int32_t* idx_ids = nullptr; // [kBT * 512]
    int32_t* idx_n = nullptr;   // [kBT]
    int32_t* cand_ids = nullptr;// [kBT * 2048]
    int32_t* cand_n = nullptr;  // [kBT]
    int32_t* dpos = nullptr;    // [4 * kMaxT]
    float* freq[2] = {nullptr, nullptr};
    RopeTable rope[2];

    // Shared & routed expert scratch (sized for kBT = 8)
    float* sh_g = nullptr;      // [kBT * n_ff_exp]
    float* sh_u = nullptr;      // [kBT * n_ff_exp]
    void* sh_q = nullptr;       // q8_1 of kBT * n_ff_exp
    float* ex_rows = nullptr;   // [kBT * 8 * n_embd]
    float* ex_cpu_rows = nullptr; // [kBT * 8 * n_embd] contiguous H2D staging for CPU experts
    float* ex_g = nullptr;      // [kBT * n_ff_exp]
    float* ex_u = nullptr;      // [kBT * n_ff_exp]
    void* ex_xq_tmp = nullptr;  // q8_1 packed for unique GPU expert's nt tokens
    void* ex_hq = nullptr;      // q8_1 of kBT * n_ff_exp
    float* ex_out_tmp = nullptr;// [kBT * n_embd]
    void* ex_grp_scr = nullptr; // scratch for native_expert_grouped
    // Device plan buffers for native_expert_grouped (sized for up to kPF * 8 entries & 384 groups)
    unsigned long long* d_grp_ptr = nullptr;
    int32_t* d_grp_start = nullptr;
    int32_t* d_n_groups = nullptr;
    int32_t* d_ent_dst = nullptr;
    int32_t* d_ent_tok = nullptr;

    // Chunked prefill buffers (kPF = 64 tokens, ~32 MiB/GPU)
    float* pf_x = nullptr;          // [kPF * 4 * n_embd]
    float* pf_x2 = nullptr;         // [kPF * 4 * n_embd]
    float* pf_normed = nullptr;     // [kPF * n_embd]
    float* pf_sh_out = nullptr;     // [kPF * n_embd]
    float* pf_coef_f[2] = {nullptr, nullptr}; // [kPF * 24]
    int32_t* pf_rids = nullptr;     // [kPF * 8]
    float* pf_rw = nullptr;         // [kPF * 8]
    void* pf_xq = nullptr;          // q8_1 of kPF * n_embd
    float* pf_ex_rows = nullptr;    // [kPF * 8 * n_embd]
    void* pf_ex_grp_scr = nullptr;  // scratch for native_expert_grouped (kPF * 8 entries)

    // Engram scratch
    float* erow_d = nullptr;    // [kBT * n_cols * 256]
    void* erow_q8 = nullptr;
    float* ekv = nullptr;       // [kBT * 5 * n_embd]

    // Feature capture scratch [kBT * n_embd]
    float* feat_tmp = nullptr;

    // Head scratch (head card only, sized for kBT = 8)
    float* logits = nullptr;    // [kBT * n_vocab]
    int32_t* argmax_d = nullptr;// [kBT]
    void* argmax_ws = nullptr;

    uint8_t* expert_vram = nullptr;
    size_t expert_vram_bytes = 0;

    bool dalloc(void** p, size_t n, std::string& err) {
        if (n == 0) { *p = nullptr; return true; }
        cudaError_t e = cudaMalloc(p, n);
        if (e != cudaSuccess) {
            err = "cudaMalloc(" + std::to_string(n >> 20) + " MiB) on dev " + std::to_string(dev) + ": " + cudaGetErrorString(e);
            return false;
        }
        allocs.push_back(*p);
        return true;
    }

    void destroy() {
        (void) cudaSetDevice(dev);
        for (void* p : allocs) (void) cudaFree(p);
        allocs.clear();
        if (ev_route) { (void) cudaEventDestroy(ev_route); ev_route = nullptr; }
        if (stream) { (void) cudaStreamDestroy(stream); stream = nullptr; }
    }
};

}  // namespace

struct Ds41Engine::Impl {
    int nc = 1;
    int cut = 0;
    CardState card[2];
    std::map<std::string, DevTensor> dev_tensors;

    // Per-layer KV caches + per-layer compress_window workspace
    std::vector<uint8_t*> ring;
    std::vector<uint8_t*> comp_kv;
    std::vector<uint8_t*> comp_ik;
    std::vector<float*> st_kv;
    std::vector<float*> st_sc;
    std::vector<void*> cws_l;
    std::vector<int32_t*> dpos_l;
    int64_t win_pos0 = -1;
    int win_n = 0;

    // Host-resident token_embd (0 NVMe runtime reads)
    std::vector<uint8_t> embd_ram;
    int embd_type = 0;
    size_t embd_row_bytes = 0;

    // Host-resident Engram table (~103 GiB in DDR5 RAM, 0 NVMe runtime reads)
    MmapSlab engram_ram;
    std::vector<int32_t> tok_hist;
    std::vector<int32_t> engram_ids;
    float* engram_row_buf = nullptr; // pinned [kBT * n_cols * 256]

    // Routed experts: VRAM-homed or DDR5 RAM-homed (0 NVMe runtime reads)
    MmapSlab experts_ram;
    struct ExpertLoc {
        uint8_t* ptr = nullptr;
        bool on_gpu = false;
        int gu_type = 0;
        int d_type = 0;
        size_t up_off = 0;
        size_t down_off = 0;
    };
    std::vector<std::vector<ExpertLoc>> eloc;
    std::vector<std::vector<float>> exp_score; // session-adaptive LFU scores for dynamic VRAM promotion
    std::vector<int> vram_cap_layer;
    uint8_t* h_swap_buf = nullptr;             // pinned bounce buffer for VRAM <-> DDR5 hot-expert swap
    size_t h_swap_bytes = 0;
    uint64_t step_counter = 0;
    uint64_t dynamic_swaps = 0;
    std::vector<strata::kernels::cpu::NativeFmt> cpu_fmt;

    // CPU worker pool + PINNED host staging buffers
    CpuPool pool;
    std::vector<void*> pinned_allocs;
    float* h_x = nullptr;           // pinned [kBT * n_embd]
    int32_t* h_ids = nullptr;       // pinned [kBT * 8]
    float* h_cpu_rows = nullptr;    // pinned [kBT * 8 * n_embd]
    float* h_xfer_x = nullptr;      // pinned [kPF * 4 * n_embd]
    float* h_xfer_coef = nullptr;   // pinned [kPF * 24]
    std::vector<uint8_t> h_act;     // [kPF * act_bytes]
    std::vector<float> h_ff_buf;    // [kPF * 8 * n_ff_exp]
    std::vector<uint8_t> h_hq_buf;  // [kPF * 8 * h_bytes]

    // Target-layer feature capture for DSpark
    std::vector<int> feat_layers;
    std::vector<float> h_feat_cap;  // [kBT][feat_layers.size() * n_embd]

    // Per-(layer, T) HIP Graph caches for static Attention+mHC+Router (A) and SharedExpert (B)
    static constexpr int kMaxGraphLayers = 48;
    cudaGraphExec_t layer_graph_a[kMaxGraphLayers][kBT + 1] = {};
    cudaGraphExec_t layer_graph_b[kMaxGraphLayers][kBT + 1] = {};
    uint8_t layer_warm_a[kMaxGraphLayers][kBT + 1] = {};
    uint8_t layer_warm_b[kMaxGraphLayers][kBT + 1] = {};
    bool graph_disabled = false;

    bool palloc(void** p, size_t n, std::string& err) {
        if (n == 0) { *p = nullptr; return true; }
        cudaError_t e = cudaHostAlloc(p, n, cudaHostAllocPortable);
        if (e != cudaSuccess) {
            err = "cudaHostAlloc(" + std::to_string(n) + "): " + cudaGetErrorString(e);
            return false;
        }
        pinned_allocs.push_back(*p);
        return true;
    }

    int card_of(int il) const { return cut > 0 && il >= cut ? 1 : 0; }

    const DevTensor* tensor(const std::string& name) const {
        auto it = dev_tensors.find(name);
        return it == dev_tensors.end() ? nullptr : &it->second;
    }
    const DevTensor* tensor(int il, const char* suf) const {
        return tensor("blk." + std::to_string(il) + "." + suf);
    }

    int feature_slot(int il) const {
        for (size_t i = 0; i < feat_layers.size(); ++i)
            if (feat_layers[i] == il) return (int) i;
        return -1;
    }

    ~Impl() {
        pool.stop();
        for (int il = 0; il < kMaxGraphLayers; ++il) {
            const int c = card_of(il);
            if (c < nc) (void) cudaSetDevice(card[c].dev);
            for (int t = 0; t <= kBT; ++t) {
                if (layer_graph_a[il][t]) (void) cudaGraphExecDestroy(layer_graph_a[il][t]);
                if (layer_graph_b[il][t]) (void) cudaGraphExecDestroy(layer_graph_b[il][t]);
            }
        }
        for (int c = 0; c < nc; ++c) card[c].destroy();
        for (void* p : pinned_allocs) (void) cudaFreeHost(p);
        pinned_allocs.clear();
    }
};

Ds41Engine::Ds41Engine() : impl_(std::make_unique<Impl>()) {}
Ds41Engine::~Ds41Engine() {
    if (impl_ && impl_->dynamic_swaps > 0 && !cfg_.user_profile_path.empty()) {
        (void) save_user_profile(cfg_.user_profile_path);
    }
}

void Ds41Engine::set_feature_layers(const std::vector<int>& layers) {
    impl_->feat_layers = layers;
    impl_->h_feat_cap.assign((size_t) kPF * layers.size() * (size_t) pack_.geo.n_embd, 0.f);
}

bool Ds41Engine::save_user_profile(const std::string& path) const {
    if (path.empty() || !impl_ || impl_->exp_score.empty()) return false;
    const Geometry& g = pack_.geo;
    // Ensure parent directory exists
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        std::string dir = path.substr(0, slash);
        for (size_t i = 1; i <= dir.size(); ++i) {
            if (i == dir.size() || dir[i] == '/') {
                (void) ::mkdir(dir.substr(0, i).c_str(), 0755);
            }
        }
    }
    const uint32_t total_pairs = (uint32_t) (g.n_layers * g.n_expert);
    const uint32_t hdr[5] = {0x50524F46u, (uint32_t) g.n_layers, (uint32_t) g.n_expert, 1u, total_pairs};
    std::vector<uint16_t> pairs;
    pairs.reserve((size_t) total_pairs * 2);
    std::vector<int> idx((size_t) g.n_expert);
    for (int il = 0; il < g.n_layers; ++il) {
        for (int e = 0; e < g.n_expert; ++e) idx[(size_t) e] = e;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            return impl_->exp_score[(size_t) il][(size_t) a] > impl_->exp_score[(size_t) il][(size_t) b];
        });
        for (int e : idx) {
            pairs.push_back((uint16_t) il);
            pairs.push_back((uint16_t) e);
        }
    }
    const std::string tmp = path + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(pairs.data()), (std::streamsize) (pairs.size() * sizeof(uint16_t)));
    ofs.close();
    if (!ofs) return false;
    return ::rename(tmp.c_str(), path.c_str()) == 0;
}

const float* Ds41Engine::captured_features() const {
    return impl_->h_feat_cap.empty() ? nullptr : impl_->h_feat_cap.data();
}

int Ds41Engine::captured_feature_floats() const {
    return (int) impl_->feat_layers.size() * pack_.geo.n_embd;
}

Ds41HeadRef Ds41Engine::head_ref() const {
    const DevTensor* h = impl_->tensor("output.weight");
    if (!h) return {};
    return {h->ptr, h->type, h->bytes, impl_->card[h->card].dev};
}

int Ds41Engine::dspark_device() const {
    return impl_->card[0].dev;
}

bool Ds41Engine::embedding_row(int32_t token, float* out, std::string& err) const {
    if (token < 0 || token >= pack_.geo.n_vocab) {
        err = "ds41: embedding_row token out of range";
        return false;
    }
    return dequant_row_f32(impl_->embd_type, impl_->embd_ram.data() + (size_t) token * impl_->embd_row_bytes,
                           pack_.geo.n_embd, out, err);
}

void Ds41Engine::reset() {
    rewind_to(0);
}

void Ds41Engine::rewind_to(int64_t pos) {
    if (pos <= 0) {
        impl_->tok_hist.clear();
    } else if ((int64_t) impl_->tok_hist.size() > pos) {
        impl_->tok_hist.resize((size_t) pos);
    }
    impl_->win_pos0 = -1;
    impl_->win_n = 0;
    const Geometry& g = pack_.geo;
    for (int il = 0; il < g.n_layers; ++il) {
        const int c = impl_->card_of(il);
        (void) cudaSetDevice(impl_->card[c].dev);
        if (impl_->st_kv[il]) {
            const int r = g.compress_ratio[(size_t) il];
            (void) cudaMemsetAsync(impl_->st_kv[il], 0, (size_t) r * kLatent * 4, impl_->card[c].stream);
            (void) cudaMemsetAsync(impl_->st_sc[il], 0, (size_t) r * kLatent * 4, impl_->card[c].stream);
        }
    }
    for (int c = 0; c < impl_->nc; ++c) {
        (void) cudaSetDevice(impl_->card[c].dev);
        (void) cudaStreamSynchronize(impl_->card[c].stream);
    }
}

void Ds41Engine::commit_window(int64_t next_pos) {
    if (impl_->win_n <= 0) return;
    const int q = (int) std::clamp<int64_t>(next_pos - impl_->win_pos0, 0, impl_->win_n);
    impl_->win_n = 0;
    impl_->win_pos0 = -1;
    if (q <= 0) return;
    const Geometry& g = pack_.geo;
    for (int il = 0; il < g.n_layers; ++il) {
        const int ratio = g.compress_ratio[(size_t) il];
        if (!ratio || kv_source(il) != il) continue;
        const int c = impl_->card_of(il);
        CardState& cs = impl_->card[c];
        (void) cudaSetDevice(cs.dev);
        CompressArgs ca;
        ca.ratio = ratio;
        ca.format = cfg_.kv_format;
        ca.rms_eps = g.rms_eps;
        ca.n_embd = g.n_embd;
        ca.w_kv = (const uint16_t*) impl_->tensor(il, "attn_compressor_kv.weight")->ptr;
        ca.w_gate = ratio == 2 ? (const uint16_t*) impl_->tensor(il, "attn_compressor_gate.weight")->ptr : nullptr;
        ca.norm_w = (const float*) impl_->tensor(il, "attn_compressor_norm.weight")->ptr;
        const DevTensor* ik = impl_->tensor(il, "indexer.attn_k.weight");
        const DevTensor* ikn = impl_->tensor(il, "indexer.k_norm.weight");
        ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
        ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
        ca.rope_freq = cs.freq[1];
        ca.state_kv = impl_->st_kv[il];
        ca.state_score = impl_->st_sc[il];
        ca.comp_kv = impl_->comp_kv[il];
        ca.comp_ik = impl_->comp_ik[il];
        compress_window_commit(ca, impl_->dpos_l[il], q, impl_->cws_l[il], cs.stream);
    }
}

bool Ds41Engine::load(const Ds41Config& cfg, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    cfg_ = cfg;
    stats_ = {};

    if (!open_pack(cfg.model_path, pack_, err)) return false;
    const Geometry& g = pack_.geo;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
        err = "ds41: no HIP/CUDA devices found";
        return false;
    }

    nc_ = (cfg.gpus.size() >= 2 && dev_count >= 2) ? 2 : 1;
    // Keep cut = 20 so IndexMode::Level1 (layer 20) and all Level2 layers (21..39)
    // live on GPU 1 and share the same device-local sparse indexer buffers.
    cut_ = (nc_ == 2) ? 20 : 0;
    impl_->nc = nc_;
    impl_->cut = cut_;
    for (int c = 0; c < nc_; ++c) {
        impl_->card[c].dev = cfg.gpus[(size_t) c];
        (void) cudaSetDevice(impl_->card[c].dev);
        if (cudaStreamCreateWithFlags(&impl_->card[c].stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&impl_->card[c].ev_route, cudaEventDisableTiming) != cudaSuccess) {
            err = "ds41: cudaStreamCreate/Event failed";
            return false;
        }
    }

    // 1. Load token_embd.weight into host RAM (0 NVMe reads at runtime)
    const TensorRef* emb = pack_.find("token_embd.weight");
    if (!emb) { err = "ds41: missing token_embd.weight"; return false; }
    impl_->embd_type = emb->type;
    impl_->embd_row_bytes = emb->bytes / (size_t) g.n_vocab;
    impl_->embd_ram.resize(emb->bytes);
    {
        const int fd = ::open(pack_.gguf_path.c_str(), O_RDONLY);
        if (fd < 0) { err = "ds41: cannot open " + pack_.gguf_path; return false; }
        if (!pread_full(fd, impl_->embd_ram.data(), emb->bytes, emb->offset)) {
            ::close(fd);
            err = "ds41: failed reading token_embd.weight";
            return false;
        }
        stats_.ram_embd_bytes = emb->bytes;

        // 2. Load all dense tensors onto their owning card (skip host-resident token_embd & engram table)
        std::vector<uint8_t> bounce;
        for (const auto& [name, tr] : pack_.tensors) {
            if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") continue;
            int layer = -1;
            if (name.compare(0, 4, "blk.") == 0) {
                size_t i = 4;
                int l = 0;
                while (i < name.size() && name[i] >= '0' && name[i] <= '9') l = l * 10 + (name[i++] - '0');
                if (i > 4 && i < name.size() && name[i] == '.') layer = l;
            }
            const int c = (layer >= 0) ? impl_->card_of(layer) : (nc_ - 1);
            CardState& cs = impl_->card[c];
            (void) cudaSetDevice(cs.dev);

            void* dptr = nullptr;
            if (!cs.dalloc(&dptr, tr.bytes, err)) { ::close(fd); return false; }
            bounce.resize(tr.bytes);
            if (!pread_full(fd, bounce.data(), tr.bytes, tr.offset)) {
                ::close(fd);
                err = "ds41: failed reading tensor " + name;
                return false;
            }
            if (cudaMemcpy(dptr, bounce.data(), tr.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                ::close(fd);
                err = "ds41: H2D failed for " + name;
                return false;
            }
            impl_->dev_tensors[name] = {dptr, tr.type, tr.bytes, c};
            stats_.vram_dense_bytes[c] += tr.bytes;
        }
        ::close(fd);
    }

    // 3. Allocate KV caches & per-card scratch (sized for kBT = 8 tokens!)
    impl_->ring.assign((size_t) g.n_layers, nullptr);
    impl_->comp_kv.assign((size_t) g.n_layers, nullptr);
    impl_->comp_ik.assign((size_t) g.n_layers, nullptr);
    impl_->st_kv.assign((size_t) g.n_layers, nullptr);
    impl_->st_sc.assign((size_t) g.n_layers, nullptr);
    impl_->cws_l.assign((size_t) g.n_layers, nullptr);
    impl_->dpos_l.assign((size_t) g.n_layers, nullptr);

    const int max_ctx = cfg.max_context;
    const CacheFormat fmt = cfg.kv_format;
    for (int il = 0; il < g.n_layers; ++il) {
        const int c = impl_->card_of(il);
        CardState& cs = impl_->card[c];
        (void) cudaSetDevice(cs.dev);
        const size_t ring_b = (size_t) kWindowSlots * (size_t) win_row_bytes(fmt);
        if (!cs.dalloc((void**) &impl_->ring[il], ring_b, err)) return false;
        stats_.vram_kv_bytes[c] += ring_b;

        const int ratio = g.compress_ratio[(size_t) il];
        if (ratio > 0 && kv_source(il) == il) {
            const size_t n_comp = (size_t) (max_ctx / ratio + 2);
            const size_t ck_b = n_comp * (size_t) comp_row_bytes(fmt);
            const size_t ik_b = n_comp * (size_t) idx_row_bytes(fmt);
            const size_t st_b = (size_t) ratio * kLatent * sizeof(float);
            if (!cs.dalloc((void**) &impl_->comp_kv[il], ck_b, err)) return false;
            if (!cs.dalloc((void**) &impl_->comp_ik[il], ik_b, err)) return false;
            if (!cs.dalloc((void**) &impl_->st_kv[il], st_b, err)) return false;
            if (!cs.dalloc((void**) &impl_->st_sc[il], st_b, err)) return false;
            if (!cs.dalloc(&impl_->cws_l[il], compress_workspace_bytes(), err)) return false;
            if (!cs.dalloc((void**) &impl_->dpos_l[il], 4 * kMaxT * 4, err)) return false;
            (void) cudaMemset(impl_->st_kv[il], 0, st_b);
            (void) cudaMemset(impl_->st_sc[il], 0, st_b);
            stats_.vram_kv_bytes[c] += ck_b + ik_b + 2 * st_b;
        }
    }

    const int n_cols = pack_.engram.present ? pack_.engram.hash.n_cols() : 24;
    for (int c = 0; c < nc_; ++c) {
        CardState& cs = impl_->card[c];
        (void) cudaSetDevice(cs.dev);

        cs.rope[0] = rope_table_window();
        cs.rope[1] = rope_table_compressed(g.comp_rope_base, g.yarn_factor, g.yarn_beta_fast, g.yarn_beta_slow, g.yarn_orig_ctx);
        float hfreq0[kRopePairs], hfreq1[kRopePairs];
        rope_freq_table(RopeParams{g.rope_base, 1.f, 0.f, 0.f, 0.f, 0}, hfreq0);
        rope_freq_table(RopeParams{g.comp_rope_base, 1.f / g.yarn_factor, 1.f, g.yarn_beta_fast, g.yarn_beta_slow, g.yarn_orig_ctx}, hfreq1);
        if (!cs.dalloc((void**) &cs.freq[0], sizeof(hfreq0), err)) return false;
        if (!cs.dalloc((void**) &cs.freq[1], sizeof(hfreq1), err)) return false;
        (void) cudaMemcpy(cs.freq[0], hfreq0, sizeof(hfreq0), cudaMemcpyHostToDevice);
        (void) cudaMemcpy(cs.freq[1], hfreq1, sizeof(hfreq1), cudaMemcpyHostToDevice);

        const size_t n = (size_t) g.n_embd;
        const size_t max_q8 = std::max({strata::kernels::native_q8_1_bytes(g.n_embd, kBT),
                                        attn_out_scratch_bytes(kBT),
                                        strata::kernels::native_q8_1_bytes(n_cols * 256, kBT)});
        if (!cs.dalloc((void**) &cs.x, kBT * 4 * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.x2, kBT * 4 * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.cur, kBT * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.normed, kBT * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.attn_out, kBT * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.moe_out, kBT * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.sh_out, kBT * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.ffn_sum, kBT * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.coef_a, kBT * kHcCoef * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.coef_f[0], kBT * kHcCoef * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.coef_f[1], kBT * kHcCoef * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.hc_ws, hc_mixes_workspace_floats(kBT) * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.rlogits, (size_t) kBT * g.n_expert * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.rids, kBT * 8 * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.rw, kBT * 8 * 4, err)) return false;

        if (!cs.dalloc(&cs.xq, max_q8, err)) return false;
        if (!cs.dalloc(&cs.xq2, q_path_scratch_bytes(kBT), err)) return false;
        if (!cs.dalloc(&cs.cws, compress_workspace_bytes(), err)) return false;
        if (!cs.dalloc(&cs.iws, indexer_workspace_bytes(max_ctx + 2), err)) return false;
        if (!cs.dalloc((void**) &cs.kvraw, kBT * kLatent * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.qr, kBT * kAttnQRank * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.q, (size_t) kBT * kAttnHeads * kAttnHeadDim * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.oa, attn_out_scratch_floats(kBT) * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.mws, sparse_mqa_workspace_floats(kBT, kTopK) * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.idx_ids, kBT * kTopK * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.idx_n, kBT * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.cand_ids, kBT * kMaxCandBlocks * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.cand_n, kBT * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.dpos, 4 * kMaxT * 4, err)) return false;

        if (!cs.dalloc((void**) &cs.sh_g, (size_t) kBT * g.n_ff_exp * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.sh_u, (size_t) kBT * g.n_ff_exp * 4, err)) return false;
        if (!cs.dalloc(&cs.sh_q, strata::kernels::native_q8_1_bytes(g.n_ff_exp, kBT), err)) return false;
        if (!cs.dalloc((void**) &cs.ex_rows, kBT * 8 * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.ex_cpu_rows, kBT * 8 * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.ex_g, (size_t) kBT * g.n_ff_exp * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.ex_u, (size_t) kBT * g.n_ff_exp * 4, err)) return false;
        if (!cs.dalloc(&cs.ex_xq_tmp, strata::kernels::native_q8_1_bytes(g.n_embd, kBT), err)) return false;
        if (!cs.dalloc(&cs.ex_hq, strata::kernels::native_q8_1_bytes(g.n_ff_exp, kBT), err)) return false;
        if (!cs.dalloc((void**) &cs.ex_out_tmp, kBT * n * 4, err)) return false;
        if (!cs.dalloc(&cs.ex_grp_scr, strata::kernels::native_expert_scratch_bytes(kBT * 8, g.n_ff_exp), err)) return false;
        if (!cs.dalloc((void**) &cs.d_grp_ptr, (size_t) g.n_expert * sizeof(unsigned long long), err)) return false;
        if (!cs.dalloc((void**) &cs.d_grp_start, (size_t) (g.n_expert + 8) * sizeof(int32_t), err)) return false;
        if (!cs.dalloc((void**) &cs.d_n_groups, 8 * sizeof(int32_t), err)) return false;
        if (!cs.dalloc((void**) &cs.d_ent_dst, (size_t) (kPF * 8) * sizeof(int32_t), err)) return false;
        if (!cs.dalloc((void**) &cs.d_ent_tok, (size_t) (kPF * 8) * sizeof(int32_t), err)) return false;

        // Chunked prefill buffers (kPF = 64 tokens, ~32 MiB/GPU)
        if (!cs.dalloc((void**) &cs.pf_x, (size_t) kPF * 4 * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.pf_x2, (size_t) kPF * 4 * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.pf_normed, (size_t) kPF * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.pf_sh_out, (size_t) kPF * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.pf_coef_f[0], (size_t) kPF * kHcCoef * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.pf_coef_f[1], (size_t) kPF * kHcCoef * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.pf_rids, (size_t) kPF * 8 * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.pf_rw, (size_t) kPF * 8 * 4, err)) return false;
        if (!cs.dalloc(&cs.pf_xq, strata::kernels::native_q8_1_bytes(g.n_embd, kPF), err)) return false;
        if (!cs.dalloc((void**) &cs.pf_ex_rows, (size_t) kPF * 8 * n * 4, err)) return false;
        if (!cs.dalloc(&cs.pf_ex_grp_scr, strata::kernels::native_expert_scratch_bytes(kPF * 8, g.n_ff_exp), err)) return false;

        if (!cs.dalloc((void**) &cs.erow_d, (size_t) kBT * n_cols * 256 * 4, err)) return false;
        if (!cs.dalloc(&cs.erow_q8, strata::kernels::native_q8_1_bytes(n_cols * 256, kBT), err)) return false;
        if (!cs.dalloc((void**) &cs.ekv, kBT * 5 * n * 4, err)) return false;
        if (!cs.dalloc((void**) &cs.feat_tmp, kBT * n * 4, err)) return false;

        if (c == nc_ - 1) {
            if (!cs.dalloc((void**) &cs.logits, (size_t) kBT * g.n_vocab * 4, err)) return false;
            if (!cs.dalloc((void**) &cs.argmax_d, kBT * 4, err)) return false;
            if (!cs.dalloc(&cs.argmax_ws, argmax_workspace_bytes(), err)) return false;
        }
    }

    // 4. Plan VRAM vs DDR5 RAM expert placement (ZERO experts left on NVMe!)
    impl_->eloc.assign((size_t) g.n_layers, std::vector<Impl::ExpertLoc>((size_t) g.n_expert));
    impl_->exp_score.assign((size_t) g.n_layers, std::vector<float>((size_t) g.n_expert, 0.0f));
    impl_->vram_cap_layer.assign((size_t) g.n_layers, 0);
    impl_->cpu_fmt.resize((size_t) g.n_layers);

    std::vector<std::vector<int>> rank_of((size_t) g.n_layers, std::vector<int>((size_t) g.n_expert, -1));
    bool has_profile = false;
    auto try_load_profile = [&](const std::string& ppath, const char* tag) -> bool {
        if (ppath.empty()) return false;
        std::vector<uint8_t> praw;
        std::string perr;
        if (!read_range(FileRange{ppath}, praw, perr) || praw.size() < 20) return false;
        uint32_t hdr[5] = {};
        std::memcpy(hdr, praw.data(), 20);
        if ((int) hdr[1] != g.n_layers || (int) hdr[2] != g.n_expert || praw.size() < 20 + (size_t) hdr[4] * 4)
            return false;
        std::vector<int> next_r((size_t) g.n_layers, 0);
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(praw.data() + 20);
        for (uint32_t i = 0; i < hdr[4]; ++i) {
            const int l = pairs[i * 2], e = pairs[i * 2 + 1];
            if (l >= 0 && l < g.n_layers && e >= 0 && e < g.n_expert && rank_of[(size_t) l][(size_t) e] < 0)
                rank_of[(size_t) l][(size_t) e] = next_r[(size_t) l]++;
        }
        for (int l = 0; l < g.n_layers; ++l)
            for (int e = 0; e < g.n_expert; ++e)
                if (rank_of[(size_t) l][(size_t) e] < 0) rank_of[(size_t) l][(size_t) e] = next_r[(size_t) l]++;
        std::fprintf(stderr, "[ds41] Loaded %s routing profile: %s (%u ranked pairs)\n", tag, ppath.c_str(), hdr[4]);
        return true;
    };
    has_profile = try_load_profile(cfg.user_profile_path, "user-learned");
    if (!has_profile) has_profile = try_load_profile(cfg.profile_path, "hot-expert");
    if (!has_profile) {
        for (int l = 0; l < g.n_layers; ++l)
            for (int e = 0; e < g.n_expert; ++e) rank_of[(size_t) l][(size_t) e] = e;
    }

    int vram_cap_per_layer[2] = {0, 0};
    for (int c = 0; c < nc_; ++c) {
        (void) cudaSetDevice(impl_->card[c].dev);
        size_t free_b = 0, total_b = 0;
        (void) cudaMemGetInfo(&free_b, &total_b);
        // Place DSpark reserve on card 0 (GPU 0) so GPU 1 (which already holds lm_head +
        // logits + Level1/Level2 sparse indexer) gets balanced hot-expert capacity!
        const size_t reserve = (cfg.vram_reserve_mib + (c == 0 ? cfg.head_extra_reserve_mib : 0)) * (1024ull * 1024ull);
        const size_t budget = free_b > reserve ? (free_b - reserve) : 0;
        uint64_t one_slot_all_layers = 0;
        for (int il = 0; il < g.n_layers; ++il)
            if (impl_->card_of(il) == c) one_slot_all_layers += pack_.experts[(size_t) il].blob_bytes;
        vram_cap_per_layer[c] = one_slot_all_layers > 0
                                    ? (int) std::min<uint64_t>((uint64_t) g.n_expert, budget / one_slot_all_layers)
                                    : 0;
        stats_.vram_experts_per_layer[c] = vram_cap_per_layer[c];
    }

    size_t card_vram_need[2] = {0, 0};
    size_t ram_need = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        const ExpertLayer& el = pack_.experts[(size_t) il];
        const int c = impl_->card_of(il);
        const int nv = vram_cap_per_layer[c];
        std::string ferr;
        if (!strata::kernels::cpu::native_fmt(el.gu_type, el.d_type, g.n_embd, g.n_ff_exp, impl_->cpu_fmt[(size_t) il], ferr)) {
            err = "ds41: CPU native_fmt failed for layer " + std::to_string(il) + ": " + ferr;
            return false;
        }
        for (int e = 0; e < g.n_expert; ++e) {
            const uint64_t sz = el.blob_size(e);
            if (rank_of[(size_t) il][(size_t) e] < nv) card_vram_need[c] += sz;
            else ram_need += sz;
        }
    }

    // Pre-flight host RAM check BEFORE GPU/RAM allocation so we never trigger Linux OOM killer
    // (an OOM SIGKILL mid-load can leave orphaned BOs in AMDGPU KFD).
    {
        const size_t engram_need = pack_.engram.present ? (size_t) (pack_.engram.rows * (uint64_t) pack_.engram.row_bytes) : 0;
        const size_t total_ram_need = ram_need + engram_need;
        FILE* mf = std::fopen("/proc/meminfo", "r");
        if (mf) {
            char line[256];
            size_t avail_kb = 0;
            while (std::fgets(line, sizeof(line), mf)) {
                if (std::sscanf(line, "MemAvailable: %zu kB", &avail_kb) == 1) break;
            }
            std::fclose(mf);
            const size_t avail_b = avail_kb * 1024ull;
            constexpr size_t kSafetyB = 4ull * 1024ull * 1024ull * 1024ull;
            if (avail_b > 0 && total_ram_need + kSafetyB > avail_b) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "ds41: insufficient host RAM (need %.1f GiB + 4 GiB headroom, available %.1f GiB; stop sleeping sidecars or use IQ1_M)",
                              total_ram_need / 1073741824.0, avail_b / 1073741824.0);
                err = buf;
                return false;
            }
        }
    }

    for (int c = 0; c < nc_; ++c) {
        if (card_vram_need[c] > 0) {
            (void) cudaSetDevice(impl_->card[c].dev);
            if (!impl_->card[c].dalloc((void**) &impl_->card[c].expert_vram, card_vram_need[c], err)) return false;
            impl_->card[c].expert_vram_bytes = card_vram_need[c];
            stats_.vram_expert_bytes[c] = card_vram_need[c];
        }
    }
    if (!impl_->experts_ram.alloc(ram_need, err)) return false;
    stats_.ram_expert_bytes = ram_need;

    // 5. Read routed experts ONCE sequentially into VRAM + DDR5 RAM
    std::fprintf(stderr, "[ds41] Loading routed experts: GPU0=%d/384 (%.1f GiB), GPU1=%d/384 (%.1f GiB), DDR5=%.1f GiB...\n",
                 vram_cap_per_layer[0], stats_.vram_expert_bytes[0] / 1073741824.0,
                 nc_ > 1 ? vram_cap_per_layer[1] : 0, stats_.vram_expert_bytes[1] / 1073741824.0,
                 stats_.ram_expert_bytes / 1073741824.0);
    {
        const int fd = ::open(pack_.experts_range.path.c_str(), O_RDONLY);
        if (fd < 0) { err = "ds41: cannot open experts file " + pack_.experts_range.path; return false; }
        size_t voff[2] = {0, 0};
        size_t roff = 0;
        std::vector<uint8_t> tmp;
        for (int il = 0; il < g.n_layers; ++il) {
            const ExpertLayer& el = pack_.experts[(size_t) il];
            const int c = impl_->card_of(il);
            const int nv = vram_cap_per_layer[c];
            (void) cudaSetDevice(impl_->card[c].dev);

            for (int e = 0; e < g.n_expert; ++e) {
                const int gu_t = el.gu_type_of(e);
                const int d_t = el.d_type_of(e);
                const uint64_t sz = el.blob_size(e);
                const uint64_t foff = pack_.experts_range.offset + el.blob_offset(e);
                const auto lay = strata::kernels::native_expert_layout(gu_t, d_t, g.n_embd, g.n_ff_exp);

                auto& loc = impl_->eloc[(size_t) il][(size_t) e];
                loc.gu_type = gu_t;
                loc.d_type = d_t;
                loc.up_off = lay.up_off;
                loc.down_off = lay.down_off;

                if (rank_of[(size_t) il][(size_t) e] < nv) {
                    tmp.resize(sz);
                    if (!pread_full(fd, tmp.data(), sz, foff)) {
                        ::close(fd);
                        err = "ds41: failed reading expert L" + std::to_string(il) + " E" + std::to_string(e);
                        return false;
                    }
                    uint8_t* dst = impl_->card[c].expert_vram + voff[c];
                    if (cudaMemcpy(dst, tmp.data(), sz, cudaMemcpyHostToDevice) != cudaSuccess) {
                        ::close(fd);
                        err = "ds41: H2D expert failed";
                        return false;
                    }
                    loc.ptr = dst;
                    loc.on_gpu = true;
                    impl_->exp_score[(size_t) il][(size_t) e] = 2.0f; // initial prior from static profile
                    voff[c] += sz;
                } else {
                    uint8_t* dst = impl_->experts_ram.ptr + roff;
                    if (!pread_full(fd, dst, sz, foff)) {
                        ::close(fd);
                        err = "ds41: failed reading RAM expert L" + std::to_string(il) + " E" + std::to_string(e);
                        return false;
                    }
                    loc.ptr = dst;
                    loc.on_gpu = false;
                    impl_->exp_score[(size_t) il][(size_t) e] = 0.0f;
                    roff += sz;
                }
            }
            impl_->vram_cap_layer[(size_t) il] = nv;
            impl_->h_swap_bytes = std::max<size_t>(impl_->h_swap_bytes, (size_t) el.blob_bytes);
            // Drop page cache for this layer immediately so buffered reads never double-buffer 123 GiB and trigger swap/zram
            (void) ::posix_fadvise(fd, (off_t) (pack_.experts_range.offset + el.blob_offset(0)),
                                   (off_t) el.total_bytes(g.n_expert), POSIX_FADV_DONTNEED);
        }
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
    }

    // 6. Load ENTIRE Engram table ONCE into DDR5 RAM (0 NVMe runtime reads!)
    if (pack_.engram.present) {
        const uint64_t ebytes = pack_.engram.rows * (uint64_t) pack_.engram.row_bytes;
        std::fprintf(stderr, "[ds41] Loading full Engram table (%.1f GiB, %llu rows) into DDR5 RAM (0 NVMe runtime I/O)...\n",
                     ebytes / 1073741824.0, (unsigned long long) pack_.engram.rows);
        if (!impl_->engram_ram.alloc(ebytes, err)) return false;
        const int fd = ::open(pack_.engram.path.c_str(), O_RDONLY);
        if (fd < 0) { err = "ds41: cannot open engram file " + pack_.engram.path; return false; }
        (void) ::posix_fadvise(fd, (off_t) pack_.engram.file_offset, (off_t) ebytes, POSIX_FADV_SEQUENTIAL);
        constexpr uint64_t kChunk = 256ull << 20;
        for (uint64_t done = 0; done < ebytes; done += kChunk) {
            const uint64_t n = std::min(kChunk, ebytes - done);
            if (!pread_full(fd, impl_->engram_ram.ptr + done, n, pack_.engram.file_offset + done)) {
                ::close(fd);
                err = "ds41: failed reading Engram table into DDR5 RAM";
                return false;
            }
            // Evict file page cache as we go so 103 GiB Engram never double-buffers in buff/cache
            (void) ::posix_fadvise(fd, (off_t) (pack_.engram.file_offset + done), (off_t) n, POSIX_FADV_DONTNEED);
        }
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        stats_.ram_engram_bytes = ebytes;
        impl_->engram_ids.resize((size_t) kBT * pack_.engram.hash.n_cols());
        if (!impl_->palloc((void**) &impl_->engram_row_buf, (size_t) kBT * pack_.engram.hash.n_cols() * 256 * 4, err))
            return false;
    }

    // 7. Start CPU worker pool & PINNED host staging buffers (sized for kPF = 64 prefill chunks)
    impl_->pool.start(cfg.cpu_threads);
    const size_t n = (size_t) g.n_embd;
    if (!impl_->palloc((void**) &impl_->h_x, (size_t) kPF * n * 4, err)) return false;
    if (!impl_->palloc((void**) &impl_->h_ids, (size_t) kPF * 8 * 4, err)) return false;
    if (!impl_->palloc((void**) &impl_->h_cpu_rows, (size_t) kPF * 8 * n * 4, err)) return false;
    if (!impl_->palloc((void**) &impl_->h_xfer_x, (size_t) kPF * 4 * n * 4, err)) return false;
    if (!impl_->palloc((void**) &impl_->h_xfer_coef, (size_t) kPF * kHcCoef * 4, err)) return false;
    if (impl_->h_swap_bytes > 0) {
        if (!impl_->palloc((void**) &impl_->h_swap_buf, impl_->h_swap_bytes, err)) return false;
    }
    impl_->h_act.resize((size_t) kPF * strata::kernels::cpu::native_act_bytes_for(g.n_embd));
    impl_->h_ff_buf.resize((size_t) kPF * 8 * (size_t) g.n_ff_exp);
    impl_->h_hq_buf.resize((size_t) kPF * 8 * strata::kernels::cpu::native_act_bytes_for(g.n_ff_exp));

    stats_.load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[ds41] Ready in %.1fs | Cards=%d (cut=%d) | GPU0=%.1f GiB GPU1=%.1f GiB | DDR5=%.1f GiB (Experts %.1f + Engram %.1f + Embd %.1f) | CPU threads=%d | NVMe runtime I/O: 0 B/tok\n",
                 stats_.load_sec, nc_, cut_,
                 (stats_.vram_dense_bytes[0] + stats_.vram_kv_bytes[0] + stats_.vram_expert_bytes[0]) / 1073741824.0,
                 nc_ > 1 ? (stats_.vram_dense_bytes[1] + stats_.vram_kv_bytes[1] + stats_.vram_expert_bytes[1]) / 1073741824.0 : 0.0,
                 (stats_.ram_expert_bytes + stats_.ram_engram_bytes + stats_.ram_embd_bytes) / 1073741824.0,
                 stats_.ram_expert_bytes / 1073741824.0, stats_.ram_engram_bytes / 1073741824.0, stats_.ram_embd_bytes / 1073741824.0,
                 impl_->pool.threads());
    return true;
}

bool Ds41Engine::step_batch(const int32_t* tokens, int T, int64_t pos0, bool want_logits, int32_t* next_toks,
                            float* logits_out, std::string& err) {
    const Geometry& g = pack_.geo;
    if (T < 1 || T > kBT || pos0 < 0 || pos0 + T > cfg_.max_context) {
        err = "ds41: step_batch T/pos out of range";
        return false;
    }
    // Commit any previous window up to pos0
    if (impl_->win_n > 0) commit_window(pos0);

    if ((int64_t) impl_->tok_hist.size() < pos0 + T) impl_->tok_hist.resize((size_t) (pos0 + T), 0);
    for (int t = 0; t < T; ++t) impl_->tok_hist[(size_t) (pos0 + t)] = tokens[t];

    // 1. Dequantize T token embeddings from RAM -> Card 0 cur + broadcast_streams -> x
    for (int t = 0; t < T; ++t) {
        if (!embedding_row(tokens[t], impl_->h_x + (size_t) t * g.n_embd, err)) return false;
    }
    CardState* cs = &impl_->card[0];
    (void) cudaSetDevice(cs->dev);
    (void) cudaMemcpyAsync(cs->cur, impl_->h_x, (size_t) T * g.n_embd * 4, cudaMemcpyHostToDevice, cs->stream);
    broadcast_streams(cs->cur, cs->x, T, g.n_embd, cs->stream);

    HcArgs hca;
    hca.n_embd = g.n_embd;
    hca.rms_eps = 1e-20f;
    hca.hc_eps = g.hc_eps;
    hca.sinkhorn_iters = g.sinkhorn_iters;

    RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = g.n_embd;
    ra.k = g.n_used;
    ra.weight_scale = g.weight_scale;
    ra.gate = RouterGate::SqrtSoftplus;

    const auto dense_mv = [&](const DevTensor& w, const float* x_in, void* q8_buf, float* y_out, int n_in, int n_out, int nt, cudaStream_t st) {
        strata::kernels::native_quantize_q8_1(x_in, q8_buf, n_in, nt, st);
        strata::kernels::native_mmvq(w.type, w.ptr, q8_buf, y_out, n_in, n_out, nt, st);
    };

    const size_t q8_row_bytes = strata::kernels::native_q8_1_bytes(g.n_embd, 1);

    // Track best cold-miss promotion candidate per layer for end-of-step adaptive VRAM swap
    std::vector<int> hot_miss_e((size_t) g.n_layers, -1);

    // 2. Layer loop (0 .. n_layers - 1)
    for (int il = 0; il < g.n_layers; ++il) {
        const int c = impl_->card_of(il);
        if (il > 0 && c != impl_->card_of(il - 1)) {
            CardState& prev = impl_->card[c - 1];
            CardState& next = impl_->card[c];
            (void) cudaSetDevice(prev.dev);
            (void) cudaMemcpyAsync(impl_->h_xfer_x, prev.x, (size_t) T * 4 * g.n_embd * 4, cudaMemcpyDeviceToHost, prev.stream);
            (void) cudaMemcpyAsync(impl_->h_xfer_coef, prev.coef_f[(il - 1) & 1], (size_t) T * kHcCoef * 4, cudaMemcpyDeviceToHost, prev.stream);
            (void) cudaStreamSynchronize(prev.stream);

            (void) cudaSetDevice(next.dev);
            (void) cudaMemcpyAsync(next.x, impl_->h_xfer_x, (size_t) T * 4 * g.n_embd * 4, cudaMemcpyHostToDevice, next.stream);
            (void) cudaMemcpyAsync(next.coef_f[(il - 1) & 1], impl_->h_xfer_coef, (size_t) T * kHcCoef * 4, cudaMemcpyHostToDevice, next.stream);
        }
        cs = &impl_->card[c];
        (void) cudaSetDevice(cs->dev);
        cudaStream_t st = cs->stream;

        // 2a. Engram lookup from DDR5 RAM (0 NVMe reads!)
        if (pack_.engram.present) {
            const auto& el = pack_.engram.layers;
            for (size_t ek = 0; ek < el.size(); ++ek) {
                if (el[ek] != il) continue;
                const int n_prev = pack_.engram.hash.n_gram - 1;
                int32_t prev_toks[8] = {};
                for (int s = 0; s < n_prev; ++s) {
                    const int64_t p = pos0 - (n_prev - s);
                    prev_toks[s] = p >= 0 ? impl_->tok_hist[(size_t) p] : 0;
                }
                engram_hash(pack_.engram.hash, (int) ek, tokens, T, pos0, pos0 == 0 ? nullptr : prev_toks, impl_->engram_ids.data());
                const int ncols = pack_.engram.hash.n_cols();
                for (int r = 0; r < T * ncols; ++r) {
                    const uint8_t* raw_row = impl_->engram_ram.ptr + (uint64_t) impl_->engram_ids[(size_t) r] * pack_.engram.row_bytes;
                    engram_row_f32(pack_.engram.type, 256, raw_row, impl_->engram_row_buf + (size_t) r * 256);
                }
                (void) cudaMemcpyAsync(cs->erow_d, impl_->engram_row_buf, (size_t) T * ncols * 256 * 4, cudaMemcpyHostToDevice, st);
                const DevTensor* kvw = impl_->tensor(il, "engram_kv.weight");
                const DevTensor* gw = impl_->tensor(il, "engram_gate.weight");
                dense_mv(*kvw, cs->erow_d, cs->erow_q8, cs->ekv, ncols * 256, 5 * g.n_embd, T, st);
                EngramArgs ea{g.n_embd, g.rms_eps};
                engram_apply(cs->ekv, (const float*) gw->ptr, nullptr, T, ea, cs->x, st);
                if (il == 0) {
                    for (int t = 0; t < T; ++t)
                        copy_rows(cs->x + (size_t) t * 4 * g.n_embd, cs->cur + (size_t) t * g.n_embd, g.n_embd, st);
                }
            }
        }

        // Capture DSpark target layer feature (mean of 4 mHC streams)
        const int fslot = impl_->feature_slot(il);
        if (fslot >= 0) {
            dspark_hc_mean(cs->x, T, g.n_embd, cs->feat_tmp, g.n_embd, st);
            const size_t ff = impl_->feat_layers.size() * (size_t) g.n_embd;
            for (int t = 0; t < T; ++t) {
                (void) cudaMemcpyAsync(impl_->h_feat_cap.data() + (size_t) t * ff + (size_t) fslot * g.n_embd,
                                       cs->feat_tmp + (size_t) t * g.n_embd,
                                       (size_t) g.n_embd * 4, cudaMemcpyDeviceToHost, st);
            }
        }

        // 2b-2e. Upload dynamic positions to dp, then run captured HIP Graph A (mHC + Attention + FFN mHC + Router)!
        const int ratio = g.compress_ratio[(size_t) il];
        const int kind = ratio ? 1 : 0;
        int32_t hpos[4 * kMaxT] = {};
        for (int t = 0; t < T; ++t) {
            const int32_t p32 = (int32_t) (pos0 + t);
            const int32_t wstart = std::max<int32_t>(0, p32 - (kWindow - 1));
            hpos[t] = p32;
            hpos[kMaxT + t] = wstart;
            hpos[2 * kMaxT + t] = p32 - wstart + 1;
            hpos[3 * kMaxT + t] = ratio ? (p32 + 1) / ratio : 0;
        }
        int32_t* dp = (ratio && kv_source(il) == il) ? impl_->dpos_l[il] : cs->dpos;
        put_words(hpos, dp, 4 * kMaxT, st);

        auto run_graph_a = [&]() {
            if (il > 0) {
                hc_pre_rms_norm(cs->x, cs->coef_f[(il - 1) & 1], kHcCoef,
                                (const float*) impl_->tensor(il, "attn_norm.weight")->ptr,
                                T, g.n_embd, g.rms_eps, nullptr, cs->normed, st);
            } else {
                rms_norm(cs->cur, (const float*) impl_->tensor(il, "attn_norm.weight")->ptr,
                         T, g.n_embd, g.rms_eps, cs->normed, st);
            }
            hc_mixes(cs->x, (const float*) impl_->tensor(il, "hc_attn_fn.weight")->ptr,
                     (const float*) impl_->tensor(il, "hc_attn_scale.weight")->ptr,
                     (const float*) impl_->tensor(il, "hc_attn_base.weight")->ptr,
                     T, hca, cs->hc_ws, cs->coef_a, st);

            strata::kernels::native_quantize_q8_1(cs->normed, cs->xq, g.n_embd, T, st);
            const DevTensor* wkv = impl_->tensor(il, "attn_kv.weight");
            strata::kernels::native_mmvq(wkv->type, wkv->ptr, cs->xq, cs->kvraw, g.n_embd, kLatent, T, st);
            kv_window(cs->kvraw, (const float*) impl_->tensor(il, "attn_kv_a_norm.weight")->ptr,
                      dp, T, g.rms_eps, cs->freq[kind], nullptr, impl_->ring[il], cfg_.kv_format, st);

            const int ks = ratio ? kv_source(il) : -1;
            if (ratio && ks == il) {
                CompressArgs ca;
                ca.ratio = ratio;
                ca.format = cfg_.kv_format;
                ca.rms_eps = g.rms_eps;
                ca.n_embd = g.n_embd;
                ca.w_kv = (const uint16_t*) impl_->tensor(il, "attn_compressor_kv.weight")->ptr;
                ca.w_gate = ratio == 2 ? (const uint16_t*) impl_->tensor(il, "attn_compressor_gate.weight")->ptr : nullptr;
                ca.norm_w = (const float*) impl_->tensor(il, "attn_compressor_norm.weight")->ptr;
                const DevTensor* ik = impl_->tensor(il, "indexer.attn_k.weight");
                const DevTensor* ikn = impl_->tensor(il, "indexer.k_norm.weight");
                ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
                ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
                ca.rope_freq = cs->freq[1];
                ca.state_kv = impl_->st_kv[il];
                ca.state_score = impl_->st_sc[il];
                ca.comp_kv = impl_->comp_kv[il];
                ca.comp_ik = impl_->comp_ik[il];
                if (T > 1) compress_window(ca, cs->normed, dp, T, impl_->cws_l[il], st);
                else compress(ca, cs->normed, dp, 1, cs->cws, st);
            }

            const DevTensor* qa = impl_->tensor(il, "attn_q_a.weight");
            const DevTensor* qb = impl_->tensor(il, "attn_q_b.weight");
            QPathWeights qw{qa->ptr, qa->type, (const float*) impl_->tensor(il, "attn_q_a_norm.weight")->ptr,
                            qb->ptr, qb->type, g.rms_eps};
            q_latent(cs->xq, qw, T, cs->qr, cs->xq2, st);

            if (ratio && index_source(il) == il) {
                IndexerArgs ia;
                ia.mode = index_mode(il);
                ia.ratio = ratio;
                ia.format = cfg_.kv_format;
                ia.n_embd = g.n_embd;
                ia.n_comp = cfg_.max_context / ratio + 1;
                ia.w_q = (const uint16_t*) impl_->tensor(il, "indexer.attn_q_b.weight")->ptr;
                ia.w_proj = (const uint16_t*) impl_->tensor(il, "indexer.proj.weight")->ptr;
                ia.rope_freq = cs->freq[1];
                ia.comp_ik = impl_->comp_ik[ks];
                ia.cand_ids = cs->cand_ids;
                ia.cand_n = cs->cand_n;
                ia.out_ids = cs->idx_ids;
                ia.out_n = cs->idx_n;
                indexer_select(ia, cs->qr, cs->normed, dp, T, cs->iws, st);
            }

            q_heads(qw, T, dp, cs->rope[kind], cs->xq2, cs->q, st);

            MqaArgs ma;
            ma.n_tokens = T;
            ma.q = cs->q;
            ma.win = impl_->ring[il];
            ma.win_type = cfg_.kv_format == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
            ma.win_cap = kWindowSlots;
            ma.win_start = dp + kMaxT;
            ma.win_n = dp + 2 * kMaxT;
            if (ratio) {
                ma.comp = impl_->comp_kv[ks];
                ma.comp_type = cfg_.kv_format == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
                ma.sel = cs->idx_ids;
                ma.n_sel = kTopK;
                ma.comp_limit = dp + 3 * kMaxT;
            }
            ma.sinks = (const float*) impl_->tensor(il, "attn_sinks.weight")->ptr;
            ma.pos = dp;
            ma.rope = cs->rope[kind];
            ma.xq_out = cs->xq;
            sparse_mqa(ma, cs->mws, st);

            const DevTensor* oa = impl_->tensor(il, "attn_output_a.weight");
            const DevTensor* ob = impl_->tensor(il, "attn_output_b.weight");
            attn_out_q8(cs->xq, AttnOutWeights{oa->ptr, oa->type, ob->ptr, ob->type}, T, cs->xq, cs->oa, cs->attn_out, st);
            hc_post(cs->attn_out, cs->x, cs->coef_a, kHcCoef, T, g.n_embd, cs->x2, st);

            // 2d. FFN mHC mixes + FFN norm (single-pass mHC uses coef_a!)
            hc_mixes(cs->x2, (const float*) impl_->tensor(il, "hc_ffn_fn.weight")->ptr,
                     (const float*) impl_->tensor(il, "hc_ffn_scale.weight")->ptr,
                     (const float*) impl_->tensor(il, "hc_ffn_base.weight")->ptr,
                     T, hca, cs->hc_ws, cs->coef_f[il & 1], st);
            hc_pre_rms_norm(cs->x2, cs->coef_a, kHcCoef, (const float*) impl_->tensor(il, "ffn_norm.weight")->ptr,
                            T, g.n_embd, g.rms_eps, nullptr, cs->normed, st);

            // 2e. Router
            const DevTensor* gate = impl_->tensor(il, "ffn_gate_inp.weight");
            const DevTensor* bias = impl_->tensor(il, "exp_probs_b.bias");
            if (gate->type == 30) {
                router_bf16(cs->normed, (const uint16_t*) gate->ptr, bias ? (const float*) bias->ptr : nullptr,
                            T, ra, cs->rlogits, cs->rids, cs->rw, st);
            } else {
                router(cs->normed, (const float*) gate->ptr, bias ? (const float*) bias->ptr : nullptr,
                       T, ra, cs->rlogits, cs->rids, cs->rw, st);
            }
        };

        auto run_graph_b = [&]() {
            strata::kernels::native_quantize_q8_1(cs->normed, cs->xq, g.n_embd, T, st);
            const DevTensor* sg = impl_->tensor(il, "ffn_gate_shexp.weight");
            const DevTensor* su = impl_->tensor(il, "ffn_up_shexp.weight");
            const DevTensor* sd = impl_->tensor(il, "ffn_down_shexp.weight");
            strata::kernels::native_mmvq(sg->type, sg->ptr, cs->xq, cs->sh_g, g.n_embd, g.n_ff_exp, T, st);
            strata::kernels::native_mmvq(su->type, su->ptr, cs->xq, cs->sh_u, g.n_embd, g.n_ff_exp, T, st);
            swiglu_clamped_q8_1(cs->sh_g, cs->sh_u, g.clamp_shexp[(size_t) il], cs->sh_q, T * g.n_ff_exp, st);
            strata::kernels::native_mmvq(sd->type, sd->ptr, cs->sh_q, cs->sh_out, g.n_ff_exp, g.n_embd, T, st);
        };

        static const bool env_no_graph = []() {
            const char* ng = std::getenv("STRATA_DS41_NO_GRAPH");
            return ng && ng[0] != '\0' && ng[0] != '0';
        }();
        auto exec_captured = [&](cudaGraphExec_t& slot, uint8_t& warm, const char* tag, auto&& fn) {
            if (!env_no_graph && !impl_->graph_disabled && il < Impl::kMaxGraphLayers && T <= kBT) {
                if (!warm) {
                    warm = 1;
                    fn();
                    return;
                }
                if (!slot) {
                    cudaGraph_t gr = nullptr;
                    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        bool threw = false;
                        try {
                            fn();
                        } catch (const std::exception& ex) {
                            threw = true;
                            std::fprintf(stderr, "[ds41] HIP graph %s capture threw (L%d T=%d): %s; falling back to eager\n",
                                         tag, il, T, ex.what());
                        }
                        cudaError_t ce = cudaStreamEndCapture(st, &gr);
                        if (!threw && ce == cudaSuccess && gr) {
                            cudaGraphExec_t ex = nullptr;
                            if (cudaGraphInstantiate(&ex, gr, 0) == cudaSuccess && ex) {
                                slot = ex;
                            } else {
                                std::fprintf(stderr, "[ds41] HIP graph %s instantiate failed (L%d T=%d): %s; falling back to eager\n",
                                             tag, il, T, cudaGetErrorString(cudaGetLastError()));
                                impl_->graph_disabled = true;
                            }
                            (void) cudaGraphDestroy(gr);
                        } else {
                            if (gr) (void) cudaGraphDestroy(gr);
                            if (!threw) {
                                std::fprintf(stderr, "[ds41] HIP graph %s end-capture failed (L%d T=%d): %s; falling back to eager\n",
                                             tag, il, T, cudaGetErrorString(ce));
                            }
                            impl_->graph_disabled = true;
                            (void) cudaGetLastError();
                        }
                    } else {
                        impl_->graph_disabled = true;
                        (void) cudaGetLastError();
                    }
                }
                if (slot) {
                    (void) cudaGraphLaunch(slot, st);
                    return;
                }
            }
            fn();
        };

        exec_captured(impl_->layer_graph_a[il][T], impl_->layer_warm_a[il][T], "A", run_graph_a);
        (void) cudaMemcpyAsync(impl_->h_ids, cs->rids, (size_t) T * g.n_used * 4, cudaMemcpyDeviceToHost, st);
        (void) cudaMemcpyAsync(impl_->h_x, cs->normed, (size_t) T * g.n_embd * 4, cudaMemcpyDeviceToHost, st);
        (void) cudaEventRecord(cs->ev_route, st);

        // Shared expert runs on GPU (captured Graph B) while host waits on ev_route & dispatches CPU experts!
        exec_captured(impl_->layer_graph_b[il][T], impl_->layer_warm_b[il][T], "B", run_graph_b);

        // Wait ONLY for ids + h_x to land (NOT for shared_expert!)
        (void) cudaEventSynchronize(cs->ev_route);

        // Group all T * g.n_used routed requests by unique expert ID
        struct ExpGroup {
            int expert = 0;
            int nt = 0;
            int toks[kBT];
            int slots[kBT]; // index in [0 .. T * g.n_used)
        };
        ExpGroup gpu_grps[kBT * 8], cpu_grps[kBT * 8];
        int n_gpu = 0, n_cpu = 0;
        const int K = g.n_used;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                const int slot = t * K + k;
                const int e = impl_->h_ids[slot];
                const auto& loc = impl_->eloc[(size_t) il][(size_t) e];
                impl_->exp_score[(size_t) il][(size_t) e] += 1.0f;
                if (!loc.on_gpu && !pack_.experts[(size_t) il].has_per_expert()) {
                    const int cur_best = hot_miss_e[(size_t) il];
                    if (cur_best < 0 || impl_->exp_score[(size_t) il][(size_t) e] > impl_->exp_score[(size_t) il][(size_t) cur_best]) {
                        hot_miss_e[(size_t) il] = e;
                    }
                }
                ExpGroup* arr = loc.on_gpu ? gpu_grps : cpu_grps;
                int& cnt = loc.on_gpu ? n_gpu : n_cpu;
                if (loc.on_gpu) ++stats_.gpu_expert_hits;
                else ++stats_.ram_expert_hits;
                int found = -1;
                for (int j = 0; j < cnt; ++j) {
                    if (arr[j].expert == e) { found = j; break; }
                }
                if (found < 0) {
                    found = cnt++;
                    arr[found].expert = e;
                    arr[found].nt = 0;
                }
                arr[found].toks[arr[found].nt] = t;
                arr[found].slots[arr[found].nt] = slot;
                ++arr[found].nt;
            }
        }

        // Launch ALL GPU-homed experts on st via native_expert_grouped (1 fused launch per quant-type bucket!)
        if (n_gpu > 0) {
            bool done[kBT * 8] = {};
            int g_off = 0, s_off = 0, e_off = 0, b_idx = 0;
            unsigned long long h_grp_ptr[kBT * 8];
            int32_t h_grp_start[kBT * 8 + 8];
            int32_t h_n_groups[8];
            int32_t h_ent_dst[kBT * 8];
            int32_t h_ent_tok[kBT * 8];
            struct Bucket {
                int gu_t = 0, d_t = 0;
                int g0 = 0, s0 = 0, e0 = 0, ng = 0, ne = 0, b = 0;
            };
            Bucket buckets[8];
            int n_buckets = 0;

            for (int i = 0; i < n_gpu; ++i) {
                if (done[i]) continue;
                const auto& loc0 = impl_->eloc[(size_t) il][(size_t) gpu_grps[i].expert];
                const int gu_t = loc0.gu_type, d_t = loc0.d_type;
                if (!strata::kernels::native_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp) || n_buckets >= 8) {
                    // Fallback to per-expert iq_mmvq
                    done[i] = true;
                    const ExpGroup& eg = gpu_grps[i];
                    const void* xq_in = nullptr;
                    if (eg.nt == 1) {
                        xq_in = (const uint8_t*) cs->xq + (size_t) eg.toks[0] * q8_row_bytes;
                    } else {
                        for (int u = 0; u < eg.nt; ++u) {
                            (void) cudaMemcpyAsync((uint8_t*) cs->ex_xq_tmp + (size_t) u * q8_row_bytes,
                                                   (const uint8_t*) cs->xq + (size_t) eg.toks[u] * q8_row_bytes,
                                                   q8_row_bytes, cudaMemcpyDeviceToDevice, st);
                        }
                        xq_in = cs->ex_xq_tmp;
                    }
                    strata::kernels::iq_mmvq(loc0.gu_type, loc0.ptr, xq_in, cs->ex_g, g.n_embd, g.n_ff_exp, eg.nt, st);
                    strata::kernels::iq_mmvq(loc0.gu_type, loc0.ptr + loc0.up_off, xq_in, cs->ex_u, g.n_embd, g.n_ff_exp, eg.nt, st);
                    swiglu_clamped_q8_1(cs->ex_g, cs->ex_u, g.clamp_exp[(size_t) il], cs->ex_hq, eg.nt * g.n_ff_exp, st);
                    float* dst_buf = (eg.nt == 1) ? (cs->ex_rows + (size_t) eg.slots[0] * g.n_embd) : cs->ex_out_tmp;
                    strata::kernels::iq_mmvq(loc0.d_type, loc0.ptr + loc0.down_off, cs->ex_hq, dst_buf, g.n_ff_exp, g.n_embd, eg.nt, st);
                    if (eg.nt > 1) {
                        for (int u = 0; u < eg.nt; ++u) {
                            copy_rows(cs->ex_out_tmp + (size_t) u * g.n_embd,
                                      cs->ex_rows + (size_t) eg.slots[u] * g.n_embd, g.n_embd, st);
                        }
                    }
                    continue;
                }
                Bucket& bk = buckets[n_buckets++];
                bk.gu_t = gu_t;
                bk.d_t = d_t;
                bk.g0 = g_off;
                bk.s0 = s_off;
                bk.e0 = e_off;
                bk.b = b_idx++;
                int local_e = 0;
                for (int j = i; j < n_gpu; ++j) {
                    if (done[j]) continue;
                    const auto& loc = impl_->eloc[(size_t) il][(size_t) gpu_grps[j].expert];
                    if (loc.gu_type != gu_t || loc.d_type != d_t) continue;
                    done[j] = true;
                    const ExpGroup& eg = gpu_grps[j];
                    h_grp_ptr[g_off++] = reinterpret_cast<unsigned long long>(loc.ptr);
                    h_grp_start[s_off++] = local_e;
                    for (int u = 0; u < eg.nt; ++u) {
                        h_ent_dst[e_off] = eg.slots[u];
                        h_ent_tok[e_off] = eg.toks[u];
                        ++e_off;
                        ++local_e;
                    }
                    ++bk.ng;
                }
                h_grp_start[s_off++] = local_e;
                bk.ne = local_e;
                h_n_groups[bk.b] = bk.ng;
            }

            if (n_buckets > 0) {
                // Upload plan via put_words (tiny device kernel, zero H2D DMA overhead)
                put_words(reinterpret_cast<const int32_t*>(h_grp_ptr), reinterpret_cast<int32_t*>(cs->d_grp_ptr), g_off * 2, st);
                put_words(h_grp_start, cs->d_grp_start, s_off, st);
                put_words(h_n_groups, cs->d_n_groups, n_buckets, st);
                put_words(h_ent_dst, cs->d_ent_dst, e_off, st);
                put_words(h_ent_tok, cs->d_ent_tok, e_off, st);

                for (int bi = 0; bi < n_buckets; ++bi) {
                    const Bucket& bk = buckets[bi];
                    const auto lay = strata::kernels::native_expert_layout(bk.gu_t, bk.d_t, g.n_embd, g.n_ff_exp);
                    strata::kernels::native_expert_grouped(
                        lay,
                        cs->d_grp_ptr + bk.g0,
                        cs->d_grp_start + bk.s0,
                        cs->d_n_groups + bk.b,
                        cs->d_ent_dst + bk.e0,
                        cs->d_ent_tok + bk.e0,
                        bk.ng, bk.ne,
                        cs->xq, cs->ex_grp_scr, cs->ex_rows, st, bk.ng);
                }
            }
        }

        // Flush HIP command queue so GPU hot experts run truly concurrently with CpuPool!
        if (n_gpu > 0 && n_cpu > 0) {
            (void) cudaStreamQuery(st);
        }

        // SIMULTANEOUSLY compute all DDR5 RAM experts on CPU thread pool (fine-grained work-stealing!)
        int grp_off[kBT * 8] = {};
        int total_cpu_slots = 0;
        if (n_cpu > 0) {
            const auto t_cpu0 = std::chrono::steady_clock::now();
            const auto& fmt = impl_->cpu_fmt[(size_t) il];
            const size_t act_stride = fmt.act_bytes;
            if (T == 1) {
                strata::kernels::cpu::native_quant_act(fmt, impl_->h_x, impl_->h_act.data());
            } else {
                impl_->pool.run(T, [&](int t) {
                    strata::kernels::cpu::native_quant_act(fmt, impl_->h_x + (size_t) t * g.n_embd,
                                                           impl_->h_act.data() + (size_t) t * act_stride);
                });
            }
            // Sort cpu_grps by descending nt (Longest Processing Time first -> optimal thread load balance)
            std::sort(cpu_grps, cpu_grps + n_cpu, [](const ExpGroup& a, const ExpGroup& b) { return a.nt > b.nt; });
            // Compute base slot offsets per cpu group
            for (int ci = 0; ci < n_cpu; ++ci) {
                grp_off[ci] = total_cpu_slots;
                total_cpu_slots += cpu_grps[ci].nt;
            }
            if (n_cpu >= 6) {
                // Fused GU + quant_h + Down per expert: eliminates 2 barriers/layer & keeps h_ff L1/L2-hot!
                impl_->pool.run(n_cpu, [&](int ci) {
                    const ExpGroup& eg = cpu_grps[ci];
                    const auto& loc = impl_->eloc[(size_t) il][(size_t) eg.expert];
                    const void* acts[kBT];
                    float* ffs[kBT];
                    const void* hqs[kBT];
                    float* outs[kBT];
                    for (int u = 0; u < eg.nt; ++u) {
                        const int s_idx = grp_off[ci] + u;
                        acts[u] = impl_->h_act.data() + (size_t) eg.toks[u] * act_stride;
                        ffs[u] = impl_->h_ff_buf.data() + (size_t) s_idx * g.n_ff_exp;
                        hqs[u] = impl_->h_hq_buf.data() + (size_t) s_idx * fmt.h_bytes;
                        outs[u] = impl_->h_cpu_rows + (size_t) s_idx * g.n_embd;
                    }
                    strata::kernels::cpu::native_gu_rows(fmt, loc.ptr, acts, eg.nt, ffs, 0, g.n_ff_exp);
                    for (int u = 0; u < eg.nt; ++u) {
                        strata::kernels::cpu::native_quant_h(
                            fmt, ffs[u], impl_->h_hq_buf.data() + (size_t) (grp_off[ci] + u) * fmt.h_bytes);
                    }
                    strata::kernels::cpu::native_down_rows(fmt, loc.ptr, hqs, eg.nt, outs, 0, g.n_embd);
                });
            } else {
                // Balanced row chunking for n_cpu < 6: divide rows cleanly across all pool threads
                // so 1/2/4-expert layers finish in 1 balanced wave instead of 2 straggler waves.
                const int nth = std::max(1, impl_->pool.threads());
                const int chunks = (nth % n_cpu == 0) ? (nth / n_cpu) : std::max(2, (2 * nth + n_cpu - 1) / n_cpu);
                const int gu_chunk = ((g.n_ff_exp + chunks - 1) / chunks + 31) & ~31;
                const int gu_chunks = (g.n_ff_exp + gu_chunk - 1) / gu_chunk;
                impl_->pool.run(n_cpu * gu_chunks, [&](int tid) {
                    const int ci = tid / gu_chunks;
                    const int ch = tid % gu_chunks;
                    const int r0 = ch * gu_chunk;
                    const int r1 = std::min(g.n_ff_exp, r0 + gu_chunk);
                    if (r0 >= r1) return;
                    const ExpGroup& eg = cpu_grps[ci];
                    const auto& loc = impl_->eloc[(size_t) il][(size_t) eg.expert];
                    const void* acts[kBT];
                    float* ffs[kBT];
                    for (int u = 0; u < eg.nt; ++u) {
                        acts[u] = impl_->h_act.data() + (size_t) eg.toks[u] * act_stride;
                        ffs[u] = impl_->h_ff_buf.data() + (size_t) (grp_off[ci] + u) * g.n_ff_exp;
                    }
                    strata::kernels::cpu::native_gu_rows(fmt, loc.ptr, acts, eg.nt, ffs, r0, r1);
                });
                if (total_cpu_slots == 1) {
                    strata::kernels::cpu::native_quant_h(fmt, impl_->h_ff_buf.data(), impl_->h_hq_buf.data());
                } else {
                    impl_->pool.run(total_cpu_slots, [&](int s_i) {
                        strata::kernels::cpu::native_quant_h(fmt, impl_->h_ff_buf.data() + (size_t) s_i * g.n_ff_exp,
                                                             impl_->h_hq_buf.data() + (size_t) s_i * fmt.h_bytes);
                    });
                }
                const int d_chunk = ((g.n_embd + chunks - 1) / chunks + 31) & ~31;
                const int d_chunks = (g.n_embd + d_chunk - 1) / d_chunk;
                impl_->pool.run(n_cpu * d_chunks, [&](int tid) {
                    const int ci = tid / d_chunks;
                    const int ch = tid % d_chunks;
                    const int r0 = ch * d_chunk;
                    const int r1 = std::min(g.n_embd, r0 + d_chunk);
                    if (r0 >= r1) return;
                    const ExpGroup& eg = cpu_grps[ci];
                    const auto& loc = impl_->eloc[(size_t) il][(size_t) eg.expert];
                    const void* hqs[kBT];
                    float* outs[kBT];
                    for (int u = 0; u < eg.nt; ++u) {
                        hqs[u] = impl_->h_hq_buf.data() + (size_t) (grp_off[ci] + u) * fmt.h_bytes;
                        outs[u] = impl_->h_cpu_rows + (size_t) (grp_off[ci] + u) * g.n_embd;
                    }
                    strata::kernels::cpu::native_down_rows(fmt, loc.ptr, hqs, eg.nt, outs, r0, r1);
                });
            }
            if (T == 1) {
                for (int ci = 0; ci < n_cpu; ++ci) {
                    const ExpGroup& eg = cpu_grps[ci];
                    for (int u = 0; u < eg.nt; ++u) {
                        (void) cudaMemcpyAsync(cs->ex_rows + (size_t) eg.slots[u] * g.n_embd,
                                               impl_->h_cpu_rows + (size_t) (grp_off[ci] + u) * g.n_embd,
                                               (size_t) g.n_embd * 4, cudaMemcpyHostToDevice, st);
                    }
                }
            } else {
                // Coalesced single PCIe H2D DMA for all CPU expert rows (weighted_sum_window reads directly via wrp!)
                (void) cudaMemcpyAsync(cs->ex_cpu_rows, impl_->h_cpu_rows,
                                       (size_t) total_cpu_slots * g.n_embd * 4, cudaMemcpyHostToDevice, st);
            }
            stats_.cpu_exp_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cpu0).count();
        }

        // Weighted sum of all T * K routed expert outputs + shared expert -> hc_post
        if (T == 1) {
            weighted_sum_rows(cs->ex_rows, cs->rw, K, g.n_embd, cs->moe_out, st);
            add(cs->moe_out, cs->sh_out, cs->ffn_sum, g.n_embd, st);
        } else {
            WindowRowPtrs wrp{};
            for (int s_i = 0; s_i < T * K; ++s_i) wrp.p[s_i] = cs->ex_rows + (size_t) s_i * g.n_embd;
            for (int ci = 0; ci < n_cpu; ++ci) {
                const ExpGroup& eg = cpu_grps[ci];
                for (int u = 0; u < eg.nt; ++u) {
                    wrp.p[eg.slots[u]] = cs->ex_cpu_rows + (size_t) (grp_off[ci] + u) * g.n_embd;
                }
            }
            weighted_sum_window(wrp, cs->rw, T, K, g.n_embd, cs->ffn_sum, st, cs->sh_out);
        }
        hc_post(cs->ffn_sum, cs->x2, cs->coef_f[il & 1], kHcCoef, T, g.n_embd, cs->x, st);
    }

    if (T > 1) {
        impl_->win_pos0 = pos0;
        impl_->win_n = T;
    }

    // 3. Head (only if logits or next_toks requested)
    if (!want_logits && !next_toks && !logits_out) {
        (void) cudaStreamSynchronize(cs->stream);
        return true;
    }

    cudaStream_t st = cs->stream;
    hc_pre(cs->x, cs->coef_f[(g.n_layers - 1) & 1], kHcCoef, T, g.n_embd, cs->cur, st);
    rms_norm(cs->cur, (const float*) impl_->tensor("output_norm.weight")->ptr, T, g.n_embd, g.rms_eps, cs->normed, st);
    const DevTensor* head = impl_->tensor("output.weight");
    dense_mv(*head, cs->normed, cs->xq, cs->logits, g.n_embd, g.n_vocab, T, st);

    if (next_toks) {
        argmax_rows(cs->logits, T, g.n_vocab, cs->argmax_d, cs->argmax_ws, st);
        (void) cudaMemcpyAsync(next_toks, cs->argmax_d, (size_t) T * 4, cudaMemcpyDeviceToHost, st);
    }
    if (logits_out) {
        (void) cudaMemcpyAsync(logits_out, cs->logits, (size_t) T * g.n_vocab * 4, cudaMemcpyDeviceToHost, st);
    }
    (void) cudaStreamSynchronize(st);

    // 4. Session-adaptive VRAM hot-expert promotion (up to 4 swaps/step, ~0.5 ms total, zero extra RAM)
    ++impl_->step_counter;
    if ((impl_->step_counter & 31u) == 0) {
        for (int il = 0; il < g.n_layers; ++il)
            for (int e = 0; e < g.n_expert; ++e) impl_->exp_score[(size_t) il][(size_t) e] *= 0.95f;
    }
    if (impl_->h_swap_buf) {
        struct SwapCand {
            int il = 0, ec = 0, ev = 0;
            float margin = 0.f;
        };
        SwapCand cands[40];
        int n_cand = 0;
        for (int il = 0; il < g.n_layers; ++il) {
            const int ec = hot_miss_e[(size_t) il];
            if (ec < 0) continue;
            const int nv = impl_->vram_cap_layer[(size_t) il];
            if (nv <= 0 || nv >= g.n_expert) continue;
            const float c_score = impl_->exp_score[(size_t) il][(size_t) ec];
            int ev = -1;
            float min_v = 1e30f;
            for (int e = 0; e < g.n_expert; ++e) {
                if (!impl_->eloc[(size_t) il][(size_t) e].on_gpu) continue;
                const float sc = impl_->exp_score[(size_t) il][(size_t) e];
                if (sc < min_v) { min_v = sc; ev = e; }
            }
            if (ev >= 0 && c_score >= min_v + 1.0f) {
                cands[n_cand++] = {il, ec, ev, c_score - min_v};
            }
        }
        if (n_cand > 0) {
            std::sort(cands, cands + n_cand, [](const SwapCand& a, const SwapCand& b) { return a.margin > b.margin; });
            const int do_swaps = std::min(8, n_cand);
            for (int si = 0; si < do_swaps; ++si) {
                const auto& sc = cands[si];
                auto& loc_c = impl_->eloc[(size_t) sc.il][(size_t) sc.ec];
                auto& loc_v = impl_->eloc[(size_t) sc.il][(size_t) sc.ev];
                const size_t sz = (size_t) pack_.experts[(size_t) sc.il].blob_bytes;
                const int card_i = impl_->card_of(sc.il);
                (void) cudaSetDevice(impl_->card[card_i].dev);
                cudaStream_t sw_st = impl_->card[card_i].stream;
                (void) cudaMemcpyAsync(impl_->h_swap_buf, loc_v.ptr, sz, cudaMemcpyDeviceToHost, sw_st);
                (void) cudaStreamSynchronize(sw_st);
                (void) cudaMemcpyAsync(loc_v.ptr, loc_c.ptr, sz, cudaMemcpyHostToDevice, sw_st);
                std::memcpy(loc_c.ptr, impl_->h_swap_buf, sz);
                (void) cudaStreamSynchronize(sw_st);
                std::swap(loc_v.ptr, loc_c.ptr);
                loc_v.on_gpu = false;
                loc_c.on_gpu = true;
                ++impl_->dynamic_swaps;
                stats_.dynamic_swaps = impl_->dynamic_swaps;
            }
        }
    }
    if ((impl_->step_counter & 255u) == 0 && impl_->dynamic_swaps > 0 && !cfg_.user_profile_path.empty()) {
        (void) save_user_profile(cfg_.user_profile_path);
    }
    return true;
}

bool Ds41Engine::prefill_chunk(const int32_t* tokens, int T, int64_t pos0, bool want_last_logits, int32_t* last_tok,
                               float* last_logits, std::string& err) {
    if (T <= kBT) {
        int32_t out_toks[kBT] = {};
        std::vector<float> tmp_logits;
        if (want_last_logits && last_logits && T > 1) tmp_logits.resize((size_t) T * pack_.geo.n_vocab);
        if (!step_batch(tokens, T, pos0, want_last_logits,
                        (want_last_logits && last_tok) ? out_toks : nullptr,
                        (want_last_logits && last_logits) ? (T > 1 ? tmp_logits.data() : last_logits) : nullptr, err)) {
            return false;
        }
        if (T > 1) commit_window(pos0 + T);
        if (want_last_logits && last_tok) *last_tok = out_toks[T - 1];
        if (want_last_logits && last_logits && T > 1) {
            std::memcpy(last_logits, tmp_logits.data() + (size_t) (T - 1) * pack_.geo.n_vocab,
                        (size_t) pack_.geo.n_vocab * sizeof(float));
        }
        return true;
    }

    const Geometry& g = pack_.geo;
    if (T > kPF || pos0 < 0 || pos0 + T > cfg_.max_context) {
        err = "ds41: prefill_chunk T/pos out of range";
        return false;
    }
    if (impl_->win_n > 0) commit_window(pos0);
    if ((int64_t) impl_->tok_hist.size() < pos0 + T) impl_->tok_hist.resize((size_t) (pos0 + T), 0);
    for (int t = 0; t < T; ++t) impl_->tok_hist[(size_t) (pos0 + t)] = tokens[t];

    // 1. Dequantize T token embeddings -> Card 0 pf_normed -> broadcast_streams into pf_x
    for (int t = 0; t < T; ++t) {
        if (!embedding_row(tokens[t], impl_->h_x + (size_t) t * g.n_embd, err)) return false;
    }
    CardState* cs = &impl_->card[0];
    (void) cudaSetDevice(cs->dev);
    (void) cudaMemcpyAsync(cs->pf_normed, impl_->h_x, (size_t) T * g.n_embd * 4, cudaMemcpyHostToDevice, cs->stream);
    broadcast_streams(cs->pf_normed, cs->pf_x, T, g.n_embd, cs->stream);

    HcArgs hca;
    hca.n_embd = g.n_embd;
    hca.rms_eps = 1e-20f;
    hca.hc_eps = g.hc_eps;
    hca.sinkhorn_iters = g.sinkhorn_iters;

    RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = g.n_embd;
    ra.k = g.n_used;
    ra.weight_scale = g.weight_scale;
    ra.gate = RouterGate::SqrtSoftplus;

    const auto dense_mv = [&](const DevTensor& w, const float* x_in, void* q8_buf, float* y_out, int n_in, int n_out, int nt, cudaStream_t st) {
        strata::kernels::native_quantize_q8_1(x_in, q8_buf, n_in, nt, st);
        strata::kernels::native_mmvq(w.type, w.ptr, q8_buf, y_out, n_in, n_out, nt, st);
    };

    const size_t q8_row_bytes = strata::kernels::native_q8_1_bytes(g.n_embd, 1);
    const int K = g.n_used;

    // 2. Layer loop (0 .. n_layers - 1)
    for (int il = 0; il < g.n_layers; ++il) {
        const int c = impl_->card_of(il);
        if (il > 0 && c != impl_->card_of(il - 1)) {
            CardState& prev = impl_->card[c - 1];
            CardState& next = impl_->card[c];
            (void) cudaSetDevice(prev.dev);
            (void) cudaMemcpyAsync(impl_->h_xfer_x, prev.pf_x, (size_t) T * 4 * g.n_embd * 4, cudaMemcpyDeviceToHost, prev.stream);
            (void) cudaMemcpyAsync(impl_->h_xfer_coef, prev.pf_coef_f[(il - 1) & 1], (size_t) T * kHcCoef * 4, cudaMemcpyDeviceToHost, prev.stream);
            (void) cudaStreamSynchronize(prev.stream);

            (void) cudaSetDevice(next.dev);
            (void) cudaMemcpyAsync(next.pf_x, impl_->h_xfer_x, (size_t) T * 4 * g.n_embd * 4, cudaMemcpyHostToDevice, next.stream);
            (void) cudaMemcpyAsync(next.pf_coef_f[(il - 1) & 1], impl_->h_xfer_coef, (size_t) T * kHcCoef * 4, cudaMemcpyHostToDevice, next.stream);
        }
        cs = &impl_->card[c];
        (void) cudaSetDevice(cs->dev);
        cudaStream_t st = cs->stream;

        // 2a. Engram lookup from DDR5 RAM (in tiles of kBT = 8)
        if (pack_.engram.present) {
            const auto& el = pack_.engram.layers;
            for (size_t ek = 0; ek < el.size(); ++ek) {
                if (el[ek] != il) continue;
                const int n_prev = pack_.engram.hash.n_gram - 1;
                const int ncols = pack_.engram.hash.n_cols();
                const DevTensor* kvw = impl_->tensor(il, "engram_kv.weight");
                const DevTensor* gw = impl_->tensor(il, "engram_gate.weight");
                EngramArgs ea{g.n_embd, g.rms_eps};
                for (int t0 = 0; t0 < T; t0 += kBT) {
                    const int nt = std::min(kBT, T - t0);
                    int32_t prev_toks[8] = {};
                    const int64_t p_t0 = pos0 + t0;
                    for (int s = 0; s < n_prev; ++s) {
                        const int64_t p = p_t0 - (n_prev - s);
                        prev_toks[s] = p >= 0 ? impl_->tok_hist[(size_t) p] : 0;
                    }
                    engram_hash(pack_.engram.hash, (int) ek, tokens + t0, nt, p_t0, p_t0 == 0 ? nullptr : prev_toks, impl_->engram_ids.data());
                    for (int r = 0; r < nt * ncols; ++r) {
                        const uint8_t* raw_row = impl_->engram_ram.ptr + (uint64_t) impl_->engram_ids[(size_t) r] * pack_.engram.row_bytes;
                        engram_row_f32(pack_.engram.type, 256, raw_row, impl_->engram_row_buf + (size_t) r * 256);
                    }
                    (void) cudaMemcpyAsync(cs->erow_d, impl_->engram_row_buf, (size_t) nt * ncols * 256 * 4, cudaMemcpyHostToDevice, st);
                    dense_mv(*kvw, cs->erow_d, cs->erow_q8, cs->ekv, ncols * 256, 5 * g.n_embd, nt, st);
                    engram_apply(cs->ekv, (const float*) gw->ptr, nullptr, nt, ea, cs->pf_x + (size_t) t0 * 4 * g.n_embd, st);
                    if (il == 0) {
                        for (int t = 0; t < nt; ++t) {
                            copy_rows(cs->pf_x + (size_t) (t0 + t) * 4 * g.n_embd,
                                      cs->pf_normed + (size_t) (t0 + t) * g.n_embd, g.n_embd, st);
                        }
                    }
                }
            }
        }

        // Capture DSpark target layer features (in tiles of kBT = 8)
        const int fslot = impl_->feature_slot(il);
        if (fslot >= 0) {
            const size_t ff = impl_->feat_layers.size() * (size_t) g.n_embd;
            for (int t0 = 0; t0 < T; t0 += kBT) {
                const int nt = std::min(kBT, T - t0);
                dspark_hc_mean(cs->pf_x + (size_t) t0 * 4 * g.n_embd, nt, g.n_embd, cs->feat_tmp, g.n_embd, st);
                for (int t = 0; t < nt; ++t) {
                    (void) cudaMemcpyAsync(impl_->h_feat_cap.data() + (size_t) (t0 + t) * ff + (size_t) fslot * g.n_embd,
                                           cs->feat_tmp + (size_t) t * g.n_embd,
                                           (size_t) g.n_embd * 4, cudaMemcpyDeviceToHost, st);
                }
            }
        }

        // 2b + 2c + 2d. Attention, mHC, Router & Shared Expert in sequential 8-token tiles
        const int ratio = g.compress_ratio[(size_t) il];
        const int kind = ratio ? 1 : 0;
        const int ks = ratio ? kv_source(il) : -1;
        const DevTensor* wkv = impl_->tensor(il, "attn_kv.weight");
        const DevTensor* qa = impl_->tensor(il, "attn_q_a.weight");
        const DevTensor* qb = impl_->tensor(il, "attn_q_b.weight");
        const DevTensor* oa = impl_->tensor(il, "attn_output_a.weight");
        const DevTensor* ob = impl_->tensor(il, "attn_output_b.weight");
        const DevTensor* gate = impl_->tensor(il, "ffn_gate_inp.weight");
        const DevTensor* bias = impl_->tensor(il, "exp_probs_b.bias");
        const DevTensor* sg = impl_->tensor(il, "ffn_gate_shexp.weight");
        const DevTensor* su = impl_->tensor(il, "ffn_up_shexp.weight");
        const DevTensor* sd = impl_->tensor(il, "ffn_down_shexp.weight");
        QPathWeights qw{qa->ptr, qa->type, (const float*) impl_->tensor(il, "attn_q_a_norm.weight")->ptr,
                        qb->ptr, qb->type, g.rms_eps};

        for (int t0 = 0; t0 < T; t0 += kBT) {
            const int nt = std::min(kBT, T - t0);
            float* x_tile = cs->pf_x + (size_t) t0 * 4 * g.n_embd;
            float* x2_tile = cs->pf_x2 + (size_t) t0 * 4 * g.n_embd;
            float* norm_tile = cs->pf_normed + (size_t) t0 * g.n_embd;
            float* coef_f_tile = cs->pf_coef_f[il & 1] + (size_t) t0 * kHcCoef;

            if (il > 0) {
                hc_pre_rms_norm(x_tile, cs->pf_coef_f[(il - 1) & 1] + (size_t) t0 * kHcCoef, kHcCoef,
                                (const float*) impl_->tensor(il, "attn_norm.weight")->ptr,
                                nt, g.n_embd, g.rms_eps, nullptr, cs->normed, st);
            } else {
                rms_norm(norm_tile, (const float*) impl_->tensor(il, "attn_norm.weight")->ptr,
                         nt, g.n_embd, g.rms_eps, cs->normed, st);
            }
            hc_mixes(x_tile, (const float*) impl_->tensor(il, "hc_attn_fn.weight")->ptr,
                     (const float*) impl_->tensor(il, "hc_attn_scale.weight")->ptr,
                     (const float*) impl_->tensor(il, "hc_attn_base.weight")->ptr,
                     nt, hca, cs->hc_ws, cs->coef_a, st);

            int32_t hpos[4 * kMaxT] = {};
            for (int t = 0; t < nt; ++t) {
                const int32_t p32 = (int32_t) (pos0 + t0 + t);
                const int32_t wstart = std::max<int32_t>(0, p32 - (kWindow - 1));
                hpos[t] = p32;
                hpos[kMaxT + t] = wstart;
                hpos[2 * kMaxT + t] = p32 - wstart + 1;
                hpos[3 * kMaxT + t] = ratio ? (p32 + 1) / ratio : 0;
            }
            put_words(hpos, cs->dpos, 4 * kMaxT, st);

            strata::kernels::native_quantize_q8_1(cs->normed, cs->xq, g.n_embd, nt, st);
            strata::kernels::native_mmvq(wkv->type, wkv->ptr, cs->xq, cs->kvraw, g.n_embd, kLatent, nt, st);
            kv_window(cs->kvraw, (const float*) impl_->tensor(il, "attn_kv_a_norm.weight")->ptr,
                      cs->dpos, nt, g.rms_eps, cs->freq[kind], nullptr, impl_->ring[il], cfg_.kv_format, st);

            if (ratio && ks == il) {
                CompressArgs ca;
                ca.ratio = ratio;
                ca.format = cfg_.kv_format;
                ca.rms_eps = g.rms_eps;
                ca.n_embd = g.n_embd;
                ca.w_kv = (const uint16_t*) impl_->tensor(il, "attn_compressor_kv.weight")->ptr;
                ca.w_gate = ratio == 2 ? (const uint16_t*) impl_->tensor(il, "attn_compressor_gate.weight")->ptr : nullptr;
                ca.norm_w = (const float*) impl_->tensor(il, "attn_compressor_norm.weight")->ptr;
                const DevTensor* ik = impl_->tensor(il, "indexer.attn_k.weight");
                const DevTensor* ikn = impl_->tensor(il, "indexer.k_norm.weight");
                ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
                ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
                ca.rope_freq = cs->freq[1];
                ca.state_kv = impl_->st_kv[il];
                ca.state_score = impl_->st_sc[il];
                ca.comp_kv = impl_->comp_kv[il];
                ca.comp_ik = impl_->comp_ik[il];
                compress(ca, cs->normed, cs->dpos, nt, cs->cws, st);
            }

            q_latent(cs->xq, qw, nt, cs->qr, cs->xq2, st);

            if (ratio && index_source(il) == il) {
                IndexerArgs ia;
                ia.mode = index_mode(il);
                ia.ratio = ratio;
                ia.format = cfg_.kv_format;
                ia.n_embd = g.n_embd;
                ia.n_comp = cfg_.max_context / ratio + 1;
                ia.w_q = (const uint16_t*) impl_->tensor(il, "indexer.attn_q_b.weight")->ptr;
                ia.w_proj = (const uint16_t*) impl_->tensor(il, "indexer.proj.weight")->ptr;
                ia.rope_freq = cs->freq[1];
                ia.comp_ik = impl_->comp_ik[ks];
                ia.cand_ids = cs->cand_ids;
                ia.cand_n = cs->cand_n;
                ia.out_ids = cs->idx_ids;
                ia.out_n = cs->idx_n;
                indexer_select(ia, cs->qr, cs->normed, cs->dpos, nt, cs->iws, st);
            }

            q_heads(qw, nt, cs->dpos, cs->rope[kind], cs->xq2, cs->q, st);

            MqaArgs ma;
            ma.n_tokens = nt;
            ma.q = cs->q;
            ma.win = impl_->ring[il];
            ma.win_type = cfg_.kv_format == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
            ma.win_cap = kWindowSlots;
            ma.win_start = cs->dpos + kMaxT;
            ma.win_n = cs->dpos + 2 * kMaxT;
            if (ratio) {
                ma.comp = impl_->comp_kv[ks];
                ma.comp_type = cfg_.kv_format == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
                ma.sel = cs->idx_ids;
                ma.n_sel = kTopK;
                ma.comp_limit = cs->dpos + 3 * kMaxT;
            }
            ma.sinks = (const float*) impl_->tensor(il, "attn_sinks.weight")->ptr;
            ma.pos = cs->dpos;
            ma.rope = cs->rope[kind];
            ma.xq_out = cs->xq;
            sparse_mqa(ma, cs->mws, st);

            attn_out_q8(cs->xq, AttnOutWeights{oa->ptr, oa->type, ob->ptr, ob->type}, nt, cs->xq, cs->oa, cs->attn_out, st);
            hc_post(cs->attn_out, x_tile, cs->coef_a, kHcCoef, nt, g.n_embd, x2_tile, st);

            // FFN mHC mixes + FFN norm + router
            hc_mixes(x2_tile, (const float*) impl_->tensor(il, "hc_ffn_fn.weight")->ptr,
                     (const float*) impl_->tensor(il, "hc_ffn_scale.weight")->ptr,
                     (const float*) impl_->tensor(il, "hc_ffn_base.weight")->ptr,
                     nt, hca, cs->hc_ws, coef_f_tile, st);
            hc_pre_rms_norm(x2_tile, cs->coef_a, kHcCoef, (const float*) impl_->tensor(il, "ffn_norm.weight")->ptr,
                            nt, g.n_embd, g.rms_eps, nullptr, norm_tile, st);

            if (gate->type == 30) {
                router_bf16(norm_tile, (const uint16_t*) gate->ptr, bias ? (const float*) bias->ptr : nullptr,
                            nt, ra, cs->rlogits, cs->pf_rids + (size_t) t0 * K, cs->pf_rw + (size_t) t0 * K, st);
            } else {
                router(norm_tile, (const float*) gate->ptr, bias ? (const float*) bias->ptr : nullptr,
                       nt, ra, cs->rlogits, cs->pf_rids + (size_t) t0 * K, cs->pf_rw + (size_t) t0 * K, st);
            }

            // Shared expert for this tile
            void* xq_tile = (uint8_t*) cs->pf_xq + (size_t) t0 * q8_row_bytes;
            strata::kernels::native_quantize_q8_1(norm_tile, xq_tile, g.n_embd, nt, st);
            strata::kernels::native_mmvq(sg->type, sg->ptr, xq_tile, cs->sh_g, g.n_embd, g.n_ff_exp, nt, st);
            strata::kernels::native_mmvq(su->type, su->ptr, xq_tile, cs->sh_u, g.n_embd, g.n_ff_exp, nt, st);
            swiglu_clamped_q8_1(cs->sh_g, cs->sh_u, g.clamp_shexp[(size_t) il], cs->sh_q, nt * g.n_ff_exp, st);
            strata::kernels::native_mmvq(sd->type, sd->ptr, cs->sh_q, cs->pf_sh_out + (size_t) t0 * g.n_embd,
                                         g.n_ff_exp, g.n_embd, nt, st);
        }

        // Single D2H of all T * K router IDs and T normed activations
        (void) cudaMemcpyAsync(impl_->h_ids, cs->pf_rids, (size_t) T * K * 4, cudaMemcpyDeviceToHost, st);
        (void) cudaMemcpyAsync(impl_->h_x, cs->pf_normed, (size_t) T * g.n_embd * 4, cudaMemcpyDeviceToHost, st);
        (void) cudaEventRecord(cs->ev_route, st);
        (void) cudaEventSynchronize(cs->ev_route);

        // Group ALL T * K routed requests across the entire 64-token chunk by unique expert ID!
        struct PfExpGroup {
            int expert = 0;
            int nt = 0;
            int toks[kPF];
            int slots[kPF];
        };
        std::vector<PfExpGroup> gpu_grps, cpu_grps;
        std::vector<int> exp_to_idx((size_t) g.n_expert, -1);
        gpu_grps.reserve(256);
        cpu_grps.reserve(256);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                const int slot = t * K + k;
                const int e = impl_->h_ids[slot];
                const auto& loc = impl_->eloc[(size_t) il][(size_t) e];
                impl_->exp_score[(size_t) il][(size_t) e] += 1.0f;
                if (loc.on_gpu) ++stats_.gpu_expert_hits;
                else ++stats_.ram_expert_hits;
                auto& vec = loc.on_gpu ? gpu_grps : cpu_grps;
                int idx = exp_to_idx[(size_t) e];
                if (idx < 0) {
                    idx = (int) vec.size();
                    exp_to_idx[(size_t) e] = idx;
                    vec.push_back(PfExpGroup{e, 0, {}, {}});
                }
                PfExpGroup& eg = vec[(size_t) idx];
                eg.toks[eg.nt] = t;
                eg.slots[eg.nt] = slot;
                ++eg.nt;
            }
        }

        const int n_gpu = (int) gpu_grps.size();
        const int n_cpu = (int) cpu_grps.size();

        // Launch ALL GPU-homed experts in ONE fused native_expert_grouped call!
        if (n_gpu > 0) {
            std::vector<bool> done((size_t) n_gpu, false);
            std::vector<unsigned long long> h_grp_ptr((size_t) n_gpu);
            std::vector<int32_t> h_grp_start((size_t) n_gpu + 8);
            int32_t h_n_groups[8] = {};
            std::vector<int32_t> h_ent_dst((size_t) T * K);
            std::vector<int32_t> h_ent_tok((size_t) T * K);
            int g_off = 0, s_off = 0, e_off = 0, b_idx = 0;
            struct Bucket { int gu_t, d_t, g0, s0, e0, ng, ne, b; };
            Bucket buckets[8];
            int n_buckets = 0;

            for (int i = 0; i < n_gpu; ++i) {
                if (done[(size_t) i]) continue;
                const auto& loc0 = impl_->eloc[(size_t) il][(size_t) gpu_grps[(size_t) i].expert];
                const int gu_t = loc0.gu_type, d_t = loc0.d_type;
                if (!strata::kernels::native_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp) || n_buckets >= 8) {
                    done[(size_t) i] = true;
                    const PfExpGroup& eg = gpu_grps[(size_t) i];
                    for (int u = 0; u < eg.nt; ++u) {
                        const void* xq_in = (const uint8_t*) cs->pf_xq + (size_t) eg.toks[u] * q8_row_bytes;
                        strata::kernels::iq_mmvq(loc0.gu_type, loc0.ptr, xq_in, cs->ex_g, g.n_embd, g.n_ff_exp, 1, st);
                        strata::kernels::iq_mmvq(loc0.gu_type, loc0.ptr + loc0.up_off, xq_in, cs->ex_u, g.n_embd, g.n_ff_exp, 1, st);
                        swiglu_clamped_q8_1(cs->ex_g, cs->ex_u, g.clamp_exp[(size_t) il], cs->ex_hq, g.n_ff_exp, st);
                        strata::kernels::iq_mmvq(loc0.d_type, loc0.ptr + loc0.down_off, cs->ex_hq,
                                                 cs->pf_ex_rows + (size_t) eg.slots[u] * g.n_embd, g.n_ff_exp, g.n_embd, 1, st);
                    }
                    continue;
                }
                Bucket& bk = buckets[n_buckets++];
                bk = {gu_t, d_t, g_off, s_off, e_off, 0, 0, b_idx++};
                int local_e = 0;
                for (int j = i; j < n_gpu; ++j) {
                    if (done[(size_t) j]) continue;
                    const auto& loc = impl_->eloc[(size_t) il][(size_t) gpu_grps[(size_t) j].expert];
                    if (loc.gu_type != gu_t || loc.d_type != d_t) continue;
                    done[(size_t) j] = true;
                    const PfExpGroup& eg = gpu_grps[(size_t) j];
                    h_grp_ptr[(size_t) g_off++] = reinterpret_cast<unsigned long long>(loc.ptr);
                    h_grp_start[(size_t) s_off++] = local_e;
                    for (int u = 0; u < eg.nt; ++u) {
                        h_ent_dst[(size_t) e_off] = eg.slots[u];
                        h_ent_tok[(size_t) e_off] = eg.toks[u];
                        ++e_off;
                        ++local_e;
                    }
                    ++bk.ng;
                }
                h_grp_start[(size_t) s_off++] = local_e;
                bk.ne = local_e;
                h_n_groups[bk.b] = bk.ng;
            }
            if (n_buckets > 0) {
                (void) cudaMemcpyAsync(cs->d_grp_ptr, h_grp_ptr.data(), (size_t) g_off * sizeof(unsigned long long), cudaMemcpyHostToDevice, st);
                (void) cudaMemcpyAsync(cs->d_grp_start, h_grp_start.data(), (size_t) s_off * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                (void) cudaMemcpyAsync(cs->d_n_groups, h_n_groups, (size_t) n_buckets * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                (void) cudaMemcpyAsync(cs->d_ent_dst, h_ent_dst.data(), (size_t) e_off * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                (void) cudaMemcpyAsync(cs->d_ent_tok, h_ent_tok.data(), (size_t) e_off * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                for (int bi = 0; bi < n_buckets; ++bi) {
                    const Bucket& bk = buckets[bi];
                    const auto lay = strata::kernels::native_expert_layout(bk.gu_t, bk.d_t, g.n_embd, g.n_ff_exp);
                    strata::kernels::native_expert_grouped(
                        lay, cs->d_grp_ptr + bk.g0, cs->d_grp_start + bk.s0, cs->d_n_groups + bk.b,
                        cs->d_ent_dst + bk.e0, cs->d_ent_tok + bk.e0,
                        bk.ng, bk.ne, cs->pf_xq, cs->pf_ex_grp_scr, cs->pf_ex_rows, st, bk.ng);
                }
            }
        }

        // Flush HIP command queue so GPU hot experts run concurrently with CpuPool!
        if (n_gpu > 0 && n_cpu > 0) {
            (void) cudaStreamQuery(st);
        }

        // SIMULTANEOUSLY compute all DDR5 RAM experts across the 64-token chunk (each expert read ONCE!)
        if (n_cpu > 0) {
            const auto t_cpu0 = std::chrono::steady_clock::now();
            const auto& fmt = impl_->cpu_fmt[(size_t) il];
            const size_t act_stride = fmt.act_bytes;
            impl_->pool.run(T, [&](int t) {
                strata::kernels::cpu::native_quant_act(fmt, impl_->h_x + (size_t) t * g.n_embd,
                                                       impl_->h_act.data() + (size_t) t * act_stride);
            });
            std::sort(cpu_grps.begin(), cpu_grps.end(), [](const PfExpGroup& a, const PfExpGroup& b) { return a.nt > b.nt; });
            std::vector<int> grp_off((size_t) n_cpu);
            int total_cpu_slots = 0;
            for (int ci = 0; ci < n_cpu; ++ci) {
                grp_off[(size_t) ci] = total_cpu_slots;
                total_cpu_slots += cpu_grps[(size_t) ci].nt;
            }
            // Fused GU + quant_h + Down per expert (0 intermediate barriers, L1-hot hidden vector!)
            impl_->pool.run(n_cpu, [&](int ci) {
                const PfExpGroup& eg = cpu_grps[(size_t) ci];
                const auto& loc = impl_->eloc[(size_t) il][(size_t) eg.expert];
                const void* acts[kPF];
                float* ffs[kPF];
                const void* hqs[kPF];
                float* outs[kPF];
                for (int u = 0; u < eg.nt; ++u) {
                    const int s_idx = grp_off[(size_t) ci] + u;
                    acts[u] = impl_->h_act.data() + (size_t) eg.toks[u] * act_stride;
                    ffs[u] = impl_->h_ff_buf.data() + (size_t) s_idx * g.n_ff_exp;
                    hqs[u] = impl_->h_hq_buf.data() + (size_t) s_idx * fmt.h_bytes;
                    outs[u] = impl_->h_cpu_rows + (size_t) s_idx * g.n_embd;
                }
                strata::kernels::cpu::native_gu_rows(fmt, loc.ptr, acts, eg.nt, ffs, 0, g.n_ff_exp);
                for (int u = 0; u < eg.nt; ++u) {
                    strata::kernels::cpu::native_quant_h(
                        fmt, ffs[u], impl_->h_hq_buf.data() + (size_t) (grp_off[(size_t) ci] + u) * fmt.h_bytes);
                }
                strata::kernels::cpu::native_down_rows(fmt, loc.ptr, hqs, eg.nt, outs, 0, g.n_embd);
            });
            for (int ci = 0; ci < n_cpu; ++ci) {
                const PfExpGroup& eg = cpu_grps[(size_t) ci];
                for (int u = 0; u < eg.nt; ++u) {
                    (void) cudaMemcpyAsync(cs->pf_ex_rows + (size_t) eg.slots[u] * g.n_embd,
                                           impl_->h_cpu_rows + (size_t) (grp_off[(size_t) ci] + u) * g.n_embd,
                                           (size_t) g.n_embd * 4, cudaMemcpyHostToDevice, st);
                }
            }
            stats_.cpu_exp_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_cpu0).count();
        }

        // Weighted sum + hc_post in tiles of kBT = 8 -> pf_x
        for (int t0 = 0; t0 < T; t0 += kBT) {
            const int nt = std::min(kBT, T - t0);
            WindowRowPtrs wrp{};
            for (int s_i = 0; s_i < nt * K; ++s_i) {
                wrp.p[s_i] = cs->pf_ex_rows + (size_t) (t0 * K + s_i) * g.n_embd;
            }
            weighted_sum_window(wrp, cs->pf_rw + (size_t) t0 * K, nt, K, g.n_embd, cs->ffn_sum, st,
                                cs->pf_sh_out + (size_t) t0 * g.n_embd);
            hc_post(cs->ffn_sum, cs->pf_x2 + (size_t) t0 * 4 * g.n_embd,
                    cs->pf_coef_f[il & 1] + (size_t) t0 * kHcCoef, kHcCoef, nt, g.n_embd,
                    cs->pf_x + (size_t) t0 * 4 * g.n_embd, st);
        }
    }

    // 3. Head (only for the last token T - 1 if requested)
    if (!want_last_logits || (!last_tok && !last_logits)) {
        (void) cudaStreamSynchronize(cs->stream);
        return true;
    }

    cudaStream_t st = cs->stream;
    hc_pre(cs->pf_x + (size_t) (T - 1) * 4 * g.n_embd,
           cs->pf_coef_f[(g.n_layers - 1) & 1] + (size_t) (T - 1) * kHcCoef,
           kHcCoef, 1, g.n_embd, cs->cur, st);
    rms_norm(cs->cur, (const float*) impl_->tensor("output_norm.weight")->ptr, 1, g.n_embd, g.rms_eps, cs->normed, st);
    const DevTensor* head = impl_->tensor("output.weight");
    dense_mv(*head, cs->normed, cs->xq, cs->logits, g.n_embd, g.n_vocab, 1, st);
    if (last_tok) {
        argmax_rows(cs->logits, 1, g.n_vocab, cs->argmax_d, cs->argmax_ws, st);
        (void) cudaMemcpyAsync(last_tok, cs->argmax_d, 4, cudaMemcpyDeviceToHost, st);
    }
    if (last_logits) {
        (void) cudaMemcpyAsync(last_logits, cs->logits, (size_t) g.n_vocab * 4, cudaMemcpyDeviceToHost, st);
    }
    (void) cudaStreamSynchronize(st);
    return true;
}

}  // namespace strata::ds41
