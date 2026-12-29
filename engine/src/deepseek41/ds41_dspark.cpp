// DeepSeek-V4.1 DSpark 3-stage block speculative drafter on gfx1201 HIP.
// Ported from jesdga95/basalt (MIT License) for kutup-strata.
#include "strata/deepseek41/ds41_dspark.hpp"

#include "strata/deepseek41/attn.hpp"
#include "strata/deepseek41/attn_index.hpp"
#include "strata/deepseek41/engram_rows.hpp"
#include "strata/deepseek41/kernels.hpp"
#include "strata/deepseek41/ops.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

namespace strata::ds41 {
namespace {

constexpr int kT = kDsparkBlock;       // 5
constexpr int kN = 5120;
constexpr int kStages = kDsparkStages; // 3
constexpr int kExperts = kDsparkExperts; // 128
constexpr int kUsed = 3;
constexpr int kFF = 2304;
constexpr int kMarkovR = 256;
constexpr int kInjectRows = 8;
constexpr float kEps = 1e-20f;
constexpr int kMxfp4 = 39;
constexpr int kMetaUpload = 4 * kT + kT * kT + 2; // 47 ints
constexpr int kMetaInts = kMetaUpload + kT;       // 52 ints

// Minimal self-contained GGUF reader for an embedded section (path, offset, bytes)
struct GgufTensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 0;
    uint64_t offset = 0; // relative to data_start
    uint64_t elements() const {
        uint64_t e = 1;
        for (uint64_t d : shape) e *= d;
        return e;
    }
};

struct GgufSection {
    uint64_t data_start = 0; // relative to section offset
    std::vector<int> target_layers;
    int32_t mask_token_id = -1;
    std::map<std::string, GgufTensor> tensors;

    static size_t ggml_type_bytes(uint32_t type, uint64_t n) {
        switch (type) {
            case 0: return (size_t) n * 4;              // F32
            case 1: return (size_t) n * 2;              // F16
            case 30: return (size_t) n * 2;             // BF16
            case 8: return (size_t) (n / 32) * 34;      // Q8_0
            case 12: return (size_t) (n / 256) * 144;   // Q4_K
            case 13: return (size_t) (n / 256) * 176;   // Q5_K
            case 14: return (size_t) (n / 256) * 210;   // Q6_K
            case 20: return (size_t) (n / 32) * 18;     // IQ4_NL
            case 39: return (size_t) (n / 32) * 17;     // MXFP4
            case 46: return (size_t) (n / 128) * 132;   // MXFP8 (4 UE8M0 + 128 E4M3)
            default: return 0;
        }
    }

    bool parse(const FileRange& sec, std::string& err) {
        const int fd = ::open(sec.path.c_str(), O_RDONLY);
        if (fd < 0) { err = "dspark: cannot open " + sec.path; return false; }
        // Read first 16 MiB (GGUF header + metadata + tensor table is ~100 KiB)
        const size_t head_n = (size_t) std::min<uint64_t>(sec.bytes, 16ull << 20);
        std::vector<uint8_t> buf(head_n);
        uint64_t done = 0;
        while (done < head_n) {
            ssize_t r = ::pread(fd, buf.data() + done, head_n - done, (off_t) (sec.offset + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { ::close(fd); err = "dspark: short read on GGUF header"; return false; }
            done += (uint64_t) r;
        }
        ::close(fd);

        size_t pos = 0;
        auto need = [&](size_t k) -> bool {
            if (pos + k > buf.size()) { err = "dspark: truncated GGUF header"; return false; }
            return true;
        };
        auto ru32 = [&](uint32_t& v) { if (!need(4)) return false; std::memcpy(&v, buf.data() + pos, 4); pos += 4; return true; };
        auto ru64 = [&](uint64_t& v) { if (!need(8)) return false; std::memcpy(&v, buf.data() + pos, 8); pos += 8; return true; };
        auto rstr = [&](std::string& s) {
            uint64_t len = 0;
            if (!ru64(len) || !need((size_t) len)) return false;
            s.assign((const char*) buf.data() + pos, (size_t) len);
            pos += (size_t) len;
            return true;
        };

        if (!need(4) || std::memcmp(buf.data(), "GGUF", 4) != 0) { err = "dspark: bad GGUF magic"; return false; }
        pos = 4;
        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!ru32(ver) || !ru64(n_tensors) || !ru64(n_kv)) return false;

        auto skip_val = [&](uint32_t vtype, auto& self) -> bool {
            switch (vtype) {
                case 0: case 1: case 7: return need(1) && ((pos += 1), true);
                case 2: case 3: return need(2) && ((pos += 2), true);
                case 4: case 5: case 6: return need(4) && ((pos += 4), true);
                case 10: case 11: case 12: return need(8) && ((pos += 8), true);
                case 8: { std::string tmp; return rstr(tmp); }
                case 9: {
                    uint32_t et = 0; uint64_t cnt = 0;
                    if (!ru32(et) || !ru64(cnt)) return false;
                    for (uint64_t i = 0; i < cnt; ++i)
                        if (!self(et, self)) return false;
                    return true;
                }
                default: err = "dspark: unknown GGUF kv type " + std::to_string(vtype); return false;
            }
        };

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vtype = 0;
            if (!rstr(key) || !ru32(vtype)) return false;
            if (key == "general.alignment" && vtype == 4) {
                uint32_t a = 32; if (!ru32(a)) return false; alignment = a;
            } else if (key == "tokenizer.ggml.mask_token_id" && (vtype == 4 || vtype == 5)) {
                uint32_t v = 0; if (!ru32(v)) return false; mask_token_id = (int32_t) v;
            } else if (key == "dflash.target_layers" && vtype == 9) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!ru32(et) || !ru64(cnt)) return false;
                target_layers.clear();
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (et == 4 || et == 5) { uint32_t v = 0; if (!ru32(v)) return false; target_layers.push_back((int) v); }
                    else if (et == 10 || et == 11) { uint64_t v = 0; if (!ru64(v)) return false; target_layers.push_back((int) v); }
                    else { err = "dspark: unexpected target_layers elem type"; return false; }
                }
            } else {
                if (!skip_val(vtype, skip_val)) return false;
            }
        }

        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensor t;
            uint32_t nd = 0;
            if (!rstr(t.name) || !ru32(nd)) return false;
            t.shape.resize(nd);
            for (uint32_t d = 0; d < nd; ++d)
                if (!ru64(t.shape[d])) return false;
            if (!ru32(t.type) || !ru64(t.offset)) return false;
            tensors[t.name] = std::move(t);
        }

        data_start = (pos + alignment - 1) / alignment * alignment;
        return !target_layers.empty() && mask_token_id >= 0;
    }
};

struct W {
    void* p = nullptr;
    int type = 0;
};

struct Stage {
    W wq_a, wq_b, wkv, wo_a, wo_b, sh_gate, sh_up, sh_down, gate_exps, up_exps, down_exps;
    float *q_norm = nullptr, *kv_norm = nullptr, *sinks = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    float *hc_attn_fn = nullptr, *hc_attn_scale = nullptr, *hc_attn_base = nullptr;
    float *hc_ffn_fn = nullptr, *hc_ffn_scale = nullptr, *hc_ffn_base = nullptr;
    float *router = nullptr, *router_bias = nullptr;
    uint16_t* ring = nullptr; // [kWindowSlots][kLatent] fp16
    int n_exp = kExperts;
};

inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    int e = (int) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m = (m | 0x800000u) >> (1 - e);
        return (uint16_t) (s | ((m + 0x1000u) >> 13));
    }
    if (e >= 31) return (uint16_t) (s | 0x7bffu);
    return (uint16_t) (s | ((uint32_t) e << 10) | ((m + 0x1000u) >> 13));
}

// Convert Basalt MXFP8 (type 46: 132 B per 128 values) -> ggml Q8_0 (type 8: 34 B per 32 values)
void mxfp8_to_q8_0(const uint8_t* src, uint64_t n_elems, std::vector<uint8_t>& dst) {
    const uint64_t n_blk128 = n_elems / 128;
    dst.resize((size_t) (n_elems / 32) * 34);
    for (uint64_t b = 0; b < n_blk128; ++b) {
        const uint8_t* blk = src + b * 132;
        const uint8_t* d4 = blk;
        const uint8_t* qs = blk + 4;
        for (int sb = 0; sb < 4; ++sb) {
            const float sc = ds41_ue8m0_to_fp32(d4[sb]);
            float vals[32];
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) {
                vals[j] = ds41_e4m3_to_fp32(qs[sb * 32 + j]) * sc;
                amax = std::max(amax, std::fabs(vals[j]));
            }
            const float d_q8 = amax / 127.0f;
            const float inv = d_q8 > 0.f ? (1.0f / d_q8) : 0.f;
            uint8_t* out = dst.data() + ((b * 4 + (uint64_t) sb) * 34);
            const uint16_t dh = f32_to_f16_bits(d_q8);
            std::memcpy(out, &dh, 2);
            int8_t* oq = reinterpret_cast<int8_t*>(out + 2);
            for (int j = 0; j < 32; ++j) {
                int q = (int) std::lround(vals[j] * inv);
                oq[j] = (int8_t) std::clamp(q, -127, 127);
            }
        }
    }
}

bool pread_all_fd(int fd, void* dst, uint64_t n, uint64_t off) {
    uint64_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, (uint8_t*) dst + done, (size_t) (n - done), (off_t) (off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        done += (uint64_t) r;
    }
    return true;
}

}  // namespace

struct Ds41Dspark::Impl {
    int device = 0;
    int n_vocab = 0;
    cudaStream_t st = nullptr;
    std::vector<void*> dev_allocs;
    std::vector<void*> host_allocs;

    std::vector<int> target_layers;
    int32_t mask_id = 0;
    uint64_t vram_bytes = 0;

    Stage stage[kStages];
    W fc, head;
    float *enc_norm = nullptr, *out_norm = nullptr, *conf_w = nullptr;
    uint16_t *w1 = nullptr, *w2 = nullptr;
    float* freq = nullptr;
    RopeTable rope;
    float* x_mask = nullptr; // [kT - 1][4][kN]

    // Scratch
    float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_o = nullptr, *ffn_sum = nullptr;
    float *sh_out = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr;
    float *rlogits = nullptr, *rw = nullptr, *kvraw = nullptr, *blockkv = nullptr, *qr = nullptr, *q = nullptr;
    float *attn = nullptr, *oa = nullptr, *mws = nullptr, *sh_g = nullptr, *sh_u = nullptr;
    float *moe_d = nullptr, *logits = nullptr, *conf_hp = nullptr, *dconf = nullptr, *hcout = nullptr;
    float *feat = nullptr, *mainx = nullptr, *mainxn = nullptr;
    void *xq = nullptr, *xq2 = nullptr, *sh_q1 = nullptr, *sh_q2 = nullptr, *moe_hq = nullptr, *moe_gws = nullptr;
    void *markov_ws = nullptr;
    int32_t *ids = nullptr, *dmeta = nullptr, *dpos = nullptr, *dstart = nullptr, *dn = nullptr, *dlim = nullptr;
    int32_t *dsel = nullptr, *dlive = nullptr, *dtok = nullptr, *dpos1 = nullptr;

    // Pinned host staging
    float* h_feat = nullptr;
    int32_t* h_pos = nullptr;
    float* h_emb = nullptr;
    int32_t* h_meta = nullptr;
    int32_t* h_out = nullptr;
    float* h_conf = nullptr;
    float* d_emb_in = nullptr;
    int32_t* d_meta_in = nullptr;

    std::vector<int64_t> ring_pos;

    cudaGraphExec_t graph_exec[kT + 1] = {};
    uint8_t graph_warm[kT + 1] = {};
    bool graph_disabled = false;

    bool dalloc(void** p, size_t n, std::string& err) {
        void* v = nullptr;
        if (cudaMalloc(&v, n) != cudaSuccess) {
            err = "dspark: cudaMalloc(" + std::to_string(n >> 20) + " MiB) failed";
            return false;
        }
        (void) cudaMemset(v, 0, n);
        dev_allocs.push_back(v);
        vram_bytes += n;
        *p = v;
        return true;
    }

    bool palloc(void** p, size_t n, std::string& err) {
        if (cudaHostAlloc(p, n, cudaHostAllocPortable) != cudaSuccess) {
            err = "dspark: cudaHostAlloc failed";
            return false;
        }
        host_allocs.push_back(*p);
        return true;
    }

    ~Impl() {
        (void) cudaSetDevice(device);
        if (st) (void) cudaStreamSynchronize(st);
        for (int i = 0; i <= kT; ++i) {
            if (graph_exec[i]) {
                (void) cudaGraphExecDestroy(graph_exec[i]);
                graph_exec[i] = nullptr;
            }
        }
        for (void* p : dev_allocs) (void) cudaFree(p);
        for (void* p : host_allocs) (void) cudaFreeHost(p);
        if (st) (void) cudaStreamDestroy(st);
    }
};

Ds41Dspark::Ds41Dspark() : impl_(std::make_unique<Impl>()) {}
Ds41Dspark::~Ds41Dspark() = default;

const std::vector<int>& Ds41Dspark::target_layers() const { return impl_->target_layers; }
int Ds41Dspark::feature_floats() const { return kN * (int) impl_->target_layers.size(); }
uint64_t Ds41Dspark::vram_bytes() const { return impl_->vram_bytes; }

void Ds41Dspark::reset() {
    std::fill(impl_->ring_pos.begin(), impl_->ring_pos.end(), -1);
}

void Ds41Dspark::forget_from(int64_t pos) {
    for (int64_t& rp : impl_->ring_pos)
        if (rp >= pos) rp = -1;
}

bool Ds41Dspark::load(const Ds41Engine& engine, const std::string& ranking_prof, int keep_experts, std::string& err) {
    const FileRange& sec = engine.pack().dspark;
    if (sec.empty() || sec.bytes == 0) {
        err = "dspark: pack has no dspark/gguf section";
        return false;
    }
    GgufSection gg;
    if (!gg.parse(sec, err)) return false;

    const Ds41HeadRef href = engine.head_ref();
    if (!href.ptr) { err = "dspark: main engine has no output.weight"; return false; }

    Impl& d = *impl_;
    d.device = engine.dspark_device();
    d.n_vocab = engine.geo().n_vocab;
    d.target_layers = gg.target_layers;
    d.mask_id = gg.mask_token_id;
    d.ring_pos.assign(kWindowSlots, -1);

    (void) cudaSetDevice(d.device);
    if (cudaStreamCreateWithFlags(&d.st, cudaStreamNonBlocking) != cudaSuccess) { err = "dspark: cudaStreamCreate failed"; return false; }

    if (d.device == href.device) {
        d.head = {href.ptr, href.type};
    } else {
        void* head_copy = nullptr;
        if (!d.dalloc(&head_copy, (size_t) href.bytes, err)) return false;
        if (cudaMemcpyPeer(head_copy, d.device, href.ptr, href.device, (size_t) href.bytes) != cudaSuccess) {
            std::vector<uint8_t> bounce((size_t) href.bytes);
            (void) cudaSetDevice(href.device);
            if (cudaMemcpy(bounce.data(), href.ptr, (size_t) href.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                err = "dspark: failed copying output.weight to host";
                return false;
            }
            (void) cudaSetDevice(d.device);
            if (cudaMemcpy(head_copy, bounce.data(), (size_t) href.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dspark: failed copying output.weight to dspark device";
                return false;
            }
        }
        (void) cudaSetDevice(d.device);
        d.head = {head_copy, href.type};
    }

    // Determine kept experts per stage (default all 128, or top-K via ranking_prof)
    std::vector<std::vector<int>> keep(kStages);
    const int k_want = (keep_experts > 0 && keep_experts < kExperts) ? keep_experts : kExperts;
    if (k_want < kExperts && !ranking_prof.empty()) {
        std::vector<uint8_t> praw;
        std::string perr;
        if (read_range(FileRange{ranking_prof}, praw, perr) && praw.size() >= 20) {
            uint32_t hdr[5] = {};
            std::memcpy(hdr, praw.data(), 20);
            if ((int) hdr[1] == kStages && (int) hdr[2] == kExperts && praw.size() >= 20 + (size_t) hdr[4] * 4) {
                std::vector<uint8_t> seen(kStages * kExperts, 0);
                const uint16_t* pairs = reinterpret_cast<const uint16_t*>(praw.data() + 20);
                for (uint32_t i = 0; i < hdr[4]; ++i) {
                    const int s = pairs[i * 2], e = pairs[i * 2 + 1];
                    if (s >= 0 && s < kStages && e >= 0 && e < kExperts &&
                        !seen[(size_t) s * kExperts + e] && (int) keep[(size_t) s].size() < k_want) {
                        seen[(size_t) s * kExperts + e] = 1;
                        keep[(size_t) s].push_back(e);
                    }
                }
            }
        }
    }
    for (int s = 0; s < kStages; ++s) {
        for (int e = 0; e < kExperts && (int) keep[(size_t) s].size() < k_want; ++e) {
            if (std::find(keep[(size_t) s].begin(), keep[(size_t) s].end(), e) == keep[(size_t) s].end())
                keep[(size_t) s].push_back(e);
        }
        std::sort(keep[(size_t) s].begin(), keep[(size_t) s].end());
    }

    const int fd = ::open(sec.path.c_str(), O_RDONLY);
    if (fd < 0) { err = "dspark: cannot open " + sec.path; return false; }
    std::vector<uint8_t> bounce;

    auto load_tensor = [&](const std::string& name, void** dst, int* out_type, size_t pad = 0) -> bool {
        auto it = gg.tensors.find(name);
        if (it == gg.tensors.end()) { err = "dspark: missing tensor " + name; return false; }
        const GgufTensor& t = it->second;
        const size_t bytes = GgufSection::ggml_type_bytes(t.type, t.elements());
        if (bytes == 0) { err = "dspark: unsupported type " + std::to_string(t.type) + " for " + name; return false; }
        bounce.resize(bytes);
        if (!pread_all_fd(fd, bounce.data(), bytes, sec.offset + gg.data_start + t.offset)) {
            err = "dspark: read failed for " + name;
            return false;
        }
        if (t.type == 46) {
            std::vector<uint8_t> q8;
            mxfp8_to_q8_0(bounce.data(), t.elements(), q8);
            if (!d.dalloc(dst, q8.size() + pad, err)) return false;
            if (cudaMemcpy(*dst, q8.data(), q8.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dspark: H2D failed for " + name;
                return false;
            }
            if (out_type) *out_type = 8; // Q8_0
            return true;
        }
        if (!d.dalloc(dst, bytes + pad, err)) return false;
        if (cudaMemcpy(*dst, bounce.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "dspark: H2D failed for " + name;
            return false;
        }
        if (out_type) *out_type = (int) t.type;
        return true;
    };

    auto load_experts = [&](const std::string& name, W& w, const std::vector<int>& kp) -> bool {
        auto it = gg.tensors.find(name);
        if (it == gg.tensors.end()) { err = "dspark: missing " + name; return false; }
        const GgufTensor& t = it->second;
        const size_t total_b = GgufSection::ggml_type_bytes(t.type, t.elements());
        const size_t one = total_b / kExperts;
        w.type = (int) t.type;
        if (!d.dalloc(&w.p, one * kp.size() + kMxfp4Pad, err)) return false;
        bounce.resize(one);
        for (size_t i = 0; i < kp.size(); ++i) {
            if (!pread_all_fd(fd, bounce.data(), one, sec.offset + gg.data_start + t.offset + (uint64_t) kp[i] * one)) {
                err = "dspark: read failed for " + name;
                return false;
            }
            if (cudaMemcpy((uint8_t*) w.p + i * one, bounce.data(), one, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dspark: H2D failed for " + name;
                return false;
            }
        }
        return true;
    };

    auto load_rows = [&](const std::string& name, float*& dst, size_t row_floats, const std::vector<int>& kp) -> bool {
        auto it = gg.tensors.find(name);
        if (it == gg.tensors.end()) { err = "dspark: missing " + name; return false; }
        const GgufTensor& t = it->second;
        const size_t row_b = row_floats * 4;
        if (!d.dalloc((void**) &dst, row_b * kp.size(), err)) return false;
        bounce.resize(row_b);
        for (size_t i = 0; i < kp.size(); ++i) {
            if (!pread_all_fd(fd, bounce.data(), row_b, sec.offset + gg.data_start + t.offset + (uint64_t) kp[i] * row_b)) {
                err = "dspark: read failed for " + name;
                return false;
            }
            if (cudaMemcpy((uint8_t*) dst + i * row_b, bounce.data(), row_b, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dspark: H2D failed for " + name;
                return false;
            }
        }
        return true;
    };

    for (int l = 0; l < kStages; ++l) {
        Stage& s = d.stage[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        const auto& kp = keep[(size_t) l];
        s.n_exp = (int) kp.size();
        bool ok = load_tensor(b + "attn_q_a.weight", &s.wq_a.p, &s.wq_a.type) &&
                  load_tensor(b + "attn_q_b.weight", &s.wq_b.p, &s.wq_b.type) &&
                  load_tensor(b + "attn_kv.weight", &s.wkv.p, &s.wkv.type) &&
                  load_tensor(b + "attn_output_a.weight", &s.wo_a.p, &s.wo_a.type) &&
                  load_tensor(b + "attn_output_b.weight", &s.wo_b.p, &s.wo_b.type) &&
                  load_tensor(b + "ffn_gate_shexp.weight", &s.sh_gate.p, &s.sh_gate.type) &&
                  load_tensor(b + "ffn_up_shexp.weight", &s.sh_up.p, &s.sh_up.type) &&
                  load_tensor(b + "ffn_down_shexp.weight", &s.sh_down.p, &s.sh_down.type) &&
                  load_experts(b + "ffn_gate_exps.weight", s.gate_exps, kp) &&
                  load_experts(b + "ffn_up_exps.weight", s.up_exps, kp) &&
                  load_experts(b + "ffn_down_exps.weight", s.down_exps, kp) &&
                  load_tensor(b + "attn_q_a_norm.weight", (void**) &s.q_norm, nullptr) &&
                  load_tensor(b + "attn_kv_a_norm.weight", (void**) &s.kv_norm, nullptr) &&
                  load_tensor(b + "attn_sinks.weight", (void**) &s.sinks, nullptr) &&
                  load_tensor(b + "attn_norm.weight", (void**) &s.attn_norm, nullptr) &&
                  load_tensor(b + "ffn_norm.weight", (void**) &s.ffn_norm, nullptr) &&
                  load_tensor(b + "hc_attn_fn.weight", (void**) &s.hc_attn_fn, nullptr) &&
                  load_tensor(b + "hc_attn_scale.weight", (void**) &s.hc_attn_scale, nullptr) &&
                  load_tensor(b + "hc_attn_base.weight", (void**) &s.hc_attn_base, nullptr) &&
                  load_tensor(b + "hc_ffn_fn.weight", (void**) &s.hc_ffn_fn, nullptr) &&
                  load_tensor(b + "hc_ffn_scale.weight", (void**) &s.hc_ffn_scale, nullptr) &&
                  load_tensor(b + "hc_ffn_base.weight", (void**) &s.hc_ffn_base, nullptr) &&
                  load_rows(b + "ffn_gate_inp.weight", s.router, kN, kp) &&
                  load_rows(b + "exp_probs_b.bias", s.router_bias, 1, kp) &&
                  d.dalloc((void**) &s.ring, (size_t) kWindowSlots * kLatent * 2, err);
        if (!ok) { ::close(fd); return false; }
    }

    bool ok = load_tensor("fc.weight", &d.fc.p, &d.fc.type) &&
              load_tensor("enc.output_norm.weight", (void**) &d.enc_norm, nullptr) &&
              load_tensor("output_norm.weight", (void**) &d.out_norm, nullptr) &&
              load_tensor("conf_proj.weight", (void**) &d.conf_w, nullptr) &&
              load_tensor("markov_w1.weight", (void**) &d.w1, nullptr) &&
              load_tensor("markov_w2.weight", (void**) &d.w2, nullptr);
    ::close(fd);
    if (!ok) return false;

    // Mask token embedding replicated into [kT - 1][4][kN]
    std::vector<float> mask_emb(kN);
    if (!engine.embedding_row(d.mask_id, mask_emb.data(), err)) return false;
    std::vector<float> xmask_h((kT - 1) * 4 * kN);
    for (int r = 0; r < kT - 1; ++r)
        for (int s = 0; s < 4; ++s)
            std::memcpy(xmask_h.data() + ((size_t) r * 4 + s) * kN, mask_emb.data(), kN * 4);
    if (!d.dalloc((void**) &d.x_mask, xmask_h.size() * 4, err)) return false;
    (void) cudaMemcpy(d.x_mask, xmask_h.data(), xmask_h.size() * 4, cudaMemcpyHostToDevice);

    // RoPE table (window-only)
    float hfreq[kRopePairs];
    rope_freq_table(RopeParams{}, hfreq);
    if (!d.dalloc((void**) &d.freq, sizeof(hfreq), err)) return false;
    (void) cudaMemcpy(d.freq, hfreq, sizeof(hfreq), cudaMemcpyHostToDevice);
    d.rope = rope_table_window();

    // Scratch buffers
    const size_t ff = (size_t) kN * d.target_layers.size();
    const size_t xq_b = std::max({strata::kernels::native_q8_1_bytes((int) ff, kInjectRows),
                                  attn_out_scratch_bytes(kT),
                                  strata::kernels::native_q8_1_bytes(kN, kT)});
    ok = d.dalloc((void**) &d.x, (size_t) kT * 4 * kN * 4, err) &&
         d.dalloc((void**) &d.x2, (size_t) kT * 4 * kN * 4, err) &&
         d.dalloc((void**) &d.cur, (size_t) kT * kN * 4, err) &&
         d.dalloc((void**) &d.normed, (size_t) kT * kN * 4, err) &&
         d.dalloc((void**) &d.attn_o, (size_t) kT * kN * 4, err) &&
         d.dalloc((void**) &d.ffn_sum, (size_t) kT * kN * 4, err) &&
         d.dalloc((void**) &d.sh_out, (size_t) kT * kN * 4, err) &&
         d.dalloc((void**) &d.coef_a, (size_t) kT * kHcCoef * 4, err) &&
         d.dalloc((void**) &d.coef_f[0], (size_t) kT * kHcCoef * 4, err) &&
         d.dalloc((void**) &d.coef_f[1], (size_t) kT * kHcCoef * 4, err) &&
         d.dalloc((void**) &d.hc_ws, hc_mixes_workspace_floats(kT) * 4, err) &&
         d.dalloc((void**) &d.rlogits, (size_t) kT * kExperts * 4, err) &&
         d.dalloc((void**) &d.rw, (size_t) kT * kUsed * 4, err) &&
         d.dalloc((void**) &d.kvraw, (size_t) kInjectRows * kLatent * 4, err) &&
         d.dalloc((void**) &d.blockkv, (size_t) kT * kLatent * 4, err) &&
         d.dalloc((void**) &d.qr, (size_t) kT * kAttnQRank * 4, err) &&
         d.dalloc((void**) &d.q, (size_t) kT * kAttnHeads * kAttnHeadDim * 4, err) &&
         d.dalloc((void**) &d.attn, (size_t) kT * kAttnHeads * kAttnHeadDim * 4, err) &&
         d.dalloc((void**) &d.oa, attn_out_scratch_floats(kT) * 4, err) &&
         d.dalloc((void**) &d.mws, sparse_mqa_workspace_floats(kT, kT) * 4, err) &&
         d.dalloc((void**) &d.sh_g, (size_t) kT * kFF * 4, err) &&
         d.dalloc((void**) &d.sh_u, (size_t) kT * kFF * 4, err) &&
         d.dalloc((void**) &d.moe_d, (size_t) kT * kUsed * kN * 4, err) &&
         d.dalloc((void**) &d.logits, (size_t) kT * d.n_vocab * 4, err) &&
         d.dalloc((void**) &d.conf_hp, (size_t) kT * kMarkovR * 4, err) &&
         d.dalloc((void**) &d.dconf, (size_t) kT * 4, err) &&
         d.dalloc((void**) &d.hcout, (size_t) kT * kN * 4, err) &&
         d.dalloc((void**) &d.feat, (size_t) kInjectRows * ff * 4, err) &&
         d.dalloc((void**) &d.mainx, (size_t) kInjectRows * kN * 4, err) &&
         d.dalloc((void**) &d.mainxn, (size_t) kInjectRows * kN * 4, err) &&
         d.dalloc(&d.xq, xq_b, err) &&
         d.dalloc(&d.xq2, q_path_scratch_bytes(kT), err) &&
         d.dalloc(&d.sh_q1, strata::kernels::native_q8_1_bytes(kN, kT), err) &&
         d.dalloc(&d.sh_q2, strata::kernels::native_q8_1_bytes(kFF, kT), err) &&
         d.dalloc(&d.moe_hq, strata::kernels::native_q8_1_bytes(kFF, kT * kUsed), err) &&
         d.dalloc(&d.moe_gws, dspark_moe_group_workspace_bytes(), err) &&
         d.dalloc(&d.markov_ws, dspark_markov_workspace_bytes(), err) &&
         d.dalloc((void**) &d.ids, (size_t) kT * kUsed * 4, err) &&
         d.dalloc((void**) &d.dmeta, (size_t) kMetaInts * 4, err) &&
         d.dalloc((void**) &d.dpos1, (size_t) kInjectRows * 4, err) &&
         d.dalloc((void**) &d.d_emb_in, (size_t) kN * 4, err) &&
         d.dalloc((void**) &d.d_meta_in, (size_t) kMetaUpload * 4, err);
    if (!ok) return false;

    d.dpos = d.dmeta;
    d.dstart = d.dmeta + kT;
    d.dn = d.dmeta + 2 * kT;
    d.dlim = d.dmeta + 3 * kT;
    d.dsel = d.dmeta + 4 * kT;
    d.dlive = d.dmeta + 4 * kT + kT * kT;
    d.dtok = d.dlive + 1;

    ok = d.palloc((void**) &d.h_feat, (size_t) kInjectRows * ff * 4, err) &&
         d.palloc((void**) &d.h_pos, (size_t) kInjectRows * 4, err) &&
         d.palloc((void**) &d.h_emb, (size_t) kN * 4, err) &&
         d.palloc((void**) &d.h_meta, (size_t) kMetaUpload * 4, err) &&
         d.palloc((void**) &d.h_out, (size_t) kT * 4, err) &&
         d.palloc((void**) &d.h_conf, (size_t) kT * 4, err);
    if (!ok) return false;

    if (const char* ng = std::getenv("STRATA_DS41_NO_GRAPH"); ng && ng[0] != '\0' && ng[0] != '0') {
        d.graph_disabled = true;
    }

    std::fprintf(stderr, "[dspark] Loaded on GPU %d: %.2f GiB (%d/128 experts/stage, %zu target layers, mask_id=%d)\n",
                 d.device, d.vram_bytes / 1073741824.0, k_want, d.target_layers.size(), d.mask_id);
    return true;
}

bool Ds41Dspark::inject(int64_t pos0, int n_rows, const float* features, std::string& err) {
    if (n_rows <= 0) return true;
    Impl& d = *impl_;
    (void) cudaSetDevice(d.device);
    const size_t ff = (size_t) feature_floats();
    for (int r = 0; r < n_rows; r += kInjectRows) {
        const int n = std::min(kInjectRows, n_rows - r);
        std::memcpy(d.h_feat, features + (size_t) r * ff, (size_t) n * ff * 4);
        for (int j = 0; j < n; ++j) {
            const int64_t p = pos0 + r + j;
            d.h_pos[j] = (int32_t) p;
            d.ring_pos[(size_t) (p % kWindowSlots)] = p;
        }
        (void) cudaMemcpyAsync(d.feat, d.h_feat, (size_t) n * ff * 4, cudaMemcpyHostToDevice, d.st);
        (void) cudaMemcpyAsync(d.dpos1, d.h_pos, (size_t) n * 4, cudaMemcpyHostToDevice, d.st);
        strata::kernels::native_quantize_q8_1(d.feat, d.xq, (int) ff, n, d.st);
        strata::kernels::native_mmvq(d.fc.type, d.fc.p, d.xq, d.mainx, (int) ff, kN, n, d.st);
        rms_norm_rows(d.mainx, d.enc_norm, n, kN, kEps, d.mainxn, d.st);
        strata::kernels::native_quantize_q8_1(d.mainxn, d.xq, kN, n, d.st);
        for (int l = 0; l < kStages; ++l) {
            strata::kernels::native_mmvq(d.stage[l].wkv.type, d.stage[l].wkv.p, d.xq, d.kvraw, kN, kLatent, n, d.st);
            dspark_kv_rope(d.kvraw, d.stage[l].kv_norm, d.dpos1, n, kEps, d.freq, nullptr, d.stage[l].ring, kWindowSlots, d.st);
        }
        (void) cudaStreamSynchronize(d.st);
    }
    return true;
}

bool Ds41Dspark::draft(const Ds41Engine& engine, int32_t anchor, int64_t pos, int n_out, Ds41DsparkDraft& out, std::string& err) {
    Impl& d = *impl_;
    n_out = std::clamp(n_out, 1, kT);
    (void) cudaSetDevice(d.device);

    if (!engine.embedding_row(anchor, d.h_emb, err)) return false;
    int64_t start = pos;
    while (start > 0 && pos - start < kDsparkWindow && d.ring_pos[(size_t) ((start - 1) % kWindowSlots)] == start - 1) --start;

    int32_t* m = d.h_meta;
    for (int t = 0; t < kT; ++t) {
        m[t] = (int32_t) (pos + t);
        m[kT + t] = (int32_t) start;
        m[2 * kT + t] = (int32_t) (pos - start);
        m[3 * kT + t] = kT;
        for (int j = 0; j < kT; ++j) m[4 * kT + t * kT + j] = j;
    }
    m[4 * kT + kT * kT] = n_out;
    m[4 * kT + kT * kT + 1] = anchor;

    (void) cudaMemcpyAsync(d.d_emb_in, d.h_emb, (size_t) kN * 4, cudaMemcpyHostToDevice, d.st);
    (void) cudaMemcpyAsync(d.d_meta_in, d.h_meta, (size_t) kMetaUpload * 4, cudaMemcpyHostToDevice, d.st);

    auto run_body = [&]() {
        dspark_block_inputs(d.d_meta_in, kMetaUpload, d.d_emb_in, d.x_mask, kN, kT, d.dmeta, d.x, d.cur, d.st);

        HcArgs hca;
        hca.n_embd = kN;
        hca.rms_eps = kEps;
        hca.hc_eps = 1e-6f;
        hca.sinkhorn_iters = 20;

        RouterArgs ra;
        ra.n_embd = kN;
        ra.k = kUsed;
        ra.weight_scale = 1.5f;
        ra.gate = RouterGate::SqrtSoftplus;

        for (int l = 0; l < kStages; ++l) {
            const Stage& s = d.stage[l];
            hc_mixes(d.x, s.hc_attn_fn, s.hc_attn_scale, s.hc_attn_base, kT, hca, d.hc_ws, d.coef_a, d.st);
            if (l == 0) rms_norm_rows(d.cur, s.attn_norm, kT, kN, kEps, d.normed, d.st);
            else hc_pre_rms_norm(d.x, d.coef_f[(l - 1) & 1], kHcCoef, s.attn_norm, kT, kN, kEps, nullptr, d.normed, d.st);

            strata::kernels::native_quantize_q8_1(d.normed, d.xq, kN, kT, d.st);
            strata::kernels::native_mmvq(s.wkv.type, s.wkv.p, d.xq, d.kvraw, kN, kLatent, kT, d.st);
            dspark_kv_rope(d.kvraw, s.kv_norm, d.dpos, kT, kEps, d.freq, d.blockkv, nullptr, 0, d.st);
            QPathWeights qw{s.wq_a.p, s.wq_a.type, s.q_norm, s.wq_b.p, s.wq_b.type, kEps};
            q_path(d.xq, qw, kT, d.dpos, d.rope, d.xq2, d.qr, d.q, d.st);

            MqaArgs a;
            a.n_tokens = kT;
            a.q = d.q;
            a.win = s.ring;
            a.win_type = LatentType::F16;
            a.win_cap = kWindowSlots;
            a.win_start = d.dstart;
            a.win_n = d.dn;
            a.comp = d.blockkv;
            a.comp_type = LatentType::F32;
            a.sel = d.dsel;
            a.n_sel = kT;
            a.comp_limit = d.dlim;
            a.sinks = s.sinks;
            a.pos = d.dpos;
            a.rope = d.rope;
            a.out = d.attn;
            sparse_mqa(a, d.mws, d.st);

            AttnOutWeights ow{s.wo_a.p, s.wo_a.type, s.wo_b.p, s.wo_b.type};
            attn_out(d.attn, ow, kT, d.xq, d.oa, d.attn_o, d.st);
            hc_post(d.attn_o, d.x, d.coef_a, kHcCoef, kT, kN, d.x2, d.st);

            hc_mixes(d.x2, s.hc_ffn_fn, s.hc_ffn_scale, s.hc_ffn_base, kT, hca, d.hc_ws, d.coef_f[l & 1], d.st);
            hc_pre_rms_norm(d.x2, d.coef_a, kHcCoef, s.ffn_norm, kT, kN, kEps, nullptr, d.normed, d.st);
            ra.n_expert = s.n_exp;
            router(d.normed, s.router, s.router_bias, kT, ra, d.rlogits, d.ids, d.rw, d.st);
            strata::kernels::native_quantize_q8_1(d.normed, d.sh_q1, kN, kT, d.st);

            const int32_t* live = (l == kStages - 1) ? d.dlive : nullptr;
            dspark_moe_group(d.ids, kT, kUsed, live, 0, d.moe_gws, d.st);
            dspark_moe_gate_up_grouped(s.gate_exps.p, s.up_exps.p, kN, kFF, d.sh_q1, d.moe_gws, kT * kUsed, 10.f, d.moe_hq, d.st);
            dspark_moe_down_grouped(s.down_exps.p, kFF, kN, d.moe_hq, d.moe_gws, kT * kUsed, live != nullptr, d.moe_d, d.st);

            strata::kernels::native_mmvq(s.sh_gate.type, s.sh_gate.p, d.sh_q1, d.sh_g, kN, kFF, kT, d.st);
            strata::kernels::native_mmvq(s.sh_up.type, s.sh_up.p, d.sh_q1, d.sh_u, kN, kFF, kT, d.st);
            swiglu_clamped_q8_1(d.sh_g, d.sh_u, 10.f, d.sh_q2, kT * kFF, d.st);
            strata::kernels::native_mmvq(s.sh_down.type, s.sh_down.p, d.sh_q2, d.sh_out, kFF, kN, kT, d.st);

            dspark_moe_combine(d.moe_d, d.rw, d.sh_out, kT, kUsed, kN, d.ffn_sum, d.st);
            hc_post(d.ffn_sum, d.x2, d.coef_f[l & 1], kHcCoef, kT, kN, d.x, d.st);
        }

        // Head + n_out-step greedy Markov chain
        hc_pre(d.x, d.coef_f[(kStages - 1) & 1], kHcCoef, kT, kN, d.hcout, d.st);
        rms_norm_rows(d.hcout, d.out_norm, kT, kN, kEps, d.normed, d.st);
        dspark_conf_h(d.conf_w, d.hcout, kT, n_out, kN, 1, kT, d.conf_hp, d.st);
        strata::kernels::native_quantize_q8_1(d.normed, d.xq, kN, n_out, d.st);
        strata::kernels::native_mmvq(d.head.type, d.head.p, d.xq, d.logits, kN, d.n_vocab, n_out, d.st);

        const size_t V = (size_t) d.n_vocab;
        for (int i = 0; i < n_out; ++i) {
            dspark_markov_step_greedy(d.w1, d.w2, d.logits + (size_t) i * V, d.conf_w + kN,
                                      d.conf_hp + (size_t) i * kMarkovR, d.dtok + i, d.n_vocab,
                                      d.dtok + i + 1, d.dconf + i, d.markov_ws, d.st);
        }
    };

    if (!d.graph_disabled) {
        if (!d.graph_warm[n_out]) {
            d.graph_warm[n_out] = 1;
            run_body();
        } else {
            cudaGraphExec_t& g = d.graph_exec[n_out];
            if (!g) {
                cudaError_t ce = cudaStreamBeginCapture(d.st, cudaStreamCaptureModeThreadLocal);
                bool threw = false;
                if (ce == cudaSuccess) {
                    try {
                        run_body();
                    } catch (const std::exception& ex) {
                        threw = true;
                        std::fprintf(stderr, "[dspark] HIP graph capture threw (n_out=%d): %s; falling back to eager\n",
                                     n_out, ex.what());
                    }
                    cudaGraph_t graph = nullptr;
                    ce = cudaStreamEndCapture(d.st, &graph);
                    if (!threw && ce == cudaSuccess && graph) {
                        ce = cudaGraphInstantiate(&g, graph, nullptr, nullptr, 0);
                        (void) cudaGraphDestroy(graph);
                    } else if (graph) {
                        (void) cudaGraphDestroy(graph);
                    }
                }
                if (threw || ce != cudaSuccess || !g) {
                    if (!threw) {
                        std::fprintf(stderr, "[dspark] HIP graph capture failed (n_out=%d, err=%s); falling back to eager\n",
                                     n_out, cudaGetErrorString(ce));
                    }
                    d.graph_disabled = true;
                    (void) cudaGetLastError();
                    run_body();
                } else {
                    (void) cudaGraphLaunch(g, d.st);
                }
            } else {
                (void) cudaGraphLaunch(g, d.st);
            }
        }
    } else {
        run_body();
    }
    (void) cudaMemcpyAsync(d.h_out, d.dtok + 1, (size_t) n_out * 4, cudaMemcpyDeviceToHost, d.st);
    (void) cudaMemcpyAsync(d.h_conf, d.dconf, (size_t) n_out * 4, cudaMemcpyDeviceToHost, d.st);
    if (cudaStreamSynchronize(d.st) != cudaSuccess) {
        err = std::string("dspark draft sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }

    out.n = n_out;
    for (int i = 0; i < n_out; ++i) {
        out.token[i] = d.h_out[i];
        out.conf[i] = d.h_conf[i];
    }
    return true;
}

}  // namespace strata::ds41
