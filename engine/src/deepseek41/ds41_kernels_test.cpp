// GPU parity test for DeepSeek-V4.1 core HIP kernels (mHC, router, row_norm, engram, ops).
#include "strata/deepseek41/attn.hpp"
#include "strata/deepseek41/attn_index.hpp"
#include "strata/deepseek41/kernels.hpp"
#include "strata/deepseek41/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::ds41;

static void check(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA/HIP error at %s: %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

static bool test_row_norm() {
    constexpr int T = 4, N = 5120;
    const float eps = 1e-20f;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> hx(T * N), hw(N), h_ref(T * N), h_out(T * N);
    for (float& v : hx) v = dist(rng);
    for (float& v : hw) v = dist(rng);
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int i = 0; i < N; ++i) ss += (double) hx[t * N + i] * hx[t * N + i];
        const float sc = 1.f / std::sqrt((float) (ss / N) + eps);
        for (int i = 0; i < N; ++i) h_ref[t * N + i] = hx[t * N + i] * sc * hw[i];
    }
    float *dx = nullptr, *dw = nullptr, *dout = nullptr;
    check(cudaMalloc(&dx, hx.size() * 4), "malloc dx");
    check(cudaMalloc(&dw, hw.size() * 4), "malloc dw");
    check(cudaMalloc(&dout, h_out.size() * 4), "malloc dout");
    check(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "H2D x");
    check(cudaMemcpy(dw, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice), "H2D w");
    rms_norm_rows(dx, dw, T, N, eps, dout, nullptr);
    check(cudaMemcpy(h_out.data(), dout, h_out.size() * 4, cudaMemcpyDeviceToHost), "D2H out");
    cudaFree(dx); cudaFree(dw); cudaFree(dout);
    const float err = max_abs_diff(h_ref, h_out);
    std::printf("[row_norm] max_abs_diff = %.3e\n", err);
    return err < 1e-5f;
}

static bool test_router() {
    constexpr int T = 3, E = 384, D = 5120, K = 6;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::vector<float> hx(T * D), hgate(E * D), hbias(E);
    for (float& v : hx) v = dist(rng);
    for (float& v : hgate) v = dist(rng);
    for (float& v : hbias) v = dist(rng) * 0.5f;

    RouterArgs args;
    args.n_expert = E;
    args.n_embd = D;
    args.k = K;
    args.weight_scale = 1.5f;
    args.gate = RouterGate::SqrtSoftplus;

    // CPU reference
    std::vector<int32_t> ref_ids(T * K);
    std::vector<float> ref_w(T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<float> s(E), sb(E);
        for (int e = 0; e < E; ++e) {
            double acc = 0.0;
            for (int d = 0; d < D; ++d) acc += (double) hx[t * D + d] * hgate[e * D + d];
            const float x = (float) acc;
            const float sp = x > 20.f ? x : std::log1pf(std::exp(x));
            s[e] = std::sqrt(sp);
            sb[e] = s[e] + hbias[e];
        }
        std::vector<int> idx(E);
        for (int e = 0; e < E; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            return sb[a] > sb[b] || (sb[a] == sb[b] && a < b);
        });
        float sum = 0.f;
        for (int k = 0; k < K; ++k) {
            ref_ids[t * K + k] = idx[k];
            sum += s[idx[k]];
        }
        for (int k = 0; k < K; ++k) ref_w[t * K + k] = s[idx[k]] / (sum + 1e-20f) * args.weight_scale;
    }

    float *dx = nullptr, *dgate = nullptr, *dbias = nullptr, *dlogits = nullptr, *dw = nullptr;
    int32_t* dids = nullptr;
    check(cudaMalloc(&dx, hx.size() * 4), "dx");
    check(cudaMalloc(&dgate, hgate.size() * 4), "dgate");
    check(cudaMalloc(&dbias, hbias.size() * 4), "dbias");
    check(cudaMalloc(&dlogits, T * E * 4), "dlogits");
    check(cudaMalloc(&dids, T * K * 4), "dids");
    check(cudaMalloc(&dw, T * K * 4), "dw");
    check(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dgate, hgate.data(), hgate.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dbias, hbias.data(), hbias.size() * 4, cudaMemcpyHostToDevice), "H2D");

    router(dx, dgate, dbias, T, args, dlogits, dids, dw, nullptr);

    std::vector<int32_t> gpu_ids(T * K);
    std::vector<float> gpu_w(T * K);
    check(cudaMemcpy(gpu_ids.data(), dids, T * K * 4, cudaMemcpyDeviceToHost), "D2H ids");
    check(cudaMemcpy(gpu_w.data(), dw, T * K * 4, cudaMemcpyDeviceToHost), "D2H w");
    cudaFree(dx); cudaFree(dgate); cudaFree(dbias); cudaFree(dlogits); cudaFree(dids); cudaFree(dw);

    bool id_ok = (gpu_ids == ref_ids);
    float w_err = max_abs_diff(ref_w, gpu_w);
    std::printf("[router] ids_match=%d max_w_diff=%.3e\n", (int) id_ok, w_err);
    return id_ok && w_err < 1e-5f;
}

static bool test_engram() {
    constexpr int T = 2, D = 5120;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> hx(T * kHcMult * D), hkv(T * (kHcMult + 1) * D), hgate(kHcMult * D);
    for (float& v : hx) v = dist(rng);
    for (float& v : hkv) v = dist(rng);
    for (float& v : hgate) v = dist(rng);

    std::vector<float> ref = hx;
    for (int t = 0; t < T; ++t) {
        const float* val = hkv.data() + ((size_t) t * (kHcMult + 1) + kHcMult) * D;
        for (int c = 0; c < kHcMult; ++c) {
            float* xc = ref.data() + ((size_t) t * kHcMult + c) * D;
            const float* kc = hkv.data() + ((size_t) t * (kHcMult + 1) + c) * D;
            const float* gw = hgate.data() + (size_t) c * D;
            double xx = 0, kk = 0, xkg = 0;
            for (int d = 0; d < D; ++d) {
                xx += (double) xc[d] * xc[d];
                kk += (double) kc[d] * kc[d];
                xkg += (double) xc[d] * kc[d] * gw[d];
            }
            const float rx = 1.f / std::sqrt((float) (xx / D) + 1e-20f);
            const float rk = 1.f / std::sqrt((float) (kk / D) + 1e-20f);
            const float dot = (float) xkg * rx * rk / std::sqrt((float) D);
            const float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
            const float gate = 1.f / (1.f + std::exp(-std::copysign(mag, dot)));
            for (int d = 0; d < D; ++d) xc[d] += gate * val[d];
        }
    }

    float *dx = nullptr, *dkv = nullptr, *dgate = nullptr;
    check(cudaMalloc(&dx, hx.size() * 4), "dx");
    check(cudaMalloc(&dkv, hkv.size() * 4), "dkv");
    check(cudaMalloc(&dgate, hgate.size() * 4), "dgate");
    check(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dkv, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dgate, hgate.data(), hgate.size() * 4, cudaMemcpyHostToDevice), "H2D");

    EngramArgs ea;
    ea.n_embd = D;
    ea.rms_eps = 1e-20f;
    engram_apply(dkv, dgate, nullptr, T, ea, dx, nullptr);

    std::vector<float> out(hx.size());
    check(cudaMemcpy(out.data(), dx, out.size() * 4, cudaMemcpyDeviceToHost), "D2H");
    cudaFree(dx); cudaFree(dkv); cudaFree(dgate);

    const float err = max_abs_diff(ref, out);
    std::printf("[engram_apply] max_abs_diff = %.3e\n", err);
    return err < 1e-5f;
}

static bool test_mhc() {
    constexpr int T = 2, D = 5120;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.02f, 0.02f);
    std::vector<float> hx(T * kHcMult * D), hfn(kHcCoef * kHcMult * D), hsc(3), hbase(kHcCoef);
    for (float& v : hx) v = dist(rng);
    for (float& v : hfn) v = dist(rng);
    for (float& v : hsc) v = 0.5f;
    for (float& v : hbase) v = dist(rng);

    float *dx = nullptr, *dfn = nullptr, *dsc = nullptr, *dbase = nullptr, *dws = nullptr, *dcoef = nullptr;
    float *dpre = nullptr, *dpost = nullptr;
    check(cudaMalloc(&dx, hx.size() * 4), "dx");
    check(cudaMalloc(&dfn, hfn.size() * 4), "dfn");
    check(cudaMalloc(&dsc, hsc.size() * 4), "dsc");
    check(cudaMalloc(&dbase, hbase.size() * 4), "dbase");
    check(cudaMalloc(&dws, hc_mixes_workspace_floats(T) * 4), "dws");
    check(cudaMalloc(&dcoef, T * kHcCoef * 4), "dcoef");
    check(cudaMalloc(&dpre, T * D * 4), "dpre");
    check(cudaMalloc(&dpost, T * kHcMult * D * 4), "dpost");
    check(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dfn, hfn.data(), hfn.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dsc, hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dbase, hbase.data(), hbase.size() * 4, cudaMemcpyHostToDevice), "H2D");

    HcArgs ha;
    ha.n_embd = D;
    hc_mixes(dx, dfn, dsc, dbase, T, ha, dws, dcoef, nullptr);
    hc_pre(dx, dcoef, kHcCoef, T, D, dpre, nullptr);
    hc_post(dpre, dx, dcoef, kHcCoef, T, D, dpost, nullptr);

    std::vector<float> hcoef(T * kHcCoef);
    check(cudaMemcpy(hcoef.data(), dcoef, hcoef.size() * 4, cudaMemcpyDeviceToHost), "D2H coef");
    cudaFree(dx); cudaFree(dfn); cudaFree(dsc); cudaFree(dbase);
    cudaFree(dws); cudaFree(dcoef); cudaFree(dpre); cudaFree(dpost);

    // Check Sinkhorn doubly-stochastic property: rows and cols of comb[4x4] sum to ~1.0
    float max_sink_err = 0.f;
    for (int t = 0; t < T; ++t) {
        const float* comb = hcoef.data() + t * kHcCoef + 8;
        for (int i = 0; i < 4; ++i) {
            float rs = 0.f, cs = 0.f;
            for (int j = 0; j < 4; ++j) {
                rs += comb[i * 4 + j];
                cs += comb[j * 4 + i];
            }
            max_sink_err = std::max(max_sink_err, std::max(std::fabs(rs - 1.f), std::fabs(cs - 1.f)));
        }
    }
    std::printf("[mhc] sinkhorn_max_err = %.3e\n", max_sink_err);
    return max_sink_err < 1e-4f;
}

static bool test_kv_mqa() {
    // End-to-end GPU test: kv_window (Fp8 & Fp16) + sparse_mqa over 4 positions, checking Fp8 vs Fp16 closeness.
    constexpr int T = 4;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> hkv(T * kLatent), hnorm(kLatent, 1.f), hq(kAttnHeads * kAttnHeadDim), hsinks(kAttnHeads, 0.f);
    for (float& v : hkv) v = dist(rng);
    for (float& v : hq) v = dist(rng);
    std::vector<int32_t> hpos = {0, 1, 2, 3};
    std::vector<float> hfreq(kRopePairs);
    rope_freq_table(RopeParams{}, hfreq.data());

    float *dkv = nullptr, *dnorm = nullptr, *dq = nullptr, *dsinks = nullptr, *dfreq = nullptr;
    float *dout_f16 = nullptr, *dout_fp8 = nullptr, *dws = nullptr;
    uint8_t *dring_f16 = nullptr, *dring_fp8 = nullptr;
    int32_t *dpos = nullptr, *dwstart = nullptr, *dwn = nullptr;
    check(cudaMalloc(&dkv, hkv.size() * 4), "dkv");
    check(cudaMalloc(&dnorm, hnorm.size() * 4), "dnorm");
    check(cudaMalloc(&dq, hq.size() * 4), "dq");
    check(cudaMalloc(&dsinks, hsinks.size() * 4), "dsinks");
    check(cudaMalloc(&dfreq, hfreq.size() * 4), "dfreq");
    check(cudaMalloc(&dout_f16, hq.size() * 4), "dout_f16");
    check(cudaMalloc(&dout_fp8, hq.size() * 4), "dout_fp8");
    check(cudaMalloc(&dws, sparse_mqa_workspace_floats(1, 0) * 4), "dws");
    check(cudaMalloc(&dring_f16, (size_t) kWindowSlots * win_row_bytes(CacheFormat::Fp16)), "dring_f16");
    check(cudaMalloc(&dring_fp8, (size_t) kWindowSlots * win_row_bytes(CacheFormat::Fp8)), "dring_fp8");
    check(cudaMalloc(&dpos, T * 4), "dpos");
    check(cudaMalloc(&dwstart, 4), "dwstart");
    check(cudaMalloc(&dwn, 4), "dwn");
    check(cudaMemcpy(dkv, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dnorm, hnorm.data(), hnorm.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dsinks, hsinks.data(), hsinks.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dfreq, hfreq.data(), hfreq.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dpos, hpos.data(), T * 4, cudaMemcpyHostToDevice), "H2D");
    int32_t ws0 = 0, wn0 = T;
    check(cudaMemcpy(dwstart, &ws0, 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(dwn, &wn0, 4, cudaMemcpyHostToDevice), "H2D");

    cudaStream_t st = nullptr;
    check(cudaStreamCreate(&st), "stream");
    kv_window(dkv, dnorm, dpos, T, 1e-20f, dfreq, nullptr, dring_f16, CacheFormat::Fp16, st);
    kv_window(dkv, dnorm, dpos, T, 1e-20f, dfreq, nullptr, dring_fp8, CacheFormat::Fp8, st);

    MqaArgs a;
    a.n_tokens = 1;
    a.q = dq;
    a.win_cap = kWindowSlots;
    a.win_start = dwstart;
    a.win_n = dwn;
    a.sinks = dsinks;
    a.pos = dpos + 3;
    a.rope = rope_table_window();

    a.win = dring_f16; a.win_type = LatentType::F16; a.comp_type = LatentType::F16; a.out = dout_f16;
    sparse_mqa(a, dws, st);
    a.win = dring_fp8; a.win_type = LatentType::Fp8; a.comp_type = LatentType::Fp4; a.out = dout_fp8;
    sparse_mqa(a, dws, st);
    check(cudaStreamSynchronize(st), "sync");

    std::vector<float> out16(hq.size()), out8(hq.size());
    check(cudaMemcpy(out16.data(), dout_f16, out16.size() * 4, cudaMemcpyDeviceToHost), "D2H");
    check(cudaMemcpy(out8.data(), dout_fp8, out8.size() * 4, cudaMemcpyDeviceToHost), "D2H");
    cudaStreamDestroy(st);
    cudaFree(dkv); cudaFree(dnorm); cudaFree(dq); cudaFree(dsinks); cudaFree(dfreq);
    cudaFree(dout_f16); cudaFree(dout_fp8); cudaFree(dws);
    cudaFree(dring_f16); cudaFree(dring_fp8); cudaFree(dpos); cudaFree(dwstart); cudaFree(dwn);

    const float diff = max_abs_diff(out16, out8);
    std::printf("[kv_window+sparse_mqa] fp16_vs_fp8 max_abs_diff = %.3e\n", diff);
    return std::isfinite(diff) && diff < 0.08f;
}

int main() {
    bool ok = true;
    ok &= test_row_norm();
    ok &= test_router();
    ok &= test_engram();
    ok &= test_mhc();
    ok &= test_kv_mqa();
    std::printf("ds41_kernels_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
