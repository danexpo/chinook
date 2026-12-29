// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
// Milestone 2A GPU 0 unit-test & microbenchmark suite for fn/nemochonk/ (Volta sm_70).
// Covers: GGUF manifests, MXFP4 (FP32 ref + fast repacked Q8_1/__dp4a), Q8_0 GEMV/embed/argmax,
// 3-stream static HC + RMSNorm + LayerNorm, 3-step Householder GDP, DeepSeek Lightning Indexer DSA + NoPE MQA
// (dense + sparse n_kv=4096->top_k=2048), AND full single-layer forward passes for ALL 4 layer types!

#include "fn/nemochonk/nemochonk.h"
#include "fn/nemochonk/nemochonk_iq_moe.cuh"
#include "fn/nemochonk/nemochonk_kernels.cuh"
#include "fn/nemochonk/nemochonk_mtp.cuh"
#include "fn/quant/decode.h"
#include "fn/runtime/expert_policy.h"
#include "fn/vision/pixtral_vision.h"
#include "nemochonk_prefill.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

// Directory holding the trunk and MTP GGUFs; override with NEMOCHONK_MODEL_DIR.
static std::string nemochonk_model_dir() {
    const char * d = std::getenv("NEMOCHONK_MODEL_DIR");
    return d ? std::string(d) : std::string("/models/NemoChonk-Nano-95B-A7B-Preview-GGUF");
}

using namespace fn::nemochonk;

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)

// ---------------- CPU FP32 reference helpers ----------------

static float cpu_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static constexpr int8_t K_E2M1_X2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

static float cpu_soft_relu_sqr(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    float t = (clamp > 0.0f) ? (clamp * std::tanh(x / clamp)) : x;
    return t * t;
}

static float cpu_silu(float x) { return x / (1.0f + std::exp(-x)); }
static float cpu_softplus(float x) { return (x > 20.0f) ? x : std::log1pf(std::exp(x)); }
static float cpu_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct ErrStats { float max_abs; float rel_l2; };

static ErrStats compare_vec(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    float ma = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (d > ma) ma = d;
        num += (double) d * d;
        den += (double) b[i] * b[i];
    }
    return {ma, (float) std::sqrt(num / (den + 1e-30))};
}

static std::vector<BlockQ8_0> make_q8_0_matrix(int N, int K, std::mt19937 & rng, float scale = 0.08f) {
    std::uniform_real_distribution<float> ud(-scale, scale);
    std::vector<BlockQ8_0> out((size_t) N * (K / 32));
    for (size_t b = 0; b < out.size(); ++b) {
        float vals[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) { vals[i] = ud(rng); amax = std::max(amax, std::fabs(vals[i])); }
        float d = amax / 127.0f;
        out[b].d_f16 = __half_as_ushort(__float2half(d));
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::lrintf(vals[i] * id);
            out[b].qs[i] = (int8_t) std::max(-127, std::min(127, q));
        }
    }
    return out;
}

static void cpu_q8_0_gemv(const std::vector<BlockQ8_0> & W, const std::vector<float> & x,
                          std::vector<float> & y, int N, int K, float relu_clamp = 0.0f, bool accumulate = false) {
    const int nb = K / 32;
    if (!accumulate) y.assign(N, 0.0f);
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const BlockQ8_0 & blk = W[(size_t) r * nb + b];
            float d = __half2float(__ushort_as_half(blk.d_f16));
            double bs = 0.0;
            for (int i = 0; i < 32; ++i) bs += (double) blk.qs[i] * x[b * 32 + i];
            acc += (double) d * bs;
        }
        float v = (float) acc;
        if (relu_clamp > 0.0f) v = cpu_soft_relu_sqr(v, relu_clamp);
        if (accumulate) y[r] += v; else y[r] = v;
    }
}

static void cpu_rmsnorm(const std::vector<float> & x, const std::vector<float> & w,
                        std::vector<float> & out, float eps) {
    double ss = 0.0;
    for (float v : x) ss += (double) v * v;
    float inv = 1.0f / std::sqrt((float)(ss / x.size()) + eps);
    out.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = x[i] * inv * w[i];
}

[[maybe_unused]] static void cpu_layernorm(const std::vector<float> & x, const std::vector<float> & w,
                          const std::vector<float> & b, std::vector<float> & out, float eps) {
    double m = 0.0, s2 = 0.0;
    for (float v : x) m += v;
    m /= x.size();
    for (float v : x) { double d = v - m; s2 += d * d; }
    float inv = 1.0f / std::sqrt((float)(s2 / x.size()) + eps);
    out.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) out[i] = ((float)(x[i] - m) * inv) * w[i] + b[i];
}

static void cpu_hc_read_rmsnorm(const std::vector<float> & streams, const std::vector<float> & hr,
                                const std::vector<float> & nw, std::vector<float> & out, int D, float eps) {
    std::vector<float> mix(D);
    for (int i = 0; i < D; ++i)
        mix[i] = hr[0] * streams[i] + hr[1] * streams[D + i] + hr[2] * streams[2 * D + i];
    cpu_rmsnorm(mix, nw, out, eps);
}

static void cpu_hc_write(std::vector<float> & streams, const std::vector<float> & hm,
                         const std::vector<float> & hw, const std::vector<float> & y, int D) {
    std::vector<float> next(3 * D);
    for (int i = 0; i < D; ++i) {
        float s0 = streams[i], s1 = streams[D + i], s2 = streams[2 * D + i], yi = y[i];
        next[i]         = hm[0]*s0 + hm[1]*s1 + hm[2]*s2 + hw[0]*yi;
        next[D + i]     = hm[3]*s0 + hm[4]*s1 + hm[5]*s2 + hw[1]*yi;
        next[2 * D + i] = hm[6]*s0 + hm[7]*s1 + hm[8]*s2 + hw[2]*yi;
    }
    streams.swap(next);
}

static void cpu_mxfp4_moe(const std::vector<BlockMxfp4> & W_up, const std::vector<BlockMxfp4> & W_dn,
                          const std::vector<float> & latent, const std::vector<int32_t> & ids,
                          const std::vector<float> & weights, std::vector<float> & out,
                          int top_k, int D_lat, int F_exp, float clamp) {
    out.assign(D_lat, 0.0f);
    const int nb_up = D_lat / 32, nb_dn = F_exp / 32;
    std::vector<float> hid(F_exp);
    for (int k = 0; k < top_k; ++k) {
        int e = ids[k];
        float wk = weights[k];
        for (int r = 0; r < F_exp; ++r) {
            double acc = 0.0;
            for (int b = 0; b < nb_up; ++b) {
                const BlockMxfp4 & blk = W_up[((size_t) e * F_exp + r) * nb_up + b];
                float d = cpu_e8m0_to_fp32_half(blk.e);
                double bs = 0.0;
                for (int i = 0; i < 16; ++i) {
                    bs += (double) K_E2M1_X2[blk.qs[i] & 0x0F] * latent[b * 32 + i];
                    bs += (double) K_E2M1_X2[blk.qs[i] >> 4]   * latent[b * 32 + 16 + i];
                }
                acc += (double) d * bs;
            }
            hid[r] = cpu_soft_relu_sqr((float) acc, clamp);
        }
        for (int r = 0; r < D_lat; ++r) {
            double acc = 0.0;
            for (int b = 0; b < nb_dn; ++b) {
                const BlockMxfp4 & blk = W_dn[((size_t) e * D_lat + r) * nb_dn + b];
                float d = cpu_e8m0_to_fp32_half(blk.e);
                double bs = 0.0;
                for (int i = 0; i < 16; ++i) {
                    bs += (double) K_E2M1_X2[blk.qs[i] & 0x0F] * hid[b * 32 + i];
                    bs += (double) K_E2M1_X2[blk.qs[i] >> 4]   * hid[b * 32 + 16 + i];
                }
                acc += (double) d * bs;
            }
            out[r] += wk * (float) acc;
        }
    }
}

static void cpu_gdp_step(const std::vector<float> & qkv_in, std::vector<float> & conv_state,
                         const std::vector<float> & conv_w, const std::vector<float> & alpha_raw,
                         const std::vector<float> & dt_b, const std::vector<float> & ssm_a,
                         const std::vector<float> & beta_raw, const std::vector<float> & gate_in,
                         const std::vector<float> & ssm_norm, std::vector<float> & state,
                         std::vector<float> & out, int H, float rms_eps) {
    const int d_k = 128, d_v = 64, n_k = 3;
    const int C = H * (d_k + n_k * (d_k + d_v));
    std::vector<float> mixed(C);
    for (int c = 0; c < C; ++c) {
        float s0 = conv_state[c*3+0], s1 = conv_state[c*3+1], s2 = conv_state[c*3+2], cur = qkv_in[c];
        float acc = s0*conv_w[c*4+0] + s1*conv_w[c*4+1] + s2*conv_w[c*4+2] + cur*conv_w[c*4+3];
        conv_state[c*3+0] = s1; conv_state[c*3+1] = s2; conv_state[c*3+2] = cur;
        mixed[c] = cpu_silu(acc);
    }
    const int q_off = 0, k_off = H * d_k, v_off = k_off + n_k * H * d_k;
    out.resize(H * d_v);
    for (int h = 0; h < H; ++h) {
        double g = -std::exp((double) ssm_a[h]) * cpu_softplus(alpha_raw[h] + dt_b[h]);
        float decay = (float) std::exp(g);
        float * S = &state[(size_t) h * d_v * d_k];
        for (int i = 0; i < d_v * d_k; ++i) S[i] *= decay;

        for (int step = 0; step < n_k; ++step) {
            const float * kp = &mixed[k_off + (step * H + h) * d_k];
            const float * vp = &mixed[v_off + (step * H + h) * d_v];
            float beta = cpu_sigmoid(beta_raw[step * H + h]);
            double kn = 0.0;
            for (int j = 0; j < d_k; ++j) kn += (double) kp[j] * kp[j];
            float ik = 1.0f / std::sqrt((float) kn + 1e-6f);
            for (int i = 0; i < d_v; ++i) {
                double dot = 0.0;
                for (int j = 0; j < d_k; ++j) dot += (double) S[i * d_k + j] * (kp[j] * ik);
                float delta = beta * (vp[i] - (float) dot);
                for (int j = 0; j < d_k; ++j) S[i * d_k + j] += delta * (kp[j] * ik);
            }
        }
        const float * qp = &mixed[q_off + h * d_k];
        double qn = 0.0;
        for (int j = 0; j < d_k; ++j) qn += (double) qp[j] * qp[j];
        float iq = 1.0f / std::sqrt((float) qn + 1e-6f);
        float qs = 1.0f / std::sqrt((float) d_k);
        std::vector<float> y(d_v);
        double ss = 0.0;
        for (int i = 0; i < d_v; ++i) {
            double dot = 0.0;
            for (int j = 0; j < d_k; ++j) dot += (double) S[i * d_k + j] * (qp[j] * iq * qs);
            y[i] = (float) dot * cpu_silu(gate_in[h * d_v + i]);
            ss += (double) y[i] * y[i];
        }
        float ir = 1.0f / std::sqrt((float)(ss / d_v) + rms_eps);
        for (int i = 0; i < d_v; ++i) out[h * d_v + i] = y[i] * ir * ssm_norm[h * d_v + i];
    }
}

// ---------------- Test 1: MXFP4 Reference vs Fast Repacked Q8_1/__dp4a + Benchmark ----------------
static bool test_mxfp4_and_bench() {
    std::printf("\n=== [1] MXFP4 LatentMoE: Accuracy + L2-Cold Volta Microbenchmark ===\n");
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> e_dist(124, 130);
    std::uniform_int_distribution<int> q_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-0.5f, 0.5f);

    const int n_exp = 32, top_k = 10, D_lat = 768;
    const float clamp = 16.0f;

    // L2 flush buffer (32 MB > V100 6 MB L2)
    uint32_t * d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, 32 * 1024 * 1024));

    auto run_shape = [&](int F_exp, const char * label) -> bool {
        const size_t up_blks = (size_t) n_exp * F_exp * (D_lat / 32);
        const size_t dn_blks = (size_t) n_exp * D_lat * (F_exp / 32);
        std::vector<BlockMxfp4> h_up(up_blks), h_dn(dn_blks);
        for (auto & b : h_up) { b.e = (uint8_t) e_dist(rng); for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t) q_dist(rng); }
        for (auto & b : h_dn) { b.e = (uint8_t) e_dist(rng); for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t) q_dist(rng); }

        std::vector<uint4> h_up_qs(up_blks), h_dn_qs(dn_blks);
        std::vector<uint8_t> h_up_e(up_blks), h_dn_e(dn_blks);
        repack_mxfp4_host(h_up.data(), h_up_qs.data(), h_up_e.data(), up_blks);
        repack_mxfp4_host(h_dn.data(), h_dn_qs.data(), h_dn_e.data(), dn_blks);

        std::vector<float> h_lat(D_lat), h_w(top_k);
        for (float & v : h_lat) v = f_dist(rng);
        std::vector<int32_t> h_ids(top_k);
        for (int k = 0; k < top_k; ++k) { h_ids[k] = (k * 3 + 1) % n_exp; h_w[k] = 0.05f + 0.02f * k; }

        std::vector<float> ref_out;
        cpu_mxfp4_moe(h_up, h_dn, h_lat, h_ids, h_w, ref_out, top_k, D_lat, F_exp, clamp);

        BlockMxfp4 * d_up = nullptr, * d_dn = nullptr;
        uint4 * d_up_qs = nullptr, * d_dn_qs = nullptr;
        uint8_t * d_up_e = nullptr, * d_dn_e = nullptr;
        float * d_lat = nullptr, * d_w = nullptr, * d_hid = nullptr, * d_out_ref = nullptr, * d_out_fast = nullptr;
        int32_t * d_ids = nullptr;
        BlockQ8_1 * d_qh = nullptr;

        CUDA_CHECK(cudaMalloc(&d_up, up_blks * sizeof(BlockMxfp4)));
        CUDA_CHECK(cudaMalloc(&d_dn, dn_blks * sizeof(BlockMxfp4)));
        CUDA_CHECK(cudaMalloc(&d_up_qs, up_blks * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_up_e, up_blks));
        CUDA_CHECK(cudaMalloc(&d_dn_qs, dn_blks * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_dn_e, dn_blks));
        CUDA_CHECK(cudaMalloc(&d_lat, D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_ids, top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_w, top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_hid, (size_t) top_k * F_exp * 4));
        CUDA_CHECK(cudaMalloc(&d_qh, (size_t) top_k * (F_exp / 32) * sizeof(BlockQ8_1)));
        CUDA_CHECK(cudaMalloc(&d_out_ref, D_lat * 4));
        float * d_part_fast = nullptr; CUDA_CHECK(cudaMalloc(&d_part_fast, (size_t) top_k * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_out_fast, D_lat * 4));

        CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), up_blks * sizeof(BlockMxfp4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dn, h_dn.data(), dn_blks * sizeof(BlockMxfp4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_up_qs, h_up_qs.data(), up_blks * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_up_e, h_up_e.data(), up_blks, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dn_qs, h_dn_qs.data(), dn_blks * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dn_e, h_dn_e.data(), dn_blks, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lat, h_lat.data(), D_lat * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), top_k * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), top_k * 4, cudaMemcpyHostToDevice));

        // Verify both reference FP32 and fast repacked Q8_1/__dp4a
        launch_mxfp4_moe_up_act(d_up, d_lat, d_ids, d_hid, top_k, D_lat, F_exp, clamp, 0);
        launch_mxfp4_moe_down_accum(d_dn, d_hid, d_ids, d_w, d_out_ref, top_k, D_lat, F_exp, 0);

        launch_mxfp4_repacked_moe_up_q8(d_up_qs, d_up_e, d_lat, d_ids, d_qh, d_out_fast, top_k, F_exp, clamp, 0);
        launch_mxfp4_repacked_moe_down_accum(d_dn_qs, d_dn_e, d_qh, d_ids, d_w, d_part_fast, d_out_fast, top_k, D_lat, F_exp, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_ref(D_lat), got_fast(D_lat);
        CUDA_CHECK(cudaMemcpy(got_ref.data(), d_out_ref, D_lat * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_fast.data(), d_out_fast, D_lat * 4, cudaMemcpyDeviceToHost));
        ErrStats e_ref = compare_vec(got_ref, ref_out);
        ErrStats e_fast = compare_vec(got_fast, ref_out);

        // L2-cold timing (50 iterations)
        const int iters = 50;
        cudaEvent_t t0, t1;
        CUDA_CHECK(cudaEventCreate(&t0));
        CUDA_CHECK(cudaEventCreate(&t1));

        float ref_ms = 0.0f, fast_ms = 0.0f;
        for (int it = 0; it < iters; ++it) {
            CUDA_CHECK(cudaMemsetAsync(d_flush, it & 0xFF, 32 * 1024 * 1024, 0));
            CUDA_CHECK(cudaEventRecord(t0, 0));
            launch_mxfp4_moe_up_act(d_up, d_lat, d_ids, d_hid, top_k, D_lat, F_exp, clamp, 0);
            launch_mxfp4_moe_down_accum(d_dn, d_hid, d_ids, d_w, d_out_ref, top_k, D_lat, F_exp, 0);
            CUDA_CHECK(cudaEventRecord(t1, 0));
            CUDA_CHECK(cudaEventSynchronize(t1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
            ref_ms += ms;
        }
        for (int it = 0; it < iters; ++it) {
            CUDA_CHECK(cudaMemsetAsync(d_flush, it & 0xFF, 32 * 1024 * 1024, 0));
            CUDA_CHECK(cudaEventRecord(t0, 0));
            launch_mxfp4_repacked_moe_up_q8(d_up_qs, d_up_e, d_lat, d_ids, d_qh, d_out_fast, top_k, F_exp, clamp, 0);
            launch_mxfp4_repacked_moe_down_accum(d_dn_qs, d_dn_e, d_qh, d_ids, d_w, d_part_fast, d_out_fast, top_k, D_lat, F_exp, 0);
            CUDA_CHECK(cudaEventRecord(t1, 0));
            CUDA_CHECK(cudaEventSynchronize(t1));
            float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
            fast_ms += ms;
        }

        double bytes = 2.0 * (double) top_k * F_exp * (D_lat / 32) * 17.0;
        double ref_us = (ref_ms / iters) * 1000.0;
        double fast_us = (fast_ms / iters) * 1000.0;
        double ref_gbs = (bytes / 1e9) / (ref_us / 1e6);
        double fast_gbs = (bytes / 1e9) / (fast_us / 1e6);

        std::printf("  [%s] FP32-ref: err(max=%.2e, rel=%.2e) | %.2f us | %.1f GB/s\n",
                    label, e_ref.max_abs, e_ref.rel_l2, ref_us, ref_gbs);
        std::printf("  [%s] Q8_1+dp4a: err(max=%.2e, rel=%.2e) | %.2f us | %.1f GB/s (%.2fx speedup)\n",
                    label, e_fast.max_abs, e_fast.rel_l2, fast_us, fast_gbs, ref_us / fast_us);

        CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
        CUDA_CHECK(cudaFree(d_up)); CUDA_CHECK(cudaFree(d_dn));
        CUDA_CHECK(cudaFree(d_up_qs)); CUDA_CHECK(cudaFree(d_up_e));
        CUDA_CHECK(cudaFree(d_dn_qs)); CUDA_CHECK(cudaFree(d_dn_e));
        CUDA_CHECK(cudaFree(d_lat)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_hid)); CUDA_CHECK(cudaFree(d_qh));
        CUDA_CHECK(cudaFree(d_out_ref)); CUDA_CHECK(cudaFree(d_part_fast)); CUDA_CHECK(cudaFree(d_out_fast));
        return (e_ref.rel_l2 < 1e-4f && e_fast.rel_l2 < 1.5e-2f);
    };

    bool ok1 = run_shape(4096, "Full F=4096");
    bool ok2 = run_shape(2048, "TP=2 F=2048");
    CUDA_CHECK(cudaFree(d_flush));
    return ok1 && ok2;
}

// ---------------- Test 2: Q8_0 GEMV + Embed + Vocab Argmax ----------------
static bool test_q8_0_ops() {
    std::printf("\n=== [2] Q8_0 GEMV + Embed Lookup + Vocab Argmax ===\n");
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    const int N = 3072, K = 3072;
    auto h_W = make_q8_0_matrix(N, K, rng, 0.05f);
    std::vector<float> h_x(K), ref_y, ref_y_act;
    for (float & v : h_x) v = ud(rng);
    cpu_q8_0_gemv(h_W, h_x, ref_y, N, K, 0.0f, false);
    cpu_q8_0_gemv(h_W, h_x, ref_y_act, N, K, 16.0f, false);

    BlockQ8_0 * d_W = nullptr; float * d_x = nullptr, * d_y = nullptr, * d_bvals = nullptr, * d_val = nullptr;
    int32_t * d_bids = nullptr, * d_id = nullptr;
    CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(BlockQ8_0)));
    CUDA_CHECK(cudaMalloc(&d_x, K * 4));
    CUDA_CHECK(cudaMalloc(&d_y, N * 4));
    CUDA_CHECK(cudaMalloc(&d_bvals, 512 * 4));
    CUDA_CHECK(cudaMalloc(&d_bids, 512 * 4));
    CUDA_CHECK(cudaMalloc(&d_val, 4));
    CUDA_CHECK(cudaMalloc(&d_id, 4));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * 4, cudaMemcpyHostToDevice));

    launch_q8_0_gemv_f32(d_W, d_x, d_y, N, K, 0.0f, false, 0);
    std::vector<float> got_y(N);
    CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, N * 4, cudaMemcpyDeviceToHost));
    ErrStats e1 = compare_vec(got_y, ref_y);

    launch_q8_0_gemv_f32(d_W, d_x, d_y, N, K, 16.0f, false, 0);
    CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, N * 4, cudaMemcpyDeviceToHost));
    ErrStats e2 = compare_vec(got_y, ref_y_act);

    // Embed lookup (row 123)
    launch_q8_0_embed_lookup(d_W, 123, d_y, K, 0);
    std::vector<float> got_emb(K), ref_emb(K);
    CUDA_CHECK(cudaMemcpy(got_emb.data(), d_y, K * 4, cudaMemcpyDeviceToHost));
    for (int b = 0; b < K / 32; ++b) {
        const auto & blk = h_W[(size_t) 123 * (K / 32) + b];
        float d = __half2float(__ushort_as_half(blk.d_f16));
        for (int i = 0; i < 32; ++i) ref_emb[b * 32 + i] = d * blk.qs[i];
    }
    ErrStats e3 = compare_vec(got_emb, ref_emb);

    // Vocab argmax
    launch_q8_0_vocab_argmax(d_W, d_x, d_bvals, d_bids, d_val, d_id, N, K, 131072, 0);
    int32_t got_id = -1;
    CUDA_CHECK(cudaMemcpy(&got_id, d_id, 4, cudaMemcpyDeviceToHost));
    int best_r = (int)(std::max_element(ref_y.begin(), ref_y.end()) - ref_y.begin()) + 131072;

    std::printf("  Q8_0 GEMV linear:  max_abs=%.3e rel_l2=%.3e\n", e1.max_abs, e1.rel_l2);
    std::printf("  Q8_0 GEMV clamp16: max_abs=%.3e rel_l2=%.3e\n", e2.max_abs, e2.rel_l2);
    std::printf("  Q8_0 Embed lookup: max_abs=%.3e rel_l2=%.3e\n", e3.max_abs, e3.rel_l2);
    std::printf("  Q8_0 Vocab argmax: got=%d expected=%d (%s)\n", got_id, best_r, got_id == best_r ? "EXACT" : "DIFF");

    CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_bvals)); CUDA_CHECK(cudaFree(d_bids)); CUDA_CHECK(cudaFree(d_val)); CUDA_CHECK(cudaFree(d_id));
    return e1.rel_l2 < 1.5e-2f && e2.rel_l2 < 1.5e-2f && e3.max_abs < 1e-6f && got_id == best_r;
}

// ---------------- Test 3: DeepSeek Lightning Indexer DSA + NoPE MQA (Dense + Sparse 4096->2048) ----------------
static bool test_dsa_mqa() {
    std::printf("\n=== [3] DeepSeek Lightning Indexer DSA + NoPE MQA (Dense & Sparse 4096->2048) ===\n");
    std::mt19937 rng(303);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    const int H_q = 8, d_head = 256, n_idx_h = 4, d_idx = 128, top_k = 2048;
    const int n_kv = 4096;

    std::vector<float> h_Q(H_q * d_head), h_idx_q(n_idx_h * d_idx), h_idx_proj(n_idx_h);
    for (float & v : h_Q) v = ud(rng);
    for (float & v : h_idx_q) v = ud(rng);
    for (float & v : h_idx_proj) v = ud(rng) + 0.5f;

    std::vector<half> h_K((size_t) n_kv * d_head), h_V((size_t) n_kv * d_head), h_iK((size_t) n_kv * d_idx);
    for (auto & v : h_K) v = __float2half(ud(rng));
    for (auto & v : h_V) v = __float2half(ud(rng));
    for (auto & v : h_iK) v = __float2half(ud(rng));

    // CPU reference indexer scores
    const float idx_scale = 1.0f / std::sqrt((float)(n_idx_h * d_idx));
    std::vector<float> ref_scores(n_kv);
    for (int t = 0; t < n_kv; ++t) {
        float s = 0.0f;
        for (int h = 0; h < n_idx_h; ++h) {
            float dot = 0.0f;
            for (int j = 0; j < d_idx; ++j)
                dot += h_idx_q[h * d_idx + j] * __half2float(h_iK[(size_t) t * d_idx + j]);
            s += h_idx_proj[h] * std::max(0.0f, dot);
        }
        ref_scores[t] = s * idx_scale;
    }

    // CPU reference top-2048 indices
    std::vector<int32_t> order(n_kv);
    std::iota(order.begin(), order.end(), 0);
    std::nth_element(order.begin(), order.begin() + top_k, order.end(),
                     [&](int a, int b) { return ref_scores[a] > ref_scores[b]; });
    std::vector<int32_t> ref_top(order.begin(), order.begin() + top_k);

    auto cpu_mqa = [&](const std::vector<int32_t> * idxs, int n_att) {
        std::vector<float> out(H_q * d_head, 0.0f);
        float sc = 1.0f / std::sqrt((float) d_head);
        for (int h = 0; h < H_q; ++h) {
            std::vector<double> logits(n_att);
            double mx = -1e300;
            for (int i = 0; i < n_att; ++i) {
                int pos = idxs ? (*idxs)[i] : i;
                double d = 0.0;
                for (int j = 0; j < d_head; ++j) d += (double) h_Q[h * d_head + j] * __half2float(h_K[(size_t) pos * d_head + j]);
                logits[i] = d * sc;
                if (logits[i] > mx) mx = logits[i];
            }
            double sum = 0.0;
            for (int i = 0; i < n_att; ++i) { logits[i] = std::exp(logits[i] - mx); sum += logits[i]; }
            for (int i = 0; i < n_att; ++i) {
                int pos = idxs ? (*idxs)[i] : i;
                double p = logits[i] / sum;
                for (int j = 0; j < d_head; ++j) out[h * d_head + j] += (float)(p * __half2float(h_V[(size_t) pos * d_head + j]));
            }
        }
        return out;
    };

    std::vector<float> ref_dense  = cpu_mqa(nullptr, 256);
    std::vector<float> ref_sparse = cpu_mqa(&ref_top, top_k);

    float * d_Q = nullptr, * d_iq = nullptr, * d_ip = nullptr, * d_sc = nullptr, * d_out = nullptr;
    half * d_K = nullptr, * d_V = nullptr, * d_iK = nullptr;
    int32_t * d_top = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, H_q * d_head * 4));
    CUDA_CHECK(cudaMalloc(&d_iq, n_idx_h * d_idx * 4));
    CUDA_CHECK(cudaMalloc(&d_ip, n_idx_h * 4));
    CUDA_CHECK(cudaMalloc(&d_sc, n_kv * 4));
    CUDA_CHECK(cudaMalloc(&d_out, H_q * d_head * 4));
    CUDA_CHECK(cudaMalloc(&d_K, h_K.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_V, h_V.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_iK, h_iK.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_top, top_k * 4));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), H_q * d_head * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iq, h_idx_q.data(), n_idx_h * d_idx * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ip, h_idx_proj.data(), n_idx_h * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), h_K.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), h_V.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iK, h_iK.data(), h_iK.size() * 2, cudaMemcpyHostToDevice));

    // Dense check (n_kv=256)
    launch_nope_mqa_decode(d_Q, d_K, d_V, nullptr, d_out, H_q, d_head, 256, 0);
    std::vector<float> got_dense(H_q * d_head);
    CUDA_CHECK(cudaMemcpy(got_dense.data(), d_out, got_dense.size() * 4, cudaMemcpyDeviceToHost));
    ErrStats e_dense = compare_vec(got_dense, ref_dense);

    // Sparse check (n_kv=4096 -> top_k=2048)
    launch_lightning_indexer_scores(d_iq, d_iK, d_ip, d_sc, n_kv, n_idx_h, d_idx, 0);
    launch_indexer_topk(d_sc, d_top, n_kv, top_k, 0);
    launch_nope_mqa_decode(d_Q, d_K, d_V, d_top, d_out, H_q, d_head, top_k, 0);

    std::vector<float> got_scores(n_kv), got_sparse(H_q * d_head);
    CUDA_CHECK(cudaMemcpy(got_scores.data(), d_sc, n_kv * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_sparse.data(), d_out, got_sparse.size() * 4, cudaMemcpyDeviceToHost));
    ErrStats e_sc = compare_vec(got_scores, ref_scores);
    ErrStats e_sp = compare_vec(got_sparse, ref_sparse);

    // Microbenchmark sparse DSA (n_kv=4096 -> top_k=2048)
    cudaEvent_t t0, t1; CUDA_CHECK(cudaEventCreate(&t0)); CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0, 0));
    for (int it = 0; it < 50; ++it) {
        launch_lightning_indexer_scores(d_iq, d_iK, d_ip, d_sc, n_kv, n_idx_h, d_idx, 0);
        launch_indexer_topk(d_sc, d_top, n_kv, top_k, 0);
        launch_nope_mqa_decode(d_Q, d_K, d_V, d_top, d_out, H_q, d_head, top_k, 0);
    }
    CUDA_CHECK(cudaEventRecord(t1, 0)); CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

    std::printf("  Dense MQA (256):    max_abs=%.3e rel_l2=%.3e\n", e_dense.max_abs, e_dense.rel_l2);
    std::printf("  Indexer scores:     max_abs=%.3e rel_l2=%.3e\n", e_sc.max_abs, e_sc.rel_l2);
    std::printf("  Sparse DSA (4096->2048): max_abs=%.3e rel_l2=%.3e | %.2f us/layer\n",
                e_sp.max_abs, e_sp.rel_l2, (ms / 50.0f) * 1000.0f);

    CUDA_CHECK(cudaEventDestroy(t0)); CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(d_Q)); CUDA_CHECK(cudaFree(d_iq)); CUDA_CHECK(cudaFree(d_ip));
    CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_K)); CUDA_CHECK(cudaFree(d_V)); CUDA_CHECK(cudaFree(d_iK)); CUDA_CHECK(cudaFree(d_top));
    return e_dense.rel_l2 < 1e-4f && e_sc.rel_l2 < 1e-4f && e_sp.rel_l2 < 2e-3f;
}

// ---------------- Test 4: Full Single-Layer Forward Passes for ALL 4 Layer Types ----------------
static bool test_four_layer_types() {
    std::printf("\n=== [4] Full Single-Layer Forward Pass Parity (All 4 Layer Types on GPU 0) ===\n");
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
    std::uniform_int_distribution<int> e_dist(124, 128);
    std::uniform_int_distribution<int> q_dist(0, 255);

    const int D = 256; // Compact D (multiple of 32) for fast CPU FP32 reference, exact real head/MoE formulas!
    const int H_gdp = 4, H_mqa = 4, d_mqa = 256;
    const int F_dense = 512, n_exp = 16, top_k = 4, D_lat = 768, F_exp = 256, F_sh = 256;
    const float eps = 1e-5f, clamp = 16.0f;

    auto rand_vec = [&](int n, float sc = 0.25f) {
        std::vector<float> v(n);
        for (float & x : v) x = ud(rng) * (sc / 0.25f);
        return v;
    };

    bool all_ok = true;
    const LayerKind kinds[4] = { LayerKind::GDP_DENSE, LayerKind::GDP_ONLY, LayerKind::DSA_MOE, LayerKind::GDP_MOE };
    const char * names[4]    = { "GDP_DENSE", "GDP_ONLY", "DSA_MOE", "GDP_MOE" };

    for (int ki = 0; ki < 4; ++ki) {
        LayerKind kind = kinds[ki];
        const bool is_gdp = (kind != LayerKind::DSA_MOE);
        const bool is_moe = (kind == LayerKind::DSA_MOE || kind == LayerKind::GDP_MOE);

        std::vector<float> h_streams_cpu = rand_vec(3 * D);
        std::vector<float> hc_ar = {0.5f, 0.3f, 0.2f}, hc_aw = {0.4f, 0.3f, 0.3f};
        std::vector<float> hc_am = {0.8f, 0.1f, 0.1f, 0.1f, 0.8f, 0.1f, 0.1f, 0.1f, 0.8f};
        std::vector<float> hc_fr = {0.3f, 0.4f, 0.3f}, hc_fw = {0.3f, 0.4f, 0.3f};
        std::vector<float> hc_fm = {0.85f, 0.05f, 0.1f, 0.05f, 0.85f, 0.1f, 0.1f, 0.05f, 0.85f};
        std::vector<float> hc_mr = {0.2f, 0.5f, 0.3f};
        std::vector<float> attn_nw = rand_vec(D, 1.0f), ffn_nw = rand_vec(D, 1.0f);
        std::vector<float> pre_nw = rand_vec(D, 1.0f), routed_nw = rand_vec(D_lat, 1.0f);
        for (float & v : attn_nw) v = 1.0f + 0.1f * v;
        for (float & v : ffn_nw) v = 1.0f + 0.1f * v;
        for (float & v : pre_nw) v = 1.0f + 0.1f * v;
        for (float & v : routed_nw) v = 1.0f + 0.1f * v;

        // Upload streams & HC weights
        float * d_streams, * d_cur, * d_sc, * d_sub;
        float * d_ar, * d_aw, * d_am, * d_fr, * d_fw, * d_fm, * d_mr, * d_anw, * d_fnw, * d_pnw, * d_rnw;
        CUDA_CHECK(cudaMalloc(&d_streams, 3 * D * 4));
        CUDA_CHECK(cudaMalloc(&d_cur, D * 4)); CUDA_CHECK(cudaMalloc(&d_sc, D * 4)); CUDA_CHECK(cudaMalloc(&d_sub, D * 4));
        CUDA_CHECK(cudaMalloc(&d_ar, 12)); CUDA_CHECK(cudaMalloc(&d_aw, 12)); CUDA_CHECK(cudaMalloc(&d_am, 36));
        CUDA_CHECK(cudaMalloc(&d_fr, 12)); CUDA_CHECK(cudaMalloc(&d_fw, 12)); CUDA_CHECK(cudaMalloc(&d_fm, 36));
        CUDA_CHECK(cudaMalloc(&d_mr, 12));
        CUDA_CHECK(cudaMalloc(&d_anw, D*4)); CUDA_CHECK(cudaMalloc(&d_fnw, D*4));
        CUDA_CHECK(cudaMalloc(&d_pnw, D*4)); CUDA_CHECK(cudaMalloc(&d_rnw, D_lat*4));

        CUDA_CHECK(cudaMemcpy(d_streams, h_streams_cpu.data(), 3 * D * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ar, hc_ar.data(), 12, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_aw, hc_aw.data(), 12, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_am, hc_am.data(), 36, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fr, hc_fr.data(), 12, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fw, hc_fw.data(), 12, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fm, hc_fm.data(), 36, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mr, hc_mr.data(), 12, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_anw, attn_nw.data(), D*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_fnw, ffn_nw.data(), D*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pnw, pre_nw.data(), D*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rnw, routed_nw.data(), D_lat*4, cudaMemcpyHostToDevice));

        // 1. Pre-attn HC reads (shortcut MoE BEFORE attn write!)
        std::vector<float> cur_cpu, sc_cpu, sub_cpu;
        cpu_hc_read_rmsnorm(h_streams_cpu, hc_ar, attn_nw, cur_cpu, D, eps);
        launch_hc_read_rmsnorm(d_streams, d_ar, d_anw, d_cur, D, eps, 0);
        if (is_moe) {
            cpu_hc_read_rmsnorm(h_streams_cpu, hc_mr, pre_nw, sc_cpu, D, eps);
            launch_hc_read_rmsnorm(d_streams, d_mr, d_pnw, d_sc, D, eps, 0);
        }

        // 2. Attention or GDP sublayer
        if (is_gdp) {
            const int C = H_gdp * (128 + 3 * (128 + 64));
            auto wq = make_q8_0_matrix(H_gdp * 128, D, rng);
            auto wk = make_q8_0_matrix(3 * H_gdp * 128, D, rng);
            auto wv = make_q8_0_matrix(3 * H_gdp * 64, D, rng);
            auto wg = make_q8_0_matrix(H_gdp * 64, D, rng);
            auto wa = make_q8_0_matrix(H_gdp, D, rng);
            auto wb = make_q8_0_matrix(3 * H_gdp, D, rng);
            auto wo = make_q8_0_matrix(D, H_gdp * 64, rng);
            auto cw = rand_vec(C * 4, 0.3f), a = rand_vec(H_gdp, 0.2f), dtb = rand_vec(H_gdp, 0.2f), sn = rand_vec(H_gdp * 64, 1.0f);
            std::vector<float> cstate(C * 3, 0.0f), sstate(H_gdp * 64 * 128, 0.0f);

            // CPU
            std::vector<float> q_c, k_c, v_c, g_c, al_c, be_c, qkv_c, gdp_out_c;
            cpu_q8_0_gemv(wq, cur_cpu, q_c, H_gdp*128, D);
            cpu_q8_0_gemv(wk, cur_cpu, k_c, 3*H_gdp*128, D);
            cpu_q8_0_gemv(wv, cur_cpu, v_c, 3*H_gdp*64, D);
            cpu_q8_0_gemv(wg, cur_cpu, g_c, H_gdp*64, D);
            cpu_q8_0_gemv(wa, cur_cpu, al_c, H_gdp, D);
            cpu_q8_0_gemv(wb, cur_cpu, be_c, 3*H_gdp, D);
            qkv_c.insert(qkv_c.end(), q_c.begin(), q_c.end());
            qkv_c.insert(qkv_c.end(), k_c.begin(), k_c.end());
            qkv_c.insert(qkv_c.end(), v_c.begin(), v_c.end());
            cpu_gdp_step(qkv_c, cstate, cw, al_c, dtb, a, be_c, g_c, sn, sstate, gdp_out_c, H_gdp, eps);
            cpu_q8_0_gemv(wo, gdp_out_c, sub_cpu, D, H_gdp * 64);

            // GPU
            BlockQ8_0 * dwq, * dwk, * dwv, * dwg, * dwa, * dwb, * dwo;
            float * dqkv, * dmix, * dg, * dal, * dbe, * dgo, * dcw, * da, * ddtb, * dsn, * dcs, * dss;
            CUDA_CHECK(cudaMalloc(&dwq, wq.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwq, wq.data(), wq.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwk, wk.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwk, wk.data(), wk.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwv, wv.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwv, wv.data(), wv.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwg, wg.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwg, wg.data(), wg.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwa, wa.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwa, wa.data(), wa.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwb, wb.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwb, wb.data(), wb.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwo, wo.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwo, wo.data(), wo.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dqkv, C*4)); CUDA_CHECK(cudaMalloc(&dmix, C*4));
            CUDA_CHECK(cudaMalloc(&dg, H_gdp*64*4)); CUDA_CHECK(cudaMalloc(&dal, H_gdp*4)); CUDA_CHECK(cudaMalloc(&dbe, 3*H_gdp*4));
            CUDA_CHECK(cudaMalloc(&dgo, H_gdp*64*4));
            CUDA_CHECK(cudaMalloc(&dcw, cw.size()*4)); CUDA_CHECK(cudaMemcpy(dcw, cw.data(), cw.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&da, a.size()*4)); CUDA_CHECK(cudaMemcpy(da, a.data(), a.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&ddtb, dtb.size()*4)); CUDA_CHECK(cudaMemcpy(ddtb, dtb.data(), dtb.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dsn, sn.size()*4)); CUDA_CHECK(cudaMemcpy(dsn, sn.data(), sn.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dcs, C*3*4)); CUDA_CHECK(cudaMemset(dcs, 0, C*3*4));
            CUDA_CHECK(cudaMalloc(&dss, H_gdp*64*128*4)); CUDA_CHECK(cudaMemset(dss, 0, H_gdp*64*128*4));

            launch_q8_0_gemv_f32(dwq, d_cur, dqkv, H_gdp*128, D, 0.0f, false, 0);
            launch_q8_0_gemv_f32(dwk, d_cur, dqkv + H_gdp*128, 3*H_gdp*128, D, 0.0f, false, 0);
            launch_q8_0_gemv_f32(dwv, d_cur, dqkv + 4*H_gdp*128, 3*H_gdp*64, D, 0.0f, false, 0);
            launch_q8_0_gemv_f32(dwg, d_cur, dg, H_gdp*64, D, 0.0f, false, 0);
            launch_q8_0_gemv_f32(dwa, d_cur, dal, H_gdp, D, 0.0f, false, 0);
            launch_q8_0_gemv_f32(dwb, d_cur, dbe, 3*H_gdp, D, 0.0f, false, 0);
            launch_gdp_decode_f32(dqkv, dcs, dcw, dmix, dal, ddtb, da, dbe, dg, dsn, dss, dgo, H_gdp, eps, 0);
            launch_q8_0_gemv_f32(dwo, dgo, d_sub, D, H_gdp*64, 0.0f, false, 0);

            CUDA_CHECK(cudaFree(dwq)); CUDA_CHECK(cudaFree(dwk)); CUDA_CHECK(cudaFree(dwv)); CUDA_CHECK(cudaFree(dwg));
            CUDA_CHECK(cudaFree(dwa)); CUDA_CHECK(cudaFree(dwb)); CUDA_CHECK(cudaFree(dwo));
            CUDA_CHECK(cudaFree(dqkv)); CUDA_CHECK(cudaFree(dmix)); CUDA_CHECK(cudaFree(dg));
            CUDA_CHECK(cudaFree(dal)); CUDA_CHECK(cudaFree(dbe)); CUDA_CHECK(cudaFree(dgo));
            CUDA_CHECK(cudaFree(dcw)); CUDA_CHECK(cudaFree(da)); CUDA_CHECK(cudaFree(ddtb));
            CUDA_CHECK(cudaFree(dsn)); CUDA_CHECK(cudaFree(dcs)); CUDA_CHECK(cudaFree(dss));
        } else {
            // DSA NoPE MQA with 16 cached tokens + current token at pos=16
            auto wq = make_q8_0_matrix(H_mqa * d_mqa, D, rng);
            auto wk = make_q8_0_matrix(d_mqa, D, rng);
            auto wv = make_q8_0_matrix(d_mqa, D, rng);
            auto wo = make_q8_0_matrix(D, H_mqa * d_mqa, rng);
            std::vector<half> h_kc(17 * d_mqa), h_vc(17 * d_mqa);
            for (int i = 0; i < 16 * d_mqa; ++i) { h_kc[i] = __float2half(ud(rng)); h_vc[i] = __float2half(ud(rng)); }

            std::vector<float> q_c, k_c, v_c, ao_c(H_mqa * d_mqa, 0.0f);
            cpu_q8_0_gemv(wq, cur_cpu, q_c, H_mqa * d_mqa, D);
            cpu_q8_0_gemv(wk, cur_cpu, k_c, d_mqa, D);
            cpu_q8_0_gemv(wv, cur_cpu, v_c, d_mqa, D);
            for (int j = 0; j < d_mqa; ++j) { h_kc[16*d_mqa + j] = __float2half(k_c[j]); h_vc[16*d_mqa + j] = __float2half(v_c[j]); }
            float sc = 1.0f / std::sqrt((float) d_mqa);
            for (int h = 0; h < H_mqa; ++h) {
                double ls[17], mx = -1e300, sum = 0.0;
                for (int t = 0; t < 17; ++t) {
                    double d = 0.0;
                    for (int j = 0; j < d_mqa; ++j) d += (double) q_c[h*d_mqa+j] * __half2float(h_kc[t*d_mqa+j]);
                    ls[t] = d * sc; mx = std::max(mx, ls[t]);
                }
                for (int t = 0; t < 17; ++t) { ls[t] = std::exp(ls[t] - mx); sum += ls[t]; }
                for (int t = 0; t < 17; ++t)
                    for (int j = 0; j < d_mqa; ++j) ao_c[h*d_mqa+j] += (float)((ls[t]/sum) * __half2float(h_vc[t*d_mqa+j]));
            }
            cpu_q8_0_gemv(wo, ao_c, sub_cpu, D, H_mqa * d_mqa);

            BlockQ8_0 * dwq, * dwk, * dwv, * dwo;
            float * dq, * dk, * dv, * dao;
            half * dkc, * dvc;
            CUDA_CHECK(cudaMalloc(&dwq, wq.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwq, wq.data(), wq.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwk, wk.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwk, wk.data(), wk.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwv, wv.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwv, wv.data(), wv.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwo, wo.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwo, wo.data(), wo.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dq, H_mqa*d_mqa*4)); CUDA_CHECK(cudaMalloc(&dk, d_mqa*4));
            CUDA_CHECK(cudaMalloc(&dv, d_mqa*4)); CUDA_CHECK(cudaMalloc(&dao, H_mqa*d_mqa*4));
            CUDA_CHECK(cudaMalloc(&dkc, 17*d_mqa*2)); CUDA_CHECK(cudaMemcpy(dkc, h_kc.data(), 16*d_mqa*2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dvc, 17*d_mqa*2)); CUDA_CHECK(cudaMemcpy(dvc, h_vc.data(), 16*d_mqa*2, cudaMemcpyHostToDevice));

            launch_q8_0_gemv_f32(dwq, d_cur, dq, H_mqa*d_mqa, D, 0.0f, false, 0);
            launch_q8_0_gemv_f32(dwk, d_cur, dk, d_mqa, D, 0.0f, false, 0);
            launch_q8_0_gemv_f32(dwv, d_cur, dv, d_mqa, D, 0.0f, false, 0);
            launch_kv_cache_append_f16(dk, dv, nullptr, dkc, dvc, nullptr, 16, d_mqa, 0, 0);
            launch_nope_mqa_decode(dq, dkc, dvc, nullptr, dao, H_mqa, d_mqa, 17, 0);
            launch_q8_0_gemv_f32(dwo, dao, d_sub, D, H_mqa*d_mqa, 0.0f, false, 0);

            CUDA_CHECK(cudaFree(dwq)); CUDA_CHECK(cudaFree(dwk)); CUDA_CHECK(cudaFree(dwv)); CUDA_CHECK(cudaFree(dwo));
            CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(dk)); CUDA_CHECK(cudaFree(dv)); CUDA_CHECK(cudaFree(dao));
            CUDA_CHECK(cudaFree(dkc)); CUDA_CHECK(cudaFree(dvc));
        }

        cpu_hc_write(h_streams_cpu, hc_am, hc_aw, sub_cpu, D);
        launch_hc_write(d_streams, d_am, d_aw, d_sub, D, 0);

        // 3. FFN / MoE sublayer (if not GDP_ONLY)
        if (kind == LayerKind::GDP_DENSE) {
            auto wu = make_q8_0_matrix(F_dense, D, rng);
            auto wd = make_q8_0_matrix(D, F_dense, rng);
            std::vector<float> fhid;
            cpu_hc_read_rmsnorm(h_streams_cpu, hc_fr, ffn_nw, cur_cpu, D, eps);
            cpu_q8_0_gemv(wu, cur_cpu, fhid, F_dense, D, clamp, false);
            cpu_q8_0_gemv(wd, fhid, sub_cpu, D, F_dense, 0.0f, false);
            cpu_hc_write(h_streams_cpu, hc_fm, hc_fw, sub_cpu, D);

            BlockQ8_0 * dwu, * dwd; float * dfh;
            CUDA_CHECK(cudaMalloc(&dwu, wu.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwu, wu.data(), wu.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwd, wd.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwd, wd.data(), wd.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dfh, F_dense*4));
            launch_hc_read_rmsnorm(d_streams, d_fr, d_fnw, d_cur, D, eps, 0);
            launch_q8_0_gemv_f32(dwu, d_cur, dfh, F_dense, D, clamp, false, 0);
            launch_q8_0_gemv_f32(dwd, dfh, d_sub, D, F_dense, 0.0f, false, 0);
            launch_hc_write(d_streams, d_fm, d_fw, d_sub, D, 0);
            CUDA_CHECK(cudaFree(dwu)); CUDA_CHECK(cudaFree(dwd)); CUDA_CHECK(cudaFree(dfh));
        } else if (is_moe) {
            auto wld = make_q8_0_matrix(D_lat, D, rng);
            auto wlu = make_q8_0_matrix(D, D_lat, rng);
            auto wsu = make_q8_0_matrix(F_sh, D, rng);
            auto wsd = make_q8_0_matrix(D, F_sh, rng);
            std::vector<BlockMxfp4> h_up((size_t) n_exp * F_exp * (D_lat / 32));
            std::vector<BlockMxfp4> h_dn((size_t) n_exp * D_lat * (F_exp / 32));
            for (auto & b : h_up) { b.e = (uint8_t) e_dist(rng); for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t) q_dist(rng); }
            for (auto & b : h_dn) { b.e = (uint8_t) e_dist(rng); for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t) q_dist(rng); }
            std::vector<uint4> uqs(h_up.size()), dqs(h_dn.size());
            std::vector<uint8_t> ue(h_up.size()), de(h_dn.size());
            repack_mxfp4_host(h_up.data(), uqs.data(), ue.data(), h_up.size());
            repack_mxfp4_host(h_dn.data(), dqs.data(), de.data(), h_dn.size());

            std::vector<int32_t> ids = {1, 4, 9, 13};
            std::vector<float> rw = {0.35f, 0.30f, 0.20f, 0.15f};

            // CPU
            std::vector<float> lat_c, lout_c, lnorm_c, sh_hid_c;
            cpu_hc_read_rmsnorm(h_streams_cpu, hc_fr, ffn_nw, cur_cpu, D, eps);
            cpu_q8_0_gemv(wld, sc_cpu, lat_c, D_lat, D);
            cpu_mxfp4_moe(h_up, h_dn, lat_c, ids, rw, lout_c, top_k, D_lat, F_exp, clamp);
            cpu_rmsnorm(lout_c, routed_nw, lnorm_c, eps);
            cpu_q8_0_gemv(wsu, cur_cpu, sh_hid_c, F_sh, D, clamp, false);
            cpu_q8_0_gemv(wsd, sh_hid_c, sub_cpu, D, F_sh, 0.0f, false);
            cpu_q8_0_gemv(wlu, lnorm_c, sub_cpu, D, D_lat, 0.0f, true);
            cpu_hc_write(h_streams_cpu, hc_fm, hc_fw, sub_cpu, D);

            // GPU
            BlockQ8_0 * dwld, * dwlu, * dwsu, * dwsd;
            uint4 * duqs, * ddqs; uint8_t * due, * dde;
            int32_t * dids; float * drw, * dlat, * dlout, * dsh;
            BlockQ8_1 * dqh;
            CUDA_CHECK(cudaMalloc(&dwld, wld.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwld, wld.data(), wld.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwlu, wlu.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwlu, wlu.data(), wlu.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwsu, wsu.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwsu, wsu.data(), wsu.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dwsd, wsd.size()*sizeof(BlockQ8_0))); CUDA_CHECK(cudaMemcpy(dwsd, wsd.data(), wsd.size()*sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&duqs, uqs.size()*sizeof(uint4))); CUDA_CHECK(cudaMemcpy(duqs, uqs.data(), uqs.size()*sizeof(uint4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&due, ue.size())); CUDA_CHECK(cudaMemcpy(due, ue.data(), ue.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&ddqs, dqs.size()*sizeof(uint4))); CUDA_CHECK(cudaMemcpy(ddqs, dqs.data(), dqs.size()*sizeof(uint4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dde, de.size())); CUDA_CHECK(cudaMemcpy(dde, de.data(), de.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dids, top_k*4)); CUDA_CHECK(cudaMemcpy(dids, ids.data(), top_k*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&drw, top_k*4)); CUDA_CHECK(cudaMemcpy(drw, rw.data(), top_k*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dlat, D_lat*4)); float * dpart = nullptr; CUDA_CHECK(cudaMalloc(&dpart, (size_t) top_k * D_lat * 4)); CUDA_CHECK(cudaMalloc(&dlout, D_lat*4));
            CUDA_CHECK(cudaMalloc(&dsh, F_sh*4));
            CUDA_CHECK(cudaMalloc(&dqh, (size_t) top_k * (F_exp / 32) * sizeof(BlockQ8_1)));

            launch_hc_read_rmsnorm(d_streams, d_fr, d_fnw, d_cur, D, eps, 0);
            launch_q8_0_gemv_f32(dwld, d_sc, dlat, D_lat, D, 0.0f, false, 0);
            launch_mxfp4_repacked_moe_up_q8(duqs, due, dlat, dids, dqh, dlout, top_k, F_exp, clamp, 0);
            launch_mxfp4_repacked_moe_down_accum(ddqs, dde, dqh, dids, drw, dpart, dlout, top_k, D_lat, F_exp, 0);
            launch_rmsnorm_f32(dlout, d_rnw, dlat, D_lat, eps, 0);
            launch_q8_0_gemv_f32(dwsu, d_cur, dsh, F_sh, D, clamp, false, 0);
            launch_q8_0_gemv_f32(dwsd, dsh, d_sub, D, F_sh, 0.0f, false, 0);
            launch_q8_0_gemv_f32(dwlu, dlat, d_sub, D, D_lat, 0.0f, true, 0);
            launch_hc_write(d_streams, d_fm, d_fw, d_sub, D, 0);

            CUDA_CHECK(cudaFree(dwld)); CUDA_CHECK(cudaFree(dwlu)); CUDA_CHECK(cudaFree(dwsu)); CUDA_CHECK(cudaFree(dwsd));
            CUDA_CHECK(cudaFree(duqs)); CUDA_CHECK(cudaFree(due)); CUDA_CHECK(cudaFree(ddqs)); CUDA_CHECK(cudaFree(dde));
            CUDA_CHECK(cudaFree(dids)); CUDA_CHECK(cudaFree(drw)); CUDA_CHECK(cudaFree(dlat)); CUDA_CHECK(cudaFree(dpart)); CUDA_CHECK(cudaFree(dlout));
            CUDA_CHECK(cudaFree(dsh)); CUDA_CHECK(cudaFree(dqh));
        }

        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got_streams(3 * D);
        CUDA_CHECK(cudaMemcpy(got_streams.data(), d_streams, 3 * D * 4, cudaMemcpyDeviceToHost));
        ErrStats e = compare_vec(got_streams, h_streams_cpu);
        bool ok = (e.rel_l2 < 1.5e-2f);
        all_ok = all_ok && ok;
        std::printf("  Layer %-10s: max_abs=%.3e rel_l2=%.3e [%s]\n", names[ki], e.max_abs, e.rel_l2, ok ? "PASS" : "FAIL");

        CUDA_CHECK(cudaFree(d_streams)); CUDA_CHECK(cudaFree(d_cur)); CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_sub));
        CUDA_CHECK(cudaFree(d_ar)); CUDA_CHECK(cudaFree(d_aw)); CUDA_CHECK(cudaFree(d_am));
        CUDA_CHECK(cudaFree(d_fr)); CUDA_CHECK(cudaFree(d_fw)); CUDA_CHECK(cudaFree(d_fm)); CUDA_CHECK(cudaFree(d_mr));
        CUDA_CHECK(cudaFree(d_anw)); CUDA_CHECK(cudaFree(d_fnw)); CUDA_CHECK(cudaFree(d_pnw)); CUDA_CHECK(cudaFree(d_rnw));
    }
    return all_ok;
}


static bool test_phase3b_mtp_and_rollback() {
    std::printf("\n[5] Phase 3B: MTP manifest, B=4 Q8_0 GEMM4 bit-exactness, Vocab Argmax4 & GDP Verify4 Rollback (a=0..3):\n");
    bool ok = true;

    // 5a. MTP GGUF manifest check (fail if NEMOCHONK_MODEL_DIR was explicitly set and file is missing)
    {
        const std::string mtp_path = nemochonk_model_dir() + "/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf";
        struct stat st_mtp{};
        if (::stat(mtp_path.c_str(), &st_mtp) == 0) {
            NemochonkManifest m_mtp;
            std::string err;
            bool mok = load_manifest(mtp_path, m_mtp, err);
            std::printf("  [5a] MTP manifest: %s (%zu tensors, is_mtp=%d)\n", mok ? "PASS" : "FAIL", m_mtp.tensors.size(), (int) m_mtp.cfg.is_mtp);
            if (!mok || m_mtp.tensors.size() != 29) ok = false;
        } else if (std::getenv("NEMOCHONK_MODEL_DIR") != nullptr) {
            std::fprintf(stderr, "  [5a] MTP manifest: FAIL (NEMOCHONK_MODEL_DIR set, missing %s)\n", mtp_path.c_str());
            ok = false;
        } else {
            std::printf("  [5a] MTP manifest: SKIP (not found at %s)\n", mtp_path.c_str());
        }
    }

    // 5b. launch_q8_0_repacked_gemm4_f32 bit-exact vs 4x launch_q8_0_repacked_gemv_f32
    {
        const int M = 256, K = 512, nb = K / 32;
        std::vector<BlockQ8_0> h_w((size_t) M * nb);
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        for (size_t i = 0; i < h_w.size(); ++i) {
            h_w[i].d_f16 = __half_as_ushort(__float2half(0.02f + 0.01f * (float)(i % 7)));
            for (int j = 0; j < 32; ++j) h_w[i].qs[j] = (int8_t)((int)(rng() % 201) - 100);
        }
        std::vector<uint4> h_qs2(h_w.size() * 2);
        std::vector<uint16_t> h_d(h_w.size());
        repack_q8_0_host(h_w.data(), h_qs2.data(), h_d.data(), h_w.size());

        std::vector<float> h_x(4 * K);
        for (auto & v : h_x) v = ud(rng);

        uint4 * d_qs2; uint16_t * d_d; float * d_x, * d_y1, * d_y4;
        CUDA_CHECK(cudaMalloc(&d_qs2, h_qs2.size() * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_d,   h_d.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_x,   4 * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y1,  4 * M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y4,  4 * M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_qs2, h_qs2.data(), h_qs2.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_d,   h_d.data(),   h_d.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x,   h_x.data(),   4 * K * sizeof(float), cudaMemcpyHostToDevice));

        for (int b = 0; b < 4; ++b) {
            launch_q8_0_repacked_gemv_f32(d_qs2, d_d, d_x + b * K, d_y1 + b * M, M, K, 0.0f, false, nullptr);
        }
        launch_q8_0_repacked_gemm4_f32(d_qs2, d_d, d_x, d_y4, M, K, 0.0f, false, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> y1(4 * M), y4(4 * M);
        CUDA_CHECK(cudaMemcpy(y1.data(), d_y1, 4 * M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y4.data(), d_y4, 4 * M * sizeof(float), cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (int i = 0; i < 4 * M; ++i) max_diff = std::max(max_diff, std::fabs(y1[i] - y4[i]));
        bool pass = (max_diff == 0.0f);
        std::printf("  [5b] Q8_0 GEMM4 vs 4x GEMV: max_abs=%.3e -> %s\n", max_diff, pass ? "BIT-EXACT PASS" : "FAIL");
        if (!pass) ok = false;

        // 5c. vocab_argmax4 vs 4x vocab_argmax
        float * d_bv1, * d_v1, * d_bv4, * d_v4;
        int32_t * d_bi1, * d_i1, * d_bi4, * d_i4;
        CUDA_CHECK(cudaMalloc(&d_bv1, 512 * sizeof(float))); CUDA_CHECK(cudaMalloc(&d_bi1, 512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_v1,  4 * sizeof(float)));   CUDA_CHECK(cudaMalloc(&d_i1,  4 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bv4, 4 * 512 * sizeof(float))); CUDA_CHECK(cudaMalloc(&d_bi4, 4 * 512 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_v4,  4 * sizeof(float)));   CUDA_CHECK(cudaMalloc(&d_i4,  4 * sizeof(int32_t)));
        for (int b = 0; b < 4; ++b) {
            launch_q8_0_repacked_vocab_argmax(d_qs2, d_d, d_x + b * K, d_bv1, d_bi1, d_v1 + b, d_i1 + b, M, K, 1000, nullptr);
        }
        launch_q8_0_repacked_vocab_argmax4(d_qs2, d_d, d_x, d_bv4, d_bi4, d_v4, d_i4, M, K, 1000, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t i1[4], i4[4]; float v1[4], v4[4];
        CUDA_CHECK(cudaMemcpy(i1, d_i1, sizeof(i1), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(i4, d_i4, sizeof(i4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(v1, d_v1, sizeof(v1), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(v4, d_v4, sizeof(v4), cudaMemcpyDeviceToHost));
        bool apass = true;
        for (int b = 0; b < 4; ++b) if (i1[b] != i4[b] || v1[b] != v4[b]) apass = false;
        std::printf("  [5c] Vocab Argmax4 vs 4x Argmax1: %s\n", apass ? "BIT-EXACT PASS" : "FAIL");
        if (!apass) ok = false;

        CUDA_CHECK(cudaFree(d_qs2)); CUDA_CHECK(cudaFree(d_d)); CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y1)); CUDA_CHECK(cudaFree(d_y4));
        CUDA_CHECK(cudaFree(d_bv1)); CUDA_CHECK(cudaFree(d_bi1)); CUDA_CHECK(cudaFree(d_v1)); CUDA_CHECK(cudaFree(d_i1));
        CUDA_CHECK(cudaFree(d_bv4)); CUDA_CHECK(cudaFree(d_bi4)); CUDA_CHECK(cudaFree(d_v4)); CUDA_CHECK(cudaFree(d_i4));
    }

    // 5d. GDP Verify4 + O(1) Snapshot Rollback for ALL partial acceptances a = 0, 1, 2, 3 vs 1-by-1 launch_gdp_decode_f32!
    {
        const int H = 12, C = 8448, conv_sz = C * 3, ssm_sz = H * 64 * 128;
        std::mt19937 rng(1337);
        std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
        std::vector<float> h_proj(4 * 9264), h_cw(C * 4), h_dtb(H), h_a(H), h_norm(H * 64);
        std::vector<float> h_conv0(conv_sz), h_ssm0(ssm_sz);
        for (auto & v : h_proj)  v = ud(rng);
        for (auto & v : h_cw)    v = ud(rng);
        for (auto & v : h_dtb)   v = ud(rng);
        for (auto & v : h_a)     v = -std::fabs(ud(rng)) - 0.1f;
        for (auto & v : h_norm)  v = 1.0f + ud(rng);
        for (auto & v : h_conv0) v = ud(rng);
        for (auto & v : h_ssm0)  v = ud(rng);

        float * d_proj, * d_cw, * d_dtb, * d_a, * d_norm, * d_mix;
        float * d_conv_v4, * d_ssm_v4, * d_conv_snaps, * d_ssm_snaps, * d_out_v4;
        float * d_conv_ref, * d_ssm_ref, * d_out_ref;
        CUDA_CHECK(cudaMalloc(&d_proj, 4 * 9264 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cw, C * 4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dtb, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_a, H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_norm, H * 64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_mix, 4 * C * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv_v4, conv_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ssm_v4, ssm_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv_snaps, 3 * conv_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ssm_snaps, 3 * ssm_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_v4, 4 * H * 64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_conv_ref, conv_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ssm_ref, ssm_sz * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_ref, 4 * H * 64 * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), 4 * 9264 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), C * 4 * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dtb, h_dtb.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), H * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), H * 64 * sizeof(float), cudaMemcpyHostToDevice));

        for (int acc = 0; acc <= 3; ++acc) {
            CUDA_CHECK(cudaMemcpy(d_conv_v4,  h_conv0.data(), conv_sz * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ssm_v4,   h_ssm0.data(),  ssm_sz  * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_conv_ref, h_conv0.data(), conv_sz * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ssm_ref,  h_ssm0.data(),  ssm_sz  * sizeof(float), cudaMemcpyHostToDevice));

            launch_gdp_verify4_f32(d_proj, d_conv_v4, d_conv_snaps, d_cw, d_mix, d_dtb, d_a, d_norm,
                                   d_ssm_v4, d_ssm_snaps, d_out_v4, H, 1e-5f, nullptr);
            if (acc < 3) {
                launch_gdp_commit_snapshot(d_conv_snaps, d_conv_v4, d_ssm_snaps, d_ssm_v4, acc, conv_sz, ssm_sz, nullptr);
            }
            for (int t = 0; t <= acc; ++t) {
                const float * p = d_proj + (size_t) t * 9264;
                launch_gdp_decode_f32(p, d_conv_ref, d_cw, d_mix, p + 9216, d_dtb, d_a, p + 9228, p + 8448,
                                      d_norm, d_ssm_ref, d_out_ref + (size_t) t * H * 64, H, 1e-5f, nullptr);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> cv(conv_sz), cr(conv_sz), sv(ssm_sz), sr(ssm_sz), ov((acc+1)*H*64), oref((acc+1)*H*64);
            CUDA_CHECK(cudaMemcpy(cv.data(), d_conv_v4,  conv_sz * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cr.data(), d_conv_ref, conv_sz * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sv.data(), d_ssm_v4,   ssm_sz  * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(sr.data(), d_ssm_ref,  ssm_sz  * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ov.data(), d_out_v4,   ov.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(oref.data(), d_out_ref, oref.size() * sizeof(float), cudaMemcpyDeviceToHost));

            float dc = 0, ds = 0, do_ = 0;
            for (int i = 0; i < conv_sz; ++i) dc = std::max(dc, std::fabs(cv[i] - cr[i]));
            for (int i = 0; i < ssm_sz;  ++i) ds = std::max(ds, std::fabs(sv[i] - sr[i]));
            for (size_t i = 0; i < ov.size(); ++i) do_ = std::max(do_, std::fabs(ov[i] - oref[i]));
            bool rpass = (dc == 0.0f && ds < 1e-6f && do_ < 1e-6f);
            std::printf("  [5d] GDP rollback a=%d (commit %d toks): conv_diff=%.3e ssm_diff=%.3e out_diff=%.3e -> %s\n",
                        acc, acc + 1, dc, ds, do_, rpass ? "EXACT PASS" : "FAIL");
            if (!rpass) ok = false;
        }
        CUDA_CHECK(cudaFree(d_proj)); CUDA_CHECK(cudaFree(d_cw)); CUDA_CHECK(cudaFree(d_dtb));
        CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_norm)); CUDA_CHECK(cudaFree(d_mix));
        CUDA_CHECK(cudaFree(d_conv_v4)); CUDA_CHECK(cudaFree(d_ssm_v4));
        CUDA_CHECK(cudaFree(d_conv_snaps)); CUDA_CHECK(cudaFree(d_ssm_snaps)); CUDA_CHECK(cudaFree(d_out_v4));
        CUDA_CHECK(cudaFree(d_conv_ref)); CUDA_CHECK(cudaFree(d_ssm_ref)); CUDA_CHECK(cudaFree(d_out_ref));
    }

    // [5e] Remaining verify4 kernels bit-exactness vs B=1
    {
        std::mt19937 rng(314159);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        const int B = 4, D = 3072, D_lat = 768, E = 256, top_k = 6, F_loc = 2048;

        // 1. hc_read_rmsnorm_batch vs hc_read_rmsnorm
        std::vector<float> h_st(B * 3 * D), h_hr(3), h_nw(D), h_out4(B * D), h_out1(B * D);
        for (auto & v : h_st) v = ud(rng);
        for (auto & v : h_hr) v = ud(rng);
        for (auto & v : h_nw) v = ud(rng);
        float *d_st, *d_hr, *d_nw, *d_o4, *d_o1;
        CUDA_CHECK(cudaMalloc(&d_st, h_st.size() * 4)); CUDA_CHECK(cudaMalloc(&d_hr, 12));
        CUDA_CHECK(cudaMalloc(&d_nw, D * 4)); CUDA_CHECK(cudaMalloc(&d_o4, B * D * 4)); CUDA_CHECK(cudaMalloc(&d_o1, B * D * 4));
        CUDA_CHECK(cudaMemcpy(d_st, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hr, h_hr.data(), 12, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), D * 4, cudaMemcpyHostToDevice));
        launch_hc_read_rmsnorm_batch(d_st, d_hr, d_nw, d_o4, B, D, 1e-5f, nullptr);
        for (int b = 0; b < B; ++b) launch_hc_read_rmsnorm(d_st + (size_t) b * 3 * D, d_hr, d_nw, d_o1 + (size_t) b * D, D, 1e-5f, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out4.data(), d_o4, B * D * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_o1, B * D * 4, cudaMemcpyDeviceToHost));
        float d_hc = 0.0f; for (size_t i = 0; i < h_out4.size(); ++i) d_hc = std::max(d_hc, std::fabs(h_out4[i] - h_out1[i]));
        std::printf("  [5e.1] hc_read_rmsnorm_batch vs B=1: max_abs=%.3e\n", d_hc);
        ok = ok && (d_hc == 0.0f);

        // 2. rmsnorm_batch vs rmsnorm_f32
        launch_rmsnorm_batch(d_o4, d_nw, d_o4, B, D_lat, 1e-5f, nullptr);
        for (int b = 0; b < B; ++b) launch_rmsnorm_f32(d_o1 + (size_t) b * D_lat, d_nw, d_o1 + (size_t) b * D_lat, D_lat, 1e-5f, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out4.data(), d_o4, B * D_lat * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_o1, B * D_lat * 4, cudaMemcpyDeviceToHost));
        float d_rn = 0.0f; for (int i = 0; i < B * D_lat; ++i) d_rn = std::max(d_rn, std::fabs(h_out4[i] - h_out1[i]));
        std::printf("  [5e.2] rmsnorm_batch vs B=1: max_abs=%.3e\n", d_rn);
        ok = ok && (d_rn == 0.0f);

        // 3. moe_route4_f16 vs moe_route_f16
        std::vector<half> h_wg(E * D);
        std::vector<float> h_bias(E), h_x(B * D);
        for (auto & v : h_wg) v = __float2half(ud(rng));
        for (auto & v : h_bias) v = ud(rng) * 0.1f;
        for (auto & v : h_x) v = ud(rng);
        half *d_wg; float *d_bias, *d_x, *d_log4, *d_log1, *d_w4, *d_w1; int32_t *d_id4, *d_id1;
        CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size() * 2)); CUDA_CHECK(cudaMalloc(&d_bias, E * 4));
        CUDA_CHECK(cudaMalloc(&d_x, B * D * 4)); CUDA_CHECK(cudaMalloc(&d_log4, B * E * 4)); CUDA_CHECK(cudaMalloc(&d_log1, B * E * 4));
        CUDA_CHECK(cudaMalloc(&d_id4, B * top_k * 4)); CUDA_CHECK(cudaMalloc(&d_id1, B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_w4, B * top_k * 4)); CUDA_CHECK(cudaMalloc(&d_w1, B * top_k * 4));
        CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), E * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), B * D * 4, cudaMemcpyHostToDevice));
        launch_moe_route4_f16(d_wg, d_x, d_bias, d_log4, d_id4, d_w4, D, E, top_k, 1.0f, true, nullptr);
        for (int b = 0; b < B; ++b)
            launch_moe_route_f16(d_wg, d_x + (size_t) b * D, d_bias, d_log1 + (size_t) b * E, d_id1 + (size_t) b * top_k, d_w1 + (size_t) b * top_k, D, E, top_k, 1.0f, true, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hl4(B * E), hl1(B * E), hw4(B * top_k), hw1(B * top_k);
        std::vector<int32_t> hi4(B * top_k), hi1(B * top_k);
        CUDA_CHECK(cudaMemcpy(hl4.data(), d_log4, B * E * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hl1.data(), d_log1, B * E * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hw4.data(), d_w4, B * top_k * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hw1.data(), d_w1, B * top_k * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hi4.data(), d_id4, B * top_k * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hi1.data(), d_id1, B * top_k * 4, cudaMemcpyDeviceToHost));
        float d_rl = 0, d_rw = 0; int id_diff = 0;
        for (size_t i = 0; i < hl4.size(); ++i) d_rl = std::max(d_rl, std::fabs(hl4[i] - hl1[i]));
        for (size_t i = 0; i < hw4.size(); ++i) { d_rw = std::max(d_rw, std::fabs(hw4[i] - hw1[i])); if (hi4[i] != hi1[i]) id_diff++; }
        std::printf("  [5e.3] moe_route4_f16 vs B=1: logits_diff=%.3e w_diff=%.3e id_diffs=%d\n", d_rl, d_rw, id_diff);
        ok = ok && (d_rl == 0.0f && d_rw == 0.0f && id_diff == 0);

        // 4. nope_mqa_verify4_dense_dev vs nope_mqa_decode
        const int n_kv = 128, n_h = 8, d_h = 256;
        std::vector<float> h_proj(B * 2688); for (auto & v : h_proj) v = ud(rng);
        std::vector<half> h_kc((n_kv + 4) * d_h), h_vc((n_kv + 4) * d_h);
        for (auto & v : h_kc) v = __float2half(ud(rng));
        for (auto & v : h_vc) v = __float2half(ud(rng));
        float *d_proj, *d_mo4, *d_mo1; half *d_kc, *d_vc; int32_t *d_vargs;
        CUDA_CHECK(cudaMalloc(&d_proj, B * 2688 * 4)); CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size() * 2)); CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_mo4, B * n_h * d_h * 4)); CUDA_CHECK(cudaMalloc(&d_mo1, B * n_h * d_h * 4)); CUDA_CHECK(cudaMalloc(&d_vargs, 5 * 4));
        int32_t h_va[5] = {0, 0, 0, 0, n_kv};
        CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), B * 2688 * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vargs, h_va, 20, cudaMemcpyHostToDevice));
        launch_nope_mqa_verify4_dense_dev(d_proj, d_kc, d_vc, d_vargs, d_mo4, n_h, d_h, nullptr);
        for (int b = 0; b < B; ++b)
            launch_nope_mqa_decode(d_proj + (size_t) b * 2688, d_kc, d_vc, nullptr, d_mo1 + (size_t) b * n_h * d_h, n_h, d_h, n_kv + b + 1, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hmo4(B * n_h * d_h), hmo1(B * n_h * d_h);
        CUDA_CHECK(cudaMemcpy(hmo4.data(), d_mo4, hmo4.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hmo1.data(), d_mo1, hmo1.size() * 4, cudaMemcpyDeviceToHost));
        float d_mq = 0; for (size_t i = 0; i < hmo4.size(); ++i) d_mq = std::max(d_mq, std::fabs(hmo4[i] - hmo1[i]));
        std::printf("  [5e.4] nope_mqa_verify4_dense vs B=1: max_abs=%.3e\n", d_mq);
        ok = ok && (d_mq == 0.0f);

        // 5. mxfp4_grouped_moe_verify4 vs B=1 mxfp4_repacked_moe_up_q8 + down_accum
        const int E_sm = 16;
        const size_t up_blks = (size_t) E_sm * F_loc * (D_lat / 32);
        const size_t dn_blks = (size_t) E_sm * D_lat * (F_loc / 32);
        std::vector<uint4> h_uqs(up_blks), h_dqs(dn_blks);
        std::vector<uint8_t> h_ue(up_blks), h_de(dn_blks);
        for (size_t i = 0; i < up_blks; ++i) { h_uqs[i] = make_uint4(rng(), rng(), rng(), rng()); h_ue[i] = 124 + (rng() & 3); }
        for (size_t i = 0; i < dn_blks; ++i) { h_dqs[i] = make_uint4(rng(), rng(), rng(), rng()); h_de[i] = 124 + (rng() & 3); }
        std::vector<float> h_lat(B * D_lat); for (auto & v : h_lat) v = ud(rng);
        std::vector<int32_t> h_mids(B * top_k); std::vector<float> h_mw(B * top_k);
        for (int b = 0; b < B; ++b) for (int k = 0; k < top_k; ++k) { h_mids[b*top_k+k] = (b * 3 + k * 2) % E_sm; h_mw[b*top_k+k] = 0.1f + 0.05f * k; }
        uint4 *d_uqs, *d_dqs; uint8_t *d_ue, *d_de; float *d_lat, *d_mw, *d_mp4, *d_mp1, *d_mo_o4, *d_mo_o1;
        int32_t *d_mids, *d_eoff, *d_stok, *d_sslot, *d_aexp, *d_nact; float *d_sw;
        BlockQ8_1 *d_mqx, *d_mqh4, *d_mqh1;
        CUDA_CHECK(cudaMalloc(&d_uqs, up_blks * 16)); CUDA_CHECK(cudaMalloc(&d_ue, up_blks));
        CUDA_CHECK(cudaMalloc(&d_dqs, dn_blks * 16)); CUDA_CHECK(cudaMalloc(&d_de, dn_blks));
        CUDA_CHECK(cudaMalloc(&d_lat, B * D_lat * 4)); CUDA_CHECK(cudaMalloc(&d_mids, B * top_k * 4)); CUDA_CHECK(cudaMalloc(&d_mw, B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_eoff, (E_sm + 1) * 4)); CUDA_CHECK(cudaMalloc(&d_stok, B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_sslot, B * top_k * 4)); CUDA_CHECK(cudaMalloc(&d_sw, B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_aexp, E_sm * 4)); CUDA_CHECK(cudaMalloc(&d_nact, 4));
        CUDA_CHECK(cudaMalloc(&d_mqx, B * (D_lat / 32) * sizeof(BlockQ8_1)));
        CUDA_CHECK(cudaMalloc(&d_mqh4, B * top_k * (F_loc / 32) * sizeof(BlockQ8_1)));
        CUDA_CHECK(cudaMalloc(&d_mqh1, top_k * (F_loc / 32) * sizeof(BlockQ8_1)));
        CUDA_CHECK(cudaMalloc(&d_mp4, B * top_k * D_lat * 4)); CUDA_CHECK(cudaMalloc(&d_mp1, top_k * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_mo_o4, B * D_lat * 4)); CUDA_CHECK(cudaMalloc(&d_mo_o1, B * D_lat * 4));
        CUDA_CHECK(cudaMemcpy(d_uqs, h_uqs.data(), up_blks * 16, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ue, h_ue.data(), up_blks, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dqs, h_dqs.data(), dn_blks * 16, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_de, h_de.data(), dn_blks, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lat, h_lat.data(), B * D_lat * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mids, h_mids.data(), B * top_k * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mw, h_mw.data(), B * top_k * 4, cudaMemcpyHostToDevice));
        launch_moe_group_by_expert(d_mids, d_mw, d_eoff, d_stok, d_sslot, d_sw, d_aexp, d_nact, B, top_k, E_sm, nullptr);
        launch_mxfp4_grouped_moe_verify4(d_uqs, d_ue, d_dqs, d_de, d_lat, d_eoff, d_stok, d_sslot, d_sw,
                                         d_mqx, d_mqh4, d_mp4, d_mo_o4, top_k, E_sm, D_lat, F_loc, 16.0f, nullptr);
        for (int b = 0; b < B; ++b) {
            launch_mxfp4_repacked_moe_up_q8(d_uqs, d_ue, d_lat + (size_t) b * D_lat, d_mids + (size_t) b * top_k, d_mqh1, d_mo_o1 + (size_t) b * D_lat, top_k, F_loc, 16.0f, nullptr);
            launch_mxfp4_repacked_moe_down_accum(d_dqs, d_de, d_mqh1, d_mids + (size_t) b * top_k, d_mw + (size_t) b * top_k, d_mp1, d_mo_o1 + (size_t) b * D_lat, top_k, D_lat, F_loc, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hm4(B * D_lat), hm1(B * D_lat);
        CUDA_CHECK(cudaMemcpy(hm4.data(), d_mo_o4, B * D_lat * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hm1.data(), d_mo_o1, B * D_lat * 4, cudaMemcpyDeviceToHost));
        float d_mx = 0; for (size_t i = 0; i < hm4.size(); ++i) d_mx = std::max(d_mx, std::fabs(hm4[i] - hm1[i]));
        std::printf("  [5e.5] mxfp4_grouped_moe_verify4 vs B=1: max_abs=%.3e\n", d_mx);
        ok = ok && (d_mx == 0.0f);

        cudaFree(d_st); cudaFree(d_hr); cudaFree(d_nw); cudaFree(d_o4); cudaFree(d_o1);
        cudaFree(d_wg); cudaFree(d_bias); cudaFree(d_x); cudaFree(d_log4); cudaFree(d_log1);
        cudaFree(d_id4); cudaFree(d_id1); cudaFree(d_w4); cudaFree(d_w1);
        cudaFree(d_proj); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_mo4); cudaFree(d_mo1); cudaFree(d_vargs);
        cudaFree(d_uqs); cudaFree(d_ue); cudaFree(d_dqs); cudaFree(d_de); cudaFree(d_lat);
        cudaFree(d_mids); cudaFree(d_mw); cudaFree(d_eoff); cudaFree(d_stok); cudaFree(d_sslot);
        cudaFree(d_sw); cudaFree(d_aexp); cudaFree(d_nact); cudaFree(d_mqx); cudaFree(d_mqh4);
        cudaFree(d_mqh1); cudaFree(d_mp4); cudaFree(d_mp1); cudaFree(d_mo_o4); cudaFree(d_mo_o1);
    }

    return ok;
}

static bool test_pr55_58_bitexact() {
    bool ok = true;
    std::mt19937 rng(20261229);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);

    std::printf("\n=== [5g] Bit-Exact Kernel Verification (PRs #55-#58) ===\n");

    // 1. Two-stage MQA (#56) vs legacy single-stage across boundary n_attend and verify4 dense/sparse
    {
        const int H = 8, Dh = 256, max_kv = 3200, top_k = 2048;
        const int q_stride = H * Dh + 640;
        std::vector<float> h_proj((size_t) 4 * q_stride);
        for (auto & v : h_proj) v = ud(rng);
        std::vector<half> h_K((size_t) max_kv * Dh), h_V((size_t) max_kv * Dh);
        for (auto & v : h_K) v = __float2half(ud(rng));
        for (auto & v : h_V) v = __float2half(ud(rng));
        std::vector<int32_t> h_top((size_t) 4 * top_k);
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < top_k; ++i) h_top[(size_t) b * top_k + i] = (i * 13 + b * 7) % max_kv;
        }

        float * d_proj = nullptr, * d_ref = nullptr, * d_fast = nullptr;
        half * d_K = nullptr, * d_V = nullptr;
        int32_t * d_top = nullptr, * d_sargs = nullptr, * d_vargs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ref,  (size_t) 4 * H * Dh * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fast, (size_t) 4 * H * Dh * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_K,    h_K.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_V,    h_V.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_top,  h_top.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sargs, 2 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_vargs, 5 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_K,    h_K.data(),    h_K.size() * sizeof(half),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_V,    h_V.data(),    h_V.size() * sizeof(half),     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_top,  h_top.data(),  h_top.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<float> href((size_t) 4 * H * Dh), hfast((size_t) 4 * H * Dh);
        auto check_eq = [&](size_t n_floats) -> bool {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(href.data(),  d_ref,  n_floats * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hfast.data(), d_fast, n_floats * sizeof(float), cudaMemcpyDeviceToHost));
            return std::memcmp(href.data(), hfast.data(), n_floats * sizeof(float)) == 0;
        };

        const int lens[] = {1, 7, 8, 9, 255, 256, 257, 2047, 2048};
        bool mqa_dec_ok = true;
        for (int n_att : lens) {
            int32_t sa[2] = {0, n_att - 1};
            CUDA_CHECK(cudaMemcpy(d_sargs, sa, sizeof(sa), cudaMemcpyHostToDevice));

            nemochonk_set_mqa_two_stage(false);
            launch_nope_mqa_decode(d_proj, d_K, d_V, nullptr, d_ref, H, Dh, n_att, nullptr);
            nemochonk_set_mqa_two_stage(true);
            launch_nope_mqa_decode(d_proj, d_K, d_V, nullptr, d_fast, H, Dh, n_att, nullptr);
            mqa_dec_ok = mqa_dec_ok && check_eq((size_t) H * Dh);

            nemochonk_set_mqa_two_stage(false);
            launch_nope_mqa_decode_dev(d_proj, d_K, d_V, d_sargs, d_ref, H, Dh, nullptr);
            nemochonk_set_mqa_two_stage(true);
            launch_nope_mqa_decode_dev(d_proj, d_K, d_V, d_sargs, d_fast, H, Dh, nullptr);
            mqa_dec_ok = mqa_dec_ok && check_eq((size_t) H * Dh);
        }
        // Sparse B=1 decode
        nemochonk_set_mqa_two_stage(false);
        launch_nope_mqa_decode(d_proj, d_K, d_V, d_top, d_ref, H, Dh, top_k, nullptr);
        nemochonk_set_mqa_two_stage(true);
        launch_nope_mqa_decode(d_proj, d_K, d_V, d_top, d_fast, H, Dh, top_k, nullptr);
        mqa_dec_ok = mqa_dec_ok && check_eq((size_t) H * Dh);

        // Verify4 dense across boundaries
        const int v4_dense_pos[] = {0, 4, 255, 2044};
        bool mqa_v4_ok = true;
        for (int pos0 : v4_dense_pos) {
            int32_t va[5] = {0, 0, 0, 0, pos0};
            CUDA_CHECK(cudaMemcpy(d_vargs, va, sizeof(va), cudaMemcpyHostToDevice));
            nemochonk_set_mqa_two_stage(false);
            launch_nope_mqa_verify4_dense_dev(d_proj, d_K, d_V, d_vargs, d_ref, H, Dh, nullptr);
            nemochonk_set_mqa_two_stage(true);
            launch_nope_mqa_verify4_dense_dev(d_proj, d_K, d_V, d_vargs, d_fast, H, Dh, nullptr);
            mqa_v4_ok = mqa_v4_ok && check_eq((size_t) 4 * H * Dh);
        }
        // Verify4 sparse: mixed dense/sparse straddling 2048 (pos0=2046) and fully sparse (pos0=3000)
        const int v4_sparse_pos[] = {2046, 3000};
        for (int pos0 : v4_sparse_pos) {
            int32_t va[5] = {0, 0, 0, 0, pos0};
            CUDA_CHECK(cudaMemcpy(d_vargs, va, sizeof(va), cudaMemcpyHostToDevice));
            nemochonk_set_mqa_two_stage(false);
            launch_nope_mqa_verify4_sparse_dev(d_proj, d_K, d_V, d_top, d_vargs, d_ref, H, Dh, top_k, nullptr);
            nemochonk_set_mqa_two_stage(true);
            launch_nope_mqa_verify4_sparse_dev(d_proj, d_K, d_V, d_top, d_vargs, d_fast, H, Dh, top_k, nullptr);
            mqa_v4_ok = mqa_v4_ok && check_eq((size_t) 4 * H * Dh);
        }
        nemochonk_set_mqa_two_stage(true);
        std::printf("  [5g.1] MQA two-stage vs legacy (memcmp): decode=%s verify4=%s\n",
                    mqa_dec_ok ? "BIT-EXACT PASS" : "FAIL",
                    mqa_v4_ok ? "BIT-EXACT PASS" : "FAIL");
        ok = ok && mqa_dec_ok && mqa_v4_ok;

        cudaFree(d_proj); cudaFree(d_ref); cudaFree(d_fast);
        cudaFree(d_K); cudaFree(d_V); cudaFree(d_top);
        cudaFree(d_sargs); cudaFree(d_vargs);
    }

    // 2. Parallel indexer top-k (#55) & grid-stride indexer scores (#58, n_kv > 8192)
    {
        const int max_ctx = 20000, n_kv = 10000, top_k = 2048;
        const int n_idx_h = 4, d_idx = 128;
        std::vector<float> h_iq((size_t) 4 * n_idx_h * d_idx);
        std::vector<float> h_iw((size_t) 4 * n_idx_h);
        std::vector<half>  h_ik((size_t) n_kv * d_idx);
        for (auto & v : h_iq) v = ud(rng);
        for (auto & v : h_iw) v = ud(rng);
        for (auto & v : h_ik) v = __float2half(ud(rng));

        float * d_iq = nullptr, * d_iw = nullptr, * d_sc_ref = nullptr, * d_sc_fast = nullptr;
        half * d_ik = nullptr;
        int32_t * d_tk_ref = nullptr, * d_tk_fast = nullptr, * d_sargs = nullptr, * d_vargs = nullptr;
        uint32_t * d_scratch = nullptr;
        CUDA_CHECK(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iw, h_iw.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ik, h_ik.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_sc_ref,  (size_t) 4 * max_ctx * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sc_fast, (size_t) 4 * max_ctx * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_tk_ref,  (size_t) 4 * top_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tk_fast, (size_t) 4 * top_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sargs,   2 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_vargs,   5 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_scratch, INDEXER_TOPK_MBLK_SCRATCH_U32 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * sizeof(half),  cudaMemcpyHostToDevice));

        // Single-token grid-stride scores (> 8192) & mblk top-k vs single-block top-k
        int32_t sa[2] = {0, n_kv - 1};
        CUDA_CHECK(cudaMemcpy(d_sargs, sa, sizeof(sa), cudaMemcpyHostToDevice));
        launch_lightning_indexer_scores(d_iq, d_ik, d_iw, d_sc_ref, n_kv, n_idx_h, d_idx, nullptr);
        launch_lightning_indexer_scores_dev(d_iq, d_ik, d_iw, d_sc_fast, d_sargs, max_ctx, n_idx_h, d_idx, nullptr);
        launch_indexer_topk_dev(d_sc_ref, d_tk_ref, d_sargs, top_k, nullptr);
        launch_indexer_topk_mblk_dev(d_sc_fast, d_tk_fast, d_sargs, d_scratch, 1, max_ctx, top_k, 1, 1, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hsr(n_kv), hsf(n_kv);
        std::vector<int32_t> htr(top_k), htf(top_k);
        CUDA_CHECK(cudaMemcpy(hsr.data(), d_sc_ref,  (size_t) n_kv * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsf.data(), d_sc_fast, (size_t) n_kv * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(htr.data(), d_tk_ref,  (size_t) top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(htf.data(), d_tk_fast, (size_t) top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
        bool idx1_ok = (std::memcmp(hsr.data(), hsf.data(), (size_t) n_kv * sizeof(float)) == 0);
        bool tk1_ok  = (std::memcmp(htr.data(), htf.data(), (size_t) top_k * sizeof(int32_t)) == 0);

        // Heavy score ties for k_topk_mblk_reduce (#55)
        std::vector<float> h_ties(n_kv);
        for (int i = 0; i < n_kv; ++i) h_ties[i] = (float)((rng() & 15) - 7) * 0.25f;
        CUDA_CHECK(cudaMemcpy(d_sc_ref, h_ties.data(), (size_t) n_kv * sizeof(float), cudaMemcpyHostToDevice));
        launch_indexer_topk_dev(d_sc_ref, d_tk_ref, d_sargs, top_k, nullptr);
        launch_indexer_topk_mblk_dev(d_sc_ref, d_tk_fast, d_sargs, d_scratch, 1, max_ctx, top_k, 1, 1, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(htr.data(), d_tk_ref,  (size_t) top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(htf.data(), d_tk_fast, (size_t) top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
        bool ties_ok = (std::memcmp(htr.data(), htf.data(), (size_t) top_k * sizeof(int32_t)) == 0);

        // Verify4 grid-stride scores + topk4 at pos0 = 9996 (causal tails 9997..10000 > 8192)
        const int pos0 = n_kv - 4;
        int32_t va[5] = {0, 0, 0, 0, pos0};
        CUDA_CHECK(cudaMemcpy(d_vargs, va, sizeof(va), cudaMemcpyHostToDevice));
        launch_idx_scores_topk4_dev(d_iq, d_iw, d_ik, d_sc_fast, d_tk_fast, d_scratch, d_vargs, n_idx_h, d_idx, top_k, max_ctx, nullptr);
        bool idx4_ok = true;
        for (int b = 0; b < 4; ++b) {
            const int nb_kv = pos0 + b + 1;
            int32_t sb[2] = {0, nb_kv - 1};
            CUDA_CHECK(cudaMemcpy(d_sargs, sb, sizeof(sb), cudaMemcpyHostToDevice));
            launch_lightning_indexer_scores(d_iq + (size_t) b * n_idx_h * d_idx, d_ik,
                                            d_iw + (size_t) b * n_idx_h, d_sc_ref, nb_kv, n_idx_h, d_idx, nullptr);
            launch_indexer_topk_dev(d_sc_ref, d_tk_ref, d_sargs, top_k, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hsr.data(), d_sc_ref, (size_t) nb_kv * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hsf.data(), d_sc_fast + (size_t) b * max_ctx, (size_t) nb_kv * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(htr.data(), d_tk_ref, (size_t) top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(htf.data(), d_tk_fast + (size_t) b * top_k, (size_t) top_k * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (std::memcmp(hsr.data(), hsf.data(), (size_t) nb_kv * sizeof(float)) != 0 ||
                std::memcmp(htr.data(), htf.data(), (size_t) top_k * sizeof(int32_t)) != 0) {
                idx4_ok = false;
            }
        }
        std::printf("  [5g.2] Indexer grid-stride (>8192) & mblk top-k: sc1=%s tk1=%s ties=%s v4=%s\n",
                    idx1_ok ? "PASS" : "FAIL", tk1_ok ? "PASS" : "FAIL",
                    ties_ok ? "PASS" : "FAIL", idx4_ok ? "PASS" : "FAIL");
        ok = ok && idx1_ok && tk1_ok && ties_ok && idx4_ok;

        cudaFree(d_iq); cudaFree(d_iw); cudaFree(d_ik);
        cudaFree(d_sc_ref); cudaFree(d_sc_fast);
        cudaFree(d_tk_ref); cudaFree(d_tk_fast);
        cudaFree(d_sargs); cudaFree(d_vargs); cudaFree(d_scratch);
    }

    return ok;
}

static bool test_prefill_mma_and_gdp_conv() {
    std::printf("\n[6] Prefill MMA MoE (B=64) & GDP multi-tile conv_state race test (B=256)\n");
    std::mt19937 rng(6060);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    bool ok = true;

    // 6a. Grouped MXFP4 MoE prefill: launch_mxfp4_grouped_moe_prefill_mma vs launch_mxfp4_grouped_moe_prefill
    {
        const int B = 64, top_k = 4, E = 16, D_lat = 768, F_loc = 2048;
        const size_t up_blks = (size_t) E * F_loc * (D_lat / 32);
        const size_t dn_blks = (size_t) E * D_lat * (F_loc / 32);
        std::vector<BlockMxfp4> h_up(up_blks), h_dn(dn_blks);
        std::uniform_int_distribution<int> ue(123, 127), uq(0, 255);
        for (size_t i = 0; i < up_blks; ++i) {
            h_up[i].e = (uint8_t) ue(rng);
            for (int j = 0; j < 16; ++j) h_up[i].qs[j] = (uint8_t) uq(rng);
        }
        for (size_t i = 0; i < dn_blks; ++i) {
            h_dn[i].e = (uint8_t) ue(rng);
            for (int j = 0; j < 16; ++j) h_dn[i].qs[j] = (uint8_t) uq(rng);
        }
        std::vector<uint4> uqs(up_blks), dqs(dn_blks);
        std::vector<uint8_t> uev(up_blks), dev(dn_blks);
        repack_mxfp4_host(h_up.data(), uqs.data(), uev.data(), up_blks);
        repack_mxfp4_host(h_dn.data(), dqs.data(), dev.data(), dn_blks);

        std::vector<float> h_lat((size_t) B * D_lat);
        for (auto & v : h_lat) v = ud(rng);
        std::vector<int32_t> h_ids((size_t) B * top_k);
        std::vector<float> h_w((size_t) B * top_k);
        // Create mix of M16, M32, and M64 buckets (expert 0 gets 40 tokens, expert 1 gets 20, rest spread)
        for (int b = 0; b < B; ++b) {
            h_ids[b * top_k + 0] = (b < 40) ? 0 : (2 + (b % (E - 2)));
            h_ids[b * top_k + 1] = (b < 20) ? 1 : (2 + ((b + 3) % (E - 2)));
            h_ids[b * top_k + 2] = 2 + ((b * 5 + 1) % (E - 2));
            h_ids[b * top_k + 3] = 2 + ((b * 7 + 2) % (E - 2));
            for (int k = 0; k < top_k; ++k) h_w[b * top_k + k] = 0.2f + 0.1f * k;
        }

        uint4 * d_uqs, * d_dqs; uint8_t * d_ue, * d_de;
        float * d_lat, * d_w, * d_sw, * d_part, * d_out_ref, * d_out_mma;
        int32_t * d_ids, * d_eoff, * d_stok, * d_sslot, * d_aexp, * d_nact;
        BlockQ8_1 * d_qx, * d_qh;
        half * d_hf16;
        CUDA_CHECK(cudaMalloc(&d_uqs, up_blks * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_ue,  up_blks));
        CUDA_CHECK(cudaMalloc(&d_dqs, dn_blks * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_de,  dn_blks));
        CUDA_CHECK(cudaMalloc(&d_lat, h_lat.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_w,   h_w.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_eoff, (E + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_stok, B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_sslot, B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_sw, B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_aexp, E * 4));
        CUDA_CHECK(cudaMalloc(&d_nact, 4));
        CUDA_CHECK(cudaMalloc(&d_qx, (size_t) B * (D_lat / 32) * sizeof(BlockQ8_1)));
        CUDA_CHECK(cudaMalloc(&d_qh, (size_t) B * top_k * (F_loc / 32) * sizeof(BlockQ8_1)));
        CUDA_CHECK(cudaMalloc(&d_hf16, (size_t) B * top_k * F_loc * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_part, (size_t) B * top_k * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_out_ref, (size_t) B * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_out_mma, (size_t) B * D_lat * 4));

        CUDA_CHECK(cudaMemcpy(d_uqs, uqs.data(), up_blks * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ue,  uev.data(), up_blks, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dqs, dqs.data(), dn_blks * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_de,  dev.data(), dn_blks, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   h_w.size() * 4,   cudaMemcpyHostToDevice));

        launch_moe_group_by_expert(d_ids, d_w, d_eoff, d_stok, d_sslot, d_sw, d_aexp, d_nact, B, top_k, E, nullptr);
        launch_mxfp4_grouped_moe_prefill(d_uqs, d_ue, d_dqs, d_de, d_lat, d_eoff, d_stok, d_sslot, d_sw, d_aexp,
                                         d_qx, d_qh, d_part, d_out_ref, B, top_k, E, D_lat, F_loc, 16.0f, nullptr);
        launch_mxfp4_grouped_moe_prefill_mma(d_uqs, d_ue, d_dqs, d_de, d_lat, d_eoff, d_stok, d_sslot, d_sw,
                                             d_hf16, d_part, d_out_mma, B, top_k, E, D_lat, F_loc, 16.0f, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_ref((size_t) B * D_lat), h_mma((size_t) B * D_lat);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_mma.data(), d_out_mma, h_mma.size() * 4, cudaMemcpyDeviceToHost));
        ErrStats st = compare_vec(h_mma, h_ref);
        const bool pass = (st.rel_l2 < 2e-2f);
        std::printf("  [6a] mxfp4_grouped_moe_prefill_mma vs Q8_1 ref (B=64, M16/M32/M64): max_abs=%.3e rel_l2=%.3e [%s]\n",
                    st.max_abs, st.rel_l2, pass ? "PASS" : "FAIL");
        ok = ok && pass;

        cudaFree(d_uqs); cudaFree(d_ue); cudaFree(d_dqs); cudaFree(d_de);
        cudaFree(d_lat); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_eoff);
        cudaFree(d_stok); cudaFree(d_sslot); cudaFree(d_sw); cudaFree(d_aexp); cudaFree(d_nact);
        cudaFree(d_qx); cudaFree(d_qh); cudaFree(d_hf16); cudaFree(d_part);
        cudaFree(d_out_ref); cudaFree(d_out_mma);
    }

    // 6b. GDP prefill B=256 (multi-tile conv_state race regression test vs sequential B=1 decode)
    {
        const int B = 256, H = 12, C = 8448;
        std::vector<float> h_proj((size_t) B * 9264), h_cw(C * 4), h_cs0(C * 3);
        std::vector<float> h_dtb(H), h_a(H), h_norm(H * 64), h_s0((size_t) H * 64 * 128);
        for (auto & v : h_proj) v = ud(rng) * 0.25f;
        for (auto & v : h_cw)   v = ud(rng) * 0.5f;
        for (auto & v : h_cs0)  v = ud(rng) * 0.5f;
        for (auto & v : h_dtb)  v = -1.0f + ud(rng);
        for (auto & v : h_a)    v = -0.5f - std::fabs(ud(rng));
        for (auto & v : h_norm) v = 0.8f + 0.4f * ud(rng);
        for (auto & v : h_s0)   v = ud(rng) * 0.05f;

        float * d_proj, * d_cw, * d_dtb, * d_a, * d_norm;
        float * d_cs_pf, * d_s_pf, * d_mix_pf, * d_out_pf;
        float * d_cs_seq, * d_s_seq, * d_mix_seq, * d_out_seq;
        CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_cw,   h_cw.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_dtb,  H * 4));
        CUDA_CHECK(cudaMalloc(&d_a,    H * 4));
        CUDA_CHECK(cudaMalloc(&d_norm, h_norm.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_cs_pf, h_cs0.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_s_pf,  h_s0.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_mix_pf, (size_t) B * C * 4));
        CUDA_CHECK(cudaMalloc(&d_out_pf, (size_t) B * H * 64 * 4));
        CUDA_CHECK(cudaMalloc(&d_cs_seq, h_cs0.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_s_seq,  h_s0.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_mix_seq, C * 4));
        CUDA_CHECK(cudaMalloc(&d_out_seq, (size_t) B * H * 64 * 4));

        CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cw,   h_cw.data(),   h_cw.size() * 4,   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dtb,  h_dtb.data(),  H * 4,             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a,    h_a.data(),    H * 4,             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cs_pf,  h_cs0.data(), h_cs0.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_pf,   h_s0.data(),  h_s0.size() * 4,  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cs_seq, h_cs0.data(), h_cs0.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s_seq,  h_s0.data(),  h_s0.size() * 4,  cudaMemcpyHostToDevice));

        // Run prefill B=256 (triggers conv_t_tile=64, 4 time tiles!)
        launch_gdp_prefill_f32(d_proj, d_cs_pf, d_cw, d_mix_pf, d_dtb, d_a, d_norm, d_s_pf, d_out_pf, B, H, 1e-5f, nullptr);
        for (int t = 0; t < B; ++t) {
            const float * p = d_proj + (size_t) t * 9264;
            launch_gdp_decode_f32(p, d_cs_seq, d_cw, d_mix_seq, p + 9216, d_dtb, d_a, p + 9228, p + 8448,
                                  d_norm, d_s_seq, d_out_seq + (size_t) t * H * 64, H, 1e-5f, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> ho_pf((size_t) B * H * 64), ho_seq((size_t) B * H * 64);
        std::vector<float> hcs_pf(h_cs0.size()), hcs_seq(h_cs0.size());
        CUDA_CHECK(cudaMemcpy(ho_pf.data(),   d_out_pf,  ho_pf.size() * 4,   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_seq.data(),  d_out_seq, ho_seq.size() * 4,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hcs_pf.data(),  d_cs_pf,   hcs_pf.size() * 4,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hcs_seq.data(), d_cs_seq,  hcs_seq.size() * 4, cudaMemcpyDeviceToHost));
        ErrStats st_o  = compare_vec(ho_pf, ho_seq);
        ErrStats st_cs = compare_vec(hcs_pf, hcs_seq);
        const bool pass = (st_cs.max_abs == 0.0f) && (st_o.rel_l2 < 5e-3f);
        std::printf("  [6b] GDP prefill B=256 vs seq B=1: out rel_l2=%.3e, conv_state max_abs=%.3e [%s]\n",
                    st_o.rel_l2, st_cs.max_abs, pass ? "PASS" : "FAIL");
        ok = ok && pass;

        cudaFree(d_proj); cudaFree(d_cw); cudaFree(d_dtb); cudaFree(d_a); cudaFree(d_norm);
        cudaFree(d_cs_pf); cudaFree(d_s_pf); cudaFree(d_mix_pf); cudaFree(d_out_pf);
        cudaFree(d_cs_seq); cudaFree(d_s_seq); cudaFree(d_mix_seq); cudaFree(d_out_seq);
    }

    // 6c. Sparse DSA prefill (covers HIP 3-pass histogram top-k + shared-KV sparse MQA prefill vs B=1 decode)
    {
        const int pos0 = 2100, B = 32, max_kv = pos0 + B, H_loc = 8, D = 256, n_ih = 4, d_i = 128, top_k = 2048;
        std::vector<half> h_kc((size_t) max_kv * D), h_vc((size_t) max_kv * D), h_ikc((size_t) max_kv * d_i);
        std::vector<float> h_proj((size_t) B * 2688), h_iq((size_t) B * n_ih * d_i), h_iw((size_t) B * n_ih);
        for (auto & v : h_kc)   v = __float2half(ud(rng));
        for (auto & v : h_vc)   v = __float2half(ud(rng));
        for (auto & v : h_ikc)  v = __float2half(ud(rng));
        for (auto & v : h_proj) v = ud(rng);
        for (auto & v : h_iq)   v = ud(rng);
        for (auto & v : h_iw)   v = 0.2f + std::fabs(ud(rng));

        half * d_kc, * d_vc, * d_ikc;
        float * d_proj, * d_iq, * d_iw, * d_sc_pf, * d_out_pf, * d_sc1, * d_out1;
        int32_t * d_tk_pf, * d_tk1;
        CUDA_CHECK(cudaMalloc(&d_kc,    h_kc.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vc,    h_vc.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_ikc,   h_ikc.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_proj,  h_proj.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_iq,    h_iq.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_iw,    h_iw.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_sc_pf, (size_t) B * max_kv * 4));
        CUDA_CHECK(cudaMalloc(&d_tk_pf, (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_out_pf,(size_t) B * H_loc * D * 4));
        CUDA_CHECK(cudaMalloc(&d_sc1,   (size_t) max_kv * 4));
        CUDA_CHECK(cudaMalloc(&d_tk1,   (size_t) top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_out1,  (size_t) B * H_loc * D * 4));

        CUDA_CHECK(cudaMemcpy(d_kc,   h_kc.data(),   h_kc.size() * sizeof(half),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc,   h_vc.data(),   h_vc.size() * sizeof(half),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ikc,  h_ikc.data(),  h_ikc.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * 4,           cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_iq,   h_iq.data(),   h_iq.size() * 4,             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_iw,   h_iw.data(),   h_iw.size() * 4,             cudaMemcpyHostToDevice));

        launch_dsa_prefill_sparse(d_proj, d_iq, d_iw, d_kc, d_vc, d_ikc,
                                  d_sc_pf, d_tk_pf, d_out_pf, pos0, B, H_loc, D, 2688, n_ih, d_i, top_k, max_kv, nullptr);
        for (int b = 0; b < B; ++b) {
            const int n_kv = pos0 + b + 1;
            launch_lightning_indexer_scores(d_iq + (size_t) b * n_ih * d_i, d_ikc, d_iw + (size_t) b * n_ih,
                                            d_sc1, n_kv, n_ih, d_i, nullptr);
            launch_indexer_topk(d_sc1, d_tk1, n_kv, top_k, nullptr);
            launch_nope_mqa_decode(d_proj + (size_t) b * 2688, d_kc, d_vc, d_tk1,
                                   d_out1 + (size_t) b * H_loc * D, H_loc, D, top_k, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> ho_pf((size_t) B * H_loc * D), ho1((size_t) B * H_loc * D);
        CUDA_CHECK(cudaMemcpy(ho_pf.data(), d_out_pf, ho_pf.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho1.data(),   d_out1,   ho1.size() * 4,   cudaMemcpyDeviceToHost));
        ErrStats st = compare_vec(ho_pf, ho1);
        const bool pass = std::isfinite(st.rel_l2) && (st.rel_l2 < 5e-3f);
        std::printf("  [6c] Sparse DSA prefill (pos0=%d, B=%d, top_k=2048) vs B=1 decode: rel_l2=%.3e [%s]\n",
                    pos0, B, st.rel_l2, pass ? "PASS" : "FAIL");
        ok = ok && pass;

        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_ikc); cudaFree(d_proj); cudaFree(d_iq); cudaFree(d_iw);
        cudaFree(d_sc_pf); cudaFree(d_tk_pf); cudaFree(d_out_pf); cudaFree(d_sc1); cudaFree(d_tk1); cudaFree(d_out1);
    }

    return ok;
}

static bool test_two_gpu_p2p_and_graphs_mode(bool force_mapped_host, bool & out_used_direct) {
    out_used_direct = false;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) {
        if (!force_mapped_host) {
            std::printf("\n[7] 2-GPU P2P & Graph Replay Suite: SKIP (found %d GPU)\n", n_dev);
        }
        return true;
    }
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, 0, 1);
    cudaDeviceCanAccessPeer(&can10, 1, 0);
    bool direct_p2p = (!force_mapped_host && can01 && can10);
    if (direct_p2p) {
        cudaSetDevice(0);
        cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
        if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) direct_p2p = false;
        cudaSetDevice(1);
        cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
        if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) direct_p2p = false;
        cudaGetLastError();
    }
    out_used_direct = direct_p2p;
    std::printf("\n[7%s] 2-GPU P2P & Graph Replay Suite (transport=%s)\n",
                force_mapped_host ? "-mapped" : "",
                direct_p2p ? "direct-P2P" : "mapped-host");

    auto alloc_p2p_buf = [&](int dev, size_t bytes, bool & is_host) -> void * {
        void * p = nullptr;
        cudaSetDevice(dev);
        if (!direct_p2p) {
            is_host = true;
            CUDA_CHECK(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
            void * dp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp, p, 0));
            if (dp != p) {
                std::fprintf(stderr, "mapped host pointer mismatch on dev %d\n", dev);
                std::exit(2);
            }
            return p;
        }
        is_host = false;
#ifdef FNFL_HIP
        CUDA_CHECK(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached));
#else
        CUDA_CHECK(cudaMalloc(&p, bytes));
#endif
        return p;
    };
    auto free_p2p_buf = [&](int dev, void * p, bool is_host) {
        if (!p) return;
        cudaSetDevice(dev);
        if (is_host) cudaFreeHost(p); else cudaFree(p);
    };

    cudaStream_t st[2]{};
    float * d_vec[2]{}, * d_vals[2]{}, * d_boost = nullptr;
    int32_t * d_ids[2]{};
    uint32_t * d_ring[2]{}, * d_g4[2]{}, * d_flag[2]{};
    float * d_st0[2]{}, * d_st1[2]{};
    half  * d_send_f16[2]{};
    bool ih_ring[2]{}, ih_g4[2]{}, ih_flag[2]{}, ih_st0[2]{}, ih_st1[2]{};
    const int N = 3840;
    const int N_PF = 65536; // 256 KB payload for batched prefill allreduce coherence testing

    for (int r = 0; r < 2; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamCreate(&st[r]));
        CUDA_CHECK(cudaMalloc(&d_vec[r],      N_PF * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_send_f16[r], N_PF * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_vals[r],     4 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ids[r],      4 * sizeof(int32_t)));
        d_ring[r] = static_cast<uint32_t *>(alloc_p2p_buf(r, 4 * N * sizeof(uint32_t), ih_ring[r]));
        d_g4[r]   = static_cast<uint32_t *>(alloc_p2p_buf(r, 8 * sizeof(uint32_t), ih_g4[r]));
        d_flag[r] = static_cast<uint32_t *>(alloc_p2p_buf(r, sizeof(uint32_t), ih_flag[r]));
        d_st0[r]  = static_cast<float *>(alloc_p2p_buf(r, N_PF * sizeof(float), ih_st0[r]));
        d_st1[r]  = static_cast<float *>(alloc_p2p_buf(r, N_PF * sizeof(float), ih_st1[r]));
        launch_p2p_sentinel_init(d_ring[r], 4 * N, st[r]);
        launch_p2p_sentinel_init(d_g4[r],   8,     st[r]);
        CUDA_CHECK(cudaMemsetAsync(d_flag[r], 0, sizeof(uint32_t), st[r]));
        CUDA_CHECK(cudaStreamSynchronize(st[r]));
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&d_boost, 16384 * sizeof(float)));

    bool ok = true;

    // 7a. Asymmetric-delay FIRST-STEP greedy_sync4 (directly tests the sentinel mismatch race!)
    {
        float hv0[4] = {1.5f, 9.0f, -2.0f, 4.0f};
        int32_t hi0[4] = {10, 20, 30, 40};
        float hv1[4] = {7.5f, 2.0f, -2.0f, 8.0f};
        int32_t hi1[4] = {110, 120, 25, 140};
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpy(d_vals[0], hv0, sizeof(hv0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids[0],  hi0, sizeof(hi0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMemcpy(d_vals[1], hv1, sizeof(hv1), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids[1],  hi1, sizeof(hi1), cudaMemcpyHostToDevice));

        std::thread t0([&]() {
            cudaSetDevice(0);
            // Delay GPU 0 so GPU 1 polls first on the very first invocation
            launch_gpu0_boost_keepalive(d_boost, 16384, 50000, st[0]);
            launch_p2p_greedy_sync4(d_vals[0], d_ids[0], d_g4[1], d_g4[0], st[0]);
            cudaStreamSynchronize(st[0]);
        });
        std::thread t1([&]() {
            cudaSetDevice(1);
            launch_p2p_greedy_sync4(d_vals[1], d_ids[1], d_g4[0], d_g4[1], st[1]);
            cudaStreamSynchronize(st[1]);
        });
        t0.join();
        t1.join();

        int32_t got0[4]{}, got1[4]{};
        const int32_t exp[4] = {110, 20, 25, 140};
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpy(got0, d_ids[0], sizeof(got0), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMemcpy(got1, d_ids[1], sizeof(got1), cudaMemcpyDeviceToHost));
        bool pass = true;
        for (int i = 0; i < 4; ++i) {
            if (got0[i] != exp[i] || got1[i] != exp[i]) pass = false;
        }
        std::printf("  [7a] First-step asymmetric-delay greedy_sync4: [%s]\n", pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    // 7b. Multi-epoch batched P2P allreduce: default single-buffer FP32 (single-threaded launch, 256 KB),
    //     double-buffered FP32, and double-buffered FP16 (detects stale L2/Infinity Cache reuse + NaN)
    {
        bool pass_sb = true, pass_db = true, pass_f16 = true;
        uint32_t epoch = 0;
        const int d0_dev = direct_p2p ? 0 : -1;
        const int d1_dev = direct_p2p ? 1 : -1;
        std::vector<float> a(N_PF), b(N_PF), o0(N_PF), o1(N_PF);

        const bool blocking_launch = []() {
            auto on = [](const char * k) {
                const char * v = std::getenv(k);
                return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
            };
            return on("HIP_LAUNCH_BLOCKING") || on("CUDA_LAUNCH_BLOCKING");
        }();
        auto dispatch_pair = [&](auto fn0, auto fn1) {
            if (blocking_launch) {
                std::thread t0([&]() { CUDA_CHECK(cudaSetDevice(0)); fn0(); });
                std::thread t1([&]() { CUDA_CHECK(cudaSetDevice(1)); fn1(); });
                t0.join();
                t1.join();
            } else {
                CUDA_CHECK(cudaSetDevice(0)); fn0();
                CUDA_CHECK(cudaSetDevice(1)); fn1();
            }
        };

        // Default engine single-buffer FP32 path (submitted from one host thread in async mode,
        // or two threads when *_LAUNCH_BLOCKING is active, across 4 back-to-back epochs)
        for (int iter = 0; iter < 4; ++iter) {
            for (int i = 0; i < N_PF; ++i) {
                a[i] = (float)(iter + 1) * 0.75f + (float)(i & 63) * 0.01f;
                b[i] = (float)(iter + 1) * 1.50f - (float)(i & 31) * 0.02f;
            }
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyAsync(d_vec[0], a.data(), N_PF * 4, cudaMemcpyHostToDevice, st[0]));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpyAsync(d_vec[1], b.data(), N_PF * 4, cudaMemcpyHostToDevice, st[1]));

            epoch += 2;
            const uint32_t ep = epoch - 1;
            dispatch_pair(
                [&]() { launch_p2p_allreduce_batch_f32(d_vec[0], d_st0[1], d_st0[0], d_flag[1], d_flag[0], ep, N_PF, st[0], d1_dev, d0_dev); },
                [&]() { launch_p2p_allreduce_batch_f32(d_vec[1], d_st0[0], d_st0[1], d_flag[0], d_flag[1], ep, N_PF, st[1], d0_dev, d1_dev); });

            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyAsync(o0.data(), d_vec[0], N_PF * 4, cudaMemcpyDeviceToHost, st[0]));
            CUDA_CHECK(cudaStreamSynchronize(st[0]));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpyAsync(o1.data(), d_vec[1], N_PF * 4, cudaMemcpyDeviceToHost, st[1]));
            CUDA_CHECK(cudaStreamSynchronize(st[1]));
            for (int i = 0; i < N_PF; ++i) {
                const float exp = a[i] + b[i];
                if (!std::isfinite(o0[i]) || !std::isfinite(o1[i]) ||
                    std::fabs(o0[i] - exp) > 1e-5f || std::fabs(o1[i] - exp) > 1e-5f) {
                    pass_sb = false;
                    break;
                }
            }
        }

        // Double-buffered FP32 path across 6 epochs
        for (int iter = 0; iter < 6; ++iter) {
            for (int i = 0; i < N_PF; ++i) {
                a[i] = (float)(iter + 1) * 1.25f + (float)(i & 31) * 0.01f;
                b[i] = (float)(iter + 1) * 2.50f - (float)(i & 15) * 0.02f;
            }
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpy(d_vec[0], a.data(), N_PF * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpy(d_vec[1], b.data(), N_PF * 4, cudaMemcpyHostToDevice));

            const int slot = (int)(epoch & 1u);
            const uint32_t ep = ++epoch;
            float * p0 = slot ? d_st1[0] : d_st0[0];
            float * p1 = slot ? d_st1[1] : d_st0[1];
            dispatch_pair(
                [&]() { launch_p2p_allreduce_batch_f32_db(d_vec[0], p1, p0, d_flag[1], d_flag[0], ep, N_PF, st[0], d1_dev, d0_dev); },
                [&]() { launch_p2p_allreduce_batch_f32_db(d_vec[1], p0, p1, d_flag[0], d_flag[1], ep, N_PF, st[1], d0_dev, d1_dev); });
            CUDA_CHECK(cudaSetDevice(0)); CUDA_CHECK(cudaStreamSynchronize(st[0]));
            CUDA_CHECK(cudaSetDevice(1)); CUDA_CHECK(cudaStreamSynchronize(st[1]));

            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpy(o0.data(), d_vec[0], N_PF * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpy(o1.data(), d_vec[1], N_PF * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N_PF; ++i) {
                const float exp = a[i] + b[i];
                if (!std::isfinite(o0[i]) || !std::isfinite(o1[i]) ||
                    std::fabs(o0[i] - exp) > 1e-5f || std::fabs(o1[i] - exp) > 1e-5f) {
                    pass_db = false;
                    break;
                }
            }
        }

        // Double-buffered FP16 path across 4 epochs
        for (int iter = 0; iter < 4; ++iter) {
            for (int i = 0; i < N_PF; ++i) {
                a[i] = (float)(iter + 1) * 0.5f;
                b[i] = (float)(iter + 1) * 0.25f;
            }
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpy(d_vec[0], a.data(), N_PF * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpy(d_vec[1], b.data(), N_PF * 4, cudaMemcpyHostToDevice));

            const int slot = (int)(epoch & 1u);
            const uint32_t ep = ++epoch;
            half * p0 = reinterpret_cast<half *>(slot ? d_st1[0] : d_st0[0]);
            half * p1 = reinterpret_cast<half *>(slot ? d_st1[1] : d_st0[1]);
            dispatch_pair(
                [&]() { launch_p2p_allreduce_batch_f16_db(d_vec[0], d_send_f16[0], p1, p0, d_flag[1], d_flag[0], ep, N_PF, st[0], d1_dev, d0_dev); },
                [&]() { launch_p2p_allreduce_batch_f16_db(d_vec[1], d_send_f16[1], p0, p1, d_flag[0], d_flag[1], ep, N_PF, st[1], d0_dev, d1_dev); });
            CUDA_CHECK(cudaSetDevice(0)); CUDA_CHECK(cudaStreamSynchronize(st[0]));
            CUDA_CHECK(cudaSetDevice(1)); CUDA_CHECK(cudaStreamSynchronize(st[1]));

            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpy(o0.data(), d_vec[0], N_PF * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpy(o1.data(), d_vec[1], N_PF * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N_PF; ++i) {
                const float exp = a[i] + b[i];
                if (!std::isfinite(o0[i]) || !std::isfinite(o1[i]) ||
                    std::fabs(o0[i] - exp) > 2e-2f || std::fabs(o1[i] - exp) > 2e-2f) {
                    pass_f16 = false;
                    break;
                }
            }
        }
        const bool pass = pass_sb && pass_db && pass_f16;
        std::printf("  [7b] Multi-epoch P2P batch allreduce (256KB: sb=%s db=%s f16=%s): [%s]\n",
                    pass_sb ? "OK" : "FAIL", pass_db ? "OK" : "FAIL", pass_f16 ? "OK" : "FAIL",
                    pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    // 7c. 2-GPU Graph capture & 8x replay of rotating sentinel allreduce + greedy_sync4
    {
        cudaGraph_t g[2]{};
        cudaGraphExec_t ge[2]{};
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaStreamBeginCapture(st[r], cudaStreamCaptureModeThreadLocal));
            for (int s = 0; s < 4; ++s) {
                launch_p2p_allreduce_sum_f32(d_vec[r], d_ring[1 - r] + s * N, d_ring[r] + s * N, N, st[r]);
            }
            launch_p2p_greedy_sync4(d_vals[r], d_ids[r], d_g4[1 - r], d_g4[r], st[r]);
            CUDA_CHECK(cudaStreamEndCapture(st[r], &g[r]));
            CUDA_CHECK(cudaGraphInstantiate(&ge[r], g[r], nullptr, nullptr, 0));
        }

        bool pass = true;
        for (int rep = 0; rep < 8; ++rep) {
            std::vector<float> a(N, (float)(rep + 1)), b(N, (float)(rep + 2));
            float hv0[4] = {(float) rep, 10.0f, 3.0f, (float) rep};
            float hv1[4] = {(float)(rep + 5), 1.0f, 3.0f, (float)(rep - 1)};
            int32_t hi0[4] = {1, 2, 50, 4};
            int32_t hi1[4] = {101, 102, 20, 104};
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpy(d_vec[0], a.data(), N * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vals[0], hv0, sizeof(hv0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ids[0],  hi0, sizeof(hi0), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpy(d_vec[1], b.data(), N * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vals[1], hv1, sizeof(hv1), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ids[1],  hi1, sizeof(hi1), cudaMemcpyHostToDevice));

            std::thread t0([&]() {
                cudaSetDevice(0);
                cudaGraphLaunch(ge[0], st[0]);
                cudaStreamSynchronize(st[0]);
            });
            std::thread t1([&]() {
                cudaSetDevice(1);
                cudaGraphLaunch(ge[1], st[1]);
                cudaStreamSynchronize(st[1]);
            });
            t0.join();
            t1.join();

            // After 4 sum-allreduces of identical copies: (a+b) * 8
            const float exp_v = ((float)(rep + 1) + (float)(rep + 2)) * 8.0f;
            float got_v0 = 0.0f, got_v1 = 0.0f;
            int32_t got_id0[4]{}, got_id1[4]{};
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpy(&got_v0, d_vec[0] + N - 1, 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_id0, d_ids[0], sizeof(got_id0), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpy(&got_v1, d_vec[1] + N - 1, 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_id1, d_ids[1], sizeof(got_id1), cudaMemcpyDeviceToHost));
            const int32_t exp_id[4] = {101, 2, 20, 4};
            if (!std::isfinite(got_v0) || !std::isfinite(got_v1) ||
                std::fabs(got_v0 - exp_v) > 1e-3f || std::fabs(got_v1 - exp_v) > 1e-3f) pass = false;
            for (int i = 0; i < 4; ++i) {
                if (got_id0[i] != exp_id[i] || got_id1[i] != exp_id[i]) pass = false;
            }
        }
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            cudaGraphExecDestroy(ge[r]);
            cudaGraphDestroy(g[r]);
        }
        std::printf("  [7c] 2-GPU Graph capture & 8x replay (4-slot ring + sync4): [%s]\n", pass ? "PASS" : "FAIL");
        ok = ok && pass;
    }

    cudaSetDevice(0);
    cudaFree(d_boost);
    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(r);
        cudaFree(d_vec[r]); cudaFree(d_send_f16[r]); cudaFree(d_vals[r]); cudaFree(d_ids[r]);
        free_p2p_buf(r, d_ring[r], ih_ring[r]);
        free_p2p_buf(r, d_g4[r],   ih_g4[r]);
        free_p2p_buf(r, d_flag[r], ih_flag[r]);
        free_p2p_buf(r, d_st0[r],  ih_st0[r]);
        free_p2p_buf(r, d_st1[r],  ih_st1[r]);
        cudaStreamDestroy(st[r]);
    }
    cudaSetDevice(0);
    return ok;
}

static bool test_two_gpu_p2p_and_graphs() {
    bool used_direct = false;
    const bool ok_primary = test_two_gpu_p2p_and_graphs_mode(false, used_direct);
    const bool ok_mapped  = used_direct ? test_two_gpu_p2p_and_graphs_mode(true, used_direct) : true;
    return ok_primary && ok_mapped;
}

// =============================================================================
// Test [8]: Phase 2a Offload Pointer-Table MXFP4 Parity (VRAM + Mapped Host) & 512-Expert Policy
// =============================================================================
static bool test_phase2a_offload_and_policy() {
    std::printf("\n[8] Phase 2a Offload Pointer-Table MXFP4 Parity (VRAM + Mapped Host) & 512-Expert Policy\n");
    bool ok = true;

    // 8a. Verify fn::runtime::policy::choose_swaps with n_exp = 512 (including e >= 256!)
    {
        const int n_layers = 4;
        const int n_exp = 512;
        std::vector<float> usage((size_t) n_layers * n_exp, 0.0f);
        std::vector<int32_t> slot_of((size_t) n_layers * n_exp, -1);
        for (int l = 0; l < n_layers; ++l) {
            for (int e = 0; e < 128; ++e) slot_of[(size_t) l * n_exp + e] = l * 128 + e;
        }
        // Make high-index experts (>= 256) hot and low-index resident experts cold
        usage[0 * n_exp + 300] = 10.0f;
        usage[2 * n_exp + 511] = 8.0f;
        fn::runtime::policy::adapt_options ao;
        ao.min_use = 2.0f; ao.min_gain = 1.5f; ao.max_swaps = 16;
        auto swaps = fn::runtime::policy::choose_swaps(n_layers, usage.data(), slot_of.data(), ao, n_exp);
        bool p = (swaps.size() == 2) &&
                 (swaps[0].layer == 0 && swaps[0].in == 300 && swaps[0].out < 128) &&
                 (swaps[1].layer == 2 && swaps[1].in == 511 && swaps[1].out < 128);
        std::printf("  [8a] expert_policy(n_exp=512) choose_swaps: got=%zu [%s]\n",
                    swaps.size(), p ? "PASS" : "FAIL");
        ok = ok && p;
    }

    // 8b. Verify packed pointer-table MXFP4 kernels (decode, verify4, prefill MMA) are BIT-EXACT
    //     vs contiguous VRAM resident arrays when half the experts live in VRAM and half live in
    //     non-coherent mapped host RAM!
    {
        constexpr int n_expert = 32;
        constexpr int top_k = 10;
        constexpr int D_lat = 768;
        constexpr int F_loc = 2048;
        constexpr int B = 32;
        const float relu_clamp = 16.0f;
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_loc, D_lat);

        std::mt19937 rng(20260417);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_e_dist(121, 131);
        std::normal_distribution<float> fdist(0.0f, 0.3f);

        std::vector<BlockMxfp4> raw_up((size_t) n_expert * lay.up_blks);
        std::vector<BlockMxfp4> raw_dn((size_t) n_expert * lay.dn_blks);
        for (auto & b : raw_up) { b.e = (uint8_t) exp_e_dist(rng); for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t) byte_dist(rng); }
        for (auto & b : raw_dn) { b.e = (uint8_t) exp_e_dist(rng); for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t) byte_dist(rng); }

        // Contiguous repacked VRAM arrays (oracle)
        std::vector<uint4> h_up_qs((size_t) n_expert * lay.up_blks), h_dn_qs((size_t) n_expert * lay.dn_blks);
        std::vector<uint8_t> h_up_e((size_t) n_expert * lay.up_blks), h_dn_e((size_t) n_expert * lay.dn_blks);
        repack_mxfp4_host(raw_up.data(), h_up_qs.data(), h_up_e.data(), raw_up.size());
        repack_mxfp4_host(raw_dn.data(), h_dn_qs.data(), h_dn_e.data(), raw_dn.size());

        uint4 * d_up_qs = nullptr, * d_dn_qs = nullptr;
        uint8_t * d_up_e = nullptr, * d_dn_e = nullptr;
        CUDA_CHECK(cudaMalloc(&d_up_qs, h_up_qs.size() * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_up_e,  h_up_e.size()));
        CUDA_CHECK(cudaMalloc(&d_dn_qs, h_dn_qs.size() * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_dn_e,  h_dn_e.size()));
        CUDA_CHECK(cudaMemcpy(d_up_qs, h_up_qs.data(), h_up_qs.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_up_e,  h_up_e.data(),  h_up_e.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dn_qs, h_dn_qs.data(), h_dn_qs.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dn_e,  h_dn_e.data(),  h_dn_e.size(), cudaMemcpyHostToDevice));

        // Packed host slab (non-coherent mapped on HIP / mapped pinned on CUDA) + half experts in VRAM pool
        const size_t slab_bytes = (size_t) n_expert * lay.total_bytes;
        void * h_slab_raw = nullptr;
#ifdef FNFL_HIP
        if (hipHostMalloc(&h_slab_raw, slab_bytes, hipHostMallocMapped | hipHostMallocNonCoherent | hipHostMallocPortable) != hipSuccess || !h_slab_raw) {
            (void) hipGetLastError();
            CUDA_CHECK(cudaHostAlloc(&h_slab_raw, slab_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        }
#else
        CUDA_CHECK(cudaHostAlloc(&h_slab_raw, slab_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
#endif
        void * h_slab_dp = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&h_slab_dp, h_slab_raw, 0));
        uint8_t * h_slab = static_cast<uint8_t *>(h_slab_raw);
        uint8_t * h_dev  = static_cast<uint8_t *>(h_slab_dp);

        for (int e = 0; e < n_expert; ++e) {
            uint8_t * dst = h_slab + (size_t) e * lay.total_bytes;
            std::memcpy(dst + lay.off_up_qs, h_up_qs.data() + (size_t) e * lay.up_blks, lay.up_blks * sizeof(uint4));
            std::memcpy(dst + lay.off_up_e,  h_up_e.data()  + (size_t) e * lay.up_blks, lay.up_blks);
            std::memcpy(dst + lay.off_dn_qs, h_dn_qs.data() + (size_t) e * lay.dn_blks, lay.dn_blks * sizeof(uint4));
            std::memcpy(dst + lay.off_dn_e,  h_dn_e.data()  + (size_t) e * lay.dn_blks, lay.dn_blks);
        }

        // Put even experts in VRAM hot pool, odd experts in mapped host RAM
        uint8_t * d_hot_pool = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hot_pool, (size_t)(n_expert / 2) * lay.total_bytes));
        std::vector<const uint8_t *> h_ptrs(n_expert, nullptr);
        for (int e = 0; e < n_expert; ++e) {
            if ((e & 1) == 0) {
                uint8_t * slot = d_hot_pool + (size_t)(e / 2) * lay.total_bytes;
                CUDA_CHECK(cudaMemcpy(slot, h_slab + (size_t) e * lay.total_bytes, lay.total_bytes, cudaMemcpyHostToDevice));
                h_ptrs[e] = slot;
            } else {
                h_ptrs[e] = h_dev + (size_t) e * lay.total_bytes;
            }
        }
        const uint8_t ** d_exp_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_exp_ptrs, (size_t) n_expert * sizeof(uint8_t *)));
        CUDA_CHECK(cudaMemcpy(d_exp_ptrs, h_ptrs.data(), (size_t) n_expert * sizeof(uint8_t *), cudaMemcpyHostToDevice));

        // Inputs & routing
        std::vector<float> h_lat((size_t) B * D_lat);
        for (float & v : h_lat) v = fdist(rng);
        std::vector<int32_t> h_ids((size_t) B * top_k);
        std::vector<float> h_w((size_t) B * top_k);
        for (int t = 0; t < B; ++t) {
            for (int k = 0; k < top_k; ++k) {
                h_ids[(size_t) t * top_k + k] = (t * 3 + k * 3) % n_expert;
                h_w[(size_t) t * top_k + k] = 0.05f + 0.01f * k;
            }
        }

        float * d_lat = nullptr, * d_w = nullptr, * d_part = nullptr, * d_out_ref = nullptr, * d_out_ptr = nullptr;
        int32_t * d_ids = nullptr, * d_off = nullptr, * d_st = nullptr, * d_ss = nullptr, * d_act = nullptr, * d_nact = nullptr;
        float * d_sw = nullptr;
        BlockQ8_1 * d_qx = nullptr, * d_qh = nullptr;
        half * d_hf16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_lat, (size_t) B * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_ids, (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_w,   (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_off, (size_t)(n_expert + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_st,  (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_ss,  (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_sw,  (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_act, (size_t) n_expert * 4));
        CUDA_CHECK(cudaMalloc(&d_nact, 4));
        CUDA_CHECK(cudaMalloc(&d_qx,  (size_t) B * (D_lat / 32) * sizeof(BlockQ8_1)));
        CUDA_CHECK(cudaMalloc(&d_qh,  (size_t) B * top_k * (F_loc / 32) * sizeof(BlockQ8_1)));
        CUDA_CHECK(cudaMalloc(&d_hf16,(size_t) B * top_k * F_loc * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_part,(size_t) B * top_k * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_out_ref, (size_t) B * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_out_ptr, (size_t) B * D_lat * 4));
        CUDA_CHECK(cudaMemcpy(d_lat, h_lat.data(), (size_t) B * D_lat * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), (size_t) B * top_k * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   (size_t) B * top_k * 4, cudaMemcpyHostToDevice));

        auto max_diff = [&](int n_floats) -> float {
            std::vector<float> a(n_floats), b(n_floats);
            CUDA_CHECK(cudaMemcpy(a.data(), d_out_ref, (size_t) n_floats * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(b.data(), d_out_ptr, (size_t) n_floats * 4, cudaMemcpyDeviceToHost));
            float mx = 0.0f;
            for (int i = 0; i < n_floats; ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30f;
                mx = std::max(mx, std::fabs(a[i] - b[i]));
            }
            return mx;
        };

        // 1) B=1 decode
        launch_mxfp4_repacked_moe_up_q8(d_up_qs, d_up_e, d_lat, d_ids, d_qh, d_out_ref, top_k, F_loc, relu_clamp, 0, nullptr);
        launch_mxfp4_repacked_moe_down_accum(d_dn_qs, d_dn_e, d_qh, d_ids, d_w, d_part, d_out_ref, top_k, D_lat, F_loc, 0, nullptr);
        launch_mxfp4_repacked_moe_up_q8(nullptr, nullptr, d_lat, d_ids, d_qh, d_out_ptr, top_k, F_loc, relu_clamp, 0, d_exp_ptrs);
        launch_mxfp4_repacked_moe_down_accum(nullptr, nullptr, d_qh, d_ids, d_w, d_part, d_out_ptr, top_k, D_lat, F_loc, 0, d_exp_ptrs);
        CUDA_CHECK(cudaDeviceSynchronize());
        const float d_dec = max_diff(D_lat);

        // 2) B=4 verify4
        launch_moe_group_by_expert(d_ids, d_w, d_off, d_st, d_ss, d_sw, d_act, d_nact, 4, top_k, n_expert, 0);
        launch_mxfp4_grouped_moe_verify4(d_up_qs, d_up_e, d_dn_qs, d_dn_e, d_lat, d_off, d_st, d_ss, d_sw,
                                         d_qx, d_qh, d_part, d_out_ref, top_k, n_expert, D_lat, F_loc, relu_clamp, 0, nullptr);
        launch_mxfp4_grouped_moe_verify4(nullptr, nullptr, nullptr, nullptr, d_lat, d_off, d_st, d_ss, d_sw,
                                         d_qx, d_qh, d_part, d_out_ptr, top_k, n_expert, D_lat, F_loc, relu_clamp, 0, d_exp_ptrs);
        CUDA_CHECK(cudaDeviceSynchronize());
        const float d_v4 = max_diff(4 * D_lat);

        // 3) B=32 prefill MMA + Q8 grouped prefill (+ WMMA on CUDA)
        launch_moe_group_by_expert(d_ids, d_w, d_off, d_st, d_ss, d_sw, d_act, d_nact, B, top_k, n_expert, 0);
        launch_mxfp4_grouped_moe_prefill_mma(d_up_qs, d_up_e, d_dn_qs, d_dn_e, d_lat, d_off, d_st, d_ss, d_sw,
                                             d_hf16, d_part, d_out_ref, B, top_k, n_expert, D_lat, F_loc, relu_clamp, 0, nullptr);
        launch_mxfp4_grouped_moe_prefill_mma(nullptr, nullptr, nullptr, nullptr, d_lat, d_off, d_st, d_ss, d_sw,
                                             d_hf16, d_part, d_out_ptr, B, top_k, n_expert, D_lat, F_loc, relu_clamp, 0, d_exp_ptrs);
        CUDA_CHECK(cudaDeviceSynchronize());
        const float d_mma = max_diff(B * D_lat);

        launch_mxfp4_grouped_moe_prefill(d_up_qs, d_up_e, d_dn_qs, d_dn_e, d_lat, d_off, d_st, d_ss, d_sw,
                                         d_act, d_qx, d_qh, d_part, d_out_ref, B, top_k, n_expert, D_lat, F_loc, relu_clamp, 0, nullptr);
        launch_mxfp4_grouped_moe_prefill(nullptr, nullptr, nullptr, nullptr, d_lat, d_off, d_st, d_ss, d_sw,
                                         d_act, d_qx, d_qh, d_part, d_out_ptr, B, top_k, n_expert, D_lat, F_loc, relu_clamp, 0, d_exp_ptrs);
        CUDA_CHECK(cudaDeviceSynchronize());
        const float d_q8p = max_diff(B * D_lat);

        // 4) Capture B=1 decode into a CUDA/HIP graph, then repeatedly swap/evict experts between VRAM
        //    and mapped host (updating d_exp_ptrs in place) and verify graph replay stays BIT-EXACT!
        cudaStream_t gs = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&gs, cudaStreamNonBlocking));
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(gs, cudaStreamCaptureModeThreadLocal));
        launch_mxfp4_repacked_moe_up_q8(nullptr, nullptr, d_lat, d_ids, d_qh, d_out_ptr, top_k, F_loc, relu_clamp, gs, d_exp_ptrs);
        launch_mxfp4_repacked_moe_down_accum(nullptr, nullptr, d_qh, d_ids, d_w, d_part, d_out_ptr, top_k, D_lat, F_loc, gs, d_exp_ptrs);
        CUDA_CHECK(cudaStreamEndCapture(gs, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        // Oracle B=1 decode in d_out_ref
        launch_mxfp4_repacked_moe_up_q8(d_up_qs, d_up_e, d_lat, d_ids, d_qh, d_out_ref, top_k, F_loc, relu_clamp, gs, nullptr);
        launch_mxfp4_repacked_moe_down_accum(d_dn_qs, d_dn_e, d_qh, d_ids, d_w, d_part, d_out_ref, top_k, D_lat, F_loc, gs, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(gs));

        float d_swap_graph = 0.0f;
        // Evict all even experts to host and promote odd experts into VRAM slots across 2 rounds
        for (int round = 0; round < 2; ++round) {
            const int hot_parity = (round == 0) ? 1 : 0;
            for (int e = 0; e < n_expert; ++e) {
                if ((e & 1) == hot_parity) {
                    uint8_t * slot = d_hot_pool + (size_t)(e / 2) * lay.total_bytes;
                    CUDA_CHECK(cudaMemcpyAsync(slot, h_slab + (size_t) e * lay.total_bytes, lay.total_bytes, cudaMemcpyHostToDevice, gs));
                    h_ptrs[e] = slot;
                } else {
                    h_ptrs[e] = h_dev + (size_t) e * lay.total_bytes;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_exp_ptrs, h_ptrs.data(), (size_t) n_expert * sizeof(uint8_t *), cudaMemcpyHostToDevice, gs));
            CUDA_CHECK(cudaGraphLaunch(ge, gs));
            CUDA_CHECK(cudaStreamSynchronize(gs));
            d_swap_graph = std::max(d_swap_graph, max_diff(D_lat));
        }
        CUDA_CHECK(cudaGraphExecDestroy(ge));
        CUDA_CHECK(cudaGraphDestroy(g));
        CUDA_CHECK(cudaStreamDestroy(gs));

        const bool p = (d_dec == 0.0f && d_v4 == 0.0f && d_mma == 0.0f && d_q8p == 0.0f && d_swap_graph == 0.0f);
        std::printf("  [8b] Pointer-table (50%% VRAM + 50%% mapped host) vs contiguous: decode=%.3e v4=%.3e mma=%.3e q8p=%.3e swap+graph=%.3e [%s]\n",
                    d_dec, d_v4, d_mma, d_q8p, d_swap_graph, p ? "BIT-EXACT PASS" : "FAIL");
        ok = ok && p;

        cudaFree(d_up_qs); cudaFree(d_up_e); cudaFree(d_dn_qs); cudaFree(d_dn_e);
        cudaFree(d_hot_pool); cudaFree(d_exp_ptrs); cudaFreeHost(h_slab_raw);
        cudaFree(d_lat); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_off);
        cudaFree(d_st); cudaFree(d_ss); cudaFree(d_sw); cudaFree(d_act); cudaFree(d_nact);
        cudaFree(d_qx); cudaFree(d_qh); cudaFree(d_hf16); cudaFree(d_part);
        cudaFree(d_out_ref); cudaFree(d_out_ptr);
    }

    return ok;
}

// ---------------- Test 9: Phase 2b IQ2/IQ3/IQ4_XS/Q2_K..Q6_K LatentMoE Parity ----------------
static bool test_phase2b_iq_moe() {
    std::printf("\n[9] Phase 2b IQ2/IQ3/IQ4_XS/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K & Hybrid LatentMoE Parity\n");
    bool ok = true;

    // [9a] Verify case-insensitive GGML K-quant spelling normalization
    {
        ExpertFmt f{};
        const std::pair<const char *, ExpertFmt> spellings[] = {
            {"mxfp4", ExpertFmt::MXFP4}, {"iq2_xxs", ExpertFmt::IQ2_XXS}, {"iq2_xs", ExpertFmt::IQ2_XS},
            {"iq2_s", ExpertFmt::IQ2_S}, {"iq3_xxs", ExpertFmt::IQ3_XXS}, {"iq3_s", ExpertFmt::IQ3_S},
            {"iq4_xs", ExpertFmt::IQ4_XS}, {"q2_K", ExpertFmt::Q2_K}, {"q3_K", ExpertFmt::Q3_K},
            {"q4_K", ExpertFmt::Q4_K}, {"q5_K", ExpertFmt::Q5_K}, {"q6_K", ExpertFmt::Q6_K},
            {"q4_k", ExpertFmt::Q4_K}, {"q6_k", ExpertFmt::Q6_K},
        };
        bool sp_ok = true;
        for (const auto & kv : spellings) {
            if (!expert_fmt_from_name(kv.first, f) || f != kv.second) sp_ok = false;
        }
        std::printf("  [9a] GGML quant spelling normalization (incl. q2_K..q6_K): [%s]\n", sp_ok ? "PASS" : "FAIL");
        ok = ok && sp_ok;
    }

    std::vector<void *> grid_allocs;
    NemochonkIqGrids grids;
    if (!upload_iq_grids(grids, grid_allocs)) {
        std::printf("  [9] upload_iq_grids FAIL\n");
        return false;
    }

    auto fill_valid_blocks = [](ExpertFmt fmt, std::vector<uint8_t> & buf, std::mt19937 & rng) {
        const size_t bb = (size_t) expert_fmt_block_bytes(fmt);
        const size_t n_blks = buf.size() / bb;
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_real_distribution<float> scale_dist(0.01f, 0.08f);
        std::uniform_int_distribution<int> mxfp4_e_dist(121, 127);
        for (size_t b = 0; b < n_blks; ++b) {
            uint8_t * p = buf.data() + b * bb;
            for (size_t i = 0; i < bb; ++i) p[i] = (uint8_t) byte_dist(rng);
            if (fmt == ExpertFmt::MXFP4) {
                p[0] = (uint8_t) mxfp4_e_dist(rng);
            } else if (fmt == ExpertFmt::Q2_K) {
                uint16_t d16 = fn::quant::f32_to_f16(scale_dist(rng) * 0.2f);
                uint16_t m16 = fn::quant::f32_to_f16(scale_dist(rng) * 0.1f);
                p[80] = (uint8_t)(d16 & 0xFFu); p[81] = (uint8_t)(d16 >> 8);
                p[82] = (uint8_t)(m16 & 0xFFu); p[83] = (uint8_t)(m16 >> 8);
            } else if (fmt == ExpertFmt::Q3_K) {
                uint16_t d16 = fn::quant::f32_to_f16(scale_dist(rng) * 0.2f);
                p[108] = (uint8_t)(d16 & 0xFFu); p[109] = (uint8_t)(d16 >> 8);
            } else if (fmt == ExpertFmt::Q6_K) {
                uint16_t d16 = fn::quant::f32_to_f16(scale_dist(rng) * 0.2f);
                p[208] = (uint8_t)(d16 & 0xFFu);
                p[209] = (uint8_t)(d16 >> 8);
            } else if (fmt == ExpertFmt::Q4_K || fmt == ExpertFmt::Q5_K) {
                uint16_t d16 = fn::quant::f32_to_f16(scale_dist(rng) * 0.1f);
                uint16_t m16 = fn::quant::f32_to_f16(scale_dist(rng) * 0.05f);
                p[0] = (uint8_t)(d16 & 0xFFu); p[1] = (uint8_t)(d16 >> 8);
                p[2] = (uint8_t)(m16 & 0xFFu); p[3] = (uint8_t)(m16 >> 8);
            } else {
                // IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS all store FP16 d at offset 0
                uint16_t d16 = fn::quant::f32_to_f16(scale_dist(rng) * 0.2f);
                p[0] = (uint8_t)(d16 & 0xFFu);
                p[1] = (uint8_t)(d16 >> 8);
            }
        }
    };

    auto cpu_decode_row = [](ExpertFmt fmt, const uint8_t * src, float * dst, int K) {
        if (fmt == ExpertFmt::MXFP4) {
            const int nb = K / 32;
            for (int b = 0; b < nb; ++b) {
                const BlockMxfp4 * blk = reinterpret_cast<const BlockMxfp4 *>(src + (size_t) b * 17u);
                const float sc = (blk->e < 2) ? (blk->e == 0 ? std::ldexp(1.0f, -128) : std::ldexp(1.0f, -127))
                                              : std::ldexp(1.0f, (int) blk->e - 128);
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j]      = sc * (float) KVALUES_MXFP4[blk->qs[j] & 0xF];
                    dst[b * 32 + j + 16] = sc * (float) KVALUES_MXFP4[blk->qs[j] >> 4];
                }
            }
            return;
        }
        if (fmt == ExpertFmt::Q2_K) {
            const int nb = K / 256;
            for (int sb = 0; sb < nb; ++sb) {
                const uint8_t * b = src + (size_t) sb * 84u;
                const float d    = fn::quant::f16_to_f32((uint16_t)(b[80] | (b[81] << 8)));
                const float dmin = fn::quant::f16_to_f32((uint16_t)(b[82] | (b[83] << 8)));
                float * y = dst + sb * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const int half = ib >> 2, j = ib & 3;
                    const uint8_t sc0 = b[8 * half + 2 * j + 0], sc1 = b[8 * half + 2 * j + 1];
                    const float dl0 = d * (float)(sc0 & 0xF), ml0 = dmin * (float)(sc0 >> 4);
                    const float dl1 = d * (float)(sc1 & 0xF), ml1 = dmin * (float)(sc1 >> 4);
                    const uint8_t * qs = b + 16 + 32 * half;
                    for (int l = 0; l < 16; ++l) {
                        y[ib * 32 + l]      = dl0 * (float)((qs[l]      >> (2 * j)) & 3) - ml0;
                        y[ib * 32 + l + 16] = dl1 * (float)((qs[l + 16] >> (2 * j)) & 3) - ml1;
                    }
                }
            }
            return;
        }
        if (fmt == ExpertFmt::Q3_K) {
            const int nb = K / 256;
            auto q3k_sc = [](const uint8_t * sc, int is) -> int {
                const int lo = (is < 8) ? (sc[is] & 0xF) : (sc[is - 8] >> 4);
                const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
                return (lo | (hi << 4)) - 32;
            };
            for (int sb = 0; sb < nb; ++sb) {
                const uint8_t * b = src + (size_t) sb * 110u;
                const float d = fn::quant::f16_to_f32((uint16_t)(b[108] | (b[109] << 8)));
                float * y = dst + sb * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const int half = ib >> 2, j = ib & 3;
                    const float dl0 = d * (float) q3k_sc(b + 96, 8 * half + 2 * j + 0);
                    const float dl1 = d * (float) q3k_sc(b + 96, 8 * half + 2 * j + 1);
                    const uint8_t * qs = b + 32 + 32 * half;
                    for (int l = 0; l < 16; ++l) {
                        const int c0 = ((qs[l]      >> (2 * j)) & 3) + (((b[l]      >> (4 * half + j)) & 1) << 2) - 4;
                        const int c1 = ((qs[l + 16] >> (2 * j)) & 3) + (((b[l + 16] >> (4 * half + j)) & 1) << 2) - 4;
                        y[ib * 32 + l]      = dl0 * (float) c0;
                        y[ib * 32 + l + 16] = dl1 * (float) c1;
                    }
                }
            }
            return;
        }
        fn::quant::wfmt wf{};
        fn::quant::wfmt_of_name(expert_fmt_name(fmt), wf);
        fn::quant::decode_row(wf, src, dst, K);
    };

    struct Case { ExpertFmt up; ExpertFmt dn; int f_loc; };
    const Case cases[] = {
        { ExpertFmt::IQ2_XXS, ExpertFmt::IQ2_XXS, 2048 },
        { ExpertFmt::IQ2_XS,  ExpertFmt::IQ2_XS,  2048 },
        { ExpertFmt::IQ2_S,   ExpertFmt::IQ2_S,   2048 },
        { ExpertFmt::IQ3_XXS, ExpertFmt::IQ3_XXS, 2048 },
        { ExpertFmt::IQ3_S,   ExpertFmt::IQ3_S,   2048 },
        { ExpertFmt::IQ4_XS,  ExpertFmt::IQ4_XS,  2048 },
        { ExpertFmt::Q2_K,    ExpertFmt::Q2_K,    2048 },
        { ExpertFmt::Q3_K,    ExpertFmt::Q3_K,    2048 },
        { ExpertFmt::Q4_K,    ExpertFmt::Q4_K,    2048 },
        { ExpertFmt::Q5_K,    ExpertFmt::Q5_K,    2048 },
        { ExpertFmt::Q6_K,    ExpertFmt::Q6_K,    2048 },
        { ExpertFmt::IQ2_S,   ExpertFmt::IQ3_XXS, 2048 }, // real IQ2_M hybrid layer
        { ExpertFmt::MXFP4,   ExpertFmt::IQ3_S,   2048 }, // raw MXFP4 + IQ3_S hybrid layer
        { ExpertFmt::IQ2_S,   ExpertFmt::Q5_K,    4096 }, // TP=1 full F_loc=4096 width
    };

    constexpr int n_expert  = 16;
    constexpr int top_k     = 10;
    constexpr int D_lat     = 768;
    constexpr int F_loc_max = 4096;
    constexpr int B         = 16;
    const float relu_clamp  = 16.0f;

    std::mt19937 rng(20260418);
    std::normal_distribution<float> fdist(0.0f, 0.35f);
    std::vector<float> h_lat((size_t) B * D_lat);
    for (float & v : h_lat) v = fdist(rng);
    std::vector<int32_t> h_ids((size_t) B * top_k);
    std::vector<float> h_w((size_t) B * top_k);
    for (int t = 0; t < B; ++t) {
        for (int k = 0; k < top_k; ++k) {
            h_ids[(size_t) t * top_k + k] = (t * 3 + k) % n_expert;
            h_w[(size_t) t * top_k + k]   = 0.05f + 0.01f * k;
        }
    }

    float * d_lat = nullptr, * d_w = nullptr, * d_part = nullptr;
    float * d_out_b1 = nullptr, * d_out_v4 = nullptr, * d_out_pf = nullptr;
    float * d_ptr_b1 = nullptr, * d_ptr_v4 = nullptr, * d_ptr_pf = nullptr;
    int32_t * d_ids = nullptr, * d_off = nullptr, * d_st = nullptr, * d_ss = nullptr, * d_act = nullptr, * d_nact = nullptr;
    float * d_sw = nullptr;
    BlockQ8_1 * d_qx = nullptr, * d_qh = nullptr;
    CUDA_CHECK(cudaMalloc(&d_lat, (size_t) B * D_lat * 4));
    CUDA_CHECK(cudaMalloc(&d_ids, (size_t) B * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_w,   (size_t) B * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_off, (size_t)(n_expert + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_st,  (size_t) B * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_ss,  (size_t) B * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_sw,  (size_t) B * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_act, (size_t) n_expert * 4));
    CUDA_CHECK(cudaMalloc(&d_nact, 4));
    CUDA_CHECK(cudaMalloc(&d_qx,  (size_t) B * (D_lat / 32) * sizeof(BlockQ8_1)));
    CUDA_CHECK(cudaMalloc(&d_qh,  (size_t) B * top_k * (F_loc_max / 32) * sizeof(BlockQ8_1)));
    CUDA_CHECK(cudaMalloc(&d_part,(size_t) B * top_k * D_lat * 4));
    CUDA_CHECK(cudaMalloc(&d_out_b1, (size_t) B * D_lat * 4));
    CUDA_CHECK(cudaMalloc(&d_out_v4, (size_t) 4 * D_lat * 4));
    CUDA_CHECK(cudaMalloc(&d_out_pf, (size_t) B * D_lat * 4));
    CUDA_CHECK(cudaMalloc(&d_ptr_b1, (size_t) B * D_lat * 4));
    CUDA_CHECK(cudaMalloc(&d_ptr_v4, (size_t) 4 * D_lat * 4));
    CUDA_CHECK(cudaMalloc(&d_ptr_pf, (size_t) B * D_lat * 4));
    CUDA_CHECK(cudaMemcpy(d_lat, h_lat.data(), (size_t) B * D_lat * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), (size_t) B * top_k * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   (size_t) B * top_k * 4, cudaMemcpyHostToDevice));

    auto exact_finite_eq = [](const std::vector<float> & a, const std::vector<float> & b, size_t n) -> bool {
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
            if (a[i] != b[i]) return false;
        }
        return std::memcmp(a.data(), b.data(), n * sizeof(float)) == 0;
    };

    for (const auto & tc : cases) {
        const int F_loc = tc.f_loc;
        const ExpertSlabLayout lay = expert_slab_layout(tc.up, tc.dn, F_loc, D_lat);
        std::vector<uint8_t> h_up((size_t) n_expert * lay.up_bytes);
        std::vector<uint8_t> h_dn((size_t) n_expert * lay.dn_bytes);
        fill_valid_blocks(tc.up, h_up, rng);
        fill_valid_blocks(tc.dn, h_dn, rng);

        // CPU FP32 reference for token 0
        std::vector<float> cpu_out(D_lat, 0.0f);
        std::vector<float> up_row(D_lat), dn_row(F_loc), hid(F_loc);
        const size_t up_rb = lay.up_bytes / (size_t) F_loc;
        const size_t dn_rb = lay.dn_bytes / (size_t) D_lat;
        for (int k = 0; k < top_k; ++k) {
            const int e = h_ids[k];
            const float w = h_w[k];
            const uint8_t * eup = h_up.data() + (size_t) e * lay.up_bytes;
            const uint8_t * edn = h_dn.data() + (size_t) e * lay.dn_bytes;
            for (int r = 0; r < F_loc; ++r) {
                cpu_decode_row(tc.up, eup + (size_t) r * up_rb, up_row.data(), D_lat);
                double acc = 0.0;
                for (int c = 0; c < D_lat; ++c) acc += (double) up_row[c] * (double) h_lat[c];
                float x = (float) acc;
                if (x <= 0.0f) hid[r] = 0.0f;
                else {
                    float t = relu_clamp * std::tanh(x / relu_clamp);
                    hid[r] = t * t;
                }
            }
            for (int r = 0; r < D_lat; ++r) {
                cpu_decode_row(tc.dn, edn + (size_t) r * dn_rb, dn_row.data(), F_loc);
                double acc = 0.0;
                for (int c = 0; c < F_loc; ++c) acc += (double) dn_row[c] * (double) hid[c];
                cpu_out[r] += w * (float) acc;
            }
        }

        // Upload contiguous VRAM weights
        uint8_t * d_up = nullptr, * d_dn = nullptr;
        CUDA_CHECK(cudaMalloc(&d_up, h_up.size()));
        CUDA_CHECK(cudaMalloc(&d_dn, h_dn.size()));
        CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dn, h_dn.data(), h_dn.size(), cudaMemcpyHostToDevice));

        // Build packed pointer-table offload slab (50% VRAM + 50% mapped host RAM)
        const size_t slab_bytes = (size_t) n_expert * lay.total_bytes;
        void * h_slab_raw = nullptr;
#ifdef FNFL_HIP
        if (hipHostMalloc(&h_slab_raw, slab_bytes, hipHostMallocMapped | hipHostMallocNonCoherent | hipHostMallocPortable) != hipSuccess || !h_slab_raw) {
            (void) hipGetLastError();
            CUDA_CHECK(cudaHostAlloc(&h_slab_raw, slab_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        }
#else
        CUDA_CHECK(cudaHostAlloc(&h_slab_raw, slab_bytes, cudaHostAllocMapped | cudaHostAllocPortable));
#endif
        void * h_slab_dp = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&h_slab_dp, h_slab_raw, 0));
        uint8_t * h_slab = static_cast<uint8_t *>(h_slab_raw);
        uint8_t * h_dev  = static_cast<uint8_t *>(h_slab_dp);
        uint8_t * d_hot  = nullptr;
        CUDA_CHECK(cudaMalloc(&d_hot, (size_t)(n_expert / 2) * lay.total_bytes));
        std::vector<const uint8_t *> h_ptrs(n_expert, nullptr);
        for (int e = 0; e < n_expert; ++e) {
            uint8_t * dst = h_slab + (size_t) e * lay.total_bytes;
            std::memcpy(dst + lay.off_up, h_up.data() + (size_t) e * lay.up_bytes, lay.up_bytes);
            std::memcpy(dst + lay.off_dn, h_dn.data() + (size_t) e * lay.dn_bytes, lay.dn_bytes);
            if ((e & 1) == 0) {
                uint8_t * slot = d_hot + (size_t)(e / 2) * lay.total_bytes;
                CUDA_CHECK(cudaMemcpy(slot, dst, lay.total_bytes, cudaMemcpyHostToDevice));
                h_ptrs[e] = slot;
            } else {
                h_ptrs[e] = h_dev + (size_t) e * lay.total_bytes;
            }
        }
        const uint8_t ** d_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptrs, (size_t) n_expert * sizeof(uint8_t *)));
        CUDA_CHECK(cudaMemcpy(d_ptrs, h_ptrs.data(), (size_t) n_expert * sizeof(uint8_t *), cudaMemcpyHostToDevice));

        // 1) B=1 decode (contiguous + pointer-table)
        for (int t = 0; t < B; ++t) {
            launch_iq_moe_up(tc.up, d_up, d_lat + (size_t) t * D_lat, d_ids + (size_t) t * top_k,
                             d_qh, grids, top_k, D_lat, F_loc, relu_clamp, 0, nullptr);
            launch_iq_moe_down_accum(tc.dn, d_dn, d_qh, d_ids + (size_t) t * top_k, d_w + (size_t) t * top_k,
                                     d_part, d_out_b1 + (size_t) t * D_lat, grids, top_k, D_lat, F_loc, lay.off_dn, 0, nullptr);
            launch_iq_moe_up(tc.up, nullptr, d_lat + (size_t) t * D_lat, d_ids + (size_t) t * top_k,
                             d_qh, grids, top_k, D_lat, F_loc, relu_clamp, 0, d_ptrs);
            launch_iq_moe_down_accum(tc.dn, nullptr, d_qh, d_ids + (size_t) t * top_k, d_w + (size_t) t * top_k,
                                     d_part, d_ptr_b1 + (size_t) t * D_lat, grids, top_k, D_lat, F_loc, lay.off_dn, 0, d_ptrs);
        }
        // 2) B=4 verify4 (contiguous + pointer-table)
        launch_moe_group_by_expert(d_ids, d_w, d_off, d_st, d_ss, d_sw, d_act, d_nact, 4, top_k, n_expert, 0);
        launch_iq_grouped_moe_verify4(tc.up, tc.dn, d_up, d_dn, d_lat, d_off, d_st, d_ss, d_sw,
                                      d_qx, d_qh, d_part, d_out_v4, grids, top_k, n_expert, D_lat, F_loc, lay.off_dn, relu_clamp, 0, nullptr);
        launch_iq_grouped_moe_verify4(tc.up, tc.dn, nullptr, nullptr, d_lat, d_off, d_st, d_ss, d_sw,
                                      d_qx, d_qh, d_part, d_ptr_v4, grids, top_k, n_expert, D_lat, F_loc, lay.off_dn, relu_clamp, 0, d_ptrs);
        // 3) B=16 prefill (contiguous + pointer-table)
        launch_moe_group_by_expert(d_ids, d_w, d_off, d_st, d_ss, d_sw, d_act, d_nact, B, top_k, n_expert, 0);
        launch_iq_grouped_moe_prefill(tc.up, tc.dn, d_up, d_dn, d_lat, d_off, d_st, d_ss, d_sw, d_act,
                                      d_qx, d_qh, d_part, d_out_pf, grids, B, top_k, n_expert, D_lat, F_loc, lay.off_dn, relu_clamp, 0, nullptr);
        launch_iq_grouped_moe_prefill(tc.up, tc.dn, nullptr, nullptr, d_lat, d_off, d_st, d_ss, d_sw, d_act,
                                      d_qx, d_qh, d_part, d_ptr_pf, grids, B, top_k, n_expert, D_lat, F_loc, lay.off_dn, relu_clamp, 0, d_ptrs);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hb1((size_t) B * D_lat), hv4((size_t) 4 * D_lat), hpf((size_t) B * D_lat);
        std::vector<float> hpb1((size_t) B * D_lat), hpv4((size_t) 4 * D_lat), hppf((size_t) B * D_lat);
        CUDA_CHECK(cudaMemcpy(hb1.data(),  d_out_b1, hb1.size()  * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv4.data(),  d_out_v4, hv4.size()  * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hpf.data(),  d_out_pf, hpf.size()  * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hpb1.data(), d_ptr_b1, hpb1.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hpv4.data(), d_ptr_v4, hpv4.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hppf.data(), d_ptr_pf, hppf.size() * 4, cudaMemcpyDeviceToHost));

        double err2 = 0.0, ref2 = 0.0;
        bool finite = true;
        for (int i = 0; i < D_lat; ++i) {
            if (!std::isfinite(hb1[i]) || !std::isfinite(cpu_out[i])) finite = false;
            double d = (double) hb1[i] - (double) cpu_out[i];
            err2 += d * d;
            ref2 += (double) cpu_out[i] * (double) cpu_out[i];
        }
        const double rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;

        const bool eq_v4   = exact_finite_eq(hv4,  hb1, hv4.size());
        const bool eq_pf   = exact_finite_eq(hpf,  hb1, hpf.size());
        const bool eq_pb1  = exact_finite_eq(hpb1, hb1, hpb1.size());
        const bool eq_pv4  = exact_finite_eq(hpv4, hb1, hpv4.size());
        const bool eq_ppf  = exact_finite_eq(hppf, hb1, hppf.size());

        const bool p = finite && rel_l2 < 2.0e-2 && eq_v4 && eq_pf && eq_pb1 && eq_pv4 && eq_ppf;
        std::printf("  [9] %-7s/%-7s F=%4d: cpu_rel_l2=%.3e bitexact(v4=%d pf=%d ptr_b1=%d ptr_v4=%d ptr_pf=%d) [%s]\n",
                    expert_fmt_name(tc.up), expert_fmt_name(tc.dn), F_loc, rel_l2,
                    (int) eq_v4, (int) eq_pf, (int) eq_pb1, (int) eq_pv4, (int) eq_ppf,
                    p ? "BIT-EXACT PASS" : "FAIL");
        ok = ok && p;

        cudaFree(d_up); cudaFree(d_dn); cudaFree(d_hot); cudaFree(d_ptrs); cudaFreeHost(h_slab_raw);
    }

    cudaFree(d_lat); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_off);
    cudaFree(d_st); cudaFree(d_ss); cudaFree(d_sw); cudaFree(d_act); cudaFree(d_nact);
    cudaFree(d_qx); cudaFree(d_qh); cudaFree(d_part);
    cudaFree(d_out_b1); cudaFree(d_out_v4); cudaFree(d_out_pf);
    cudaFree(d_ptr_b1); cudaFree(d_ptr_v4); cudaFree(d_ptr_pf);
    for (void * p : grid_allocs) cudaFree(p);
    return ok;
}

static bool test_phase2c_tp1_full_width() {
    std::printf("\n[10] Phase 2c TP=1 full-width kernels (F_exp=4096, H_gdp=24, H_mqa=16)\n");
    bool ok = true;
    std::mt19937 rng(20260420);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // 10a: MXFP4 F_loc=4096 (B=1 decode vs B=4 verify4 vs B=12 prefill Q8 + MMA, contiguous + pointer table)
    {
        constexpr int n_exp = 16, top_k = 10, D_lat = 768, F_loc = 4096, B = 12;
        const float relu_clamp = 16.0f;
        const int up_blks = F_loc * (D_lat / 32);
        const int dn_blks = D_lat * (F_loc / 32);
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_loc, D_lat);

        std::vector<uint4>   h_up_qs((size_t) n_exp * up_blks);
        std::vector<uint8_t> h_up_e ((size_t) n_exp * up_blks);
        std::vector<uint4>   h_dn_qs((size_t) n_exp * dn_blks);
        std::vector<uint8_t> h_dn_e ((size_t) n_exp * dn_blks);
        for (size_t i = 0; i < h_up_qs.size(); ++i) {
            h_up_qs[i] = make_uint4(rng(), rng(), rng(), rng());
            h_up_e[i]  = (uint8_t)(124 + (rng() & 7));
        }
        for (size_t i = 0; i < h_dn_qs.size(); ++i) {
            h_dn_qs[i] = make_uint4(rng(), rng(), rng(), rng());
            h_dn_e[i]  = (uint8_t)(124 + (rng() & 7));
        }
        std::vector<float> h_lat((size_t) B * D_lat);
        for (float & v : h_lat) v = nd(rng);
        std::vector<int32_t> h_ids((size_t) B * top_k);
        std::vector<float>   h_w  ((size_t) B * top_k);
        for (int t = 0; t < B; ++t) {
            for (int k = 0; k < top_k; ++k) {
                h_ids[(size_t) t * top_k + k] = (t + k) % n_exp;
                h_w  [(size_t) t * top_k + k] = 0.08f + 0.01f * k;
            }
        }

        uint4 * d_up_qs = nullptr, * d_dn_qs = nullptr;
        uint8_t * d_up_e = nullptr, * d_dn_e = nullptr;
        float * d_lat = nullptr, * d_w = nullptr, * d_sw = nullptr, * d_part = nullptr;
        float * d_b1 = nullptr, * d_v4 = nullptr, * d_v4_ptr = nullptr, * d_pf_q8 = nullptr, * d_pf_q8_ptr = nullptr, * d_pf_mma = nullptr;
        int32_t * d_ids = nullptr, * d_off = nullptr, * d_st = nullptr, * d_ss = nullptr, * d_act = nullptr, * d_nact = nullptr;
        BlockQ8_1 * d_qx = nullptr, * d_qh = nullptr;
        half * d_hf16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_up_qs, h_up_qs.size() * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_up_e,  h_up_e.size()));
        CUDA_CHECK(cudaMalloc(&d_dn_qs, h_dn_qs.size() * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_dn_e,  h_dn_e.size()));
        CUDA_CHECK(cudaMemcpy(d_up_qs, h_up_qs.data(), h_up_qs.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_up_e,  h_up_e.data(),  h_up_e.size(),                  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dn_qs, h_dn_qs.data(), h_dn_qs.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dn_e,  h_dn_e.data(),  h_dn_e.size(),                  cudaMemcpyHostToDevice));

        // Pointer table slab (all experts packed on GPU for clean comparison)
        uint8_t * d_slab = nullptr;
        CUDA_CHECK(cudaMalloc(&d_slab, (size_t) n_exp * lay.total_bytes));
        std::vector<const uint8_t *> h_ptrs(n_exp, nullptr);
        for (int e = 0; e < n_exp; ++e) {
            uint8_t * ep = d_slab + (size_t) e * lay.total_bytes;
            CUDA_CHECK(cudaMemcpy(ep + lay.off_up_qs, h_up_qs.data() + (size_t) e * up_blks, (size_t) up_blks * 16, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ep + lay.off_up_e,  h_up_e.data()  + (size_t) e * up_blks, (size_t) up_blks,      cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ep + lay.off_dn_qs, h_dn_qs.data() + (size_t) e * dn_blks, (size_t) dn_blks * 16, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ep + lay.off_dn_e,  h_dn_e.data()  + (size_t) e * dn_blks, (size_t) dn_blks,      cudaMemcpyHostToDevice));
            h_ptrs[e] = ep;
        }
        const uint8_t ** d_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptrs, (size_t) n_exp * sizeof(uint8_t *)));
        CUDA_CHECK(cudaMemcpy(d_ptrs, h_ptrs.data(), (size_t) n_exp * sizeof(uint8_t *), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_lat, (size_t) B * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_ids, (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_w,   (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_off, (size_t)(n_exp + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_st,  (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_ss,  (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_sw,  (size_t) B * top_k * 4));
        CUDA_CHECK(cudaMalloc(&d_act, (size_t) n_exp * 4));
        CUDA_CHECK(cudaMalloc(&d_nact, 4));
        CUDA_CHECK(cudaMalloc(&d_qx,  (size_t) B * (D_lat / 32) * sizeof(BlockQ8_1)));
        CUDA_CHECK(cudaMalloc(&d_qh,  (size_t) B * top_k * (F_loc / 32) * sizeof(BlockQ8_1)));
        CUDA_CHECK(cudaMalloc(&d_hf16,(size_t) B * top_k * F_loc * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_part,(size_t) B * top_k * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_b1,  (size_t) B * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_v4,  (size_t) 4 * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_v4_ptr, (size_t) 4 * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_pf_q8, (size_t) B * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_pf_q8_ptr, (size_t) B * D_lat * 4));
        CUDA_CHECK(cudaMalloc(&d_pf_mma, (size_t) B * D_lat * 4));
        CUDA_CHECK(cudaMemcpy(d_lat, h_lat.data(), (size_t) B * D_lat * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), (size_t) B * top_k * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   (size_t) B * top_k * 4, cudaMemcpyHostToDevice));

        for (int t = 0; t < B; ++t) {
            launch_mxfp4_repacked_moe_up_q8(d_up_qs, d_up_e, d_lat + (size_t) t * D_lat, d_ids + (size_t) t * top_k,
                                            d_qh, d_b1 + (size_t) t * D_lat, top_k, F_loc, relu_clamp, 0, nullptr);
            launch_mxfp4_repacked_moe_down_accum(d_dn_qs, d_dn_e, d_qh, d_ids + (size_t) t * top_k, d_w + (size_t) t * top_k,
                                                 d_part, d_b1 + (size_t) t * D_lat, top_k, D_lat, F_loc, 0, nullptr);
        }
        launch_moe_group_by_expert(d_ids, d_w, d_off, d_st, d_ss, d_sw, d_act, d_nact, 4, top_k, n_exp, 0);
        launch_mxfp4_grouped_moe_verify4(d_up_qs, d_up_e, d_dn_qs, d_dn_e, d_lat, d_off, d_st, d_ss, d_sw,
                                         d_qx, d_qh, d_part, d_v4, top_k, n_exp, D_lat, F_loc, relu_clamp, 0, nullptr);
        launch_mxfp4_grouped_moe_verify4(nullptr, nullptr, nullptr, nullptr, d_lat, d_off, d_st, d_ss, d_sw,
                                         d_qx, d_qh, d_part, d_v4_ptr, top_k, n_exp, D_lat, F_loc, relu_clamp, 0, d_ptrs);

        launch_moe_group_by_expert(d_ids, d_w, d_off, d_st, d_ss, d_sw, d_act, d_nact, B, top_k, n_exp, 0);
        launch_mxfp4_grouped_moe_prefill(d_up_qs, d_up_e, d_dn_qs, d_dn_e, d_lat, d_off, d_st, d_ss, d_sw, d_act,
                                         d_qx, d_qh, d_part, d_pf_q8, B, top_k, n_exp, D_lat, F_loc, relu_clamp, 0, nullptr);
        launch_mxfp4_grouped_moe_prefill(nullptr, nullptr, nullptr, nullptr, d_lat, d_off, d_st, d_ss, d_sw, d_act,
                                         d_qx, d_qh, d_part, d_pf_q8_ptr, B, top_k, n_exp, D_lat, F_loc, relu_clamp, 0, d_ptrs);
        launch_mxfp4_grouped_moe_prefill_mma(d_up_qs, d_up_e, d_dn_qs, d_dn_e, d_lat, d_off, d_st, d_ss, d_sw,
                                             d_hf16, d_part, d_pf_mma, B, top_k, n_exp, D_lat, F_loc, relu_clamp, 0, d_ptrs);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hb1((size_t) B * D_lat), hv4((size_t) 4 * D_lat), hv4p((size_t) 4 * D_lat);
        std::vector<float> hq8((size_t) B * D_lat), hq8p((size_t) B * D_lat), hmma((size_t) B * D_lat);
        CUDA_CHECK(cudaMemcpy(hb1.data(),  d_b1,        hb1.size()  * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv4.data(),  d_v4,        hv4.size()  * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hv4p.data(), d_v4_ptr,    hv4p.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hq8.data(),  d_pf_q8,     hq8.size()  * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hq8p.data(), d_pf_q8_ptr, hq8p.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hmma.data(), d_pf_mma,    hmma.size() * 4, cudaMemcpyDeviceToHost));

        auto finite_max_diff = [](const std::vector<float> & a, const std::vector<float> & b, size_t n, bool & fin) {
            float m = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { fin = false; return 1e30f; }
                m = std::max(m, std::fabs(a[i] - b[i]));
            }
            return m;
        };
        bool fin = true;
        float dv4  = finite_max_diff(hv4,  hb1, hv4.size(),  fin);
        float dv4p = finite_max_diff(hv4p, hv4, hv4p.size(), fin);
        float dq8  = finite_max_diff(hq8,  hb1, hq8.size(),  fin);
        float dq8p = finite_max_diff(hq8p, hq8, hq8p.size(), fin);
        float dmma = finite_max_diff(hmma, hb1, hmma.size(), fin);
        double ref_norm = 0.0;
        double err_sq = 0.0;
        for (size_t i = 0; i < hb1.size(); ++i) {
            double d = (double) hmma[i] - (double) hb1[i];
            err_sq += d * d;
            ref_norm += (double) hb1[i] * (double) hb1[i];
        }
        double mma_rel = (ref_norm > 0.0) ? std::sqrt(err_sq / ref_norm) : 0.0;
        const bool p = fin && dv4 == 0.0f && dv4p == 0.0f && dq8 == 0.0f && dq8p == 0.0f && mma_rel < 2e-2;
        std::printf("  [10a] MXFP4 F=4096: v4=%.1e v4_ptr=%.1e pf_q8=%.1e pf_q8_ptr=%.1e pf_mma_rel=%.2e [%s]\n",
                    dv4, dv4p, dq8, dq8p, mma_rel, p ? "PASS" : "FAIL");
        ok = ok && p;

        cudaFree(d_up_qs); cudaFree(d_up_e); cudaFree(d_dn_qs); cudaFree(d_dn_e);
        cudaFree(d_slab); cudaFree(d_ptrs);
        cudaFree(d_lat); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_off);
        cudaFree(d_st); cudaFree(d_ss); cudaFree(d_sw); cudaFree(d_act); cudaFree(d_nact);
        cudaFree(d_qx); cudaFree(d_qh); cudaFree(d_hf16); cudaFree(d_part);
        cudaFree(d_b1); cudaFree(d_v4); cudaFree(d_v4_ptr); cudaFree(d_pf_q8); cudaFree(d_pf_q8_ptr); cudaFree(d_pf_mma);
    }

    // 10b: Full-width GDP H_gdp=24 (proj_stride=18528, channels=16896): B=1 decode vs prefill (B=4 split + B=64 WY WMMA) vs verify4 + 3-slot rollback
    {
        constexpr int H = 24, ch = H * 704, stride = H * 772, out_d = H * 64, B = 64;
        const float eps = 1e-5f;
        std::vector<float> h_proj((size_t) B * stride), h_cw((size_t) ch * 4), h_dt(H), h_a(H), h_norm(out_d);
        for (float & v : h_proj) v = nd(rng);
        for (float & v : h_cw)   v = nd(rng) * 0.5f;
        for (int i = 0; i < H; ++i) { h_dt[i] = -0.5f + 0.05f * i; h_a[i] = -1.2f - 0.03f * i; }
        for (int i = 0; i < out_d; ++i) h_norm[i] = 0.8f + 0.01f * (i % 64);

        float * d_proj = nullptr, * d_cw = nullptr, * d_dt = nullptr, * d_a = nullptr, * d_norm = nullptr;
        float * d_cs1 = nullptr, * d_ss1 = nullptr, * d_cs2 = nullptr, * d_ss2 = nullptr, * d_cs3 = nullptr, * d_ss3 = nullptr;
        float * d_cs4 = nullptr, * d_ss4 = nullptr;
        float * d_cs_sn = nullptr, * d_ss_sn = nullptr, * d_mix = nullptr;
        float * d_o1 = nullptr, * d_o2 = nullptr, * d_o3 = nullptr, * d_o4 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_proj, h_proj.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_cw,   h_cw.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_dt,   H * 4));
        CUDA_CHECK(cudaMalloc(&d_a,    H * 4));
        CUDA_CHECK(cudaMalloc(&d_norm, (size_t) out_d * 4));
        CUDA_CHECK(cudaMalloc(&d_cs1,  (size_t) ch * 3 * 4));
        CUDA_CHECK(cudaMalloc(&d_ss1,  (size_t) H * 64 * 128 * 4));
        CUDA_CHECK(cudaMalloc(&d_cs2,  (size_t) ch * 3 * 4));
        CUDA_CHECK(cudaMalloc(&d_ss2,  (size_t) H * 64 * 128 * 4));
        CUDA_CHECK(cudaMalloc(&d_cs3,  (size_t) ch * 3 * 4));
        CUDA_CHECK(cudaMalloc(&d_ss3,  (size_t) H * 64 * 128 * 4));
        CUDA_CHECK(cudaMalloc(&d_cs4,  (size_t) ch * 3 * 4));
        CUDA_CHECK(cudaMalloc(&d_ss4,  (size_t) H * 64 * 128 * 4));
        CUDA_CHECK(cudaMalloc(&d_cs_sn,(size_t) 3 * ch * 3 * 4));
        CUDA_CHECK(cudaMalloc(&d_ss_sn,(size_t) 3 * H * 64 * 128 * 4));
        CUDA_CHECK(cudaMalloc(&d_mix,  (size_t) B * ch * 4));
        CUDA_CHECK(cudaMalloc(&d_o1,   (size_t) B * out_d * 4));
        CUDA_CHECK(cudaMalloc(&d_o2,   (size_t) B * out_d * 4));
        CUDA_CHECK(cudaMalloc(&d_o3,   (size_t) 4 * out_d * 4));
        CUDA_CHECK(cudaMalloc(&d_o4,   (size_t) 4 * out_d * 4));
        CUDA_CHECK(cudaMemcpy(d_proj, h_proj.data(), h_proj.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cw,   h_cw.data(),   h_cw.size() * 4,   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dt,   h_dt.data(),   H * 4,             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_a,    h_a.data(),    H * 4,             cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), (size_t) out_d * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_cs1, 0, (size_t) ch * 3 * 4));
        CUDA_CHECK(cudaMemset(d_ss1, 0, (size_t) H * 64 * 128 * 4));
        CUDA_CHECK(cudaMemset(d_cs2, 0, (size_t) ch * 3 * 4));
        CUDA_CHECK(cudaMemset(d_ss2, 0, (size_t) H * 64 * 128 * 4));
        CUDA_CHECK(cudaMemset(d_cs3, 0, (size_t) ch * 3 * 4));
        CUDA_CHECK(cudaMemset(d_ss3, 0, (size_t) H * 64 * 128 * 4));
        CUDA_CHECK(cudaMemset(d_cs4, 0, (size_t) ch * 3 * 4));
        CUDA_CHECK(cudaMemset(d_ss4, 0, (size_t) H * 64 * 128 * 4));

        std::vector<float> cs_ref[3], ss_ref[3];
        for (int s = 0; s < 3; ++s) {
            cs_ref[s].resize((size_t) ch * 3);
            ss_ref[s].resize((size_t) H * 64 * 128);
        }
        for (int t = 0; t < B; ++t) {
            const float * pr = d_proj + (size_t) t * stride;
            launch_gdp_decode_f32(pr, d_cs1, d_cw, d_mix, pr + ch + out_d, d_dt, d_a,
                                  pr + ch + out_d + H, pr + ch, d_norm, d_ss1, d_o1 + (size_t) t * out_d, H, eps, 0);
            if (t < 3) {
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(cs_ref[t].data(), d_cs1, cs_ref[t].size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ss_ref[t].data(), d_ss1, ss_ref[t].size() * 4, cudaMemcpyDeviceToHost));
            }
        }
        launch_gdp_prefill_f32(d_proj, d_cs2, d_cw, d_mix, d_dt, d_a, d_norm, d_ss2, d_o2, B, H, eps, 0);
        launch_gdp_prefill_f32(d_proj, d_cs4, d_cw, d_mix, d_dt, d_a, d_norm, d_ss4, d_o4, 4, H, eps, 0);
        launch_gdp_verify4_f32(d_proj, d_cs3, d_cs_sn, d_cw, d_mix, d_dt, d_a, d_norm, d_ss3, d_ss_sn, d_o3, H, eps, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> ho1((size_t) B * out_d), ho2((size_t) B * out_d), ho3((size_t) 4 * out_d), ho4((size_t) 4 * out_d);
        std::vector<float> cs_rb((size_t) ch * 3), ss_rb((size_t) H * 64 * 128);
        CUDA_CHECK(cudaMemcpy(ho1.data(), d_o1, ho1.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho2.data(), d_o2, ho2.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho3.data(), d_o3, ho3.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho4.data(), d_o4, ho4.size() * 4, cudaMemcpyDeviceToHost));

        bool fin = true;
        float d_pf64 = 0.0f, d_pf4 = 0.0f, d_v4 = 0.0f, d_rb = 0.0f;
        for (int slot = 0; slot < 3; ++slot) {
            launch_gdp_commit_snapshot(d_cs_sn, d_cs3, d_ss_sn, d_ss3, slot, ch * 3, H * 64 * 128, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(cs_rb.data(), d_cs3, cs_rb.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ss_rb.data(), d_ss3, ss_rb.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < cs_rb.size(); ++i) {
                if (!std::isfinite(cs_rb[i])) { fin = false; break; }
                d_rb = std::max(d_rb, std::fabs(cs_rb[i] - cs_ref[slot][i]));
            }
            for (size_t i = 0; i < ss_rb.size(); ++i) {
                if (!std::isfinite(ss_rb[i])) { fin = false; break; }
                d_rb = std::max(d_rb, std::fabs(ss_rb[i] - ss_ref[slot][i]));
            }
        }
        for (size_t i = 0; i < ho1.size(); ++i) {
            if (!std::isfinite(ho1[i]) || !std::isfinite(ho2[i])) { fin = false; break; }
            d_pf64 = std::max(d_pf64, std::fabs(ho2[i] - ho1[i]));
        }
        for (size_t i = 0; i < ho3.size(); ++i) {
            if (!std::isfinite(ho3[i]) || !std::isfinite(ho4[i])) { fin = false; break; }
            d_pf4 = std::max(d_pf4, std::fabs(ho4[i] - ho1[i]));
            d_v4  = std::max(d_v4,  std::fabs(ho3[i] - ho1[i]));
        }
        const bool p = fin && d_pf4 < 2e-5f && d_pf64 < 5e-3f && d_v4 == 0.0f && d_rb == 0.0f;
        std::printf("  [10b] GDP H=24 (stride=%d): pf4=%.2e pf64=%.2e v4=%.2e rb=%.2e [%s]\n",
                    stride, d_pf4, d_pf64, d_v4, d_rb, p ? "PASS" : "FAIL");
        ok = ok && p;

        cudaFree(d_proj); cudaFree(d_cw); cudaFree(d_dt); cudaFree(d_a); cudaFree(d_norm);
        cudaFree(d_cs1); cudaFree(d_ss1); cudaFree(d_cs2); cudaFree(d_ss2); cudaFree(d_cs3); cudaFree(d_ss3);
        cudaFree(d_cs4); cudaFree(d_ss4); cudaFree(d_cs_sn); cudaFree(d_ss_sn); cudaFree(d_mix);
        cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_o3); cudaFree(d_o4);
    }

    // 10c: Full-width DSA MQA H_mqa=16 (dsa_q=4096, dsa_proj_stride=4736): B=1 decode vs prefill (B=32 flash/sharedkv + sparse) vs verify4 (dense + sparse)
    {
        constexpr int H = 16, Dh = 256, dsa_q = H * Dh, stride = dsa_q + 640, base_pos = 16, B = 32, max_kv = 64, top_k = 12;
        std::vector<half>  h_k((size_t) max_kv * Dh), h_v((size_t) max_kv * Dh), h_ik((size_t) max_kv * 128);
        for (int i = 0; i < base_pos * Dh; ++i) {
            h_k[i] = __float2half(nd(rng));
            h_v[i] = __float2half(nd(rng));
        }
        std::vector<float> h_proj((size_t) B * stride), h_ik_in((size_t) B * 128);
        for (float & v : h_proj)  v = nd(rng);
        for (float & v : h_ik_in) v = nd(rng);
        std::vector<int32_t> h_top((size_t) B * top_k);
        for (int t = 0; t < B; ++t) {
            for (int k = 0; k < top_k; ++k) h_top[(size_t) t * top_k + k] = (k * 3 + t) % (base_pos + t + 1);
        }

        half * d_k = nullptr, * d_v = nullptr, * d_ik = nullptr;
        float * d_proj = nullptr, * d_ik_in = nullptr;
        float * d_o_b1 = nullptr, * d_o_pf = nullptr, * d_o_v4 = nullptr;
        float * d_s_b1 = nullptr, * d_s_pf = nullptr, * d_s_v4 = nullptr;
        int32_t * d_top = nullptr, * d_v4_args = nullptr;
        CUDA_CHECK(cudaMalloc(&d_k,     h_k.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_v,     h_v.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_ik,    h_ik.size() * 2));
        CUDA_CHECK(cudaMalloc(&d_proj,  h_proj.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_ik_in, h_ik_in.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_top,   h_top.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_v4_args, 5 * 4));
        CUDA_CHECK(cudaMalloc(&d_o_b1,  (size_t) B * dsa_q * 4));
        CUDA_CHECK(cudaMalloc(&d_o_pf,  (size_t) B * dsa_q * 4));
        CUDA_CHECK(cudaMalloc(&d_o_v4,  (size_t) 4 * dsa_q * 4));
        CUDA_CHECK(cudaMalloc(&d_s_b1,  (size_t) B * dsa_q * 4));
        CUDA_CHECK(cudaMalloc(&d_s_pf,  (size_t) B * dsa_q * 4));
        CUDA_CHECK(cudaMalloc(&d_s_v4,  (size_t) 4 * dsa_q * 4));
        CUDA_CHECK(cudaMemcpy(d_k,     h_k.data(),     h_k.size() * 2,     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v,     h_v.data(),     h_v.size() * 2,     cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_proj,  h_proj.data(),  h_proj.size() * 4,  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ik_in, h_ik_in.data(), h_ik_in.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_top,   h_top.data(),   h_top.size() * 4,   cudaMemcpyHostToDevice));
        const int32_t h_va[5] = {0, 0, 0, 0, base_pos};
        CUDA_CHECK(cudaMemcpy(d_v4_args, h_va, sizeof(h_va), cudaMemcpyHostToDevice));

        // Independently verify both KV appenders (batch B=32 and verify4 B=4) against host FP16 values
        bool kv_append_ok = true;
        auto check_kv_rows = [&](int n_rows) {
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<half> hk_out((size_t) n_rows * Dh), hv_out((size_t) n_rows * Dh), hik_out((size_t) n_rows * 128);
            CUDA_CHECK(cudaMemcpy(hk_out.data(),  d_k  + (size_t) base_pos * Dh,  hk_out.size() * 2,  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hv_out.data(),  d_v  + (size_t) base_pos * Dh,  hv_out.size() * 2,  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hik_out.data(), d_ik + (size_t) base_pos * 128, hik_out.size() * 2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < n_rows; ++t) {
                const float * pr = h_proj.data() + (size_t) t * stride;
                for (int d = 0; d < Dh; ++d) {
                    if (std::fabs(__half2float(hk_out[(size_t) t * Dh + d]) - __half2float(__float2half(pr[dsa_q + d]))) > 0.0f) kv_append_ok = false;
                    if (std::fabs(__half2float(hv_out[(size_t) t * Dh + d]) - __half2float(__float2half(pr[dsa_q + Dh + d]))) > 0.0f) kv_append_ok = false;
                }
                for (int d = 0; d < 128; ++d) {
                    if (std::fabs(__half2float(hik_out[(size_t) t * 128 + d]) - __half2float(__float2half(h_ik_in[(size_t) t * 128 + d]))) > 0.0f) kv_append_ok = false;
                }
            }
        };
        CUDA_CHECK(cudaMemset(d_k  + (size_t) base_pos * Dh,  0, (size_t) B * Dh * 2));
        CUDA_CHECK(cudaMemset(d_v  + (size_t) base_pos * Dh,  0, (size_t) B * Dh * 2));
        CUDA_CHECK(cudaMemset(d_ik + (size_t) base_pos * 128, 0, (size_t) B * 128 * 2));
        launch_kv_cache_append4_f16_dev(d_proj, d_ik_in, d_k, d_v, d_ik, d_v4_args, Dh, 128, 0, H);
        check_kv_rows(4);
        CUDA_CHECK(cudaMemset(d_k  + (size_t) base_pos * Dh,  0, (size_t) B * Dh * 2));
        CUDA_CHECK(cudaMemset(d_v  + (size_t) base_pos * Dh,  0, (size_t) B * Dh * 2));
        CUDA_CHECK(cudaMemset(d_ik + (size_t) base_pos * 128, 0, (size_t) B * 128 * 2));
        launch_kv_cache_append_f16_batch(d_proj, d_ik_in, d_k, d_v, d_ik, base_pos, B, Dh, 128, 0, H);
        check_kv_rows(B);
        // Dense & sparse reference (B=1 decode) vs prefill (B=32) vs verify4 (B=4)
        for (int t = 0; t < B; ++t) {
            launch_nope_mqa_decode(d_proj + (size_t) t * stride, d_k, d_v, nullptr, d_o_b1 + (size_t) t * dsa_q, H, Dh, base_pos + t + 1, 0);
            launch_nope_mqa_decode(d_proj + (size_t) t * stride, d_k, d_v, d_top + (size_t) t * top_k, d_s_b1 + (size_t) t * dsa_q, H, Dh, top_k, 0);
        }
        launch_nope_mqa_prefill_dense(d_proj, d_k, d_v, d_o_pf, base_pos, B, H, Dh, 0);
        launch_nope_mqa_verify4_dense_dev(d_proj, d_k, d_v, d_v4_args, d_o_v4, H, Dh, 0);
        launch_nope_mqa_prefill_sparse(d_proj, d_k, d_v, d_top, d_s_pf, base_pos, B, H, Dh, stride, top_k, 0);
        launch_nope_mqa_verify4_sparse_dev(d_proj, d_k, d_v, d_top, d_v4_args, d_s_v4, H, Dh, top_k, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hob1((size_t) B * dsa_q), hopf((size_t) B * dsa_q), hov4((size_t) 4 * dsa_q);
        std::vector<float> hsb1((size_t) B * dsa_q), hspf((size_t) B * dsa_q), hsv4((size_t) 4 * dsa_q);
        CUDA_CHECK(cudaMemcpy(hob1.data(), d_o_b1, hob1.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hopf.data(), d_o_pf, hopf.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hov4.data(), d_o_v4, hov4.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsb1.data(), d_s_b1, hsb1.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hspf.data(), d_s_pf, hspf.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsv4.data(), d_s_v4, hsv4.size() * 4, cudaMemcpyDeviceToHost));

        bool fin = true;
        float dd_pf = 0.0f, dd_v4 = 0.0f, ds_pf = 0.0f, ds_v4 = 0.0f;
        for (size_t i = 0; i < hob1.size(); ++i) {
            if (!std::isfinite(hob1[i]) || !std::isfinite(hopf[i]) || !std::isfinite(hsb1[i]) || !std::isfinite(hspf[i])) {
                fin = false; break;
            }
            dd_pf = std::max(dd_pf, std::fabs(hopf[i] - hob1[i]));
            ds_pf = std::max(ds_pf, std::fabs(hspf[i] - hsb1[i]));
        }
        for (size_t i = 0; i < hov4.size(); ++i) {
            if (!std::isfinite(hov4[i]) || !std::isfinite(hsv4[i])) { fin = false; break; }
            dd_v4 = std::max(dd_v4, std::fabs(hov4[i] - hob1[i]));
            ds_v4 = std::max(ds_v4, std::fabs(hsv4[i] - hsb1[i]));
        }
        const bool p = kv_append_ok && fin && dd_pf < 3e-3f && dd_v4 == 0.0f && ds_pf < 3e-3f && ds_v4 == 0.0f;
        std::printf("  [10c] MQA H=16 (stride=%d, B=%d): kv_append=%d dense(pf=%.2e v4=%.2e) sparse(pf=%.2e v4=%.2e) [%s]\n",
                    stride, B, (int) kv_append_ok, dd_pf, dd_v4, ds_pf, ds_v4, p ? "PASS" : "FAIL");
        ok = ok && p;

        cudaFree(d_k); cudaFree(d_v); cudaFree(d_ik); cudaFree(d_proj); cudaFree(d_ik_in);
        cudaFree(d_top); cudaFree(d_v4_args);
        cudaFree(d_o_b1); cudaFree(d_o_pf); cudaFree(d_o_v4);
        cudaFree(d_s_b1); cudaFree(d_s_pf); cudaFree(d_s_v4);
    }

    return ok;
}

static bool test_phase4_pixtral_vision() {
    std::printf("\n[11] Phase 4 Host-CPU Pixtral Vision Self-Test & MTP F32 Overlay Parity\n");
    bool ok = true;

    // 11a. Host-CPU Pixtral resize/cap, 2D RoPE, 2x2 unfold, [IMG_BREAK] splice vs FP64 reference
    {
        std::string verr;
        const bool p = fn::vision::pixtral::host_encoder::self_test(verr);
        std::printf("  [11a] Pixtral ViT host self-test (resize/cap + 2D RoPE + 2x2 unfold + IMG_BREAK): [%s]%s%s\n",
                    p ? "PASS" : "FAIL", p ? "" : " ", p ? "" : verr.c_str());
        ok = ok && p;
    }

    // 11b. GPU MTP enorm/hnorm concat with embd_f32 overlay vs Q8_0 tok_embd (bit-exact)
    {
        const int B = 8, D = 3072, nb = D / 32, n_vocab = 16;
        std::mt19937 rng(4110);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        std::vector<BlockQ8_0> h_emb(n_vocab * nb);
        for (size_t i = 0; i < h_emb.size(); ++i) {
            h_emb[i].d_f16 = __half_as_ushort(__float2half(0.02f + 0.001f * (i & 31)));
            for (int j = 0; j < 32; ++j) h_emb[i].qs[j] = (int8_t)((i * 7 + j * 11) % 201 - 100);
        }
        std::vector<int32_t> h_toks(B);
        for (int b = 0; b < B; ++b) h_toks[b] = (b * 3 + 1) % n_vocab;
        std::vector<float> h_pend(D), h_trunk(B * D), h_en(D), h_hn(D);
        for (auto & v : h_pend)  v = ud(rng);
        for (auto & v : h_trunk) v = ud(rng);
        for (auto & v : h_en)    v = 0.7f + 0.3f * ud(rng);
        for (auto & v : h_hn)    v = 0.7f + 0.3f * ud(rng);

        BlockQ8_0 * d_emb = nullptr;
        int32_t * d_toks = nullptr;
        float * d_pend = nullptr, * d_trunk = nullptr, * d_en = nullptr, * d_hn = nullptr;
        float * d_emb_f32 = nullptr, * d_out_q8 = nullptr, * d_out_f32 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_emb,     h_emb.size() * sizeof(BlockQ8_0)));
        CUDA_CHECK(cudaMalloc(&d_toks,    B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pend,    D * 4));
        CUDA_CHECK(cudaMalloc(&d_trunk,   B * D * 4));
        CUDA_CHECK(cudaMalloc(&d_en,      D * 4));
        CUDA_CHECK(cudaMalloc(&d_hn,      D * 4));
        CUDA_CHECK(cudaMalloc(&d_emb_f32, B * D * 4));
        CUDA_CHECK(cudaMalloc(&d_out_q8,  B * 2 * D * 4));
        CUDA_CHECK(cudaMalloc(&d_out_f32, B * 2 * D * 4));
        CUDA_CHECK(cudaMemcpy(d_emb,   h_emb.data(),   h_emb.size() * sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_toks,  h_toks.data(),  B * sizeof(int32_t),              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pend,  h_pend.data(),  D * 4,                            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_trunk, h_trunk.data(), B * D * 4,                        cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_en,    h_en.data(),    D * 4,                            cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hn,    h_hn.data(),    D * 4,                            cudaMemcpyHostToDevice));

        launch_q8_0_embed_lookup_batch(d_emb, d_toks, d_emb_f32, B, D, 0);
        launch_mtp_enorm_hnorm_concat_batch(d_emb, d_toks, d_pend, d_trunk, d_en, d_hn, d_out_q8,  B, D, 1e-5f, 0, nullptr);
        launch_mtp_enorm_hnorm_concat_batch(d_emb, d_toks, d_pend, d_trunk, d_en, d_hn, d_out_f32, B, D, 1e-5f, 0, d_emb_f32);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> ho_q8(B * 2 * D), ho_f32(B * 2 * D);
        CUDA_CHECK(cudaMemcpy(ho_q8.data(),  d_out_q8,  ho_q8.size() * 4,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ho_f32.data(), d_out_f32, ho_f32.size() * 4, cudaMemcpyDeviceToHost));
        bool fin = true;
        for (float v : ho_f32) if (!std::isfinite(v)) { fin = false; break; }
        const bool exact = fin && (std::memcmp(ho_q8.data(), ho_f32.data(), ho_q8.size() * 4) == 0);
        std::printf("  [11b] MTP enorm_hnorm_concat embd_f32 vs Q8_0 (memcmp): [%s]\n",
                    exact ? "BIT-EXACT PASS" : "FAIL");
        ok = ok && exact;

        cudaFree(d_emb); cudaFree(d_toks); cudaFree(d_pend); cudaFree(d_trunk);
        cudaFree(d_en); cudaFree(d_hn); cudaFree(d_emb_f32); cudaFree(d_out_q8); cudaFree(d_out_f32);
    }

    return ok;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Nemochonk Milestone 2A GPU 0 Suite on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    // Manifest check (fail if NEMOCHONK_MODEL_DIR was explicitly set and file is missing)
    bool ok0 = true;
    const std::string trunk_path = nemochonk_model_dir() + "/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf";
    struct stat st_trunk{};
    if (::stat(trunk_path.c_str(), &st_trunk) == 0) {
        NemochonkManifest m_trunk;
        std::string err;
        ok0 = load_manifest(trunk_path, m_trunk, err);
        if (!ok0) { std::fprintf(stderr, "Trunk manifest FAIL: %s\n", err.c_str()); return 1; }
        std::printf("[0] Trunk manifest OK: %zu tensors, %d layers\n", m_trunk.tensors.size(), m_trunk.cfg.n_layer);
    } else if (std::getenv("NEMOCHONK_MODEL_DIR") != nullptr) {
        std::fprintf(stderr, "[0] Trunk manifest FAIL (NEMOCHONK_MODEL_DIR set, missing %s)\n", trunk_path.c_str());
        return 1;
    } else {
        std::printf("[0] Trunk manifest SKIP (not found at %s)\n", trunk_path.c_str());
    }

    bool ok1 = test_mxfp4_and_bench();
    bool ok2 = test_q8_0_ops();
    bool ok3 = test_dsa_mqa();
    bool ok4 = test_four_layer_types();

    bool ok5 = test_phase3b_mtp_and_rollback();
    bool ok6 = test_prefill_mma_and_gdp_conv();
    bool ok7 = test_two_gpu_p2p_and_graphs();
    bool ok8 = test_phase2a_offload_and_policy();
    bool ok9 = test_phase2b_iq_moe();
    bool ok10 = test_phase2c_tp1_full_width();
    bool ok11 = test_phase4_pixtral_vision();
    bool all = ok0 && ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7 && ok8 && ok9 && ok10 && ok11;
    // [5f] Compare _dev vs non-_dev kernels bit-exactness
    {
        int32_t * d_args = nullptr;
        cudaMalloc(&d_args, 2 * sizeof(int32_t));
        int32_t h_args[2] = { 17, 190 };
        cudaMemcpy(d_args, h_args, sizeof(h_args), cudaMemcpyHostToDevice);

        // 1. nope_mqa_decode vs _dev
        const int H = 8, Dh = 256, Nkv = 191;
        std::vector<float> h_Q(H * Dh);
        std::vector<half> h_K(Nkv * Dh), h_V(Nkv * Dh);
        for (int i = 0; i < H * Dh; ++i) h_Q[i] = std::sin(i * 0.13f) * 1.5f;
        for (int i = 0; i < Nkv * Dh; ++i) { h_K[i] = __float2half(std::cos(i * 0.07f)); h_V[i] = __float2half(std::sin(i * 0.11f)); }
        float * d_Q, * d_o1, * d_o2; half * d_K, * d_V;
        cudaMalloc(&d_Q, H * Dh * 4); cudaMalloc(&d_o1, H * Dh * 4); cudaMalloc(&d_o2, H * Dh * 4);
        cudaMalloc(&d_K, Nkv * Dh * 2); cudaMalloc(&d_V, Nkv * Dh * 2);
        cudaMemcpy(d_Q, h_Q.data(), H * Dh * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_K, h_K.data(), Nkv * Dh * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_V, h_V.data(), Nkv * Dh * 2, cudaMemcpyHostToDevice);
        launch_nope_mqa_decode(d_Q, d_K, d_V, nullptr, d_o1, H, Dh, Nkv, 0);
        launch_nope_mqa_decode_dev(d_Q, d_K, d_V, d_args, d_o2, H, Dh, 0);
        cudaDeviceSynchronize();
        std::vector<float> ho1(H * Dh), ho2(H * Dh);
        cudaMemcpy(ho1.data(), d_o1, H * Dh * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho2.data(), d_o2, H * Dh * 4, cudaMemcpyDeviceToHost);
        float mx = 0.0f; int nd = 0;
        for (int i = 0; i < H * Dh; ++i) { float d = std::fabs(ho1[i] - ho2[i]); if (d > mx) mx = d; if (ho1[i] != ho2[i]) ++nd; }
        std::printf("  [5f.1] nope_mqa_decode vs _dev: max_abs=%.3e ndiff=%d\n", mx, nd);
        all = all && (nd == 0);

        // 2. embed_lookup vs _dev
        const int D = 3072, nb = D / 32, ntok = 32;
        std::vector<BlockQ8_0> h_emb(ntok * nb);
        for (size_t i = 0; i < h_emb.size(); ++i) {
            h_emb[i].d_f16 = (uint16_t)(0x3800 + (i & 255));
            for (int j = 0; j < 32; ++j) h_emb[i].qs[j] = (int8_t)((i * 7 + j * 13) & 127) - 64;
        }
        BlockQ8_0 * d_emb; float * d_e1, * d_e2;
        cudaMalloc(&d_emb, h_emb.size() * sizeof(BlockQ8_0));
        cudaMalloc(&d_e1, D * 4); cudaMalloc(&d_e2, D * 4);
        cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(BlockQ8_0), cudaMemcpyHostToDevice);
        launch_q8_0_embed_lookup(d_emb, 17, d_e1, D, 0);
        launch_q8_0_embed_lookup_dev(d_emb, d_args, d_e2, D, 0);
        cudaDeviceSynchronize();
        std::vector<float> he1(D), he2(D);
        cudaMemcpy(he1.data(), d_e1, D * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(he2.data(), d_e2, D * 4, cudaMemcpyDeviceToHost);
        mx = 0.0f; nd = 0;
        for (int i = 0; i < D; ++i) { float d = std::fabs(he1[i] - he2[i]); if (d > mx) mx = d; if (he1[i] != he2[i]) ++nd; }
        std::printf("  [5f.2] embed_lookup vs _dev: max_abs=%.3e ndiff=%d\n", mx, nd);
        all = all && (nd == 0);

        cudaFree(d_args); cudaFree(d_Q); cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_K); cudaFree(d_V);
        cudaFree(d_emb); cudaFree(d_e1); cudaFree(d_e2);
    }
    all = all && test_pr55_58_bitexact();

    // [12] Phase 5: 3-stream Hyper-Connection directional ablation kernel parity & determinism
    {
        std::printf("\n[12] Phase 5 3-Stream Directional Ablation (mode 0 [D] & mode 1 [3*D])\n");
        const int D = 3072;
        const int B_max = 64;
        std::mt19937 rng(202605);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

        std::vector<float> h_in((size_t) B_max * 3 * D);
        for (float & v : h_in) v = dist(rng);

        auto make_unit = [&](int n) {
            std::vector<float> r(n);
            double sq = 0.0;
            for (int i = 0; i < n; ++i) { r[i] = dist(rng); sq += (double) r[i] * r[i]; }
            double inv = 1.0 / std::sqrt(sq);
            for (int i = 0; i < n; ++i) r[i] = (float)((double) r[i] * inv);
            return r;
        };
        std::vector<float> r_d  = make_unit(D);
        std::vector<float> r_3d = make_unit(3 * D);

        float * d_s64 = nullptr, * d_s4 = nullptr, * d_s1 = nullptr;
        float * d_rd = nullptr, * d_r3d = nullptr;
        cudaMalloc(&d_s64, h_in.size() * sizeof(float));
        cudaMalloc(&d_s4,  (size_t) 4 * 3 * D * sizeof(float));
        cudaMalloc(&d_s1,  (size_t) 1 * 3 * D * sizeof(float));
        cudaMalloc(&d_rd,  (size_t) D * sizeof(float));
        cudaMalloc(&d_r3d, (size_t) 3 * D * sizeof(float));
        cudaMemcpy(d_rd,  r_d.data(),  (size_t) D * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_r3d, r_3d.data(), (size_t) 3 * D * sizeof(float), cudaMemcpyHostToDevice);

        bool p5_ok = true;
        for (int mode = 0; mode <= 1; ++mode) {
            const float * d_dir = (mode == 0) ? d_rd : d_r3d;
            const auto &  h_dir = (mode == 0) ? r_d  : r_3d;

            // (a) scale=0.0 must be a bitwise no-op
            cudaMemcpy(d_s64, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice);
            launch_hc_ablate_streams_batch(d_s64, d_dir, B_max, D, 0.0f, mode, 0);
            cudaDeviceSynchronize();
            std::vector<float> h_noop(h_in.size());
            cudaMemcpy(h_noop.data(), d_s64, h_in.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const bool noop_exact = (std::memcmp(h_noop.data(), h_in.data(), h_in.size() * sizeof(float)) == 0);

            // (b) scale=1.0: orthogonality + FP64 reference + bitwise B=1 == B=4 == B=64
            cudaMemcpy(d_s64, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice);
            launch_hc_ablate_streams_batch(d_s64, d_dir, B_max, D, 1.0f, mode, 0);
            cudaDeviceSynchronize();
            std::vector<float> h_out64(h_in.size());
            cudaMemcpy(h_out64.data(), d_s64, h_in.size() * sizeof(float), cudaMemcpyDeviceToHost);

            bool all_finite = true;
            for (float v : h_out64) { if (!std::isfinite(v)) all_finite = false; }
            double max_ortho = 0.0;
            double max_ref_err = 0.0;
            for (int t = 0; t < B_max; ++t) {
                const float * in_t  = h_in.data() + (size_t) t * 3 * D;
                const float * out_t = h_out64.data() + (size_t) t * 3 * D;
                if (mode == 0) {
                    for (int k = 0; k < 3; ++k) {
                        double dot_in = 0.0, dot_out = 0.0;
                        for (int i = 0; i < D; ++i) {
                            dot_in  += (double) in_t[k * D + i]  * (double) h_dir[i];
                            dot_out += (double) out_t[k * D + i] * (double) h_dir[i];
                        }
                        max_ortho = std::max(max_ortho, std::fabs(dot_out));
                        for (int i = 0; i < D; ++i) {
                            double ref = (double) in_t[k * D + i] - dot_in * (double) h_dir[i];
                            max_ref_err = std::max(max_ref_err, std::fabs((double) out_t[k * D + i] - ref));
                        }
                    }
                } else {
                    double dot_in = 0.0, dot_out = 0.0;
                    for (int j = 0; j < 3 * D; ++j) {
                        dot_in  += (double) in_t[j]  * (double) h_dir[j];
                        dot_out += (double) out_t[j] * (double) h_dir[j];
                    }
                    max_ortho = std::max(max_ortho, std::fabs(dot_out));
                    for (int j = 0; j < 3 * D; ++j) {
                        double ref = (double) in_t[j] - dot_in * (double) h_dir[j];
                        max_ref_err = std::max(max_ref_err, std::fabs((double) out_t[j] - ref));
                    }
                }
            }

            // B=4 and B=1 bitwise parity against B=64 rows
            bool b4_exact = true, b1_exact = true;
            std::vector<float> h_out4((size_t) 4 * 3 * D);
            std::vector<float> h_out1((size_t) 3 * D);
            for (int base_t = 0; base_t < 16; base_t += 4) {
                cudaMemcpy(d_s4, h_in.data() + (size_t) base_t * 3 * D,
                           (size_t) 4 * 3 * D * sizeof(float), cudaMemcpyHostToDevice);
                launch_hc_ablate_streams_batch(d_s4, d_dir, 4, D, 1.0f, mode, 0);
                cudaDeviceSynchronize();
                cudaMemcpy(h_out4.data(), d_s4, (size_t) 4 * 3 * D * sizeof(float), cudaMemcpyDeviceToHost);
                if (std::memcmp(h_out4.data(), h_out64.data() + (size_t) base_t * 3 * D,
                                (size_t) 4 * 3 * D * sizeof(float)) != 0) {
                    b4_exact = false;
                }
            }
            for (int t = 0; t < 8; ++t) {
                cudaMemcpy(d_s1, h_in.data() + (size_t) t * 3 * D,
                           (size_t) 3 * D * sizeof(float), cudaMemcpyHostToDevice);
                launch_hc_ablate_streams_batch(d_s1, d_dir, 1, D, 1.0f, mode, 0);
                cudaDeviceSynchronize();
                cudaMemcpy(h_out1.data(), d_s1, (size_t) 3 * D * sizeof(float), cudaMemcpyDeviceToHost);
                if (std::memcmp(h_out1.data(), h_out64.data() + (size_t) t * 3 * D,
                                (size_t) 3 * D * sizeof(float)) != 0) {
                    b1_exact = false;
                }
            }

            // (c) partial scale=0.7 vs FP64 reference
            cudaMemcpy(d_s1, h_in.data(), (size_t) 3 * D * sizeof(float), cudaMemcpyHostToDevice);
            launch_hc_ablate_streams_batch(d_s1, d_dir, 1, D, 0.7f, mode, 0);
            cudaDeviceSynchronize();
            cudaMemcpy(h_out1.data(), d_s1, (size_t) 3 * D * sizeof(float), cudaMemcpyDeviceToHost);
            for (float v : h_out1) { if (!std::isfinite(v)) all_finite = false; }
            double max_s07_err = 0.0;
            if (mode == 0) {
                for (int k = 0; k < 3; ++k) {
                    double dot_in = 0.0;
                    for (int i = 0; i < D; ++i) dot_in += (double) h_in[k * D + i] * (double) h_dir[i];
                    for (int i = 0; i < D; ++i) {
                        double ref = (double) h_in[k * D + i] - 0.7 * dot_in * (double) h_dir[i];
                        max_s07_err = std::max(max_s07_err, std::fabs((double) h_out1[k * D + i] - ref));
                    }
                }
            } else {
                double dot_in = 0.0;
                for (int j = 0; j < 3 * D; ++j) dot_in += (double) h_in[j] * (double) h_dir[j];
                for (int j = 0; j < 3 * D; ++j) {
                    double ref = (double) h_in[j] - 0.7 * dot_in * (double) h_dir[j];
                    max_s07_err = std::max(max_s07_err, std::fabs((double) h_out1[j] - ref));
                }
            }

            const bool mode_ok = all_finite && noop_exact && b4_exact && b1_exact &&
                                 std::isfinite(max_ortho) && max_ortho < 1e-4 &&
                                 std::isfinite(max_ref_err) && max_ref_err < 1e-4 &&
                                 std::isfinite(max_s07_err) && max_s07_err < 1e-4;
            std::printf("  [12.%d] mode=%s: ortho=%.2e ref=%.2e s0.7=%.2e noop=%d b1==b4==b64=%d [%s]\n",
                        mode, mode == 0 ? "D   " : "3*D ",
                        max_ortho, max_ref_err, max_s07_err,
                        noop_exact ? 1 : 0, (b1_exact && b4_exact) ? 1 : 0,
                        mode_ok ? "BIT-EXACT PASS" : "FAIL");
            p5_ok = p5_ok && mode_ok;
        }

        cudaFree(d_s64); cudaFree(d_s4); cudaFree(d_s1);
        cudaFree(d_rd); cudaFree(d_r3d);
        all = all && p5_ok;
    }

    std::printf("\n=== OVERALL MILESTONE 2A GPU 0 SUITE: %s ===\n", all ? "ALL PASS" : "FAILED");
    return all ? 0 : 1;
}
