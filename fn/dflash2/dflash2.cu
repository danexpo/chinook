// Native CUDA/HIP DFlash2 parallel speculative drafter for FNFL (Qwen4-35B-A3B-Dflash2, Qwen3.8-27B-DFlash2, ...).
// Every geometry comes from config.json; kernels assume head_dim = 128, conv_kernel = 2, GQA group <= 8, wave/warp 32.

#include "fn/dflash2/dflash2.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fn::dflash2 {
namespace {

bool fail(std::string & err, const std::string & msg) {
    err = msg;
    return false;
}

bool cu_ok(cudaError_t e, const char * what, std::string & err) {
    if (e == cudaSuccess) {
        return true;
    }
    err = std::string("dflash2: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

bool cb_ok(cublasStatus_t s, const char * what, std::string & err) {
    if (s == CUBLAS_STATUS_SUCCESS) {
        return true;
    }
    err = std::string("dflash2: ") + what + ": cublas status " + std::to_string(int(s));
    return false;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ---- Minimal JSON parser for config.json and safetensors header ----
struct jreader {
    const std::string & s;
    size_t i = 0;
    bool ok = true;
    explicit jreader(const std::string & t) : s(t) {}
    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) {
            ++i;
        }
    }
    bool lit(char c) {
        ws();
        if (i < s.size() && s[i] == c) {
            ++i;
            return true;
        }
        return false;
    }
    std::string str() {
        std::string r;
        ws();
        if (i >= s.size() || s[i] != '"') {
            ok = false;
            return r;
        }
        ++i;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
            }
            r += s[i++];
        }
        if (i >= s.size()) {
            ok = false;
            return r;
        }
        ++i;
        return r;
    }
    double num() {
        ws();
        char * e = nullptr;
        const double v = std::strtod(s.c_str() + i, &e);
        if (e == s.c_str() + i) {
            ok = false;
        }
        i = static_cast<size_t>(e - s.c_str());
        return v;
    }
    void skip() {
        ws();
        if (i >= s.size()) {
            ok = false;
            return;
        }
        if (s[i] == '"') {
            (void) str();
            return;
        }
        if (s[i] == '{' || s[i] == '[') {
            const char open = s[i], close = open == '{' ? '}' : ']';
            ++i;
            if (lit(close)) {
                return;
            }
            do {
                if (open == '{') {
                    (void) str();
                    (void) lit(':');
                }
                skip();
            } while (ok && lit(','));
            (void) lit(close);
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && !std::isspace(static_cast<unsigned char>(s[i]))) {
            ++i;
        }
    }
};

struct st_tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t a = 0;
    uint64_t b = 0;
};

bool read_safetensors_header(std::ifstream & f, std::map<std::string, st_tensor> & out, uint64_t & data_start,
                             std::string & err) {
    uint64_t n = 0;
    f.read(reinterpret_cast<char *>(&n), 8);
    if (!f || n == 0 || n > (64u << 20)) {
        return fail(err, "dflash2: bad safetensors header length");
    }
    std::string h(static_cast<size_t>(n), '\0');
    f.read(&h[0], static_cast<std::streamsize>(n));
    if (!f) {
        return fail(err, "dflash2: truncated safetensors header");
    }
    data_start = 8 + n;
    jreader j(h);
    if (!j.lit('{')) {
        return fail(err, "dflash2: safetensors header is not JSON object");
    }
    if (j.lit('}')) {
        return true;
    }
    do {
        const std::string name = j.str();
        (void) j.lit(':');
        if (name == "__metadata__") {
            j.skip();
            continue;
        }
        st_tensor t;
        if (!j.lit('{')) {
            return fail(err, "dflash2: bad tensor entry " + name);
        }
        if (!j.lit('}')) {
            do {
                const std::string k = j.str();
                (void) j.lit(':');
                if (k == "dtype") {
                    t.dtype = j.str();
                } else if (k == "shape") {
                    (void) j.lit('[');
                    if (!j.lit(']')) {
                        do {
                            t.shape.push_back(static_cast<int64_t>(j.num()));
                        } while (j.ok && j.lit(','));
                        (void) j.lit(']');
                    }
                } else if (k == "data_offsets") {
                    (void) j.lit('[');
                    t.a = static_cast<uint64_t>(j.num());
                    (void) j.lit(',');
                    t.b = static_cast<uint64_t>(j.num());
                    (void) j.lit(']');
                } else {
                    j.skip();
                }
            } while (j.ok && j.lit(','));
            (void) j.lit('}');
        }
        out[name] = std::move(t);
    } while (j.ok && j.lit(','));
    if (!j.ok) {
        return fail(err, "dflash2: safetensors header parse error");
    }
    return true;
}

bool parse_config_json(const std::string & path, config & cfg, std::string & err) {
    std::ifstream f(path);
    if (!f) {
        return fail(err, "dflash2: cannot open config.json: " + path);
    }
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    jreader j(text);
    if (!j.lit('{')) {
        return fail(err, "dflash2: invalid config.json");
    }
    auto parse_int_arr = [&](std::vector<int32_t> & dst) {
        dst.clear();
        if (!j.lit('[')) {
            j.skip();
            return;
        }
        if (!j.lit(']')) {
            do {
                dst.push_back(static_cast<int32_t>(j.num()));
            } while (j.ok && j.lit(','));
            (void) j.lit(']');
        }
    };
    if (!j.lit('}')) {
        do {
            const std::string k = j.str();
            (void) j.lit(':');
            if (k == "num_hidden_layers") cfg.n_layers = static_cast<int32_t>(j.num());
            else if (k == "hidden_size") cfg.hidden_size = static_cast<int32_t>(j.num());
            else if (k == "intermediate_size") cfg.intermediate = static_cast<int32_t>(j.num());
            else if (k == "num_attention_heads") cfg.n_q_heads = static_cast<int32_t>(j.num());
            else if (k == "num_key_value_heads") cfg.n_kv_heads = static_cast<int32_t>(j.num());
            else if (k == "head_dim") cfg.head_dim = static_cast<int32_t>(j.num());
            else if (k == "vocab_size") cfg.vocab_size = static_cast<int32_t>(j.num());
            else if (k == "sliding_window") cfg.sliding_window = static_cast<int32_t>(j.num());
            else if (k == "block_size") cfg.block_size = static_cast<int32_t>(j.num());
            else if (k == "rms_norm_eps") cfg.rms_eps = static_cast<float>(j.num());
            else if (k == "rope_theta") cfg.rope_theta = static_cast<float>(j.num());
            else if (k == "num_target_layers") cfg.num_target_layers = static_cast<int32_t>(j.num());
            else if (k == "rope_parameters" || k == "rope_scaling") {
                // transformers >= 5: {"rope_theta": 1e7, "rope_type": "default"}
                if (j.lit('{')) {
                    if (!j.lit('}')) {
                        do {
                            const std::string rk = j.str();
                            (void) j.lit(':');
                            if (rk == "rope_theta") cfg.rope_theta = static_cast<float>(j.num());
                            else j.skip();
                        } while (j.ok && j.lit(','));
                        (void) j.lit('}');
                    }
                } else {
                    j.skip();
                }
            }
            else if (k == "dflash_config") {
                if (j.lit('{')) {
                    if (!j.lit('}')) {
                        do {
                            const std::string dk = j.str();
                            (void) j.lit(':');
                            if (dk == "block_size") cfg.block_size = static_cast<int32_t>(j.num());
                            else if (dk == "mask_token_id") cfg.mask_token_id = static_cast<int32_t>(j.num());
                            else if (dk == "conv_kernel_size") cfg.conv_kernel = static_cast<int32_t>(j.num());
                            else if (dk == "conv_group_size") cfg.conv_group = static_cast<int32_t>(j.num());
                            else if (dk == "selector_rank") cfg.selector_rank = static_cast<int32_t>(j.num());
                            else if (dk == "selector_top_k") cfg.selector_top_k = static_cast<int32_t>(j.num());
                            else if (dk == "target_layer_ids") parse_int_arr(cfg.target_layer_ids);
                            else j.skip();
                        } while (j.ok && j.lit(','));
                        (void) j.lit('}');
                    }
                } else {
                    j.skip();
                }
            } else {
                j.skip();
            }
        } while (j.ok && j.lit(','));
        (void) j.lit('}');
    }
    if (!j.ok) {
        return fail(err, "dflash2: failed parsing config.json");
    }
    if (cfg.target_layer_ids.empty()) {
        cfg.target_layer_ids = {19, 23, 27, 31, 35};
    }
    return true;
}

// ---- CUDA Kernels ----

// Compute 4-stream HC mean for one card's half (F = D/2 = 1024):
// x: [rows][4][F] F32, inj: [rows][4] F32, out: [rows][F] F32 -> dst: [rows][F] F32
__global__ void k_hc_mean_half_from_rec(const float * __restrict__ x,
                                        const float * __restrict__ inj,
                                        const float * __restrict__ out,
                                        float * __restrict__ dst,
                                        int32_t rows, int32_t F) {
    const int32_t r = blockIdx.y;
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || i >= F) return;
    const float * xr = x + static_cast<size_t>(r) * 4 * F;
    const float * ir = inj + static_cast<size_t>(r) * 4;
    const float x_sum = xr[0 * F + i] + xr[1 * F + i] + xr[2 * F + i] + xr[3 * F + i];
    const float i_sum = ir[0] + ir[1] + ir[2] + ir[3];
    dst[static_cast<size_t>(r) * F + i] = 0.25f * (x_sum + i_sum * out[static_cast<size_t>(r) * F + i]);
}

// Compute 4-stream HC mean for full replicated streams S on Card 0 (prefill):
// S: [rows][4][D] F32 -> dst_f16: [rows][D] FP16
__global__ void k_hc_mean_full_to_f16(const float * __restrict__ S, __half * __restrict__ dst_f16,
                                      int32_t rows, int32_t D) {
    const int32_t r = blockIdx.y;
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= D) return;
    const float * sr = S + static_cast<size_t>(r) * 4 * D;
    const float v = 0.25f * (sr[0 * D + c] + sr[1 * D + c] + sr[2 * D + c] + sr[3 * D + c]);
    dst_f16[static_cast<size_t>(r) * D + c] = __float2half(v);
}

// Interleave card0 [n_taps][rows][F] + card1 [n_taps][rows][F] F32 -> ws_feats_f16 [rows][n_taps * 2*F] FP16
__global__ void k_interleave_halves_to_f16(const float * __restrict__ h0, const float * __restrict__ h1,
                                           int32_t n_taps, int32_t rows, int32_t F, __half * __restrict__ out) {
    const int32_t r   = blockIdx.y;
    const int32_t tap = blockIdx.z;
    const int32_t c   = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. 2*F - 1
    const int32_t D   = 2 * F;
    if (r >= rows || tap >= n_taps || c >= D) return;
    const size_t src_off = (static_cast<size_t>(tap) * rows + r) * F + (c < F ? c : (c - F));
    const float v = (c < F) ? h0[src_off] : h1[src_off];
    out[(static_cast<size_t>(r) * n_taps + tap) * D + c] = __float2half(v);
}

// Up to max_taps tap source pointers, passed by value (any n_taps in 1..max_taps)
struct tap_src_f32 { const float *    p[max_taps]; };
struct tap_src_f16 { const uint16_t * p[max_taps]; };

__global__ void k_interleave_taps_f32_to_f16(const tap_src_f32 taps, int32_t n_taps, int32_t n_rows, int32_t D,
                                             __half * out) {
    const int32_t row = blockIdx.y;
    const int32_t tap = blockIdx.z;
    const int32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows || tap >= n_taps || col >= D) {
        return;
    }
    const float * src = taps.p[tap];
    out[(static_cast<size_t>(row) * n_taps + tap) * D + col] = __float2half(src[static_cast<size_t>(row) * D + col]);
}

__global__ void k_interleave_taps_f16_to_f16(const tap_src_f16 taps, int32_t n_taps, int32_t n_rows, int32_t D,
                                             __half * out) {
    const int32_t row = blockIdx.y;
    const int32_t tap = blockIdx.z;
    const int32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_rows || tap >= n_taps || col >= D) {
        return;
    }
    const uint16_t * src = taps.p[tap];
    reinterpret_cast<uint16_t *>(out)[(static_cast<size_t>(row) * n_taps + tap) * D + col] =
        src[static_cast<size_t>(row) * D + col];
}

// Dense single-stream prefill tap: [rows][D] F32 -> [rows][D] FP16
__global__ void k_f32_rows_to_f16(const float * __restrict__ x, __half * __restrict__ dst, int32_t rows, int32_t D) {
    const int32_t r = blockIdx.y;
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= D) return;
    dst[static_cast<size_t>(r) * D + c] = __float2half(x[static_cast<size_t>(r) * D + c]);
}

__global__ void k_copy_f32(float * __restrict__ dst, const float * __restrict__ src, int32_t n) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// RMSNorm: F32 in -> F32 and/or FP16 out (one block of 256 threads per row)
__global__ void k_rms_norm_f32(const float * __restrict__ x, const float * __restrict__ w,
                               float * __restrict__ out_f32, __half * __restrict__ out_f16,
                               int32_t rows, int32_t D, float eps) {
    const int32_t row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float * xr = x + static_cast<size_t>(row) * D;
    float ss = 0.0f;
    for (int32_t c = threadIdx.x; c < D; c += blockDim.x) {
        const float v = xr[c];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        sm[warp] = ss;
    }
    __syncthreads();
    if (warp == 0) {
        float t = lane < static_cast<int>(blockDim.x >> 5) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            t += __shfl_xor_sync(0xffffffffu, t, off);
        }
        if (lane == 0) {
            sm[0] = rsqrtf(t / static_cast<float>(D) + eps);
        }
    }
    __syncthreads();
    const float inv = sm[0];
    float * of = out_f32 ? out_f32 + static_cast<size_t>(row) * D : nullptr;
    __half * oh = out_f16 ? out_f16 + static_cast<size_t>(row) * D : nullptr;
    for (int32_t c = threadIdx.x; c < D; c += blockDim.x) {
        const float y = xr[c] * inv * w[c];
        if (of) of[c] = y;
        if (oh) oh[c] = __float2half(y);
    }
}

// Grouped dynamic causal conv (k=2, g=16) on [B, D] F32 -> [B, D] F32 & optional FP16
// dyn: [B, 2, 2, n_groups] F32; base: [2, 2, D] F32; side: 0 or 1
__global__ void k_dflash2_conv(const float * __restrict__ x, const float * __restrict__ dyn,
                               const float * __restrict__ base, float * __restrict__ out_f32,
                               __half * __restrict__ out_f16,
                               int32_t B, int32_t D, int32_t group_size, int32_t side, bool add_to_out = false) {
    const int32_t t = blockIdx.y;
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || c >= D) {
        return;
    }
    const int32_t n_groups = D / group_size;
    const int32_t grp = c / group_size;
    const float * b0 = base + (static_cast<size_t>(side) * 2 + 0) * D;
    const float * b1 = base + (static_cast<size_t>(side) * 2 + 1) * D;
    const float d0 = dyn[((static_cast<size_t>(t) * 2 + side) * 2 + 0) * n_groups + grp];
    const float d1 = dyn[((static_cast<size_t>(t) * 2 + side) * 2 + 1) * n_groups + grp];
    float acc = (b0[c] + d0) * x[static_cast<size_t>(t) * D + c];
    if (t > 0) {
        acc += (b1[c] + d1) * x[static_cast<size_t>(t - 1) * D + c];
    }
    if (out_f32) { if (add_to_out) out_f32[static_cast<size_t>(t) * D + c] += acc; else out_f32[static_cast<size_t>(t) * D + c] = acc; }
    if (out_f16) out_f16[static_cast<size_t>(t) * D + c] = __float2half(acc);
}

// Per-head RMSNorm + NeoX RoPE on [rows, n_heads, 128] F32 -> F32 or FP16
// Grid: (n_heads, rows), Block: 128 (hd=128)
__global__ void k_set_i64(int64_t * dst, int64_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = val;
}

__global__ void k_head_norm_rope(const float * __restrict__ in, const float * __restrict__ w,
                                 const float * __restrict__ inv_freq,
                                 float * __restrict__ out_f32, __half * __restrict__ out_f16,
                                 int32_t rows, int32_t n_heads, int64_t pos0, float eps,
                                 const int64_t * pos0_dev = nullptr) {
    const int32_t h = blockIdx.x;
    const int32_t r = blockIdx.y;
    const int32_t d = threadIdx.x; // 0..127
    if (h >= n_heads || r >= rows || d >= 128) {
        return;
    }
    const size_t base = (static_cast<size_t>(r) * n_heads + h) * 128;
    const float v = in[base + d];
    float ss = v * v;
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float sm[4];
    __shared__ float xn[128];
    const int warp = d >> 5;
    const int lane = d & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < 4 ? sm[lane] : 0.0f;
        t += __shfl_xor_sync(0xffffffffu, t, 2);
        t += __shfl_xor_sync(0xffffffffu, t, 1);
        if (lane == 0) sm[0] = rsqrtf(t / 128.0f + eps);
    }
    __syncthreads();
    xn[d] = v * sm[0] * w[d];
    __syncthreads();
    const int32_t j = d & 63;
    const int64_t p0 = pos0_dev ? *pos0_dev : pos0;
    const double angle = static_cast<double>(p0 + r) * static_cast<double>(inv_freq[j]);
    const float cs = static_cast<float>(cos(angle));
    const float sn = static_cast<float>(sin(angle));
    const float x0 = xn[j];
    const float x1 = xn[j + 64];
    const float y = (d < 64) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    if (out_f32) out_f32[base + d] = y;
    if (out_f16) out_f16[base + d] = __float2half(y);
}

// Store [rows, n_kv, 128] K_f16 and V_f32 into sliding-window ring [win, n_kv, 128] FP16 + update pos_ring[win]
__global__ void k_kv_ring_store(const __half * __restrict__ k_in, const float * __restrict__ v_in,
                                __half * __restrict__ k_ring, __half * __restrict__ v_ring,
                                int64_t * __restrict__ pos_ring, bool write_pos,
                                int32_t rows, int32_t n_kv, int32_t win, int64_t pos0) {
    const int32_t r = blockIdx.y;
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t stride = n_kv * 128;
    if (r >= rows || idx >= stride) {
        return;
    }
    const int64_t p = pos0 + r;
    const int32_t slot = static_cast<int32_t>(p % win);
    k_ring[static_cast<size_t>(slot) * stride + idx] = k_in[static_cast<size_t>(r) * stride + idx];
    v_ring[static_cast<size_t>(slot) * stride + idx] = __float2half(v_in[static_cast<size_t>(r) * stride + idx]);
    if (write_pos && idx == 0) {
        pos_ring[slot] = p;
    }
}

__global__ void k_pos_ring_reset(int64_t * pos_ring, int32_t win) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < win) {
        pos_ring[i] = -1;
    }
}

__global__ void k_pos_ring_truncate(int64_t * pos_ring, int32_t win, int64_t n_keep) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < win && pos_ring[i] >= n_keep) {
        pos_ring[i] = -1;
    }
}

// Fast bandwidth-bound FP16xFP16->F32 GEMM for small N (1..8), K % 8 == 0:
// 4 warps/block, 2 output rows per warp (8 rows/block) so each X load is reused across 2 W rows.
// Uses __half22float2 + fmaf in FP32 accumulation (exact same accuracy, half the X loads).
template <int N_STATIC>
__global__ void k_gemm_f16_smalln(const __half * __restrict__ W_mk,
                                  const __half * __restrict__ X_nk,
                                  float * __restrict__ Y_nm,
                                  int32_t M, int32_t N_dyn, int32_t K) {
    const int32_t N = (N_STATIC > 0) ? N_STATIC : N_dyn;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t m0 = (blockIdx.x * 4 + warp) * 2;
    if (m0 >= M) return;
    const bool has1 = (m0 + 1) < M;

    const int32_t K8 = K >> 3;
    const uint4 * W0 = reinterpret_cast<const uint4 *>(W_mk + static_cast<size_t>(m0) * K);
    const uint4 * W1 = has1 ? reinterpret_cast<const uint4 *>(W_mk + static_cast<size_t>(m0 + 1) * K) : W0;

    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (int n = 0; n < 8; ++n) { acc0[n] = 0.0f; acc1[n] = 0.0f; }

    for (int32_t k8 = lane; k8 < K8; k8 += 32) {
        const uint4 wv0 = W0[k8];
        const __half2 * wh0 = reinterpret_cast<const __half2 *>(&wv0);
        const float2 a0 = __half22float2(wh0[0]);
        const float2 a1 = __half22float2(wh0[1]);
        const float2 a2 = __half22float2(wh0[2]);
        const float2 a3 = __half22float2(wh0[3]);

        float2 b0, b1, b2, b3;
        if (has1) {
            const uint4 wv1 = W1[k8];
            const __half2 * wh1 = reinterpret_cast<const __half2 *>(&wv1);
            b0 = __half22float2(wh1[0]);
            b1 = __half22float2(wh1[1]);
            b2 = __half22float2(wh1[2]);
            b3 = __half22float2(wh1[3]);
        }

        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            if (n >= N) break;
            const uint4 xv = reinterpret_cast<const uint4 *>(X_nk + static_cast<size_t>(n) * K)[k8];
            const __half2 * xh = reinterpret_cast<const __half2 *>(&xv);
            const float2 x0 = __half22float2(xh[0]);
            const float2 x1 = __half22float2(xh[1]);
            const float2 x2 = __half22float2(xh[2]);
            const float2 x3 = __half22float2(xh[3]);
            acc0[n] = fmaf(a0.x, x0.x, acc0[n]);
            acc0[n] = fmaf(a0.y, x0.y, acc0[n]);
            acc0[n] = fmaf(a1.x, x1.x, acc0[n]);
            acc0[n] = fmaf(a1.y, x1.y, acc0[n]);
            acc0[n] = fmaf(a2.x, x2.x, acc0[n]);
            acc0[n] = fmaf(a2.y, x2.y, acc0[n]);
            acc0[n] = fmaf(a3.x, x3.x, acc0[n]);
            acc0[n] = fmaf(a3.y, x3.y, acc0[n]);
            if (has1) {
                acc1[n] = fmaf(b0.x, x0.x, acc1[n]);
                acc1[n] = fmaf(b0.y, x0.y, acc1[n]);
                acc1[n] = fmaf(b1.x, x1.x, acc1[n]);
                acc1[n] = fmaf(b1.y, x1.y, acc1[n]);
                acc1[n] = fmaf(b2.x, x2.x, acc1[n]);
                acc1[n] = fmaf(b2.y, x2.y, acc1[n]);
                acc1[n] = fmaf(b3.x, x3.x, acc1[n]);
                acc1[n] = fmaf(b3.y, x3.y, acc1[n]);
            }
        }
    }

    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        if (n >= N) break;
        float v0 = acc0[n];
        for (int off = 16; off > 0; off >>= 1) v0 += __shfl_xor_sync(0xffffffffu, v0, off);
        if (lane == 0) Y_nm[static_cast<size_t>(n) * M + m0] = v0;
        if (has1) {
            float v1 = acc1[n];
            for (int off = 16; off > 0; off >>= 1) v1 += __shfl_xor_sync(0xffffffffu, v1, off);
            if (lane == 0) Y_nm[static_cast<size_t>(n) * M + m0 + 1] = v1;
        }
    }
}

// ---- Q8 weights: int8 rows [M][K] + per-32 FP16 scales [M][K/32] (split layout: every load 16-byte aligned) ----
constexpr int32_t kQ8Block = 32;

// Quantize activations X [N][K] FP16 -> int8 [N][K] + F32 per-32 scales [N][K/32]. One thread per 32-block.
// K % 32 == 0: every row and block start is 64-byte (X) / 32-byte (xq) aligned.
__global__ void k_quant_x_q8(const __half * __restrict__ X, int8_t * __restrict__ xq, float * __restrict__ xs,
                             int32_t N, int32_t K) {
    const int32_t nb = K / kQ8Block;
    const int32_t i  = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N * nb) return;
    const int32_t n = i / nb;
    const int32_t b = i - n * nb;
    const uint4 * src = reinterpret_cast<const uint4 *>(X + static_cast<size_t>(n) * K + static_cast<size_t>(b) * kQ8Block);
    float v[kQ8Block];
#pragma unroll
    for (int32_t u = 0; u < 4; ++u) {
        const uint4 w = src[u];
        const __half2 * h = reinterpret_cast<const __half2 *>(&w);
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h[j]);
            v[u * 8 + j * 2 + 0] = f.x;
            v[u * 8 + j * 2 + 1] = f.y;
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (int32_t j = 0; j < kQ8Block; ++j) amax = fmaxf(amax, fabsf(v[j]));
    const float d  = amax * (1.0f / 127.0f);
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    uint32_t pk[8];
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
        uint32_t p = 0;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            int32_t q = __float2int_rn(v[k * 4 + j] * id);
            q = max(-127, min(127, q));
            p |= (static_cast<uint32_t>(q) & 0xffu) << (8 * j);
        }
        pk[k] = p;
    }
    uint4 * dst = reinterpret_cast<uint4 *>(xq + static_cast<size_t>(n) * K + static_cast<size_t>(b) * kQ8Block);
    dst[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    dst[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
    xs[static_cast<size_t>(n) * nb + b] = d;
}

// Bandwidth-bound Q8 x Q8 -> F32 GEMM for small N (1..8): Y[n][m] = sum_k W[m][k] * X[n][k].
// 8 warps per block, R weight rows per warp. The quantized activations are staged per K tile (N x 2048 int8 + scales)
// in LDS once per block, so the 8 warps read X from LDS instead of each re-reading it from L2 (at N = 8 the previous
// 4-warp, 2-rows-per-warp kernel pulled 4.5x the weight bytes of X through L2 and reached ~330 GB/s on a 6900 XT;
// this one streams ~470 GB/s). Each lane owns whole 32-blocks (kb = lane, lane + 32, ...): 2 x 16-byte weight loads
// + 8 dp4a + 1 FMA per (row, n), then the same shuffle tree as before, so the output is bitwise identical to the
// previous kernel. __dp4a = dp4a on sm_61+ (sm_70) and v_dot4_i32_i8 on gfx1030 (hip_shim).
// GLU: rows [0, R/2) are gate rows (Wa) and rows [R/2, R) the up rows (Wb) of the same outputs; the block writes
// silu(gate) * up as FP16 A_nm (gate_proj + up_proj + k_silu_mul_to_f16 in one launch, bitwise equal to the three).
constexpr int32_t kQ8Warps = 8;
constexpr int32_t kQ8Tile  = 2048;

template <int R, int N_STATIC, bool GLU>
__global__ void __launch_bounds__(kQ8Warps * 32)
k_gemm_q8_smalln(const int8_t * __restrict__ Wa, const __half * __restrict__ Sa,
                 const int8_t * __restrict__ Wb, const __half * __restrict__ Sb,
                 const int8_t * __restrict__ Xq, const float * __restrict__ Xs,
                 float * __restrict__ Y_nm, __half * __restrict__ A_nm, int32_t M, int32_t N_dyn, int32_t K) {
    constexpr int RM = GLU ? R / 2 : R; // output rows per warp
    const int32_t N    = (N_STATIC > 0) ? N_STATIC : N_dyn;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t m0   = (blockIdx.x * kQ8Warps + warp) * RM;
    const int32_t nb   = K / kQ8Block;
    __shared__ int4  x_lds[8 * kQ8Tile / 16];
    __shared__ float xs_lds[8 * kQ8Tile / kQ8Block];
    __shared__ float red[kQ8Warps][R * 8];

    // No early exit (the block barriers need every warp): rows past M are clamped and their stores skipped.
    const int8_t * wr[R];
    const __half * sr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int  m = min(m0 + (r % RM), M - 1);
        const bool b = GLU && r >= RM;
        wr[r] = (b ? Wb : Wa) + static_cast<size_t>(m) * K;
        sr[r] = (b ? Sb : Sa) + static_cast<size_t>(m) * nb;
    }
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int n = 0; n < 8; ++n) acc[r][n] = 0.0f;
    }

    for (int32_t kt0 = 0; kt0 < K; kt0 += kQ8Tile) {
        const int32_t tl  = min(kQ8Tile, K - kt0); // multiple of 32
        const int32_t c16 = tl / 16;
        const int32_t c32 = tl / kQ8Block;
        __syncthreads();
        for (int32_t i = threadIdx.x; i < N * c16; i += kQ8Warps * 32) {
            const int32_t n = i / c16;
            const int32_t j = i - n * c16;
            x_lds[n * (kQ8Tile / 16) + j] = *reinterpret_cast<const int4 *>(Xq + static_cast<size_t>(n) * K + kt0 + j * 16);
        }
        for (int32_t i = threadIdx.x; i < N * c32; i += kQ8Warps * 32) {
            const int32_t n = i / c32;
            const int32_t j = i - n * c32;
            xs_lds[n * (kQ8Tile / kQ8Block) + j] = Xs[static_cast<size_t>(n) * nb + kt0 / kQ8Block + j];
        }
        __syncthreads();
        // kQ8Tile / 32 = 64 blocks per full tile: lane keeps owning kb = lane (mod 32) across tiles
        for (int32_t jb = lane; jb < c32; jb += 32) {
            const int32_t kb = kt0 / kQ8Block + jb;
            int4  w0[R];
            int4  w1[R];
            float s[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int4 * p = reinterpret_cast<const int4 *>(wr[r] + static_cast<size_t>(kb) * kQ8Block);
                w0[r] = p[0];
                w1[r] = p[1];
            }
#pragma unroll
            for (int r = 0; r < R; ++r) s[r] = __half2float(sr[r][kb]);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                if (n >= N) break;
                const int4  x0 = x_lds[n * (kQ8Tile / 16) + jb * 2];
                const int4  x1 = x_lds[n * (kQ8Tile / 16) + jb * 2 + 1];
                const float xs = xs_lds[n * (kQ8Tile / kQ8Block) + jb];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int32_t d = __dp4a(w0[r].x, x0.x, 0);
                    d = __dp4a(w0[r].y, x0.y, d);
                    d = __dp4a(w0[r].z, x0.z, d);
                    d = __dp4a(w0[r].w, x0.w, d);
                    d = __dp4a(w1[r].x, x1.x, d);
                    d = __dp4a(w1[r].y, x1.y, d);
                    d = __dp4a(w1[r].z, x1.z, d);
                    d = __dp4a(w1[r].w, x1.w, d);
                    acc[r][n] = fmaf(static_cast<float>(d), s[r] * xs, acc[r][n]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            if (n >= N) break;
            float v = acc[r][n];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) red[warp][r * 8 + n] = v;
        }
    }
    __syncthreads();
    // consecutive lanes -> consecutive m for a fixed n
    for (int i = lane; i < RM * 8; i += 32) {
        const int n = i / RM;
        const int r = i - n * RM;
        const int m = m0 + r;
        if (n < N && m < M) {
            if constexpr (GLU) {
                const float g = red[warp][r * 8 + n];
                const float u = red[warp][(r + RM) * 8 + n];
                A_nm[static_cast<size_t>(n) * M + m] = __float2half(g / (1.0f + expf(-g)) * u);
            } else {
                Y_nm[static_cast<size_t>(n) * M + m] = red[warp][r * 8 + n];
            }
        }
    }
}

// FP16 small-N GEMM for wide drafters (hidden >= 4096: Qwen3.8-27B's conv projections, and every block GEMM when
// Q8 is off): 8 warps per block, 1 weight row per warp, the FP16 X tile (N x 1024) staged once per block in LDS
// instead of re-read from L2 by every warp. Lane k-chunks, FMA order and the shuffle tree match k_gemm_f16_smalln,
// so the output is bitwise identical to it. The 2048-wide Qwen4 drafter keeps k_gemm_f16_smalln.
constexpr int32_t kF16Tile = 1024;

template <int N_STATIC>
__global__ void __launch_bounds__(kQ8Warps * 32)
k_gemm_f16_smalln_lds(const __half * __restrict__ W_mk, const __half * __restrict__ X_nk, float * __restrict__ Y_nm,
                      int32_t M, int32_t N_dyn, int32_t K) {
    const int32_t N    = (N_STATIC > 0) ? N_STATIC : N_dyn;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t m    = blockIdx.x * kQ8Warps + warp;
    __shared__ uint4 x_lds[8 * kF16Tile / 8];

    // No early exit (block barriers): a warp past M reads row M - 1 and skips its store.
    const __half * Wr = W_mk + static_cast<size_t>(min(m, M - 1)) * K;
    float acc[8];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n] = 0.0f;

    for (int32_t kt0 = 0; kt0 < K; kt0 += kF16Tile) {
        const int32_t c8 = min(kF16Tile, K - kt0) / 8; // K % 8 == 0
        __syncthreads();
        for (int32_t i = threadIdx.x; i < N * c8; i += kQ8Warps * 32) {
            const int32_t n = i / c8;
            const int32_t j = i - n * c8;
            x_lds[n * (kF16Tile / 8) + j] = *reinterpret_cast<const uint4 *>(X_nk + static_cast<size_t>(n) * K + kt0 + j * 8);
        }
        __syncthreads();
        for (int32_t j = lane; j < c8; j += 32) {
            const uint4 wv = *reinterpret_cast<const uint4 *>(Wr + kt0 + j * 8);
            const __half2 * wh = reinterpret_cast<const __half2 *>(&wv);
            const float2 a0 = __half22float2(wh[0]);
            const float2 a1 = __half22float2(wh[1]);
            const float2 a2 = __half22float2(wh[2]);
            const float2 a3 = __half22float2(wh[3]);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                if (n >= N) break;
                const uint4 xv = x_lds[n * (kF16Tile / 8) + j];
                const __half2 * xh = reinterpret_cast<const __half2 *>(&xv);
                const float2 x0 = __half22float2(xh[0]);
                const float2 x1 = __half22float2(xh[1]);
                const float2 x2 = __half22float2(xh[2]);
                const float2 x3 = __half22float2(xh[3]);
                acc[n] = fmaf(a0.x, x0.x, acc[n]);
                acc[n] = fmaf(a0.y, x0.y, acc[n]);
                acc[n] = fmaf(a1.x, x1.x, acc[n]);
                acc[n] = fmaf(a1.y, x1.y, acc[n]);
                acc[n] = fmaf(a2.x, x2.x, acc[n]);
                acc[n] = fmaf(a2.y, x2.y, acc[n]);
                acc[n] = fmaf(a3.x, x3.x, acc[n]);
                acc[n] = fmaf(a3.y, x3.y, acc[n]);
            }
        }
    }

#pragma unroll
    for (int n = 0; n < 8; ++n) {
        if (n >= N) break;
        float v = acc[n];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0 && m < M) Y_nm[static_cast<size_t>(n) * M + m] = v;
    }
}

// Dequantize Q8 rows [rows][K] (+ scales [rows][K/32]) -> FP16 [rows][K] for the large-N (prefill inject) GEMM.
// One thread per 8 elements: 8-byte int8 load, 16-byte FP16 store.
__global__ void k_dequant_q8_rows(const int8_t * __restrict__ Wq, const __half * __restrict__ Ws,
                                  __half * __restrict__ out, int32_t rows, int32_t K) {
    const size_t i      = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total8 = static_cast<size_t>(rows) * K / 8;
    if (i >= total8) return;
    const size_t  e = i * 8;
    const size_t  r = e / static_cast<size_t>(K);
    const int32_t c = static_cast<int32_t>(e - r * static_cast<size_t>(K));
    const float   sc = __half2float(Ws[r * static_cast<size_t>(K / kQ8Block) + c / kQ8Block]);
    const uint2   q  = *reinterpret_cast<const uint2 *>(Wq + e);
    const int8_t * qb = reinterpret_cast<const int8_t *>(&q);
    __half2 h[4];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        h[j].x = __float2half(static_cast<float>(qb[2 * j + 0]) * sc);
        h[j].y = __float2half(static_cast<float>(qb[2 * j + 1]) * sc);
    }
    *reinterpret_cast<uint4 *>(out + e) = *reinterpret_cast<const uint4 *>(h);
}

// Non-causal GQA block attention (Split-K + Shared-KV across 8 Q heads per KV head):
// Grid: (n_kv=2, B=8, S=8) = 128 blocks; Block: 256 threads = 8 warps (1 warp per Q head in group).
// Each lane holds 4 dims of head_dim=128 (d = lane*4 .. lane*4+3). Zero per-token __syncthreads().
constexpr int32_t kAttnSplits = 8;
constexpr int32_t kAttnTile   = 16;

// Quantize n_rows of K (FP16) and V (F32) into the per-slot int8 far archive (1 block per (kvh, row), 128 threads).
__global__ void k_far_store_int8(const __half * __restrict__ K16, const float * __restrict__ Vf32,
                                 int8_t * __restrict__ far_k_q, __half * __restrict__ far_k_s,
                                 int8_t * __restrict__ far_v_q, __half * __restrict__ far_v_s,
                                 int64_t * __restrict__ far_pos, bool write_pos,
                                 int32_t n_rows, int32_t n_kv, int32_t far_cap, int64_t pos0) {
    const int32_t kvh = blockIdx.x;
    const int32_t r   = blockIdx.y;
    const int32_t d   = threadIdx.x; // 0..127
    if (kvh >= n_kv || r >= n_rows || d >= 128) return;
    const int64_t pos  = pos0 + r;
    const int32_t slot = static_cast<int32_t>(pos % far_cap);
    const size_t src_off = (static_cast<size_t>(r) * n_kv + kvh) * 128 + d;
    const float kv = __half2float(K16[src_off]);
    const float vv = Vf32[src_off];

    float mk = fabsf(kv);
    float mv = fabsf(vv);
    for (int32_t off = 16; off > 0; off >>= 1) {
        mk = fmaxf(mk, __shfl_xor_sync(0xffffffffu, mk, off));
        mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
    }
    __shared__ float sm_k[4], sm_v[4];
    const int32_t warp = d >> 5;
    const int32_t lane = d & 31;
    if (lane == 0) {
        sm_k[warp] = mk;
        sm_v[warp] = mv;
    }
    __syncthreads();
    if (warp == 0) {
        float bk = lane < 4 ? sm_k[lane] : 0.0f;
        float bv = lane < 4 ? sm_v[lane] : 0.0f;
        for (int32_t off = 2; off > 0; off >>= 1) {
            bk = fmaxf(bk, __shfl_xor_sync(0xffffffffu, bk, off));
            bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, off));
        }
        if (lane == 0) {
            sm_k[0] = fmaxf(bk * (1.0f / 127.0f), 1e-8f);
            sm_v[0] = fmaxf(bv * (1.0f / 127.0f), 1e-8f);
        }
    }
    __syncthreads();
    const float ks = sm_k[0];
    const float vs = sm_v[0];
    const size_t dst_off = (static_cast<size_t>(slot) * n_kv + kvh) * 128 + d;
    far_k_q[dst_off] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, kv / ks))));
    far_v_q[dst_off] = static_cast<int8_t>(rintf(fmaxf(-127.0f, fminf(127.0f, vv / vs))));
    if (d == 0) {
        far_k_s[static_cast<size_t>(slot) * n_kv + kvh] = __float2half(ks);
        far_v_s[static_cast<size_t>(slot) * n_kv + kvh] = __float2half(vs);
        if (write_pos && kvh == 0) {
            far_pos[slot] = pos;
        }
    }
}

// Recompute FP16 mean-key summaries for chunks touched by [pos0, pos0 + n_rows) (1 block per (kvh, chunk), 128 threads).
__global__ void k_far_update_ksum(const int8_t * __restrict__ far_k_q, const __half * __restrict__ far_k_s,
                                  const int64_t * __restrict__ far_pos,
                                  __half * __restrict__ far_ksum, int64_t * __restrict__ far_cpos, bool write_cpos,
                                  int64_t c0, int32_t n_chunks_touch, int32_t n_far_chunks, int32_t n_kv) {
    const int32_t kvh = blockIdx.x;
    const int32_t ci  = blockIdx.y;
    const int32_t d   = threadIdx.x;
    if (kvh >= n_kv || ci >= n_chunks_touch || d >= 128) return;
    const int32_t cslot = static_cast<int32_t>((c0 + ci) % n_far_chunks);
    const int32_t base_row = cslot * k_far_chunk;

    float acc = 0.0f;
    int32_t cnt = 0;
    int64_t max_p = -1;
    for (int32_t t = 0; t < k_far_chunk; ++t) {
        const int64_t p = far_pos[base_row + t];
        if (p >= 0) {
            const float ks = __half2float(far_k_s[static_cast<size_t>(base_row + t) * n_kv + kvh]);
            acc += static_cast<float>(far_k_q[(static_cast<size_t>(base_row + t) * n_kv + kvh) * 128 + d]) * ks;
            ++cnt;
            if (p > max_p) max_p = p;
        }
    }
    const float mean = cnt > 0 ? (acc / static_cast<float>(cnt)) : 0.0f;
    far_ksum[(static_cast<size_t>(cslot) * n_kv + kvh) * 128 + d] = __float2half(mean);
    if (write_cpos && kvh == 0 && d == 0) {
        far_cpos[cslot] = cnt > 0 ? max_p : -1;
    }
}

// Pass 1: Parallel chunk scoring across 64 blocks (dim3(n_kv, 32), 256 threads = 8 warps/block).
// Instant exit on short contexts (p0_eff <= win).
__global__ void k_far_score_chunks(const float * __restrict__ Q,
                                   const __half * __restrict__ far_ksum,
                                   const int64_t * __restrict__ far_cpos,
                                   float * __restrict__ out_scores,
                                   int32_t n_q, int32_t n_kv, int32_t n_far_chunks,
                                   int32_t top_k, int32_t win, int64_t pos0,
                                   const int64_t * pos0_dev = nullptr) {
    const int32_t kvh = blockIdx.x;
    const int32_t blk = blockIdx.y;
    const int32_t tid = threadIdx.x;
    if (kvh >= n_kv) return;
    const int64_t p0_eff = pos0_dev ? *pos0_dev : pos0;
    const int32_t k_lim = min(top_k, k_far_max_select);
    if (p0_eff <= win || k_lim <= 0) return;

    const int32_t recent = max(0, win - k_lim * k_far_chunk);
    const int64_t far_cut = p0_eff - recent;
    const int32_t gqa = n_q / n_kv;
    __shared__ float s_qm[128];
    if (tid < 128) {
        float sum = 0.0f;
        for (int32_t g = 0; g < gqa; ++g) {
            sum += Q[static_cast<size_t>(kvh * gqa + g) * 128 + tid];
        }
        s_qm[tid] = sum / static_cast<float>(gqa);
    }
    __syncthreads();

    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const float4 qv = *reinterpret_cast<const float4 *>(s_qm + lane * 4);
    const int32_t per_blk = (n_far_chunks + gridDim.y - 1) / gridDim.y;
    const int32_t c_beg = blk * per_blk;
    const int32_t c_end = min(n_far_chunks, c_beg + per_blk);

    for (int32_t c = c_beg + warp; c < c_end; c += 8) {
        const int64_t cp = far_cpos[c];
        float dot = -FLT_MAX;
        if (cp >= 0 && cp < far_cut) {
            const uint2 kh = *reinterpret_cast<const uint2 *>(
                far_ksum + (static_cast<size_t>(c) * n_kv + kvh) * 128 + lane * 4);
            const __half2 * kh2 = reinterpret_cast<const __half2 *>(&kh);
            const float2 k0 = __half22float2(kh2[0]);
            const float2 k1 = __half22float2(kh2[1]);
            dot = qv.x * k0.x + qv.y * k0.y + qv.z * k1.x + qv.w * k1.y;
            dot += __shfl_xor_sync(0xffffffffu, dot, 16);
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        }
        if (lane == 0) {
            out_scores[static_cast<size_t>(kvh) * k_far_max_chunks + c] = dot;
        }
    }
}

// Pass 2: Register-resident top-K selection (each of 256 threads holds <=8 scores in registers;
// only the single winning thread refreshes its local max each iteration -> ~15 us/layer!).
__global__ void k_far_topk_chunks(const float * __restrict__ scores,
                                  const int64_t * __restrict__ far_cpos,
                                  int32_t * __restrict__ out_sel,
                                  int32_t * __restrict__ out_nsel,
                                  int32_t n_kv, int32_t n_far_chunks,
                                  int32_t top_k, int32_t win, int64_t pos0,
                                  const int64_t * pos0_dev = nullptr) {
    const int32_t kvh = blockIdx.x;
    const int32_t tid = threadIdx.x;
    if (kvh >= n_kv) return;
    const int64_t p0_eff = pos0_dev ? *pos0_dev : pos0;
    const int32_t k_lim = min(top_k, k_far_max_select);
    if (p0_eff <= win || k_lim <= 0) {
        if (tid == 0) out_nsel[kvh] = 0;
        return;
    }

    constexpr int32_t kPerThr = (k_far_max_chunks + 255) / 256; // 8
    float   rv[kPerThr];
    int32_t ri[kPerThr];
    const float * sc_row = scores + static_cast<size_t>(kvh) * k_far_max_chunks;
    float   lv = -FLT_MAX;
    int32_t li = -1;
    int32_t lslot = -1;
    #pragma unroll
    for (int32_t u = 0; u < kPerThr; ++u) {
        const int32_t c = tid + u * 256;
        if (c < n_far_chunks) {
            const float v = sc_row[c];
            rv[u] = v;
            ri[u] = c;
            if (v > lv) { lv = v; li = c; lslot = u; }
        } else {
            rv[u] = -FLT_MAX;
            ri[u] = -1;
        }
    }

    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_wt[8];
    __shared__ int32_t s_sel[k_far_max_select];
    __shared__ int64_t s_pos[k_far_max_select];
    __shared__ int32_t s_win_tid;
    __shared__ int32_t s_done;
    if (tid == 0) { s_done = 0; s_win_tid = -1; }
    __syncthreads();

    int32_t found = 0;
    for (int32_t k = 0; k < k_lim; ++k) {
        float   bv = lv;
        int32_t bi = li;
        int32_t bt = tid;
        #pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const int32_t ot = __shfl_xor_sync(0xffffffffu, bt, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov; bi = oi; bt = ot;
            }
        }
        if (lane == 0) { s_wv[warp] = bv; s_wi[warp] = bi; s_wt[warp] = bt; }
        __syncthreads();
        if (warp == 0) {
            float   gv = lane < 8 ? s_wv[lane] : -FLT_MAX;
            int32_t gi = lane < 8 ? s_wi[lane] : -1;
            int32_t gt = lane < 8 ? s_wt[lane] : -1;
            #pragma unroll
            for (int32_t off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, gv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);
                const int32_t ot = __shfl_xor_sync(0xffffffffu, gt, off);
                if (ov > gv || (ov == gv && oi >= 0 && (gi < 0 || oi < gi))) {
                    gv = ov; gi = oi; gt = ot;
                }
            }
            if (lane == 0) {
                if (gi < 0 || gv <= -1e37f) {
                    s_done = 1;
                    s_win_tid = -1;
                } else {
                    s_sel[k] = gi;
                    s_pos[k] = far_cpos[gi];
                    s_win_tid = gt;
                }
            }
        }
        __syncthreads();
        if (s_done) break;
        ++found;
        if (tid == s_win_tid) {
            if (lslot >= 0) rv[lslot] = -FLT_MAX;
            lv = -FLT_MAX; li = -1; lslot = -1;
            #pragma unroll
            for (int32_t u = 0; u < kPerThr; ++u) {
                if (rv[u] > lv) { lv = rv[u]; li = ri[u]; lslot = u; }
            }
        }
    }
    if (tid == 0) {
        for (int32_t i = 1; i < found; ++i) {
            const int32_t key_c = s_sel[i];
            const int64_t key_p = s_pos[i];
            int32_t j = i - 1;
            while (j >= 0 && s_pos[j] > key_p) {
                s_sel[j + 1] = s_sel[j];
                s_pos[j + 1] = s_pos[j];
                --j;
            }
            s_sel[j + 1] = key_c;
            s_pos[j + 1] = key_p;
        }
        for (int32_t i = 0; i < found; ++i) {
            out_sel[kvh * k_far_max_select + i] = s_sel[i];
        }
        out_nsel[kvh] = found;
    }
}

// Gather + dequantize + in-window delta-RoPE the <=32 retrieved far chunks ONCE into [n_kv][K*16][128] FP16 scratch
// so k_block_gqa_attn_split does pure vectorized FP16 loads across all B=8 query rows with zero redundant sincosf.
__global__ void k_far_gather_rerope(const int8_t * __restrict__ far_k_q, const __half * __restrict__ far_k_s,
                                    const int8_t * __restrict__ far_v_q, const __half * __restrict__ far_v_s,
                                    const int64_t * __restrict__ far_pos,
                                    const int32_t * __restrict__ far_sel, const int32_t * __restrict__ far_nsel,
                                    const float * __restrict__ inv_freq,
                                    __half * __restrict__ dst_k16, __half * __restrict__ dst_v16,
                                    int8_t * __restrict__ dst_valid,
                                    int32_t n_kv, int32_t win, int64_t pos0, const int64_t * pos0_dev) {
    const int32_t kvh = blockIdx.x;
    const int32_t fi  = blockIdx.y;
    const int32_t tid = threadIdx.x; // 256 threads: lt = 0..15, d0 = (tid & 15) * 4
    const int32_t n_far = far_nsel[kvh];
    if (fi >= n_far) return;

    const int64_t p0_eff = pos0_dev ? *pos0_dev : pos0;
    const int64_t local_min_pos = p0_eff - (win - n_far * k_far_chunk);
    const int64_t far_base_pos  = p0_eff - win;
    const int32_t ci = far_sel[kvh * k_far_max_select + fi];
    const int32_t base_row = ci * k_far_chunk;

    __shared__ float  sInvF[64];
    __shared__ float  sDelta[k_far_chunk];
    __shared__ int8_t sVal[k_far_chunk];
    if (tid < 64) sInvF[tid] = inv_freq[tid];
    if (tid < k_far_chunk) {
        const int64_t kpos = far_pos[base_row + tid];
        const bool ok = (kpos >= 0 && kpos < local_min_pos);
        sVal[tid] = ok ? 1 : 0;
        sDelta[tid] = ok ? static_cast<float>((far_base_pos + static_cast<int64_t>(fi) * k_far_chunk + tid) - kpos) : 0.0f;
        dst_valid[(static_cast<size_t>(kvh) * k_far_max_select + fi) * k_far_chunk + tid] = ok ? 1 : 0;
    }
    __syncthreads();

    const int32_t lt = tid >> 4;
    const int32_t d0 = (tid & 15) << 2;
    if (!sVal[lt]) return;

    const size_t row_idx = static_cast<size_t>(base_row + lt);
    const size_t kv_stride = static_cast<size_t>(n_kv) * 128;
    const float ks = __half2float(far_k_s[row_idx * n_kv + kvh]);
    const float vs = __half2float(far_v_s[row_idx * n_kv + kvh]);
    const float dp = sDelta[lt];
    const size_t src_off = row_idx * kv_stride + static_cast<size_t>(kvh) * 128 + d0;
    const uint32_t k0_p = *reinterpret_cast<const uint32_t *>(far_k_q + src_off);
    const uint32_t k1_p = *reinterpret_cast<const uint32_t *>(far_k_q + src_off + 64);
    const uint32_t v0_p = *reinterpret_cast<const uint32_t *>(far_v_q + src_off);
    const uint32_t v1_p = *reinterpret_cast<const uint32_t *>(far_v_q + src_off + 64);
    const int8_t * klo = reinterpret_cast<const int8_t *>(&k0_p);
    const int8_t * khi = reinterpret_cast<const int8_t *>(&k1_p);
    const int8_t * vlo = reinterpret_cast<const int8_t *>(&v0_p);
    const int8_t * vhi = reinterpret_cast<const int8_t *>(&v1_p);

    const size_t dst_row = (static_cast<size_t>(kvh) * k_far_max_select + fi) * k_far_chunk + lt;
    __half * dk = dst_k16 + dst_row * 128;
    __half * dv = dst_v16 + dst_row * 128;
    __half2 hk0[2], hk1[2], hv0[2], hv1[2];
#pragma unroll
    for (int32_t u = 0; u < 4; ++u) {
        const float ang = dp * sInvF[d0 + u];
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float a = static_cast<float>(klo[u]) * ks;
        const float b = static_cast<float>(khi[u]) * ks;
        const __half rk0 = __float2half(a * cs - b * sn);
        const __half rk1 = __float2half(b * cs + a * sn);
        const __half rv0 = __float2half(static_cast<float>(vlo[u]) * vs);
        const __half rv1 = __float2half(static_cast<float>(vhi[u]) * vs);
        if ((u & 1) == 0) {
            hk0[u >> 1].x = rk0; hk1[u >> 1].x = rk1;
            hv0[u >> 1].x = rv0; hv1[u >> 1].x = rv1;
        } else {
            hk0[u >> 1].y = rk0; hk1[u >> 1].y = rk1;
            hv0[u >> 1].y = rv0; hv1[u >> 1].y = rv1;
        }
    }
    *reinterpret_cast<uint2 *>(dk + d0)      = *reinterpret_cast<const uint2 *>(hk0);
    *reinterpret_cast<uint2 *>(dk + d0 + 64) = *reinterpret_cast<const uint2 *>(hk1);
    *reinterpret_cast<uint2 *>(dv + d0)      = *reinterpret_cast<const uint2 *>(hv0);
    *reinterpret_cast<uint2 *>(dv + d0 + 64) = *reinterpret_cast<const uint2 *>(hv1);
}

__global__ void k_block_gqa_attn_split(const float * __restrict__ Q,
                                       const __half * __restrict__ K_ring, const __half * __restrict__ V_ring,
                                       const int64_t * __restrict__ pos_ring,
                                       const float * __restrict__ K_blk, const float * __restrict__ V_blk,
                                       float * __restrict__ part_o,  // [B, n_q, S, 128]
                                       float * __restrict__ part_ml, // [B, n_q, S, 2] (m, l)
                                       int32_t B, int32_t n_q, int32_t n_kv, int32_t win, int64_t pos0,
                                       const int64_t * pos0_dev = nullptr,
                                       const __half * __restrict__ far_k16 = nullptr,
                                       const __half * __restrict__ far_v16 = nullptr,
                                       const int8_t * __restrict__ far_valid = nullptr,
                                       const int32_t * __restrict__ far_nsel = nullptr) {
    const int32_t kvh = blockIdx.x;
    const int32_t bi  = blockIdx.y;
    const int32_t sp  = blockIdx.z;
    const int32_t tid = threadIdx.x;
    const int32_t warp = tid >> 5; // 0..7 -> local Q head in GQA group
    const int32_t lane = tid & 31; // 0..31 -> 4 head dims
    const int32_t gqa = n_q / n_kv;
    const int32_t qh  = kvh * gqa + warp;
    const int64_t p0_eff = pos0_dev ? *pos0_dev : pos0;
    const int64_t qpos = p0_eff + bi;
    constexpr float scale = 0.08838834764831845f; // 1 / sqrt(128)

    const float4 qv = (warp < gqa)
        ? *reinterpret_cast<const float4 *>(Q + (static_cast<size_t>(bi) * n_q + qh) * 128 + lane * 4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    __shared__ __half sK[kAttnTile][128];
    __shared__ __half sV[kAttnTile][128];
    __shared__ int8_t sValid[kAttnTile];

    const int32_t chunk = (win + kAttnSplits - 1) / kAttnSplits;
    const int32_t j_beg = sp * chunk;
    const int32_t j_end = min(win, j_beg + chunk);
    const int32_t kv_stride = n_kv * 128;

    auto warp_step = [&](const float4 & kv_k, const float4 & kv_v) {
        float dot = qv.x * kv_k.x + qv.y * kv_k.y + qv.z * kv_k.z + qv.w * kv_k.w;
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        const float sc = dot * scale;
        const float m_new = fmaxf(m_max, sc);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
        const float p = expf(sc - m_new);
        l_sum = l_sum * alpha + p;
        a0 = a0 * alpha + p * kv_v.x;
        a1 = a1 * alpha + p * kv_v.y;
        a2 = a2 * alpha + p * kv_v.z;
        a3 = a3 * alpha + p * kv_v.w;
        m_max = m_new;
    };

    const int32_t n_far_active = (far_nsel != nullptr) ? far_nsel[kvh] : 0;
    const int64_t local_min_pos = (n_far_active > 0) ? (p0_eff - (win - n_far_active * k_far_chunk)) : (qpos - win + 1);

    // 1. Sliding-window context ring in tiles of 16
    for (int32_t j0 = j_beg; j0 < j_end; j0 += kAttnTile) {
        const int32_t nt = min(kAttnTile, j_end - j0);
        if (tid < nt) {
            const int64_t kpos = pos_ring[j0 + tid];
            sValid[tid] = (kpos >= 0 && kpos < p0_eff && kpos >= local_min_pos) ? 1 : 0;
        }
        __syncthreads();

        // Check if any slot in this tile is valid before loading KV
        // Cooperatively load valid rows: 256 threads load 16*128 halfs = 8 halfs/thread (or 4 half2s/thread)
        // Map tid -> (row t = tid >> 4, col8 = (tid & 15) * 8) -> 16 rows x 16 groups of 8 = 256 threads!
        const int32_t lt = tid >> 4;
        const int32_t lc = (tid & 15) << 3;
        if (lt < nt && sValid[lt]) {
            const size_t off = static_cast<size_t>(j0 + lt) * kv_stride + kvh * 128 + lc;
            *reinterpret_cast<uint4 *>(&sK[lt][lc]) = *reinterpret_cast<const uint4 *>(K_ring + off);
            *reinterpret_cast<uint4 *>(&sV[lt][lc]) = *reinterpret_cast<const uint4 *>(V_ring + off);
        }
        __syncthreads();

        if (warp < gqa) {
            for (int32_t t = 0; t < nt; ++t) {
                if (!sValid[t]) continue;
                const uint2 kh = *reinterpret_cast<const uint2 *>(&sK[t][lane * 4]);
                const uint2 vh = *reinterpret_cast<const uint2 *>(&sV[t][lane * 4]);
                const __half2 * kh2 = reinterpret_cast<const __half2 *>(&kh);
                const __half2 * vh2 = reinterpret_cast<const __half2 *>(&vh);
                const float2 k0 = __half22float2(kh2[0]);
                const float2 k1 = __half22float2(kh2[1]);
                const float2 v0 = __half22float2(vh2[0]);
                const float2 v1 = __half22float2(vh2[1]);
                warp_step(make_float4(k0.x, k0.y, k1.x, k1.y), make_float4(v0.x, v0.y, v1.x, v1.y));
            }
        }
        __syncthreads();
    }

    // 1b. Pre-gathered, delta-RoPE'd far chunks in [n_kv][K*16][128] FP16 (pure uint4 loads!)
    if (n_far_active > 0) {
        const size_t kvh_base = static_cast<size_t>(kvh) * k_far_max_select * k_far_chunk;
        for (int32_t fi = sp; fi < n_far_active; fi += kAttnSplits) {
            const size_t frow0 = kvh_base + static_cast<size_t>(fi) * k_far_chunk;
            if (tid < k_far_chunk) {
                sValid[tid] = far_valid[frow0 + tid];
            }
            __syncthreads();
            const int32_t lt = tid >> 4;
            const int32_t lc = (tid & 15) << 3;
            if (sValid[lt]) {
                const size_t off = (frow0 + lt) * 128 + lc;
                *reinterpret_cast<uint4 *>(&sK[lt][lc]) = *reinterpret_cast<const uint4 *>(far_k16 + off);
                *reinterpret_cast<uint4 *>(&sV[lt][lc]) = *reinterpret_cast<const uint4 *>(far_v16 + off);
            }
            __syncthreads();
            if (warp < gqa) {
                for (int32_t t = 0; t < k_far_chunk; ++t) {
                    if (!sValid[t]) continue;
                    const uint2 kh = *reinterpret_cast<const uint2 *>(&sK[t][lane * 4]);
                    const uint2 vh = *reinterpret_cast<const uint2 *>(&sV[t][lane * 4]);
                    const __half2 * kh2 = reinterpret_cast<const __half2 *>(&kh);
                    const __half2 * vh2 = reinterpret_cast<const __half2 *>(&vh);
                    const float2 k0 = __half22float2(kh2[0]);
                    const float2 k1 = __half22float2(kh2[1]);
                    const float2 v0 = __half22float2(vh2[0]);
                    const float2 v1 = __half22float2(vh2[1]);
                    warp_step(make_float4(k0.x, k0.y, k1.x, k1.y), make_float4(v0.x, v0.y, v1.x, v1.y));
                }
            }
            __syncthreads();
        }
    }

    // 2. Last split also attends to the B non-causal block tokens (F32 K_blk, V_blk)
    if (sp == kAttnSplits - 1 && warp < gqa) {
        for (int32_t j = 0; j < B; ++j) {
            const size_t off = static_cast<size_t>(j) * kv_stride + kvh * 128 + lane * 4;
            const float4 kv_k = *reinterpret_cast<const float4 *>(K_blk + off);
            const float4 kv_v = *reinterpret_cast<const float4 *>(V_blk + off);
            warp_step(kv_k, kv_v);
        }
    }

    if (warp < gqa) {
        const size_t base = (static_cast<size_t>(bi) * n_q + qh) * kAttnSplits + sp;
        *reinterpret_cast<float4 *>(part_o + base * 128 + lane * 4) = make_float4(a0, a1, a2, a3);
        if (lane == 0) {
            part_ml[base * 2 + 0] = m_max;
            part_ml[base * 2 + 1] = l_sum;
        }
    }
}

__global__ void k_block_gqa_attn_merge(const float * __restrict__ part_o,
                                       const float * __restrict__ part_ml,
                                       float * __restrict__ out,
                                       int32_t B, int32_t n_q) {
    const int32_t qh = blockIdx.x;
    const int32_t bi = blockIdx.y;
    const int32_t d  = threadIdx.x; // 0..127
    if (qh >= n_q || bi >= B || d >= 128) return;
    const size_t base0 = (static_cast<size_t>(bi) * n_q + qh) * kAttnSplits;

    float m_all = -FLT_MAX;
    for (int32_t sp = 0; sp < kAttnSplits; ++sp) {
        const float l = part_ml[(base0 + sp) * 2 + 1];
        if (l > 0.0f) {
            m_all = fmaxf(m_all, part_ml[(base0 + sp) * 2 + 0]);
        }
    }
    float l_all = 0.0f;
    float acc = 0.0f;
    for (int32_t sp = 0; sp < kAttnSplits; ++sp) {
        const float m = part_ml[(base0 + sp) * 2 + 0];
        const float l = part_ml[(base0 + sp) * 2 + 1];
        if (l > 0.0f) {
            const float w = expf(m - m_all);
            l_all += l * w;
            acc   += part_o[(base0 + sp) * 128 + d] * w;
        }
    }
    out[(static_cast<size_t>(bi) * n_q + qh) * 128 + d] = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
}

__global__ void k_silu_mul_to_f16(const float * __restrict__ gate, const float * __restrict__ up,
                                  __half * __restrict__ out_f16, int32_t n) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float s = g / (1.0f + expf(-g));
        out_f16[i] = __float2half(s * up[i]);
    }
}

__global__ void k_f32_to_f16(const float * __restrict__ in, __half * __restrict__ out, int32_t n) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = __float2half(in[i]);
    }
}

[[maybe_unused]] __global__ void k_add_inplace(float * __restrict__ dst, const float * __restrict__ src, int32_t n) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += src[i];
    }
}

__global__ void k_fill_block_embd(const float * __restrict__ anchor, const float * __restrict__ mask,
                                  float * __restrict__ dst, int32_t B, int32_t D) {
    const int32_t r = blockIdx.y;
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= B || c >= D) {
        return;
    }
    dst[static_cast<size_t>(r) * D + c] = (r == 0) ? anchor[c] : mask[c];
}

// Decode 1 token's Q8_0 half-embedding (n_own = 1024, 32 blocks of 34 bytes: fp16 d + 32 int8 q)
__global__ void k_embed_gather_q8(const uint8_t * __restrict__ table, int32_t tok, int32_t n_own,
                                  float * __restrict__ dst) {
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_own) {
        return;
    }
    const int32_t n_blk = n_own / 32;
    const int32_t b = c / 32;
    const int32_t j = c & 31;
    const uint8_t * blk = table + (static_cast<size_t>(tok) * n_blk + b) * 34;
    uint16_t dh = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half *>(&dh));
    const int8_t q = static_cast<int8_t>(blk[2 + j]);
    dst[c] = d * static_cast<float>(q);
}

// Exact 2-stage GPU Top-16 reduction over [rows][n_cols] F32 logits
constexpr int32_t kTop16Parts = 64;

__device__ __forceinline__ bool better_cand(float va, int32_t ia, float vb, int32_t ib) {
    if (isnan(vb)) return !isnan(va);
    if (isnan(va)) return false;
    return (va > vb) || (va == vb && ia < ib);
}

// Reference kernels (CHINOOK_DFLASH2_TOP16_REF=1): the original 16-pass block-tree selection.
// Stage 1: 64 blocks per row, each finds top-16 over its stripe of n_cols (using 256 threads + iterative block argmax 16 times)
__global__ void k_top16_stage1_ref(const float * __restrict__ logits, int32_t rows, int32_t n_cols, int32_t id_offset,
                               float * __restrict__ part_v, int32_t * __restrict__ part_id) {
    const int32_t p = blockIdx.x; // 0..63
    const int32_t r = blockIdx.y; // 0..rows-1
    if (r >= rows) return;
    const int32_t chunk = (n_cols + kTop16Parts - 1) / kTop16Parts;
    const int32_t c0 = p * chunk;
    const int32_t c1 = min(n_cols, c0 + chunk);
    const float * row_ptr = logits + static_cast<size_t>(r) * n_cols;

    __shared__ float   sv[256];
    __shared__ int32_t si[256];
    __shared__ float   picked_v[16];
    __shared__ int32_t picked_i[16];

    const int tid = threadIdx.x;
    for (int k = 0; k < 16; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        for (int32_t c = c0 + tid; c < c1; c += 256) {
            const int32_t gid = id_offset + c;
            bool skip = false;
            for (int prev = 0; prev < k; ++prev) {
                if (picked_i[prev] == gid) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;
            const float v = row_ptr[c];
            if (better_cand(v, gid, bv, bi)) {
                bv = v;
                bi = gid;
            }
        }
        sv[tid] = bv;
        si[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && better_cand(sv[tid + s], si[tid + s], sv[tid], si[tid])) {
                sv[tid] = sv[tid + s];
                si[tid] = si[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            picked_v[k] = sv[0];
            picked_i[k] = si[0];
        }
        __syncthreads();
    }
    if (tid < 16) {
        const size_t dst = (static_cast<size_t>(r) * kTop16Parts + p) * 16 + tid;
        part_v[dst]  = picked_v[tid];
        part_id[dst] = picked_i[tid];
    }
}

// Stage 2: 1 block per row reduces 64 * 16 = 1024 candidates -> exact top-16
__global__ void k_top16_stage2_ref(const float * __restrict__ part_v, const int32_t * __restrict__ part_id,
                               int32_t rows, float * __restrict__ out_v, int32_t * __restrict__ out_id) {
    const int32_t r = blockIdx.x;
    if (r >= rows) return;
    const int32_t N = kTop16Parts * 16; // 1024
    const float * pv = part_v + static_cast<size_t>(r) * N;
    const int32_t * pi = part_id + static_cast<size_t>(r) * N;

    __shared__ float   sv[256];
    __shared__ int32_t si[256];
    __shared__ int32_t picked_pos[16];

    const int tid = threadIdx.x;
    for (int k = 0; k < 16; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        int32_t bpos = -1;
        for (int32_t i = tid; i < N; i += 256) {
            bool skip = false;
            for (int prev = 0; prev < k; ++prev) {
                if (picked_pos[prev] == i) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;
            if (better_cand(pv[i], pi[i], bv, bi)) {
                bv = pv[i];
                bi = pi[i];
                bpos = i;
            }
        }
        sv[tid] = bv;
        si[tid] = bpos; // store index in [0..1023]
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const int32_t idx_a = si[tid];
                const int32_t idx_b = si[tid + s];
                if (idx_b >= 0) {
                    const int32_t id_a = idx_a >= 0 ? pi[idx_a] : 0x7fffffff;
                    const int32_t id_b = pi[idx_b];
                    if (idx_a < 0 || better_cand(sv[tid + s], id_b, sv[tid], id_a)) {
                        sv[tid] = sv[tid + s];
                        si[tid] = idx_b;
                    }
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int32_t best = si[0];
            picked_pos[k] = best;
            out_v[static_cast<size_t>(r) * 16 + k]  = best >= 0 ? pv[best] : -FLT_MAX;
            out_id[static_cast<size_t>(r) * 16 + k] = best >= 0 ? pi[best] : 0;
        }
        __syncthreads();
    }
}


// Fast exact top-16 (default). Same output as the _ref kernels bit for bit: better_cand is a strict total order on the
// non-NaN (value, id) pairs (ids unique within a row), so pass k's pick under the _ref rule - the best candidate not
// picked yet, never below the sentinel (-FLT_MAX, INT_MAX) - is the best candidate strictly below pass k-1's pick.
// That threshold replaces the O(k) picked-list scan, a wave32 shuffle butterfly + one 8-entry LDS step replaces the
// 8-barrier tree (1 barrier a pass, double-buffered), and each thread keeps its stripe in registers (<= 16 values per
// thread when n_cols <= 64 * 4096, every row of a 248K vocab; wider rows re-read through the cache).
constexpr int32_t kTop16Threads = 256;
constexpr int32_t kTop16Warps   = kTop16Threads / 32;
constexpr int32_t kTop16Cache   = 16;

__device__ __forceinline__ void warp_best_cand(float & v, int32_t & id) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);
        if (better_cand(ov, oi, v, id)) {
            v  = ov;
            id = oi;
        }
    }
}

// Block-wide best of each thread's (v, id): every thread returns it. wv / wi: [2][kTop16Warps] LDS, buf = pass & 1.
__device__ __forceinline__ void block_best_cand(float & v, int32_t & id, float (*wv)[kTop16Warps],
                                                int32_t (*wi)[kTop16Warps], int32_t buf) {
    warp_best_cand(v, id);
    const int32_t warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        wv[buf][warp] = v;
        wi[buf][warp] = id;
    }
    __syncthreads();
    v  = wv[buf][0];
    id = wi[buf][0];
#pragma unroll
    for (int32_t w = 1; w < kTop16Warps; ++w) {
        if (better_cand(wv[buf][w], wi[buf][w], v, id)) {
            v  = wv[buf][w];
            id = wi[buf][w];
        }
    }
}

template <bool CACHED>
__global__ void __launch_bounds__(kTop16Threads)
k_top16_stage1(const float * __restrict__ logits, int32_t rows, int32_t n_cols, int32_t id_offset,
               float * __restrict__ part_v, int32_t * __restrict__ part_id) {
    const int32_t p = blockIdx.x;
    const int32_t r = blockIdx.y;
    if (r >= rows) return; // whole block
    const int32_t chunk = (n_cols + kTop16Parts - 1) / kTop16Parts;
    const int32_t c0 = p * chunk;
    const int32_t c1 = min(n_cols, c0 + chunk);
    const float * row_ptr = logits + static_cast<size_t>(r) * n_cols;
    const int32_t tid = threadIdx.x;

    __shared__ float   wv[2][kTop16Warps];
    __shared__ int32_t wi[2][kTop16Warps];

    float cache[CACHED ? kTop16Cache : 1];
    if constexpr (CACHED) {
#pragma unroll
        for (int32_t u = 0; u < kTop16Cache; ++u) {
            const int32_t c = c0 + tid + u * kTop16Threads;
            cache[u] = c < c1 ? row_ptr[c] : __int_as_float(0x7fc00000); // NaN pad: never a candidate
        }
    }

    float   last_v = 0.0f, my_v = -FLT_MAX;
    int32_t last_i = 0,    my_i = 0x7fffffff;
    for (int32_t k = 0; k < 16; ++k) {
        float   bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
        if constexpr (CACHED) {
#pragma unroll
            for (int32_t u = 0; u < kTop16Cache; ++u) {
                const int32_t gid = id_offset + c0 + tid + u * kTop16Threads;
                const float   v   = cache[u];
                if (k > 0 && !better_cand(last_v, last_i, v, gid)) continue;
                if (better_cand(v, gid, bv, bi)) {
                    bv = v;
                    bi = gid;
                }
            }
        } else {
            for (int32_t c = c0 + tid; c < c1; c += kTop16Threads) {
                const int32_t gid = id_offset + c;
                const float   v   = row_ptr[c];
                if (k > 0 && !better_cand(last_v, last_i, v, gid)) continue;
                if (better_cand(v, gid, bv, bi)) {
                    bv = v;
                    bi = gid;
                }
            }
        }
        block_best_cand(bv, bi, wv, wi, k & 1);
        last_v = bv;
        last_i = bi;
        if (tid == k) {
            my_v = bv;
            my_i = bi;
        }
    }
    if (tid < 16) {
        const size_t dst = (static_cast<size_t>(r) * kTop16Parts + p) * 16 + tid;
        part_v[dst]  = my_v;
        part_id[dst] = my_i;
    }
}

// Stage 2: 1 block per row, the 64 * 16 = 1024 stage-1 candidates (4 a thread, in registers) -> exact top-16.
// A stage-1 sentinel never beats the start value, so a row with fewer than 16 real candidates pads (-FLT_MAX, 0)
// exactly as the _ref kernel does.
__global__ void __launch_bounds__(kTop16Threads)
k_top16_stage2(const float * __restrict__ part_v, const int32_t * __restrict__ part_id,
               int32_t rows, float * __restrict__ out_v, int32_t * __restrict__ out_id) {
    constexpr int32_t kPer = kTop16Parts * 16 / kTop16Threads; // 4
    const int32_t r = blockIdx.x;
    if (r >= rows) return;
    const float *   pv  = part_v + static_cast<size_t>(r) * kTop16Parts * 16;
    const int32_t * pi  = part_id + static_cast<size_t>(r) * kTop16Parts * 16;
    const int32_t   tid = threadIdx.x;

    __shared__ float   wv[2][kTop16Warps];
    __shared__ int32_t wi[2][kTop16Warps];

    float   cv[kPer];
    int32_t ci[kPer];
#pragma unroll
    for (int32_t u = 0; u < kPer; ++u) {
        cv[u] = pv[tid + u * kTop16Threads];
        ci[u] = pi[tid + u * kTop16Threads];
    }
    float   last_v = 0.0f, my_v = -FLT_MAX;
    int32_t last_i = 0,    my_i = 0x7fffffff;
    for (int32_t k = 0; k < 16; ++k) {
        float   bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
#pragma unroll
        for (int32_t u = 0; u < kPer; ++u) {
            if (k > 0 && !better_cand(last_v, last_i, cv[u], ci[u])) continue;
            if (better_cand(cv[u], ci[u], bv, bi)) {
                bv = cv[u];
                bi = ci[u];
            }
        }
        block_best_cand(bv, bi, wv, wi, k & 1);
        last_v = bv;
        last_i = bi;
        if (tid == k) {
            my_v = bv;
            my_i = bi;
        }
    }
    if (tid < 16) {
        const bool none = my_i == 0x7fffffff; // no candidate beat the sentinel
        out_v[static_cast<size_t>(r) * 16 + tid]  = none ? -FLT_MAX : my_v;
        out_id[static_cast<size_t>(r) * 16 + tid] = none ? 0 : my_i;
    }
}

} // namespace

// ---- engine::impl ----
struct engine::impl {
    config cfg;
    int32_t dev = 0;
    int32_t dev1 = 0;
    int32_t n_slots = 0;
    bool ok = false;
    cublasHandle_t cublas = nullptr;
    int32_t prompt_lanes = 2;

    // One linear weight [M][K]: FP16 rows, or Q8 (int8 rows + per-32 FP16 scales) when cfg.q8_weights
    struct wmat {
        __half * f16 = nullptr; // [M][K] FP16
        int8_t * q   = nullptr; // [M][K] int8
        __half * s   = nullptr; // [M][K/32] FP16 scales
        int32_t  M   = 0;
        int32_t  K   = 0;
    };

    struct layer_w {
        float  * in_norm = nullptr;
        float  * post_norm = nullptr;
        wmat     q_proj;    // [NQ*128, D]
        wmat     k_proj;    // [NKV*128, D]
        wmat     v_proj;    // [NKV*128, D]
        wmat     o_proj;    // [D, NQ*128]
        float  * q_norm = nullptr;
        float  * k_norm = nullptr;
        wmat     gate_proj; // [FFN, D]
        wmat     up_proj;   // [FFN, D]
        wmat     down_proj; // [D, FFN]
        float  * attn_conv_base = nullptr; // [2, 2, D] F32
        __half * attn_conv_proj = nullptr; // [4 * D / conv_group, D] FP16 (512 rows on Qwen4, 1280 on Qwen3.8-27B)
        float  * mlp_conv_base  = nullptr; // [2, 2, D] F32
        __half * mlp_conv_proj  = nullptr; // [4 * D / conv_group, D] FP16
    };

    wmat     fc_w;                   // [D, n_taps * D]
    float  * hidden_norm = nullptr;  // [D] F32
    float  * final_norm = nullptr;   // [D] F32
    __half * sel_hidden_w = nullptr; // [rank, D] FP16
    float  * inv_freq = nullptr;     // [64] F32
    std::vector<layer_w> layers;

    // Host-resident BF16 candidate selector codebooks (254 MiB host RAM, 0 VRAM)
    std::vector<uint16_t> pred_cb; // [V, rank]
    std::vector<uint16_t> succ_cb; // [V, rank]

    // Per-slot W=2048 sliding-window KV rings on Card 0
    struct slot_kv {
        __half  * k_ring = nullptr;   // [n_layers][win][n_kv][128] FP16
        __half  * v_ring = nullptr;   // [n_layers][win][n_kv][128] FP16
        int64_t * pos_ring = nullptr; // [win] int64
        // Optional int8 far archive for long-context retrieval (allocated only when cfg.retrieve_chunks > 0)
        int8_t  * far_k_q  = nullptr; // [n_layers][far_cap][n_kv][128] I8
        int8_t  * far_v_q  = nullptr; // [n_layers][far_cap][n_kv][128] I8
        __half  * far_k_s  = nullptr; // [n_layers][far_cap][n_kv] FP16
        __half  * far_v_s  = nullptr; // [n_layers][far_cap][n_kv] FP16
        int64_t * far_pos  = nullptr; // [far_cap] int64
        __half  * far_ksum = nullptr; // [n_layers][n_far_chunks][n_kv][128] FP16
        int64_t * far_cpos = nullptr; // [n_far_chunks] int64
        float   * rec_x[2][max_taps]   = {}; // [max_rec_rows][4][F] F32 on card c
        float   * rec_inj[2][max_taps] = {}; // [max_rec_rows][4] F32 on card c
        float   * rec_out[2][max_taps] = {}; // [max_rec_rows][F] F32 on card c
        float   * mixed_buf[max_taps]  = {}; // [max_rec_rows][D] F32 on dev0 (block-input)
        cudaGraphExec_t block_exec[max_draft_out + 1] = {};
        cudaGraphExec_t block_exec_rows[max_draft_out + 1] = {};
    };
    std::vector<slot_kv> slots;

    // Prompt prefill tap staging buffers on Card 0: [win][D] FP16 each
    uint16_t * prompt_taps[2][max_taps] = {};

    // Reusable workspace on Card 0
    __half * ws_feats_f16 = nullptr; // [win][n_taps * D] FP16 (max inject chunk)
    float  * ws_inj_h     = nullptr; // [win][D] F32
    __half * ws_inj_h16   = nullptr; // [win][D] FP16
    float  * ws_inj_kv    = nullptr; // [win][n_kv * 128] F32 (K or V)
    __half * ws_inj_k16   = nullptr; // [win][n_kv * 128] FP16

    // Block forward workspace (B = block_size = 8)
    float  * ws_h       = nullptr; // [B][D] F32
    float  * ws_x       = nullptr; // [B][D] F32
    __half * ws_x16     = nullptr; // [B][D] FP16
    float  * ws_dyn     = nullptr; // [B][512] F32
    float  * ws_q       = nullptr; // [B][n_q * 128] F32
    float  * ws_k       = nullptr; // [B][n_kv * 128] F32
    float  * ws_v       = nullptr; // [B][n_kv * 128] F32
    float  * ws_q_r     = nullptr; // [B][n_q * 128] F32 (normed + roped)
    float  * ws_k_r     = nullptr; // [B][n_kv * 128] F32 (normed + roped)
    float  * ws_attn    = nullptr; // [B][max(D, NQ*128)] F32 (attention output is NQ*128 wide)
    float  * ws_attn_po = nullptr; // [B][n_q][kAttnSplits][128] F32
    float  * ws_attn_ml = nullptr; // [B][n_q][kAttnSplits][2] F32
    __half * ws_attn16  = nullptr; // [B][max(D, NQ*128)] FP16
    float  * ws_o       = nullptr; // [B][D] F32
    float  * ws_gate    = nullptr; // [B][FFN] F32
    float  * ws_up      = nullptr; // [B][FFN] F32
    __half * ws_act16   = nullptr; // [B][FFN] FP16
    float  * ws_hp      = nullptr; // [B][rank] F32
    float  * d_mask_embd    = nullptr; // [D] F32 on dev0
    float  * d_anchor_embd  = nullptr; // [D] F32 on dev0
    float  * d_draft_hidden = nullptr; // [max_draft_out][D] F32 on dev0
    float  * d_block_in     = nullptr; // [B][D] F32 on dev0 (run_block_rows graph-stable input)
    // Q8 weight path scratch (allocated only when cfg.q8_weights)
    int8_t * ws_xq  = nullptr;         // [max_block][k_max] int8 activations
    float  * ws_xs  = nullptr;         // [max_block][k_max / 32] F32 scales
    __half * ws_deq = nullptr;         // [k_deq_elems] FP16 dequant chunk for N > 8 GEMMs
    int32_t  k_max  = 0;
    const __half * xq_src = nullptr;   // X last quantized into ws_xq (reuse_xq bookkeeping)
    int32_t  xq_n   = 0;
    int32_t  xq_k   = 0;
    static constexpr size_t k_deq_elems = size_t(16) << 20; // 32 MiB
    // Block graphs: one eager block runs before the first capture (any lazy library / code-object setup happens
    // outside a capture); a failed capture or instantiate turns graphs off for this engine and the block runs eager.
    bool     graph_warm = false;
    bool     graph_off  = false;
    size_t   bytes_dev0 = 0;           // all device bytes on dev0
    size_t   bytes_w    = 0;           // weight bytes on dev0
    float  * d_embd_half1   = nullptr; // [F] F32 on dev1
    float  * d_tap_h0       = nullptr; // [max_taps][max_rec_rows][F] F32 on dev0
    float  * d_tap_h1_c1    = nullptr; // [max_taps][max_rec_rows][F] F32 on dev1
    float  * d_tap_h1_c0    = nullptr; // [max_taps][max_rec_rows][F] F32 on dev0 (P2P recv)
    int8_t  * d_lm_codes[2]  = {nullptr, nullptr}; // [max_draft_out][D] I8
    float   * d_lm_scales[2] = {nullptr, nullptr}; // [max_draft_out][D/32][2] F32
    float   * d_lm_t16_v[2]  = {nullptr, nullptr}; // [max_draft_out][16] F32
    int32_t * d_lm_t16_i[2]  = {nullptr, nullptr}; // [max_draft_out][16] I32
    cudaEvent_t ev_c0 = nullptr;
    cudaEvent_t ev_c1 = nullptr;
    int64_t * d_pos = nullptr;
    float   * ws_far_scores = nullptr; // [n_kv][k_far_max_chunks]
    int32_t * ws_far_sel    = nullptr; // [n_kv][k_far_max_select]
    int32_t * ws_far_nsel   = nullptr; // [n_kv]
    __half  * ws_far_k16   = nullptr; // [n_kv][k_far_max_select * k_far_chunk][128] FP16 (256 KiB)
    __half  * ws_far_v16   = nullptr; // [n_kv][k_far_max_select * k_far_chunk][128] FP16 (256 KiB)
    int8_t  * ws_far_valid = nullptr; // [n_kv][k_far_max_select * k_far_chunk]
    uint16_t * host_prompt_taps[2][max_taps] = {}; // pinned [k_prompt_tap_rows][D] FP16 when retrieval enabled
    bool       lane_use_host[2] = {false, false};
    float   * h_hp_pinned = nullptr;

    std::vector<void *> allocs;
    std::vector<void *> allocs1;

    template <typename T>
    bool dalloc(T ** ptr, size_t count, const char * what, std::string & err) {
        void * p = nullptr;
        if (!cu_ok(cudaMalloc(&p, count * sizeof(T)), what, err)) {
            return false;
        }
        allocs.push_back(p);
        bytes_dev0 += count * sizeof(T);
        *ptr = static_cast<T *>(p);
        return true;
    }

    template <typename T>
    bool dalloc_on(int32_t d, T ** ptr, size_t count, const char * what, std::string & err) {
        if (!cu_ok(cudaSetDevice(d), "setDevice", err)) return false;
        void * p = nullptr;
        if (!cu_ok(cudaMalloc(&p, count * sizeof(T)), what, err)) {
            return false;
        }
        if (d == dev) {
            allocs.push_back(p);
            bytes_dev0 += count * sizeof(T);
        } else {
            allocs1.push_back(p);
        }
        *ptr = static_cast<T *>(p);
        return true;
    }

    bool gemm_f16_f32(const __half * W_mk, const __half * X_nk, float * Y_nm,
                      int32_t M, int32_t N, int32_t K, cudaStream_t s, std::string & err) {
        if (N >= 1 && N <= 8 && (K & 7) == 0 && cfg.hidden_size >= 4096) {
            const int32_t grid = (M + kQ8Warps - 1) / kQ8Warps;
            if (N == 8) {
                k_gemm_f16_smalln_lds<8><<<grid, kQ8Warps * 32, 0, s>>>(W_mk, X_nk, Y_nm, M, 8, K);
            } else {
                k_gemm_f16_smalln_lds<0><<<grid, kQ8Warps * 32, 0, s>>>(W_mk, X_nk, Y_nm, M, N, K);
            }
            return cu_ok(cudaGetLastError(), "k_gemm_f16_smalln_lds", err);
        }
        if (N >= 1 && N <= 8 && (K & 7) == 0) {
            const int32_t grid = (M + 7) / 8;
            if (N == 8) {
                k_gemm_f16_smalln<8><<<grid, 128, 0, s>>>(W_mk, X_nk, Y_nm, M, 8, K);
            } else if (N == 4) {
                k_gemm_f16_smalln<4><<<grid, 128, 0, s>>>(W_mk, X_nk, Y_nm, M, 4, K);
            } else {
                k_gemm_f16_smalln<0><<<grid, 128, 0, s>>>(W_mk, X_nk, Y_nm, M, N, K);
            }
            return cu_ok(cudaGetLastError(), "k_gemm_f16_smalln", err);
        }
        if (!cb_ok(cublasSetStream(cublas, s), "set stream", err)) {
            return false;
        }
        const float alpha = 1.0f, beta = 0.0f;
        return cb_ok(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K,
                                  &alpha,
                                  W_mk, CUDA_R_16F, K,
                                  X_nk, CUDA_R_16F, K,
                                  &beta,
                                  Y_nm, CUDA_R_32F, M,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                     "cublasGemmEx", err);
    }

    // Quantize X [N][K] FP16 into ws_xq / ws_xs for the small-N Q8 GEMM.
    // reuse_xq: the previous Q8 gemm on this stream quantized this same X (same N, K, unchanged): skip re-quantizing.
    void quant_x(const __half * X_nk, int32_t N, int32_t K, cudaStream_t s, bool reuse_xq) {
        if (reuse_xq && xq_src == X_nk && xq_n == N && xq_k == K) {
            return;
        }
        const int32_t nblk = N * (K / kQ8Block);
        k_quant_x_q8<<<(nblk + 127) / 128, 128, 0, s>>>(X_nk, ws_xq, ws_xs, N, K);
        xq_src = X_nk;
        xq_n   = N;
        xq_k   = K;
    }

    // act16[N][M] = FP16(silu(X @ G^T) * (X @ U^T)). Both weights Q8 and N <= 8: one fused launch (bitwise equal to
    // the two Q8 GEMMs + k_silu_mul_to_f16); otherwise the two GEMMs into gate_f32 / up_f32 and the SiLU kernel.
    bool gemm_glu(const wmat & G, const wmat & U, const __half * X_nk, float * gate_f32, float * up_f32,
                  __half * act16, int32_t M, int32_t N, int32_t K, cudaStream_t s, std::string & err) {
        if (G.q != nullptr && U.q != nullptr && G.M == M && G.K == K && U.M == M && U.K == K &&
            N >= 1 && N <= 8 && K <= k_max) {
            quant_x(X_nk, N, K, s, false);
            const int32_t grid = (M + kQ8Warps - 1) / kQ8Warps;
            if (N == 8) {
                k_gemm_q8_smalln<2, 8, true><<<grid, kQ8Warps * 32, 0, s>>>(G.q, G.s, U.q, U.s, ws_xq, ws_xs,
                                                                           nullptr, act16, M, 8, K);
            } else {
                k_gemm_q8_smalln<2, 0, true><<<grid, kQ8Warps * 32, 0, s>>>(G.q, G.s, U.q, U.s, ws_xq, ws_xs,
                                                                           nullptr, act16, M, N, K);
            }
            return cu_ok(cudaGetLastError(), "k_gemm_q8_smalln glu", err);
        }
        if (!gemm_w(G, X_nk, gate_f32, M, N, K, s, err) || !gemm_w(U, X_nk, up_f32, M, N, K, s, err, true)) {
            return false;
        }
        k_silu_mul_to_f16<<<(N * M + 255) / 256, 256, 0, s>>>(gate_f32, up_f32, act16, N * M);
        return cu_ok(cudaGetLastError(), "k_silu_mul_to_f16", err);
    }

    // Y[N][M] = X[N][K] @ W^T for an FP16 or Q8 weight (M, K must match the weight; checked at load).
    // reuse_xq: the previous Q8 gemm_w on this stream quantized this same X (same N, K, unchanged): skip re-quantizing.
    bool gemm_w(const wmat & W, const __half * X_nk, float * Y_nm, int32_t M, int32_t N, int32_t K, cudaStream_t s,
                std::string & err, bool reuse_xq = false) {
        if (W.M != M || W.K != K) {
            return fail(err, "dflash2: gemm shape mismatch (" + std::to_string(M) + "x" + std::to_string(K) +
                             " vs weight " + std::to_string(W.M) + "x" + std::to_string(W.K) + ")");
        }
        if (W.q == nullptr) {
            return gemm_f16_f32(W.f16, X_nk, Y_nm, M, N, K, s, err);
        }
        if (N >= 1 && N <= 8 && K <= k_max) {
            quant_x(X_nk, N, K, s, reuse_xq);
            const int32_t grid = (M + kQ8Warps - 1) / kQ8Warps;
            if (N == 8) {
                k_gemm_q8_smalln<1, 8, false><<<grid, kQ8Warps * 32, 0, s>>>(W.q, W.s, W.q, W.s, ws_xq, ws_xs,
                                                                            Y_nm, nullptr, M, 8, K);
            } else {
                k_gemm_q8_smalln<1, 0, false><<<grid, kQ8Warps * 32, 0, s>>>(W.q, W.s, W.q, W.s, ws_xq, ws_xs,
                                                                            Y_nm, nullptr, M, N, K);
            }
            return cu_ok(cudaGetLastError(), "k_gemm_q8_smalln", err);
        }
        // Large N (prefill inject): dequantize row chunks into ws_deq and run the FP16 GEMM per chunk (ldc = M)
        xq_src = nullptr;
        if (!cb_ok(cublasSetStream(cublas, s), "set stream", err)) {
            return false;
        }
        const int32_t rows_per = static_cast<int32_t>(std::max<size_t>(8, std::min<size_t>(static_cast<size_t>(M),
                                                       k_deq_elems / static_cast<size_t>(K))) & ~size_t(7));
        const float alpha = 1.0f, beta = 0.0f;
        for (int32_t m0 = 0; m0 < M; m0 += rows_per) {
            const int32_t mc = std::min(rows_per, M - m0);
            const size_t  n8 = static_cast<size_t>(mc) * K / 8;
            k_dequant_q8_rows<<<static_cast<unsigned>((n8 + 255) / 256), 256, 0, s>>>(
                W.q + static_cast<size_t>(m0) * K, W.s + static_cast<size_t>(m0) * (K / kQ8Block), ws_deq, mc, K);
            if (!cb_ok(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, mc, N, K,
                                    &alpha,
                                    ws_deq, CUDA_R_16F, K,
                                    X_nk, CUDA_R_16F, K,
                                    &beta,
                                    Y_nm + m0, CUDA_R_32F, M,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "cublasGemmEx q8 chunk", err)) {
                return false;
            }
        }
        return cu_ok(cudaGetLastError(), "gemm_w q8", err);
    }

    bool run_block_any(int32_t slot, int64_t pos, const float * anchor_embd_f32, const float * mask_embd_f32,
                       const float * block_rows_f32, int32_t d_want, float * out_hidden_f32, float * out_hp_host,
                       void * stream, std::string & err);

    bool inject_common(int32_t slot, int64_t pos0, int32_t n_rows, cudaStream_t s, std::string & err) {
        impl & I = *this;
    const int32_t D   = I.cfg.hidden_size;
    const int32_t nt  = static_cast<int32_t>(I.cfg.tap_layers.size());
    const int32_t W   = I.cfg.sliding_window;
    const int32_t NKV = I.cfg.n_kv_heads;
    const int32_t L   = I.cfg.n_layers;

    // 1. fc: [n_rows, nt*D] -> [n_rows, D] F32, then hidden_norm -> FP16
    if (!I.gemm_w(I.fc_w, I.ws_feats_f16, I.ws_inj_h, D, n_rows, nt * D, s, err)) {
        return false;
    }
    k_rms_norm_f32<<<n_rows, 256, 0, s>>>(I.ws_inj_h, I.hidden_norm, nullptr, I.ws_inj_h16, n_rows, D, I.cfg.rms_eps);

    auto & sk = I.slots[static_cast<size_t>(slot)];
    const size_t layer_kv_el = static_cast<size_t>(W) * NKV * 128;
    const dim3 g_rope(NKV, n_rows);
    const dim3 g_st((NKV * 128 + 255) / 256, n_rows);

    // 2. For each draft layer, project K, V, apply k_norm + RoPE, store in W=2048 ring
    for (int32_t l = 0; l < L; ++l) {
        const auto & lw = I.layers[static_cast<size_t>(l)];
        if (!I.gemm_w(lw.k_proj, I.ws_inj_h16, I.ws_inj_kv, NKV * 128, n_rows, D, s, err)) {
            return false;
        }
        k_head_norm_rope<<<g_rope, 128, 0, s>>>(I.ws_inj_kv, lw.k_norm, I.inv_freq, nullptr, I.ws_inj_k16,
                                                n_rows, NKV, pos0, I.cfg.rms_eps);
        if (!I.gemm_w(lw.v_proj, I.ws_inj_h16, I.ws_inj_kv, NKV * 128, n_rows, D, s, err, true)) {
            return false;
        }
        k_kv_ring_store<<<g_st, 256, 0, s>>>(I.ws_inj_k16, I.ws_inj_kv,
                                             sk.k_ring + static_cast<size_t>(l) * layer_kv_el,
                                             sk.v_ring + static_cast<size_t>(l) * layer_kv_el,
                                             sk.pos_ring, l == L - 1,
                                             n_rows, NKV, W, pos0);
        if (I.cfg.retrieve_chunks > 0 && sk.far_k_q != nullptr) {
            const int32_t fc = I.cfg.far_capacity;
            const int32_t n_fc = fc / k_far_chunk;
            const size_t fl_q = static_cast<size_t>(fc) * NKV * 128;
            const size_t fl_s = static_cast<size_t>(fc) * NKV;
            const size_t fl_c = static_cast<size_t>(n_fc) * NKV * 128;
            k_far_store_int8<<<dim3(NKV, n_rows), 128, 0, s>>>(
                I.ws_inj_k16, I.ws_inj_kv,
                sk.far_k_q + static_cast<size_t>(l) * fl_q,
                sk.far_k_s + static_cast<size_t>(l) * fl_s,
                sk.far_v_q + static_cast<size_t>(l) * fl_q,
                sk.far_v_s + static_cast<size_t>(l) * fl_s,
                sk.far_pos, l == 0, n_rows, NKV, fc, pos0);
            const int64_t c0 = pos0 / k_far_chunk;
            const int64_t c1 = (pos0 + n_rows - 1) / k_far_chunk;
            const int32_t nt_c = static_cast<int32_t>(c1 - c0 + 1);
            k_far_update_ksum<<<dim3(NKV, nt_c), 128, 0, s>>>(
                sk.far_k_q + static_cast<size_t>(l) * fl_q,
                sk.far_k_s + static_cast<size_t>(l) * fl_s,
                sk.far_pos,
                sk.far_ksum + static_cast<size_t>(l) * fl_c,
                sk.far_cpos, l == 0, c0, nt_c, n_fc, NKV);
        }
    }
    return cu_ok(cudaGetLastError(), "inject_common", err);
}

};

// Shared block forward. Block input: block_rows_f32 ([B][D] F32 on dev0) when non-null, else [anchor, mask, ...].
bool engine::impl::run_block_any(int32_t slot, int64_t pos, const float * anchor_embd_f32, const float * mask_embd_f32,
                                 const float * block_rows_f32, int32_t d_want, float * out_hidden_f32,
                                 float * out_hp_host, void * stream, std::string & err) {
    impl & I = *this;
    if (!I.ok) return fail(err, "dflash2: not initialized");
    if (slot < 0 || slot >= I.n_slots) return fail(err, "dflash2: run_block invalid slot");
    const int32_t B   = I.cfg.block_size;
    const int32_t D   = I.cfg.hidden_size;
    const int32_t FFN = I.cfg.intermediate;
    const int32_t NQ  = I.cfg.n_q_heads;
    const int32_t NKV = I.cfg.n_kv_heads;
    const int32_t W   = I.cfg.sliding_window;
    const int32_t L   = I.cfg.n_layers;
    const int32_t R   = I.cfg.selector_rank;
    const int32_t QD  = NQ * 128;
    const int32_t conv_out = 2 * I.cfg.conv_kernel * (D / I.cfg.conv_group);
    if (d_want < 1 || d_want >= B || d_want > max_draft_out) {
        return fail(err, "dflash2: d_want outside 1..min(block_size-1, max_draft_out)");
    }
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    auto & sk = I.slots[static_cast<size_t>(slot)];
    // Graph replay only when every pointer is an engine-owned buffer (the captured graph bakes them in)
    const bool own_bufs = ((block_rows_f32 != nullptr)
                               ? (block_rows_f32 == I.d_block_in)
                               : (anchor_embd_f32 == I.d_anchor_embd && mask_embd_f32 == I.d_mask_embd)) &&
                          out_hidden_f32  == I.d_draft_hidden &&
                          out_hp_host     == I.h_hp_pinned &&
                          d_want >= 1 && d_want <= max_draft_out;
#ifdef FNFL_HIP
    // HIP graph on by default (CHINOOK_DFLASH2_HIP_GRAPH=0 / off / false / no turns it off, as CHINOOK_DSPARK_GRAPH).
    // Only when no block GEMM can reach hipBLAS (whose first call may lazily allocate workspace): N = B <= 8 and every
    // K (D, NQ*128, FFN) a multiple of 8, so gemm_f16_f32 / gemm_w / gemm_glu all take the custom small-N kernels
    // (Q8 rows: K <= k_max by construction). The first block runs eager either way (graph_warm).
    static const bool hip_graph_env = [] {
        const char * e = std::getenv("CHINOOK_DFLASH2_HIP_GRAPH");
        if (e == nullptr || *e == '\0') return true;
        std::string v(e);
        for (char & ch : v) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        return !(v == "0" || v == "off" || v == "false" || v == "no");
    }();
    const bool q8_fit    = !I.cfg.q8_weights || (D <= I.k_max && QD <= I.k_max && FFN <= I.k_max);
    const bool blas_free = B <= 8 && (D % 8) == 0 && (QD % 8) == 0 && (FFN % 8) == 0 && q8_fit;
    const bool can_graph = hip_graph_env && blas_free && own_bufs && !I.graph_off;
#else
    const bool can_graph = own_bufs && !I.graph_off;
#endif
    cudaGraphExec_t * exec_cache = (block_rows_f32 != nullptr) ? sk.block_exec_rows : sk.block_exec;

    auto enqueue_body = [&](const int64_t * pos_dev_ptr, std::string & err) -> bool {
        // 1. Fill block embeddings [anchor, MASK, ..., MASK] (or copy the caller's rows)
        if (block_rows_f32 != nullptr) {
            k_copy_f32<<<(B * D + 255) / 256, 256, 0, s>>>(I.ws_h, block_rows_f32, B * D);
        } else {
            k_fill_block_embd<<<dim3((D + 255) / 256, B), 256, 0, s>>>(anchor_embd_f32, mask_embd_f32, I.ws_h, B, D);
        }

        const size_t layer_kv_el = static_cast<size_t>(W) * NKV * 128;
        const dim3 g_conv((D + 255) / 256, B);
        const dim3 g_qrope(NQ, B);
        const dim3 g_krope(NKV, B);
        const dim3 g_attn(NQ, B);

        // 2. 5 DFlash2 layers
        for (int32_t l = 0; l < L; ++l) {
            const auto & lw = I.layers[static_cast<size_t>(l)];

            // -- Attention sublayer --
            k_rms_norm_f32<<<B, 256, 0, s>>>(I.ws_h, lw.in_norm, I.ws_x, I.ws_x16, B, D, I.cfg.rms_eps);
            if (!I.gemm_f16_f32(lw.attn_conv_proj, I.ws_x16, I.ws_dyn, conv_out, B, D, s, err)) return false;
            k_dflash2_conv<<<g_conv, 256, 0, s>>>(I.ws_x, I.ws_dyn, lw.attn_conv_base, nullptr, I.ws_x16,
                                                  B, D, I.cfg.conv_group, 0);

            if (!I.gemm_w(lw.q_proj, I.ws_x16, I.ws_q, NQ * 128, B, D, s, err) ||
                !I.gemm_w(lw.k_proj, I.ws_x16, I.ws_k, NKV * 128, B, D, s, err, true) ||
                !I.gemm_w(lw.v_proj, I.ws_x16, I.ws_v, NKV * 128, B, D, s, err, true)) {
                return false;
            }
            k_head_norm_rope<<<g_qrope, 128, 0, s>>>(I.ws_q, lw.q_norm, I.inv_freq, I.ws_q_r, nullptr,
                                                     B, NQ, pos, I.cfg.rms_eps, pos_dev_ptr);
            k_head_norm_rope<<<g_krope, 128, 0, s>>>(I.ws_k, lw.k_norm, I.inv_freq, I.ws_k_r, nullptr,
                                                     B, NKV, pos, I.cfg.rms_eps, pos_dev_ptr);

            const __half  * fk16 = nullptr;
            const __half  * fv16 = nullptr;
            const int8_t  * fval = nullptr;
            const int32_t * fnsel = nullptr;
            if (I.cfg.retrieve_chunks > 0 && sk.far_k_q != nullptr) {
                const int32_t fc = I.cfg.far_capacity;
                const int32_t n_fc = fc / k_far_chunk;
                const size_t fl_q = static_cast<size_t>(fc) * NKV * 128;
                const size_t fl_s = static_cast<size_t>(fc) * NKV;
                const size_t fl_c = static_cast<size_t>(n_fc) * NKV * 128;
                k_far_score_chunks<<<dim3(NKV, 32), 256, 0, s>>>(
                    I.ws_q_r,
                    sk.far_ksum + static_cast<size_t>(l) * fl_c,
                    sk.far_cpos,
                    I.ws_far_scores,
                    NQ, NKV, n_fc, I.cfg.retrieve_chunks, W, pos, pos_dev_ptr);
                k_far_topk_chunks<<<NKV, 256, 0, s>>>(
                    I.ws_far_scores, sk.far_cpos,
                    I.ws_far_sel, I.ws_far_nsel,
                    NKV, n_fc, I.cfg.retrieve_chunks, W, pos, pos_dev_ptr);
                k_far_gather_rerope<<<dim3(NKV, I.cfg.retrieve_chunks), 256, 0, s>>>(
                    sk.far_k_q + static_cast<size_t>(l) * fl_q,
                    sk.far_k_s + static_cast<size_t>(l) * fl_s,
                    sk.far_v_q + static_cast<size_t>(l) * fl_q,
                    sk.far_v_s + static_cast<size_t>(l) * fl_s,
                    sk.far_pos,
                    I.ws_far_sel, I.ws_far_nsel, I.inv_freq,
                    I.ws_far_k16, I.ws_far_v16, I.ws_far_valid,
                    NKV, W, pos, pos_dev_ptr);
                fk16  = I.ws_far_k16;
                fv16  = I.ws_far_v16;
                fval  = I.ws_far_valid;
                fnsel = I.ws_far_nsel;
            }
            k_block_gqa_attn_split<<<dim3(NKV, B, kAttnSplits), 256, 0, s>>>(
                I.ws_q_r,
                sk.k_ring + static_cast<size_t>(l) * layer_kv_el,
                sk.v_ring + static_cast<size_t>(l) * layer_kv_el,
                sk.pos_ring,
                I.ws_k_r, I.ws_v, I.ws_attn_po, I.ws_attn_ml,
                B, NQ, NKV, W, pos, pos_dev_ptr,
                fk16, fv16, fval, fnsel);
            k_block_gqa_attn_merge<<<g_attn, 128, 0, s>>>(I.ws_attn_po, I.ws_attn_ml, I.ws_attn, B, NQ);

            // attention output is [B][NQ * 128] (== D on Qwen4 only; 4096 vs D = 5120 on Qwen3.8-27B)
            k_f32_to_f16<<<(B * QD + 255) / 256, 256, 0, s>>>(I.ws_attn, I.ws_attn16, B * QD);
            if (!I.gemm_w(lw.o_proj, I.ws_attn16, I.ws_o, D, B, QD, s, err)) return false;
            k_dflash2_conv<<<g_conv, 256, 0, s>>>(I.ws_o, I.ws_dyn, lw.attn_conv_base, I.ws_h, nullptr,
                                                  B, D, I.cfg.conv_group, 1, true);

            // -- MLP sublayer --
            k_rms_norm_f32<<<B, 256, 0, s>>>(I.ws_h, lw.post_norm, I.ws_x, I.ws_x16, B, D, I.cfg.rms_eps);
            if (!I.gemm_f16_f32(lw.mlp_conv_proj, I.ws_x16, I.ws_dyn, conv_out, B, D, s, err)) return false;
            k_dflash2_conv<<<g_conv, 256, 0, s>>>(I.ws_x, I.ws_dyn, lw.mlp_conv_base, nullptr, I.ws_x16,
                                                  B, D, I.cfg.conv_group, 0);

            if (!I.gemm_glu(lw.gate_proj, lw.up_proj, I.ws_x16, I.ws_gate, I.ws_up, I.ws_act16, FFN, B, D, s, err)) {
                return false;
            }
            if (!I.gemm_w(lw.down_proj, I.ws_act16, I.ws_o, D, B, FFN, s, err)) return false;
            k_dflash2_conv<<<g_conv, 256, 0, s>>>(I.ws_o, I.ws_dyn, lw.mlp_conv_base, I.ws_h, nullptr,
                                                  B, D, I.cfg.conv_group, 1, true);
        }

        // 3. Final RMSNorm on rows 1..d_want -> out_hidden_f32 & FP16 for hidden_projection
        k_rms_norm_f32<<<d_want, 256, 0, s>>>(I.ws_h + D, I.final_norm, out_hidden_f32, I.ws_x16, d_want, D, I.cfg.rms_eps);

        // 4. candidate_selector.hidden_projection: [d_want, D] -> [d_want, rank] F32 -> D2H
        if (!I.gemm_f16_f32(I.sel_hidden_w, I.ws_x16, I.ws_hp, R, d_want, D, s, err)) return false;
        if (!cu_ok(cudaMemcpyAsync(out_hp_host, I.ws_hp, static_cast<size_t>(d_want) * R * sizeof(float),
                                   cudaMemcpyDeviceToHost, s),
                   "hp D2H", err)) {
            return false;
        }
        return true;
    };

#ifdef FNFL_HIP
    const bool warm_first = !I.graph_warm; // HIP: one eager block before the first capture
#else
    const bool warm_first = false;
#endif
    if (can_graph && !warm_first) {
        if (exec_cache[d_want] == nullptr) {
            // A capture-specific failure (begin / a launch inside / end / instantiate) falls back to eager for good;
            // a real enqueue error (shape mismatch) fails the eager run below the same way it would have failed here.
            cudaGraphExec_t exec = nullptr;
            const char * why = nullptr;
            cudaError_t  ce  = cudaSuccess;
            std::string  cap_err;
            if ((ce = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal)) != cudaSuccess) {
                why = "begin capture";
            } else {
                const bool ok_cap = enqueue_body(I.d_pos, cap_err);
                cudaGraph_t g = nullptr;
                ce = cudaStreamEndCapture(s, &g);
                if (!ok_cap || ce != cudaSuccess || g == nullptr) {
                    why = !ok_cap ? "enqueue under capture" : "end capture";
                } else if ((ce = cudaGraphInstantiate(&exec, g, 0)) != cudaSuccess || exec == nullptr) {
                    why  = "instantiate";
                    exec = nullptr;
                }
                if (g) (void) cudaGraphDestroy(g);
            }
            if (why != nullptr) {
                (void) cudaGetLastError(); // clear the capture error so the eager path starts clean
                I.graph_off = true;
                std::fprintf(stderr, "FNFL dflash2: block graph %s failed (%s), running eager\n", why,
                             !cap_err.empty() ? cap_err.c_str() : cudaGetErrorString(ce));
                return enqueue_body(nullptr, err);
            }
            exec_cache[d_want] = exec;
        }
        k_set_i64<<<1, 1, 0, s>>>(I.d_pos, pos);
        return cu_ok(cudaGraphLaunch(exec_cache[d_want], s), "df2 graph launch", err);
    }

    const bool ok_eager = enqueue_body(nullptr, err);
    if (ok_eager) I.graph_warm = true;
    return ok_eager;
}

engine::engine() = default;
engine::~engine() { destroy(); }

bool engine::ready() const { return p_ && p_->ok; }
const config & engine::cfg() const { return p_->cfg; }
int32_t engine::device() const { return p_ ? p_->dev : 0; }
int32_t engine::n_taps() const { return p_ ? static_cast<int32_t>(p_->cfg.tap_layers.size()) : 0; }
int32_t engine::tap_layer(int32_t idx) const { return p_->cfg.tap_layers[static_cast<size_t>(idx)]; }
int32_t engine::tap_record_layer(int32_t idx) const { return p_->cfg.record_layers[static_cast<size_t>(idx)]; }
int32_t engine::retrieve_chunks() const { return p_ ? p_->cfg.retrieve_chunks : 0; }
int32_t engine::far_capacity() const { return p_ ? p_->cfg.far_capacity : 0; }
bool    engine::q8_weights() const { return p_ && p_->cfg.q8_weights; }
size_t  engine::weight_bytes() const { return p_ ? p_->bytes_w : 0; }
size_t  engine::workspace_bytes() const { return p_ ? (p_->bytes_dev0 - p_->bytes_w) : 0; }

float * engine::slot_rec_x(int32_t slot, int32_t card, int32_t tap_idx) const {
    return p_->slots[static_cast<size_t>(slot)].rec_x[card][tap_idx];
}
float * engine::slot_rec_inject(int32_t slot, int32_t card, int32_t tap_idx) const {
    return p_->slots[static_cast<size_t>(slot)].rec_inj[card][tap_idx];
}
float * engine::slot_rec_out(int32_t slot, int32_t card, int32_t tap_idx) const {
    return p_->slots[static_cast<size_t>(slot)].rec_out[card][tap_idx];
}
float * engine::slot_mixed_tap(int32_t slot, int32_t tap_idx) const {
    return p_->slots[static_cast<size_t>(slot)].mixed_buf[tap_idx];
}
const float * const * engine::slot_mixed_ptrs(int32_t slot) const {
    return p_->slots[static_cast<size_t>(slot)].mixed_buf;
}
uint16_t * engine::prompt_tap_buf(int32_t tap_idx, int32_t lane) const {
    return p_->prompt_taps[lane & 1][static_cast<size_t>(tap_idx)];
}
const uint16_t * const * engine::prompt_tap_ptrs(int32_t lane) const {
    return p_->prompt_taps[lane & 1];
}
float *   engine::mask_embd_dev() const    { return p_->d_mask_embd; }
float *   engine::anchor_embd_dev() const  { return p_->d_anchor_embd; }
float *   engine::draft_hidden_dev() const { return p_->d_draft_hidden; }
int8_t *  engine::lm_x_codes(int32_t c) const  { return p_->d_lm_codes[c]; }
float *   engine::lm_x_scales(int32_t c) const { return p_->d_lm_scales[c]; }
float *   engine::lm_top16_v(int32_t c) const  { return p_->d_lm_t16_v[c]; }
int32_t * engine::lm_top16_id(int32_t c) const { return p_->d_lm_t16_i[c]; }
void *    engine::sync_event_c0() const { return p_->ev_c0; }
void *    engine::sync_event_c1() const { return p_->ev_c1; }
float *   engine::hp_pinned_host() const { return p_->h_hp_pinned; }

void engine::destroy() {
    if (!p_) return;
    (void) cudaSetDevice(p_->dev);
    for (auto & sk : p_->slots) {
        for (int32_t d = 0; d <= max_draft_out; ++d) {
            if (sk.block_exec[d]) { (void) cudaGraphExecDestroy(sk.block_exec[d]); sk.block_exec[d] = nullptr; }
            if (sk.block_exec_rows[d]) { (void) cudaGraphExecDestroy(sk.block_exec_rows[d]); sk.block_exec_rows[d] = nullptr; }
        }
    }
    if (p_->h_hp_pinned) { (void) cudaFreeHost(p_->h_hp_pinned); p_->h_hp_pinned = nullptr; }
    for (int32_t lane = 0; lane < 2; ++lane) {
        for (int32_t k = 0; k < max_taps; ++k) {
            if (p_->host_prompt_taps[lane][k]) {
                (void) cudaFreeHost(p_->host_prompt_taps[lane][k]);
                p_->host_prompt_taps[lane][k] = nullptr;
            }
        }
    }
    if (p_->ev_c0) { (void) cudaEventDestroy(p_->ev_c0); p_->ev_c0 = nullptr; }
    if (p_->cublas) {
        cublasDestroy(p_->cublas);
        p_->cublas = nullptr;
    }
    for (void * ptr : p_->allocs) {
        (void) cudaFree(ptr);
    }
    p_->allocs.clear();
    if (!p_->allocs1.empty() || p_->ev_c1) {
        (void) cudaSetDevice(p_->dev1);
        if (p_->ev_c1) { (void) cudaEventDestroy(p_->ev_c1); p_->ev_c1 = nullptr; }
        for (void * ptr : p_->allocs1) {
            (void) cudaFree(ptr);
        }
        p_->allocs1.clear();
    }
    p_.reset();
}

bool engine::init(const std::string & model_path, int32_t n_slots, int32_t device, bool tap_pre, std::string & err,
                  int32_t dev1, int32_t retrieve_chunks, int32_t prompt_lanes) {
    destroy();
    p_ = std::make_unique<impl>();
    impl & I = *p_;
    I.dev = device;
    I.dev1 = (dev1 >= 0) ? dev1 : device;
    I.n_slots = n_slots;
    I.prompt_lanes = (prompt_lanes <= 1) ? 1 : 2;
    if (n_slots < 1) {
        return fail(err, "dflash2: n_slots must be >= 1");
    }

    std::string dir = model_path;
    std::string st_path = model_path;
    if (model_path.size() >= 12 && model_path.compare(model_path.size() - 12, 12, ".safetensors") == 0) {
        const size_t sl = model_path.find_last_of("/\\");
        dir = (sl == std::string::npos) ? "." : model_path.substr(0, sl);
    } else {
        st_path = dir + "/model.safetensors";
    }
    const std::string cfg_path = dir + "/config.json";
    if (!parse_config_json(cfg_path, I.cfg, err)) {
        return false;
    }
    I.cfg.tap_pre = tap_pre;
    I.cfg.retrieve_chunks = std::max(0, std::min(retrieve_chunks, k_far_max_select));
    I.cfg.far_capacity = k_far_capacity;
    I.cfg.tap_layers.clear();
    I.cfg.record_layers.clear();
    for (int32_t id : I.cfg.target_layer_ids) {
        const int32_t pl = tap_pre ? id : (id + 1);
        I.cfg.tap_layers.push_back(pl);
        I.cfg.record_layers.push_back(pl - 1);
    }
    const int32_t nt = static_cast<int32_t>(I.cfg.tap_layers.size());
    {
        const config & c = I.cfg;
        std::string why;
        if (nt < 1 || nt > max_taps) why = "n_taps " + std::to_string(nt) + " outside 1.." + std::to_string(max_taps);
        else if (c.head_dim != 128) why = "head_dim " + std::to_string(c.head_dim) + " != 128";
        else if (c.conv_kernel != 2) why = "conv_kernel_size " + std::to_string(c.conv_kernel) + " != 2";
        else if (c.n_kv_heads < 1 || c.n_q_heads % c.n_kv_heads != 0 || c.n_q_heads / c.n_kv_heads > 8)
            why = "GQA " + std::to_string(c.n_q_heads) + "/" + std::to_string(c.n_kv_heads) + " (group must be 1..8)";
        else if (c.hidden_size % kQ8Block != 0 || c.intermediate % kQ8Block != 0)
            why = "hidden/intermediate must be multiples of 32";
        else if (c.conv_group < 1 || c.hidden_size % c.conv_group != 0) why = "hidden_size % conv_group_size != 0";
        else if (c.block_size < 2 || c.block_size > max_block) why = "block_size outside 2.." + std::to_string(max_block);
        else if (c.selector_top_k != selector_k) why = "selector_top_k " + std::to_string(c.selector_top_k) + " != 16";
        else if (c.selector_rank < 1 || c.selector_rank % 8 != 0) why = "selector_rank must be a positive multiple of 8";
        else if (c.sliding_window < 16) why = "sliding_window < 16";
        if (!why.empty()) {
            return fail(err, "dflash2: unsupported model geometry: " + why);
        }
    }

    std::ifstream sf(st_path, std::ios::binary);
    if (!sf) {
        return fail(err, "dflash2: cannot open " + st_path);
    }
    std::map<std::string, st_tensor> header;
    uint64_t data_start = 0;
    if (!read_safetensors_header(sf, header, data_start, err)) {
        return false;
    }

    if (!cu_ok(cudaSetDevice(device), "cudaSetDevice", err)) {
        return false;
    }
    {
        // Q8 weights: forced by CHINOOK_DFLASH2_Q8=1 (=0/off/false/no forbids); default on for wide drafters
        // (hidden >= 4096, Qwen3.8-27B) on every card: Q8 beat FP16 on both 2x RX 6900 XT and 2x 32 GiB V100 with
        // identical greedy output and 1.5 GiB less VRAM. The 2048-wide Qwen4 drafter stays FP16.
        const char * q8e = std::getenv("CHINOOK_DFLASH2_Q8");
        if (q8e != nullptr && *q8e != '\0') {
            I.cfg.q8_weights = !(std::strcmp(q8e, "0") == 0 || std::strcmp(q8e, "off") == 0 ||
                                 std::strcmp(q8e, "false") == 0 || std::strcmp(q8e, "no") == 0);
        } else {
            I.cfg.q8_weights = I.cfg.hidden_size >= 4096;
        }
    }
    if (!cb_ok(cublasCreate(&I.cublas), "cublasCreate", err)) {
        return false;
    }
    if (!cb_ok(cublasSetMathMode(I.cublas, CUBLAS_TENSOR_OP_MATH), "cublasSetMathMode", err)) {
        return false;
    }

    auto read_bf16 = [&](const std::string & name, std::vector<uint16_t> & dst) -> bool {
        auto it = header.find(name);
        if (it == header.end()) {
            return fail(err, "dflash2: missing tensor " + name);
        }
        const st_tensor & t = it->second;
        if (t.dtype != "BF16") {
            return fail(err, "dflash2: expected BF16 for " + name + ", got " + t.dtype);
        }
        const uint64_t bytes = t.b - t.a;
        dst.resize(static_cast<size_t>(bytes / 2));
        sf.seekg(static_cast<std::streamoff>(data_start + t.a), std::ios::beg);
        sf.read(reinterpret_cast<char *>(dst.data()), static_cast<std::streamsize>(bytes));
        if (!sf) {
            return fail(err, "dflash2: read failed for " + name);
        }
        return true;
    };

    // Every tensor's element count is checked against config.json (shape mismatch = wrong drafter for this build).
    auto check_numel = [&](const std::string & name, size_t got, size_t want) -> bool {
        if (want != 0 && got != want) {
            return fail(err, "dflash2: tensor " + name + " has " + std::to_string(got) + " elements, config expects " +
                             std::to_string(want));
        }
        return true;
    };

    auto upload_f32 = [&](const std::string & name, float ** dst, size_t want) -> bool {
        std::vector<uint16_t> raw;
        if (!read_bf16(name, raw) || !check_numel(name, raw.size(), want)) return false;
        std::vector<float> f(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) f[i] = bf16_to_f32(raw[i]);
        const size_t b0 = I.bytes_dev0;
        if (!I.dalloc(dst, f.size(), name.c_str(), err)) return false;
        I.bytes_w += I.bytes_dev0 - b0;
        return cu_ok(cudaMemcpy(*dst, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice), name.c_str(), err);
    };

    auto upload_f16 = [&](const std::string & name, __half ** dst, size_t want) -> bool {
        std::vector<uint16_t> raw;
        if (!read_bf16(name, raw) || !check_numel(name, raw.size(), want)) return false;
        std::vector<__half> h(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) h[i] = __float2half(bf16_to_f32(raw[i]));
        const size_t b0 = I.bytes_dev0;
        if (!I.dalloc(dst, h.size(), name.c_str(), err)) return false;
        I.bytes_w += I.bytes_dev0 - b0;
        return cu_ok(cudaMemcpy(*dst, h.data(), h.size() * sizeof(__half), cudaMemcpyHostToDevice), name.c_str(), err);
    };

    // Linear weight [M][K]: FP16, or Q8 (per-32 absmax int8 + FP16 scale; q computed against the rounded scale)
    auto upload_w = [&](const std::string & name, impl::wmat & W, int32_t M, int32_t K) -> bool {
        W.M = M;
        W.K = K;
        if (!I.cfg.q8_weights) {
            return upload_f16(name, &W.f16, static_cast<size_t>(M) * K);
        }
        std::vector<uint16_t> raw;
        if (!read_bf16(name, raw) || !check_numel(name, raw.size(), static_cast<size_t>(M) * K)) return false;
        const size_t nb = static_cast<size_t>(K) / kQ8Block;
        std::vector<int8_t> q(raw.size());
        std::vector<__half> sc(static_cast<size_t>(M) * nb);
        for (size_t r = 0; r < static_cast<size_t>(M); ++r) {
            for (size_t b = 0; b < nb; ++b) {
                const size_t o = r * static_cast<size_t>(K) + b * kQ8Block;
                float amax = 0.0f;
                for (int32_t j = 0; j < kQ8Block; ++j) amax = std::max(amax, std::fabs(bf16_to_f32(raw[o + j])));
                const __half dh = __float2half(amax / 127.0f);
                const float  d  = __half2float(dh);
                const float  id = d > 0.0f ? 1.0f / d : 0.0f;
                for (int32_t j = 0; j < kQ8Block; ++j) {
                    const float v = std::nearbyint(bf16_to_f32(raw[o + j]) * id);
                    q[o + j] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, v)));
                }
                sc[r * nb + b] = dh;
            }
        }
        const size_t b0 = I.bytes_dev0;
        if (!I.dalloc(&W.q, q.size(), name.c_str(), err) || !I.dalloc(&W.s, sc.size(), name.c_str(), err)) {
            return false;
        }
        I.bytes_w += I.bytes_dev0 - b0;
        return cu_ok(cudaMemcpy(W.q, q.data(), q.size(), cudaMemcpyHostToDevice), name.c_str(), err) &&
               cu_ok(cudaMemcpy(W.s, sc.data(), sc.size() * sizeof(__half), cudaMemcpyHostToDevice), name.c_str(), err);
    };

    const int32_t gD   = I.cfg.hidden_size;
    const int32_t gF   = I.cfg.intermediate;
    const int32_t gQD  = I.cfg.n_q_heads * 128;
    const int32_t gKVD = I.cfg.n_kv_heads * 128;
    const int32_t gCO  = 2 * I.cfg.conv_kernel * (gD / I.cfg.conv_group);
    const size_t  gV   = static_cast<size_t>(I.cfg.vocab_size);
    const size_t  gR   = static_cast<size_t>(I.cfg.selector_rank);
    if (!upload_w("fc.weight", I.fc_w, gD, nt * gD) ||
        !upload_f32("hidden_norm.weight", &I.hidden_norm, gD) ||
        !upload_f32("norm.weight", &I.final_norm, gD) ||
        !upload_f16("candidate_selector.hidden_projection.weight", &I.sel_hidden_w, gR * gD) ||
        !read_bf16("candidate_selector.predecessor_codebook", I.pred_cb) ||
        !check_numel("candidate_selector.predecessor_codebook", I.pred_cb.size(), gV * gR) ||
        !read_bf16("candidate_selector.successor_codebook", I.succ_cb) ||
        !check_numel("candidate_selector.successor_codebook", I.succ_cb.size(), gV * gR)) {
        return false;
    }

    I.layers.resize(static_cast<size_t>(I.cfg.n_layers));
    for (int32_t l = 0; l < I.cfg.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        impl::layer_w & lw = I.layers[static_cast<size_t>(l)];
        if (!upload_f32(p + "input_layernorm.weight", &lw.in_norm, gD) ||
            !upload_f32(p + "post_attention_layernorm.weight", &lw.post_norm, gD) ||
            !upload_w(p + "self_attn.q_proj.weight", lw.q_proj, gQD, gD) ||
            !upload_w(p + "self_attn.k_proj.weight", lw.k_proj, gKVD, gD) ||
            !upload_w(p + "self_attn.v_proj.weight", lw.v_proj, gKVD, gD) ||
            !upload_w(p + "self_attn.o_proj.weight", lw.o_proj, gD, gQD) ||
            !upload_f32(p + "self_attn.q_norm.weight", &lw.q_norm, 128) ||
            !upload_f32(p + "self_attn.k_norm.weight", &lw.k_norm, 128) ||
            !upload_w(p + "mlp.gate_proj.weight", lw.gate_proj, gF, gD) ||
            !upload_w(p + "mlp.up_proj.weight", lw.up_proj, gF, gD) ||
            !upload_w(p + "mlp.down_proj.weight", lw.down_proj, gD, gF) ||
            !upload_f32(p + "attention_conv.base_kernel", &lw.attn_conv_base, static_cast<size_t>(4) * gD) ||
            !upload_f16(p + "attention_conv.kernel_projection.weight", &lw.attn_conv_proj, static_cast<size_t>(gCO) * gD) ||
            !upload_f32(p + "mlp_conv.base_kernel", &lw.mlp_conv_base, static_cast<size_t>(4) * gD) ||
            !upload_f16(p + "mlp_conv.kernel_projection.weight", &lw.mlp_conv_proj, static_cast<size_t>(gCO) * gD)) {
            return false;
        }
    }

    // RoPE inv_freq
    std::vector<float> h_inv(64);
    for (int j = 0; j < 64; ++j) {
        h_inv[j] = static_cast<float>(1.0 / std::pow(static_cast<double>(I.cfg.rope_theta), (2.0 * j) / 128.0));
    }
    I.bytes_w += 64 * sizeof(float);
    if (!I.dalloc(&I.inv_freq, 64, "inv_freq", err) ||
        !cu_ok(cudaMemcpy(I.inv_freq, h_inv.data(), 64 * sizeof(float), cudaMemcpyHostToDevice), "inv_freq", err)) {
        return false;
    }

    const int32_t D   = I.cfg.hidden_size;
    const int32_t FFN = I.cfg.intermediate;
    const int32_t W   = I.cfg.sliding_window;
    const int32_t B   = I.cfg.block_size;
    const int32_t L   = I.cfg.n_layers;
    const int32_t NKV = I.cfg.n_kv_heads;
    const int32_t NQ  = I.cfg.n_q_heads;
    const int32_t R   = I.cfg.selector_rank;
    const int32_t QD  = NQ * 128;
    const int32_t AD  = std::max(D, QD);
    const int32_t conv_out = 2 * I.cfg.conv_kernel * (D / I.cfg.conv_group);

    // Per-slot sliding-window KV rings + tap buffers
    I.slots.resize(static_cast<size_t>(n_slots));
    for (int32_t s = 0; s < n_slots; ++s) {
        impl::slot_kv & sk = I.slots[static_cast<size_t>(s)];
        const size_t kv_el = static_cast<size_t>(L) * W * NKV * 128;
        if (!I.dalloc(&sk.k_ring, kv_el, "k_ring", err) ||
            !I.dalloc(&sk.v_ring, kv_el, "v_ring", err) ||
            !I.dalloc(&sk.pos_ring, static_cast<size_t>(W), "pos_ring", err)) {
            return false;
        }
        k_pos_ring_reset<<<(W + 255) / 256, 256>>>(sk.pos_ring, W);
        if (I.cfg.retrieve_chunks > 0) {
            const int32_t fc = I.cfg.far_capacity;
            const int32_t n_fc = fc / k_far_chunk;
            if (!I.dalloc(&sk.far_k_q,  static_cast<size_t>(L) * fc * NKV * 128, "far_k_q", err) ||
                !I.dalloc(&sk.far_v_q,  static_cast<size_t>(L) * fc * NKV * 128, "far_v_q", err) ||
                !I.dalloc(&sk.far_k_s,  static_cast<size_t>(L) * fc * NKV,       "far_k_s", err) ||
                !I.dalloc(&sk.far_v_s,  static_cast<size_t>(L) * fc * NKV,       "far_v_s", err) ||
                !I.dalloc(&sk.far_pos,  static_cast<size_t>(fc),                 "far_pos", err) ||
                !I.dalloc(&sk.far_ksum, static_cast<size_t>(L) * n_fc * NKV * 128, "far_ksum", err) ||
                !I.dalloc(&sk.far_cpos, static_cast<size_t>(n_fc),               "far_cpos", err)) {
                return false;
            }
            k_pos_ring_reset<<<(fc + 255) / 256, 256>>>(sk.far_pos, fc);
            k_pos_ring_reset<<<(n_fc + 255) / 256, 256>>>(sk.far_cpos, n_fc);
        }
        const int32_t F = D / 2;
        for (int32_t c = 0; c < 2; ++c) {
            const int32_t d = (c == 0) ? I.dev : I.dev1;
            for (int32_t k = 0; k < nt; ++k) {
                if (!I.dalloc_on(d, &sk.rec_x[c][k],   static_cast<size_t>(max_rec_rows) * 4 * F, "rec_x", err) ||
                    !I.dalloc_on(d, &sk.rec_inj[c][k], static_cast<size_t>(max_rec_rows) * 4,     "rec_inj", err) ||
                    !I.dalloc_on(d, &sk.rec_out[c][k], static_cast<size_t>(max_rec_rows) * F,     "rec_out", err)) {
                    return false;
                }
            }
        }
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice dev0", err)) return false;
        for (int32_t k = 0; k < nt; ++k) {
            if (!I.dalloc(&sk.mixed_buf[k], static_cast<size_t>(max_rec_rows) * D, "mixed_buf", err)) {
                return false;
            }
        }
    }

    for (int32_t lane = 0; lane < I.prompt_lanes; ++lane) {
        for (int32_t k = 0; k < nt; ++k) {
            if (!I.dalloc(&I.prompt_taps[lane][k], static_cast<size_t>(W) * D, "prompt_tap_buf", err)) {
                return false;
            }
            if (I.cfg.retrieve_chunks > 0) {
                if (!cu_ok(cudaHostAlloc(reinterpret_cast<void **>(&I.host_prompt_taps[lane][k]),
                                         static_cast<size_t>(k_prompt_tap_rows) * D * sizeof(uint16_t),
                                         cudaHostAllocPortable), "host_prompt_taps", err)) {
                    return false;
                }
            }
        }
    }
    if (I.cfg.retrieve_chunks > 0) {
        const size_t frows = static_cast<size_t>(NKV) * k_far_max_select * k_far_chunk;
        if (!I.dalloc(&I.ws_far_scores, static_cast<size_t>(NKV) * k_far_max_chunks, "ws_far_scores", err) ||
            !I.dalloc(&I.ws_far_sel,    static_cast<size_t>(NKV) * k_far_max_select, "ws_far_sel", err) ||
            !I.dalloc(&I.ws_far_nsel,   static_cast<size_t>(NKV), "ws_far_nsel", err) ||
            !I.dalloc(&I.ws_far_k16,   frows * 128, "ws_far_k16", err) ||
            !I.dalloc(&I.ws_far_v16,   frows * 128, "ws_far_v16", err) ||
            !I.dalloc(&I.ws_far_valid, frows, "ws_far_valid", err)) {
            return false;
        }
    }

    // Workspaces
    if (!I.dalloc(&I.ws_feats_f16, static_cast<size_t>(W) * nt * D, "ws_feats_f16", err) ||
        !I.dalloc(&I.ws_inj_h,     static_cast<size_t>(W) * D, "ws_inj_h", err) ||
        !I.dalloc(&I.ws_inj_h16,   static_cast<size_t>(W) * D, "ws_inj_h16", err) ||
        !I.dalloc(&I.ws_inj_kv,    static_cast<size_t>(W) * NKV * 128, "ws_inj_kv", err) ||
        !I.dalloc(&I.ws_inj_k16,   static_cast<size_t>(W) * NKV * 128, "ws_inj_k16", err) ||
        !I.dalloc(&I.ws_h,         static_cast<size_t>(B) * D, "ws_h", err) ||
        !I.dalloc(&I.ws_x,         static_cast<size_t>(B) * D, "ws_x", err) ||
        !I.dalloc(&I.ws_x16,       static_cast<size_t>(B) * D, "ws_x16", err) ||
        !I.dalloc(&I.ws_dyn,       static_cast<size_t>(B) * conv_out, "ws_dyn", err) ||
        !I.dalloc(&I.ws_q,         static_cast<size_t>(B) * NQ * 128, "ws_q", err) ||
        !I.dalloc(&I.ws_k,         static_cast<size_t>(B) * NKV * 128, "ws_k", err) ||
        !I.dalloc(&I.ws_v,         static_cast<size_t>(B) * NKV * 128, "ws_v", err) ||
        !I.dalloc(&I.ws_q_r,       static_cast<size_t>(B) * NQ * 128, "ws_q_r", err) ||
        !I.dalloc(&I.ws_k_r,       static_cast<size_t>(B) * NKV * 128, "ws_k_r", err) ||
        !I.dalloc(&I.ws_attn,      static_cast<size_t>(B) * AD, "ws_attn", err) ||
        !I.dalloc(&I.ws_attn_po,   static_cast<size_t>(B) * NQ * kAttnSplits * 128, "ws_attn_po", err) ||
        !I.dalloc(&I.ws_attn_ml,   static_cast<size_t>(B) * NQ * kAttnSplits * 2,   "ws_attn_ml", err) ||
        !I.dalloc(&I.ws_attn16,    static_cast<size_t>(B) * AD, "ws_attn16", err) ||
        !I.dalloc(&I.ws_o,         static_cast<size_t>(B) * D, "ws_o", err) ||
        !I.dalloc(&I.ws_gate,      static_cast<size_t>(B) * FFN, "ws_gate", err) ||
        !I.dalloc(&I.ws_up,        static_cast<size_t>(B) * FFN, "ws_up", err) ||
        !I.dalloc(&I.ws_act16,     static_cast<size_t>(B) * FFN, "ws_act16", err) ||
        !I.dalloc(&I.ws_hp,        static_cast<size_t>(B) * R, "ws_hp", err) ||
        !I.dalloc(&I.d_mask_embd,    static_cast<size_t>(D), "d_mask_embd", err) ||
        !I.dalloc(&I.d_anchor_embd,  static_cast<size_t>(D), "d_anchor_embd", err) ||
        !I.dalloc(&I.d_draft_hidden, static_cast<size_t>(max_draft_out) * D, "d_draft_hidden", err) ||
        !I.dalloc(&I.d_block_in,     static_cast<size_t>(B) * D, "d_block_in", err) ||
        !I.dalloc(&I.d_tap_h0,       static_cast<size_t>(nt) * max_rec_rows * (D / 2), "d_tap_h0", err) ||
        !I.dalloc(&I.d_tap_h1_c0,    static_cast<size_t>(nt) * max_rec_rows * (D / 2), "d_tap_h1_c0", err) ||
        !I.dalloc(&I.d_pos,          1, "d_pos", err) ||
        !cu_ok(cudaHostAlloc(reinterpret_cast<void **>(&I.h_hp_pinned), static_cast<size_t>(max_draft_out) * R * sizeof(float), cudaHostAllocPortable), "h_hp_pinned", err)) {
        return false;
    }
    if (I.cfg.q8_weights) {
        I.k_max = std::max(std::max(nt * D, FFN), AD);
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice dev0", err) ||
            !I.dalloc(&I.ws_xq,  static_cast<size_t>(max_block) * I.k_max, "ws_xq", err) ||
            !I.dalloc(&I.ws_xs,  static_cast<size_t>(max_block) * (I.k_max / kQ8Block), "ws_xs", err) ||
            !I.dalloc(&I.ws_deq, impl::k_deq_elems, "ws_deq", err)) {
            return false;
        }
    }
    if (!I.dalloc_on(I.dev1, &I.d_embd_half1, static_cast<size_t>(D / 2), "d_embd_half1", err) ||
        !I.dalloc_on(I.dev1, &I.d_tap_h1_c1,  static_cast<size_t>(nt) * max_rec_rows * (D / 2), "d_tap_h1_c1", err)) {
        return false;
    }
    for (int32_t c = 0; c < 2; ++c) {
        const int32_t d = (c == 0) ? I.dev : I.dev1;
        if (!I.dalloc_on(d, &I.d_lm_codes[c],  static_cast<size_t>(max_draft_out) * D, "lm_codes", err) ||
            !I.dalloc_on(d, &I.d_lm_scales[c], static_cast<size_t>(max_draft_out) * (D / 32) * 2, "lm_scales", err) ||
            !I.dalloc_on(d, &I.d_lm_t16_v[c],  static_cast<size_t>(max_draft_out) * selector_k, "lm_t16_v", err) ||
            !I.dalloc_on(d, &I.d_lm_t16_i[c],  static_cast<size_t>(max_draft_out) * selector_k, "lm_t16_i", err)) {
            return false;
        }
    }
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice dev0", err) ||
        !cu_ok(cudaEventCreateWithFlags(&I.ev_c0, cudaEventDisableTiming), "ev_c0", err) ||
        !cu_ok(cudaSetDevice(I.dev1), "setDevice dev1", err) ||
        !cu_ok(cudaEventCreateWithFlags(&I.ev_c1, cudaEventDisableTiming), "ev_c1", err) ||
        !cu_ok(cudaSetDevice(I.dev), "setDevice dev0", err)) {
        return false;
    }

    if (!cu_ok(cudaDeviceSynchronize(), "init sync", err)) {
        return false;
    }
    I.ok = true;
    return true;
}

bool engine::reset_slot(int32_t slot, void * stream, std::string & err) {
    if (!ready() || slot < 0 || slot >= p_->n_slots) {
        return fail(err, "dflash2: reset_slot invalid slot");
    }
    if (!cu_ok(cudaSetDevice(p_->dev), "setDevice", err)) return false;
    const int32_t W = p_->cfg.sliding_window;
    auto & sk = p_->slots[static_cast<size_t>(slot)];
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    k_pos_ring_reset<<<(W + 255) / 256, 256, 0, s>>>(sk.pos_ring, W);
    if (p_->cfg.retrieve_chunks > 0 && sk.far_pos != nullptr) {
        const int32_t fc = p_->cfg.far_capacity;
        const int32_t n_fc = fc / k_far_chunk;
        k_pos_ring_reset<<<(fc + 255) / 256, 256, 0, s>>>(sk.far_pos, fc);
        k_pos_ring_reset<<<(n_fc + 255) / 256, 256, 0, s>>>(sk.far_cpos, n_fc);
    }
    return cu_ok(cudaGetLastError(), "reset_slot", err);
}

bool engine::truncate_slot(int32_t slot, int64_t n_keep, void * stream, std::string & err) {
    if (!ready() || slot < 0 || slot >= p_->n_slots) {
        return fail(err, "dflash2: truncate_slot invalid slot");
    }
    if (!cu_ok(cudaSetDevice(p_->dev), "setDevice", err)) return false;
    const int32_t W = p_->cfg.sliding_window;
    auto & sk = p_->slots[static_cast<size_t>(slot)];
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    k_pos_ring_truncate<<<(W + 255) / 256, 256, 0, s>>>(sk.pos_ring, W, n_keep);
    if (p_->cfg.retrieve_chunks > 0 && sk.far_pos != nullptr) {
        const int32_t fc = p_->cfg.far_capacity;
        const int32_t n_fc = fc / k_far_chunk;
        k_pos_ring_truncate<<<(fc + 255) / 256, 256, 0, s>>>(sk.far_pos, fc, n_keep);
        k_pos_ring_truncate<<<(n_fc + 255) / 256, 256, 0, s>>>(sk.far_cpos, n_fc, n_keep);
    }
    return cu_ok(cudaGetLastError(), "truncate_slot", err);
}

bool engine::inject_f32(int32_t slot, int64_t pos0, int32_t n_rows, const float * const * taps, void * stream,
                        std::string & err) {
    if (!ready() || n_rows <= 0) return true;
    impl & I = *p_;
    if (n_rows > I.cfg.sliding_window) {
        return fail(err, "dflash2: inject_f32 n_rows exceeds sliding_window");
    }
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int32_t D = I.cfg.hidden_size;
    const int32_t nt = static_cast<int32_t>(I.cfg.tap_layers.size());
    const dim3 g((D + 255) / 256, n_rows, nt);
    tap_src_f32 src = {};
    for (int32_t t = 0; t < nt; ++t) src.p[t] = taps[t];
    k_interleave_taps_f32_to_f16<<<g, 256, 0, s>>>(src, nt, n_rows, D, I.ws_feats_f16);
    return I.inject_common(slot, pos0, n_rows, s, err);
}

bool engine::inject_f16(int32_t slot, int64_t pos0, int32_t n_rows, const uint16_t * const * taps, void * stream,
                        std::string & err) {
    if (!ready() || n_rows <= 0) return true;
    impl & I = *p_;
    if (n_rows > I.cfg.sliding_window) {
        return fail(err, "dflash2: inject_f16 n_rows exceeds sliding_window");
    }
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int32_t D = I.cfg.hidden_size;
    const int32_t nt = static_cast<int32_t>(I.cfg.tap_layers.size());
    const dim3 g((D + 255) / 256, n_rows, nt);
    tap_src_f16 src = {};
    for (int32_t t = 0; t < nt; ++t) src.p[t] = taps[t];
    k_interleave_taps_f16_to_f16<<<g, 256, 0, s>>>(src, nt, n_rows, D, I.ws_feats_f16);
    return I.inject_common(slot, pos0, n_rows, s, err);
}

bool engine::run_block(int32_t slot, int64_t pos, const float * anchor_embd_f32, const float * mask_embd_f32,
                       int32_t d_want, float * out_hidden_f32, float * out_hp_host, void * stream, std::string & err) {
    if (!ready()) return fail(err, "dflash2: not initialized");
    return p_->run_block_any(slot, pos, anchor_embd_f32, mask_embd_f32, nullptr, d_want, out_hidden_f32, out_hp_host,
                             stream, err);
}

bool engine::run_block_rows(int32_t slot, int64_t pos, const float * block_in_f32, int32_t d_want,
                            float * out_hidden_f32, float * out_hp_host, void * stream0, std::string & err) {
    if (!ready()) return fail(err, "dflash2: not initialized");
    if (block_in_f32 == nullptr) return fail(err, "dflash2: run_block_rows null block input");
    return p_->run_block_any(slot, pos, nullptr, nullptr, block_in_f32, d_want, out_hidden_f32, out_hp_host,
                             stream0, err);
}

bool engine::draft_block_hidden(int32_t slot, int64_t pos, int32_t d_want, void * stream0, std::string & err) {
    if (!ready()) return fail(err, "dflash2: not initialized");
    return p_->run_block_any(slot, pos, p_->d_anchor_embd, p_->d_mask_embd, nullptr, d_want, p_->d_draft_hidden,
                             p_->h_hp_pinned, stream0, err);
}

bool engine::prompt_tap_f32(int32_t lane, int32_t tap_idx, int32_t dst_row, int32_t n_rows, const float * x_f32,
                            void * stream0, std::string & err) {
    if (!ready() || tap_idx < 0 || tap_idx >= n_taps() || n_rows <= 0) return true;
    impl & I = *p_;
    const int32_t l = lane & 1;
    if (l >= I.prompt_lanes) return fail(err, "dflash2: prompt_tap_f32 lane not allocated");
    const int32_t D = I.cfg.hidden_size;
    const int32_t W = I.cfg.sliding_window;
    const int32_t max_r = I.lane_use_host[l] ? k_prompt_tap_rows : W;
    if (dst_row < 0 || dst_row + n_rows > max_r) {
        return fail(err, "dflash2: prompt_tap_f32 row out of range");
    }
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream0);
    if (!I.lane_use_host[l]) {
        __half * dst = reinterpret_cast<__half *>(I.prompt_taps[l][tap_idx]) + static_cast<size_t>(dst_row) * D;
        k_f32_rows_to_f16<<<dim3((D + 255) / 256, n_rows), 256, 0, s>>>(x_f32, dst, n_rows, D);
        return cu_ok(cudaGetLastError(), "prompt_tap_f32", err);
    }
    // Retrieval: rows beyond W stage through the GPU buffer into pinned host rows (W rows at a time)
    for (int32_t off = 0; off < n_rows; off += W) {
        const int32_t n = std::min(W, n_rows - off);
        __half * tmp = reinterpret_cast<__half *>(I.prompt_taps[l][tap_idx]);
        k_f32_rows_to_f16<<<dim3((D + 255) / 256, n), 256, 0, s>>>(x_f32 + static_cast<size_t>(off) * D, tmp, n, D);
        if (!cu_ok(cudaMemcpyAsync(I.host_prompt_taps[l][tap_idx] + static_cast<size_t>(dst_row + off) * D,
                                   tmp, static_cast<size_t>(n) * D * sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost, s), "prompt_tap_f32 D2H", err)) {
            return false;
        }
    }
    return cu_ok(cudaGetLastError(), "prompt_tap_f32", err);
}

bool engine::decode_tap_f32(int32_t slot, int32_t tap_idx, int32_t row0, int32_t n_rows, const float * x_f32,
                            void * stream0, std::string & err) {
    if (!ready() || n_rows <= 0) return true;
    impl & I = *p_;
    if (slot < 0 || slot >= I.n_slots || tap_idx < 0 || tap_idx >= n_taps() || row0 < 0 ||
        row0 + n_rows > max_rec_rows) {
        return fail(err, "dflash2: decode_tap_f32 out of range");
    }
    const int32_t D = I.cfg.hidden_size;
    float * dst = I.slots[static_cast<size_t>(slot)].mixed_buf[tap_idx] + static_cast<size_t>(row0) * D;
    const int32_t n = n_rows * D;
    k_copy_f32<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream0)>>>(dst, x_f32, n);
    return cu_ok(cudaGetLastError(), "decode_tap_f32", err);
}

bool engine::commit_decode_taps(int32_t slot, int64_t pos0, int32_t n_rows, void * stream0, std::string & err) {
    if (!ready() || n_rows <= 0) return true;
    if (slot < 0 || slot >= p_->n_slots || n_rows > max_rec_rows || pos0 < 0) {
        return fail(err, "dflash2: commit_decode_taps out of range");
    }
    return inject_f32(slot, pos0, n_rows, slot_mixed_ptrs(slot), stream0, err);
}

bool engine::select_tokens(int32_t anchor_tok, int32_t d_want, const float * hp_host,
                           const float * top16_vals_host, const int32_t * top16_ids_host,
                           int32_t * prop_out, float * probs_out) const {
    if (!ready() || d_want < 1 || anchor_tok < 0 || anchor_tok >= p_->cfg.vocab_size) {
        return false;
    }
    const int32_t R = p_->cfg.selector_rank;
    const int32_t K = p_->cfg.selector_top_k;
    const int32_t V = p_->cfg.vocab_size;
    const uint16_t * A = p_->pred_cb.data();
    const uint16_t * B = p_->succ_cb.data();

    std::vector<float> cond(static_cast<size_t>(R));
    std::vector<float> scores(static_cast<size_t>(K));

    int32_t pred = anchor_tok;
    for (int32_t i = 0; i < d_want; ++i) {
        if (pred < 0 || pred >= V) {
            for (int32_t j = i; j < d_want; ++j) {
                prop_out[j] = -1;
                if (probs_out != nullptr) probs_out[j] = 0.0f;
            }
            break;
        }
        const uint16_t * a_row = A + static_cast<size_t>(pred) * R;
        const float * hp = hp_host + static_cast<size_t>(i) * R;
        for (int32_t r = 0; r < R; ++r) {
            cond[static_cast<size_t>(r)] = bf16_to_f32(a_row[r]) * hp[r];
        }
        int32_t best_j = 0;
        float best_sc = -FLT_MAX;
        for (int32_t k = 0; k < K; ++k) {
            const int32_t cid = top16_ids_host[static_cast<size_t>(i) * K + k];
            float dot = 0.0f;
            if (cid >= 0 && cid < V) {
                const uint16_t * b_row = B + static_cast<size_t>(cid) * R;
                for (int32_t r = 0; r < R; ++r) {
                    dot += bf16_to_f32(b_row[r]) * cond[static_cast<size_t>(r)];
                }
            }
            const float sc = top16_vals_host[static_cast<size_t>(i) * K + k] + dot;
            scores[static_cast<size_t>(k)] = sc;
            if (k == 0 || sc > best_sc) {
                best_sc = sc;
                best_j = k;
            }
        }
        if (probs_out != nullptr) {
            float sum = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                sum += std::exp(scores[static_cast<size_t>(k)] - best_sc);
            }
            probs_out[i] = sum > 0.0f ? (1.0f / sum) : 0.0f;
        }
        pred = top16_ids_host[static_cast<size_t>(i) * K + best_j];
        prop_out[i] = pred;
    }
    return true;
}


void engine::prompt_tap_begin(int32_t lane, int32_t cap_rows) {
    if (!ready()) return;
    p_->lane_use_host[lane & 1] = (cap_rows > p_->cfg.sliding_window && p_->cfg.retrieve_chunks > 0);
}

bool engine::prompt_tap_finish(int32_t slot, int32_t lane, int64_t pos0, int32_t cap_rows, void * stream0,
                               std::string & err) {
    if (!ready() || cap_rows <= 0) return true;
    impl & I = *p_;
    const int32_t l = lane & 1;
    if (l >= I.prompt_lanes) return fail(err, "dflash2: prompt_tap_finish lane not allocated");
    if (!I.lane_use_host[l]) {
        return inject_f16(slot, pos0, cap_rows, I.prompt_taps[l], stream0, err);
    }
    I.lane_use_host[l] = false;
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream0);
    const int32_t W  = I.cfg.sliding_window;
    const int32_t D  = I.cfg.hidden_size;
    const int32_t nt = static_cast<int32_t>(I.cfg.tap_layers.size());
    for (int32_t off = 0; off < cap_rows; off += W) {
        const int32_t n = std::min(W, cap_rows - off);
        for (int32_t ti = 0; ti < nt; ++ti) {
            if (!cu_ok(cudaMemcpyAsync(I.prompt_taps[l][ti],
                                       I.host_prompt_taps[l][ti] + static_cast<size_t>(off) * D,
                                       static_cast<size_t>(n) * D * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, s), "prompt_tap_finish H2D", err)) {
                return false;
            }
        }
        if (!inject_f16(slot, pos0 + off, n, I.prompt_taps[l], stream0, err)) {
            return false;
        }
    }
    return true;
}

bool engine::prompt_tap_s_f32(int32_t lane, int32_t tap_idx, int32_t dst_row, int32_t n_rows, const float * s_f32,
                              void * stream0, std::string & err) {
    if (!ready() || tap_idx < 0 || tap_idx >= n_taps() || n_rows <= 0) return true;
    impl & I = *p_;
    const int32_t l = lane & 1;
    if (l >= I.prompt_lanes) return fail(err, "dflash2: prompt_tap_s_f32 lane not allocated");
    const int32_t D = I.cfg.hidden_size;
    const int32_t W = I.cfg.sliding_window;
    const int32_t max_r = I.lane_use_host[l] ? k_prompt_tap_rows : W;
    if (dst_row < 0 || dst_row + n_rows > max_r) {
        return fail(err, "dflash2: prompt_tap_s_f32 row out of range");
    }
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream0);
    if (!I.lane_use_host[l]) {
        __half * dst = reinterpret_cast<__half *>(I.prompt_taps[l][tap_idx]) + static_cast<size_t>(dst_row) * D;
        k_hc_mean_full_to_f16<<<dim3((D + 255) / 256, n_rows), 256, 0, s>>>(s_f32, dst, n_rows, D);
        return cu_ok(cudaGetLastError(), "prompt_tap_s_f32", err);
    }
    for (int32_t off = 0; off < n_rows; off += W) {
        const int32_t n = std::min(W, n_rows - off);
        __half * tmp = reinterpret_cast<__half *>(I.prompt_taps[l][tap_idx]);
        k_hc_mean_full_to_f16<<<dim3((D + 255) / 256, n), 256, 0, s>>>(
            s_f32 + static_cast<size_t>(off) * 4 * D, tmp, n, D);
        if (!cu_ok(cudaMemcpyAsync(I.host_prompt_taps[l][tap_idx] + static_cast<size_t>(dst_row + off) * D,
                                   tmp, static_cast<size_t>(n) * D * sizeof(uint16_t),
                                   cudaMemcpyDeviceToHost, s), "prompt_tap_s_f32 D2H", err)) {
            return false;
        }
    }
    return cu_ok(cudaGetLastError(), "prompt_tap_s_f32", err);
}

bool engine::prompt_tap_mixed_f16(int32_t lane, int32_t tap_idx, int32_t dst_row, int32_t n_rows,
                                  const uint16_t * mixed16, void * stream0, std::string & err) {
    if (!ready() || tap_idx < 0 || tap_idx >= n_taps() || n_rows <= 0) return true;
    impl & I = *p_;
    const int32_t l = lane & 1;
    if (l >= I.prompt_lanes) return fail(err, "dflash2: prompt_tap_mixed_f16 lane not allocated");
    const int32_t D = I.cfg.hidden_size;
    const int32_t max_r = I.lane_use_host[l] ? k_prompt_tap_rows : I.cfg.sliding_window;
    if (dst_row < 0 || dst_row + n_rows > max_r) {
        return fail(err, "dflash2: prompt_tap_mixed_f16 row out of range");
    }
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream0);
    if (!I.lane_use_host[l]) {
        uint16_t * dst = I.prompt_taps[l][tap_idx] + static_cast<size_t>(dst_row) * D;
        return cu_ok(cudaMemcpyAsync(dst, mixed16, static_cast<size_t>(n_rows) * D * sizeof(uint16_t),
                                     cudaMemcpyDeviceToDevice, s), "prompt_tap_mixed_f16", err);
    }
    uint16_t * dst = I.host_prompt_taps[l][tap_idx] + static_cast<size_t>(dst_row) * D;
    return cu_ok(cudaMemcpyAsync(dst, mixed16, static_cast<size_t>(n_rows) * D * sizeof(uint16_t),
                                 cudaMemcpyDeviceToHost, s), "prompt_tap_mixed_f16 D2H", err);
}

bool engine::inject_from_records(int32_t slot, int64_t pos0, int32_t n_rows, void * stream0, void * stream1,
                                 std::string & err) {
    if (!ready() || n_rows <= 0) return true;
    impl & I = *p_;
    if (slot < 0 || slot >= I.n_slots || n_rows > max_rec_rows) {
        return fail(err, "dflash2: inject_from_records invalid slot or n_rows");
    }
    const int32_t D  = I.cfg.hidden_size;
    const int32_t F  = D / 2;
    const int32_t nt = static_cast<int32_t>(I.cfg.tap_layers.size());
    const auto & sk  = I.slots[static_cast<size_t>(slot)];
    cudaStream_t s0  = static_cast<cudaStream_t>(stream0);
    cudaStream_t s1  = static_cast<cudaStream_t>(stream1);
    const dim3 g_half((F + 255) / 256, n_rows);

    // Card 0 half
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;
    for (int32_t t = 0; t < nt; ++t) {
        k_hc_mean_half_from_rec<<<g_half, 256, 0, s0>>>(
            sk.rec_x[0][t], sk.rec_inj[0][t], sk.rec_out[0][t],
            I.d_tap_h0 + static_cast<size_t>(t) * n_rows * F, n_rows, F);
    }

    // Card 1 half + P2P copy to Card 0
    if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1", err)) return false;
    for (int32_t t = 0; t < nt; ++t) {
        k_hc_mean_half_from_rec<<<g_half, 256, 0, s1>>>(
            sk.rec_x[1][t], sk.rec_inj[1][t], sk.rec_out[1][t],
            I.d_tap_h1_c1 + static_cast<size_t>(t) * n_rows * F, n_rows, F);
    }
    const size_t half_bytes = static_cast<size_t>(nt) * n_rows * F * sizeof(float);
    if (I.dev1 == I.dev) {
        if (!cu_ok(cudaMemcpyAsync(I.d_tap_h1_c0, I.d_tap_h1_c1, half_bytes, cudaMemcpyDeviceToDevice, s1),
                   "tap h1 D2D", err)) return false;
    } else {
        if (!cu_ok(cudaMemcpyPeerAsync(I.d_tap_h1_c0, I.dev, I.d_tap_h1_c1, I.dev1, half_bytes, s1),
                   "tap h1 P2P", err)) return false;
    }
    if (!cu_ok(cudaEventRecord(I.ev_c1, s1), "ev_c1 record", err)) return false;

    // Card 0 waits for Card 1 P2P, interleaves [half0, half1] -> ws_feats_f16, injects into KV ring
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err) ||
        !cu_ok(cudaStreamWaitEvent(s0, I.ev_c1, 0), "s0 wait ev_c1", err)) {
        return false;
    }
    k_interleave_halves_to_f16<<<dim3((D + 255) / 256, n_rows, nt), 256, 0, s0>>>(
        I.d_tap_h0, I.d_tap_h1_c0, nt, n_rows, F, I.ws_feats_f16);
    return I.inject_common(slot, pos0, n_rows, s0, err);
}

bool engine::gather_full_embd_q8(const uint8_t * embd0, const uint8_t * embd1, int32_t tok, float * dst_dev0,
                                 void * stream0, void * stream1, std::string & err) {
    if (!ready()) return fail(err, "dflash2: not initialized");
    impl & I = *p_;
    const int32_t F = I.cfg.hidden_size / 2;
    cudaStream_t s0 = static_cast<cudaStream_t>(stream0);
    cudaStream_t s1 = static_cast<cudaStream_t>(stream1);
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err) ||
        !embed_gather_q8(embd0, tok, F, dst_dev0, s0, err)) {
        return false;
    }
    if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1", err) ||
        !embed_gather_q8(embd1, tok, F, I.d_embd_half1, s1, err)) {
        return false;
    }
    if (I.dev1 == I.dev) {
        if (!cu_ok(cudaMemcpyAsync(dst_dev0 + F, I.d_embd_half1, static_cast<size_t>(F) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s1), "embd h1 D2D", err)) return false;
    } else {
        if (!cu_ok(cudaMemcpyPeerAsync(dst_dev0 + F, I.dev, I.d_embd_half1, I.dev1,
                                       static_cast<size_t>(F) * sizeof(float), s1), "embd h1 P2P", err)) return false;
    }
    if (!cu_ok(cudaEventRecord(I.ev_c1, s1), "embd ev_c1", err) ||
        !cu_ok(cudaSetDevice(I.dev), "setDevice c0", err) ||
        !cu_ok(cudaStreamWaitEvent(s0, I.ev_c1, 0), "embd wait ev_c1", err)) {
        return false;
    }
    return true;
}

bool engine::select_tokens_sampled(int32_t anchor_tok, int32_t d_want, const float * hp_host,
                                   const float * top16_vals_host, const int32_t * top16_ids_host,
                                   float temp, float top_p, float min_p, uint64_t & rng_state,
                                   int32_t * prop_out, int32_t * q_ids_out, float * q_probs_out, int32_t * q_n_out) const {
    if (!ready() || d_want < 1 || anchor_tok < 0 || anchor_tok >= p_->cfg.vocab_size) {
        return false;
    }
    const impl & I = *p_;
    const int32_t R = I.cfg.selector_rank;
    const int32_t K = I.cfg.selector_top_k;
    const int32_t V = I.cfg.vocab_size;
    const uint16_t * A = I.pred_cb.data();
    const uint16_t * B = I.succ_cb.data();
    const float inv_t = (temp > 1e-6f) ? (1.0f / temp) : 1.0f;

    std::vector<float> cond(static_cast<size_t>(R));
    std::vector<float> scores(static_cast<size_t>(K));
    std::vector<float> probs(static_cast<size_t>(K));

    auto next_u01 = [&]() -> double {
        // xorshift64*
        uint64_t x = rng_state ? rng_state : 0x9e3779b97f4a7c15ULL;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        rng_state = x;
        return static_cast<double>((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    };

    int32_t pred = anchor_tok;
    for (int32_t i = 0; i < d_want; ++i) {
        const float * hpi = hp_host + static_cast<size_t>(i) * R;
        const uint16_t * a_row = A + static_cast<size_t>(pred) * R;
        for (int32_t r = 0; r < R; ++r) {
            cond[static_cast<size_t>(r)] = bf16_to_f32(a_row[r]) * hpi[r];
        }
        float max_sc = -FLT_MAX;
        for (int32_t k = 0; k < K; ++k) {
            const int32_t cid = top16_ids_host[static_cast<size_t>(i) * K + k];
            float dot = 0.0f;
            if (cid >= 0 && cid < V) {
                const uint16_t * b_row = B + static_cast<size_t>(cid) * R;
                for (int32_t r = 0; r < R; ++r) {
                    dot += bf16_to_f32(b_row[r]) * cond[static_cast<size_t>(r)];
                }
            }
            const float sc = top16_vals_host[static_cast<size_t>(i) * K + k] + dot;
            scores[static_cast<size_t>(k)] = sc;
            if (k == 0 || sc > max_sc) {
                max_sc = sc;
            }
        }
        std::vector<int32_t> ord(static_cast<size_t>(K));
        for (int32_t k = 0; k < K; ++k) ord[static_cast<size_t>(k)] = k;
        std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
            return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
        });
        double sum = 0.0;
        for (int32_t k = 0; k < K; ++k) {
            const int32_t idx = ord[static_cast<size_t>(k)];
            const double w = std::exp(static_cast<double>((scores[static_cast<size_t>(idx)] - max_sc) * inv_t));
            probs[static_cast<size_t>(k)] = static_cast<float>(w);
            sum += w;
        }
        const float inv_sum0 = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
        for (int32_t k = 0; k < K; ++k) probs[static_cast<size_t>(k)] *= inv_sum0;

        // Apply min_p and top_p nucleus filtering so proposal support matches target sampler
        const float p_max = probs[0];
        int32_t n_keep = 0;
        float cum = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
            if (n_keep > 0 && min_p > 0.0f && probs[static_cast<size_t>(k)] < min_p * p_max) break;
            ++n_keep;
            cum += probs[static_cast<size_t>(k)];
            if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
        }
        if (n_keep < 1) n_keep = 1;
        const float renorm = (cum > 0.0f) ? (1.0f / cum) : 1.0f;
        for (int32_t k = 0; k < n_keep; ++k) {
            probs[static_cast<size_t>(k)] *= renorm;
            if (q_ids_out)   q_ids_out[static_cast<size_t>(i) * K + k]   = top16_ids_host[static_cast<size_t>(i) * K + ord[static_cast<size_t>(k)]];
            if (q_probs_out) q_probs_out[static_cast<size_t>(i) * K + k] = probs[static_cast<size_t>(k)];
        }
        if (q_n_out) q_n_out[i] = n_keep;
        double u = next_u01();
        int32_t pick_ord = 0;
        for (int32_t k = 0; k < n_keep; ++k) {
            u -= static_cast<double>(probs[static_cast<size_t>(k)]);
            if (u < 0.0) {
                pick_ord = k;
                break;
            }
        }
        pred = top16_ids_host[static_cast<size_t>(i) * K + ord[static_cast<size_t>(pick_ord)]];
        prop_out[i] = pred;
    }
    return true;
}

void engine::merge_top_k(int32_t d_want, int32_t k,
                         const float * v0, const int32_t * id0,
                         const float * v1, const int32_t * id1,
                         float * out_v, int32_t * out_id) {
    struct cand { float v; int32_t id; };
    std::vector<cand> all(static_cast<size_t>(2 * k));
    for (int32_t i = 0; i < d_want; ++i) {
        for (int32_t j = 0; j < k; ++j) {
            all[static_cast<size_t>(j)]     = { v0[static_cast<size_t>(i) * k + j], id0[static_cast<size_t>(i) * k + j] };
            all[static_cast<size_t>(k + j)] = { v1[static_cast<size_t>(i) * k + j], id1[static_cast<size_t>(i) * k + j] };
        }
        std::sort(all.begin(), all.end(), [](const cand & a, const cand & b) {
            if (std::isnan(b.v)) return !std::isnan(a.v);
            if (std::isnan(a.v)) return false;
            return (a.v > b.v) || (a.v == b.v && a.id < b.id);
        });
        for (int32_t j = 0; j < k; ++j) {
            out_v[static_cast<size_t>(i) * k + j]  = all[static_cast<size_t>(j)].v;
            out_id[static_cast<size_t>(i) * k + j] = all[static_cast<size_t>(j)].id;
        }
    }
}

bool engine::top16_reduce(const float * logits, int32_t rows, int32_t n_cols, int32_t id_offset,
                          float * out_vals_dev, int32_t * out_ids_dev, void * stream, std::string & err) {
    // Per-device small static scratch (64 * 16 * 8 = 8 KiB * max_rows = 64 KiB)
    struct scratch_t { float * pv = nullptr; int32_t * pi = nullptr; int32_t cap = 0; };
    static scratch_t sc[8];
    int dev = 0;
    if (!cu_ok(cudaGetDevice(&dev), "getDevice", err)) return false;
    scratch_t & s = sc[dev & 7];
    if (s.cap < rows) {
        if (s.pv) (void) cudaFree(s.pv);
        if (s.pi) (void) cudaFree(s.pi);
        const int32_t cap = std::max(rows, 8);
        if (!cu_ok(cudaMalloc(&s.pv, static_cast<size_t>(cap) * kTop16Parts * 16 * sizeof(float)), "top16 pv", err) ||
            !cu_ok(cudaMalloc(&s.pi, static_cast<size_t>(cap) * kTop16Parts * 16 * sizeof(int32_t)), "top16 pi", err)) {
            return false;
        }
        s.cap = cap;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    static const bool use_ref = [] {
        const char * e = std::getenv("CHINOOK_DFLASH2_TOP16_REF");
        return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
    }();
    if (use_ref) {
        k_top16_stage1_ref<<<dim3(kTop16Parts, rows), 256, 0, cs>>>(logits, rows, n_cols, id_offset, s.pv, s.pi);
        k_top16_stage2_ref<<<rows, 256, 0, cs>>>(s.pv, s.pi, rows, out_vals_dev, out_ids_dev);
    } else {
        const int32_t chunk = (n_cols + kTop16Parts - 1) / kTop16Parts;
        if (chunk <= kTop16Cache * kTop16Threads) {
            k_top16_stage1<true><<<dim3(kTop16Parts, rows), kTop16Threads, 0, cs>>>(logits, rows, n_cols, id_offset,
                                                                                   s.pv, s.pi);
        } else {
            k_top16_stage1<false><<<dim3(kTop16Parts, rows), kTop16Threads, 0, cs>>>(logits, rows, n_cols, id_offset,
                                                                                    s.pv, s.pi);
        }
        k_top16_stage2<<<rows, kTop16Threads, 0, cs>>>(s.pv, s.pi, rows, out_vals_dev, out_ids_dev);
    }
    return cu_ok(cudaGetLastError(), "top16_reduce", err);
}

bool engine::embed_gather_q8(const uint8_t * table_q8, int32_t tok, int32_t n_own, float * dst_f32,
                             void * stream, std::string & err) {
    k_embed_gather_q8<<<(n_own + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        table_q8, tok, n_own, dst_f32);
    return cu_ok(cudaGetLastError(), "embed_gather_q8", err);
}

} // namespace fn::dflash2
