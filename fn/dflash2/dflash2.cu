// Native CUDA/HIP DFlash2 parallel speculative drafter for FNFL (Qwen4-35B-A3B-Dflash2, Qwen3.8-27B-DFlash2, ...).
// Every geometry comes from config.json; kernels assume head_dim = 128, conv_kernel = 2, GQA group <= 8, wave/warp 32.

#include "fn/dflash2/dflash2.h"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/kernels/samp/samp.h"
#include "fn/qwen35/qwen35_host_embd.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "fn/kernels/common/load_2al.cuh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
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

bool env_flag_default_on(const char * name) {
    const char * e = std::getenv(name);
    if (e == nullptr || *e == '\0') return true;
    std::string v(e);
    for (char & ch : v) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return !(v == "0" || v == "off" || v == "false" || v == "no");
}

bool env_flag_default_off(const char * name) {
    const char * e = std::getenv(name);
    if (e == nullptr || *e == '\0') return false;
    std::string v(e);
    for (char & ch : v) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    return (v == "1" || v == "on" || v == "true" || v == "yes");
}

bool joint_batch_enabled() {
#if defined(FNFL_HIP) || defined(FNFL_PASCAL)
    static const bool on = env_flag_default_off("CHINOOK_DFLASH2_JOINT_BATCH");
#else
    static const bool on = env_flag_default_on("CHINOOK_DFLASH2_JOINT_BATCH");
#endif
    return on;
}

int64_t env_int64(const char * name, int64_t def) {
    const char * e = std::getenv(name);
    if (e == nullptr || *e == '\0') return def;
    char * end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    return (end != e) ? static_cast<int64_t>(v) : def;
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
    bool consume_null() {
        ws();
        if (i + 4 <= s.size() && s.compare(i, 4, "null") == 0) {
            i += 4;
            return true;
        }
        return false;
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
            else if (k == "sliding_window") { if (!j.consume_null()) cfg.sliding_window = static_cast<int32_t>(j.num()); }
            else if (k == "block_size") cfg.block_size = static_cast<int32_t>(j.num());
            else if (k == "rms_norm_eps") cfg.rms_eps = static_cast<float>(j.num());
            else if (k == "rope_theta") { if (!j.consume_null()) cfg.rope_theta = static_cast<float>(j.num()); }
            else if (k == "num_target_layers") { if (!j.consume_null()) cfg.num_target_layers = static_cast<int32_t>(j.num()); }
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

// RMSNorm: F32 in -> F32 and/or FP16 out (one block of 256 threads per row; supports in-place x == out_f32)
__global__ void k_rms_norm_f32(const float * x, const float * __restrict__ w,
                               float * out_f32, __half * __restrict__ out_f16,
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
// dyn: [B, 2, 2, n_groups] F32; base: [2, 2, D] F32; side: 0 or 1; B_slot > 0 isolates per-slot conv boundaries.
__global__ void k_dflash2_conv(const float * __restrict__ x, const float * __restrict__ dyn,
                               const float * __restrict__ base, float * __restrict__ out_f32,
                               __half * __restrict__ out_f16,
                               int32_t B, int32_t D, int32_t group_size, int32_t side, bool add_to_out = false,
                               int32_t B_slot = 0) {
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
    const int32_t t_local = (B_slot > 0) ? (t % B_slot) : t;
    if (t_local > 0) {
        acc += (b1[c] + d1) * x[static_cast<size_t>(t - 1) * D + c];
    }
    if (out_f32) { if (add_to_out) out_f32[static_cast<size_t>(t) * D + c] += acc; else out_f32[static_cast<size_t>(t) * D + c] = acc; }
    if (out_f16) out_f16[static_cast<size_t>(t) * D + c] = __float2half(acc);
}

// Fused conv(side=1, residual add into h_io) + next sublayer RMSNorm -> out_x (F32) & out_x16 (FP16).
// Eliminates 9 kernel launches and 9 full ws_h global round-trips per 5-layer draft; bitwise equivalent to running
// k_dflash2_conv(side=1, add_to_out=true) followed by k_rms_norm_f32.
__global__ void __launch_bounds__(256)
k_dflash2_conv1_add_rms_norm(const float * __restrict__ x, const float * __restrict__ dyn,
                             const float * __restrict__ base, float * __restrict__ h_io,
                             const float * __restrict__ norm_w,
                             float * __restrict__ out_x, __half * __restrict__ out_x16,
                             int32_t B, int32_t D, int32_t group_size, float eps, int32_t B_slot = 0) {
    const int32_t t = blockIdx.x;
    if (t >= B) return;
    const int32_t tid      = threadIdx.x;
    const int32_t n_groups = D / group_size;
    const float * b0       = base + static_cast<size_t>(2) * D; // side=1, tap=0
    const float * b1       = base + static_cast<size_t>(3) * D; // side=1, tap=1
    const float * dyn0     = dyn + ((static_cast<size_t>(t) * 2 + 1) * 2 + 0) * n_groups;
    const float * dyn1     = dyn + ((static_cast<size_t>(t) * 2 + 1) * 2 + 1) * n_groups;
    const float * xt       = x + static_cast<size_t>(t) * D;
    const int32_t t_local  = (B_slot > 0) ? (t % B_slot) : t;
    const float * xp       = (t_local > 0) ? (x + static_cast<size_t>(t - 1) * D) : nullptr;
    float       * ht       = h_io + static_cast<size_t>(t) * D;

    float h_reg[8];
    float ss = 0.0f;
    int32_t ri = 0;
    for (int32_t c = tid; c < D; c += 256, ++ri) {
        const int32_t grp = c / group_size;
        float acc = (b0[c] + dyn0[grp]) * xt[c];
        if (xp != nullptr) {
            acc += (b1[c] + dyn1[grp]) * xp[c];
        }
        const float hv = ht[c] + acc;
        ht[c] = hv;
        if (ri < 8) h_reg[ri] = hv;
        ss += hv * hv;
    }
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float sm[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float sum = lane < 8 ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) sm[0] = rsqrtf(sum / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    float  * ox  = out_x   + static_cast<size_t>(t) * D;
    __half * oxh = out_x16 + static_cast<size_t>(t) * D;
    ri = 0;
    for (int32_t c = tid; c < D; c += 256, ++ri) {
        const float hv = (ri < 8) ? h_reg[ri] : ht[c];
        const float y  = hv * inv * norm_w[c];
        ox[c]  = y;
        oxh[c] = __float2half(y);
    }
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
    __shared__ float s_cs[64];
    __shared__ float s_sn[64];
    const int warp = d >> 5;
    const int lane = d & 31;
    if (lane == 0) sm[warp] = ss;
    if (d < 64) {
        const int64_t p0 = pos0_dev ? *pos0_dev : pos0;
        const double angle = static_cast<double>(p0 + r) * static_cast<double>(inv_freq[d]);
        double sn_d = 0.0, cs_d = 0.0;
        sincos(angle, &sn_d, &cs_d);
        s_cs[d] = static_cast<float>(cs_d);
        s_sn[d] = static_cast<float>(sn_d);
    }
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
    const float cs = s_cs[j];
    const float sn = s_sn[j];
    const float x0 = xn[j];
    const float x1 = xn[j + 64];
    const float y = (d < 64) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    if (out_f32) out_f32[base + d] = y;
    if (out_f16) out_f16[base + d] = __float2half(y);
}

// Fused Q+K per-head RMSNorm + NeoX RoPE in one launch: Grid (n_q + n_kv, rows), Block 128.
// On Qwen4 (16+2=18 heads, B=8) launches 144 CTAs = 2 exact waves on 72 SMs instead of 128 + 16.
__global__ void k_head_norm_rope_qk(const float * __restrict__ in_q, const float * __restrict__ w_q,
                                    float * __restrict__ out_q,
                                    const float * __restrict__ in_k, const float * __restrict__ w_k,
                                    float * __restrict__ out_k,
                                    const float * __restrict__ inv_freq,
                                    int32_t rows, int32_t n_q, int32_t n_kv, int64_t pos0, float eps,
                                    const int64_t * pos0_dev = nullptr) {
    const int32_t hb = blockIdx.x;
    const int32_t r  = blockIdx.y;
    const int32_t d  = threadIdx.x;
    if (hb >= n_q + n_kv || r >= rows || d >= 128) return;
    const bool    is_k    = (hb >= n_q);
    const int32_t h       = is_k ? (hb - n_q) : hb;
    const int32_t n_heads = is_k ? n_kv : n_q;
    const float * in      = is_k ? in_k : in_q;
    const float * w       = is_k ? w_k  : w_q;
    float       * out     = is_k ? out_k : out_q;
    const size_t base = (static_cast<size_t>(r) * n_heads + h) * 128;
    const float v = in[base + d];
    float ss = v * v;
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float sm[4];
    __shared__ float xn[128];
    __shared__ float s_cs[64];
    __shared__ float s_sn[64];
    const int warp = d >> 5;
    const int lane = d & 31;
    if (lane == 0) sm[warp] = ss;
    if (d < 64) {
        const int64_t p0 = pos0_dev ? *pos0_dev : pos0;
        const double angle = static_cast<double>(p0 + r) * static_cast<double>(inv_freq[d]);
        double sn_d = 0.0, cs_d = 0.0;
        sincos(angle, &sn_d, &cs_d);
        s_cs[d] = static_cast<float>(cs_d);
        s_sn[d] = static_cast<float>(sn_d);
    }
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
    const float cs = s_cs[j];
    const float sn = s_sn[j];
    const float x0 = xn[j];
    const float x1 = xn[j + 64];
    out[base + d] = (d < 64) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
}

constexpr int32_t kMaxJointSlots = 4;
struct slot_pos4 {
    int64_t p[kMaxJointSlots];
};
struct slot_tok4 {
    int32_t tok[kMaxJointSlots];
};
struct multi_attn_slots {
    const __half  * k_ring[kMaxJointSlots];
    const __half  * v_ring[kMaxJointSlots];
    const int64_t * pos_ring[kMaxJointSlots];
    const __half  * far_k16[kMaxJointSlots];
    const __half  * far_v16[kMaxJointSlots];
    const int8_t  * far_valid[kMaxJointSlots];
    const int32_t * far_nsel[kMaxJointSlots];
    int64_t         pos0[kMaxJointSlots];
};

// Multi-slot fused Q+K per-head RMSNorm + NeoX RoPE on [nm * B_slot, n_q + n_kv, 128] with independent per-slot pos0.
__global__ void k_head_norm_rope_qk_multi(const float * __restrict__ in_q, const float * __restrict__ w_q,
                                          float * __restrict__ out_q,
                                          const float * __restrict__ in_k, const float * __restrict__ w_k,
                                          float * __restrict__ out_k,
                                          const float * __restrict__ inv_freq,
                                          int32_t rows, int32_t B_slot, int32_t n_q, int32_t n_kv,
                                          slot_pos4 sp, float eps) {
    const int32_t hb = blockIdx.x;
    const int32_t r  = blockIdx.y;
    const int32_t d  = threadIdx.x;
    if (hb >= n_q + n_kv || r >= rows || d >= 128) return;
    const bool    is_k    = (hb >= n_q);
    const int32_t h       = is_k ? (hb - n_q) : hb;
    const int32_t n_heads = is_k ? n_kv : n_q;
    const float * in      = is_k ? in_k : in_q;
    const float * w       = is_k ? w_k  : w_q;
    float       * out     = is_k ? out_k : out_q;
    const size_t base = (static_cast<size_t>(r) * n_heads + h) * 128;
    const float v = in[base + d];
    float ss = v * v;
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float sm[4];
    __shared__ float xn[128];
    __shared__ float s_cs[64];
    __shared__ float s_sn[64];
    const int warp = d >> 5;
    const int lane = d & 31;
    if (lane == 0) sm[warp] = ss;
    if (d < 64) {
        const int32_t s_idx = r / B_slot;
        const int32_t r_loc = r - s_idx * B_slot;
        const double angle = static_cast<double>(sp.p[s_idx] + r_loc) * static_cast<double>(inv_freq[d]);
        double sn_d = 0.0, cs_d = 0.0;
        sincos(angle, &sn_d, &cs_d);
        s_cs[d] = static_cast<float>(cs_d);
        s_sn[d] = static_cast<float>(sn_d);
    }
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
    const float cs = s_cs[j];
    const float sn = s_sn[j];
    const float x0 = xn[j];
    const float x1 = xn[j + 64];
    out[base + d] = (d < 64) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
}

// Batched Q8_0 half-embedding gather for nm slots into contiguous [nm][n_own] F32.
__global__ void k_embed_gather_q8_multi(const uint8_t * __restrict__ table, slot_tok4 toks, int32_t nm,
                                        int32_t n_own, float * __restrict__ dst) {
    const int32_t s = blockIdx.y;
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= nm || c >= n_own) return;
    const int32_t tok = toks.tok[s];
    const int32_t n_blk = n_own / 32;
    const int32_t b = c / 32;
    const int32_t j = c & 31;
    const uint8_t * blk = table + (static_cast<size_t>(tok) * n_blk + b) * 34;
    uint16_t dh = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    const float d = __half2float(*reinterpret_cast<const __half *>(&dh));
    const int8_t q = static_cast<int8_t>(blk[2 + j]);
    dst[static_cast<size_t>(s) * n_own + c] = d * static_cast<float>(q);
}

// Fill [nm * B_slot][D] block input: slot s row 0 = [h0[s], h1[s]], rows 1..B_slot-1 = mask.
__global__ void k_fill_block_embd_multi(const float * __restrict__ h0, const float * __restrict__ h1,
                                        const float * __restrict__ mask, float * __restrict__ dst,
                                        int32_t nm, int32_t B_slot, int32_t D) {
    const int32_t r = blockIdx.y;
    const int32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= nm * B_slot || c >= D) return;
    const int32_t s_idx = r / B_slot;
    const int32_t b_loc = r - s_idx * B_slot;
    const int32_t F     = D >> 1;
    float val;
    if (b_loc == 0) {
        val = (c < F) ? h0[static_cast<size_t>(s_idx) * F + c]
                      : h1[static_cast<size_t>(s_idx) * F + (c - F)];
    } else {
        val = mask[c];
    }
    dst[static_cast<size_t>(r) * D + c] = val;
}

// Final RMSNorm extracting rows [s * B_slot + 1 .. s * B_slot + dd] for all nm slots into [nm * dd][D].
__global__ void k_rms_norm_f32_slots(const float * __restrict__ x, const float * __restrict__ w,
                                     float * __restrict__ out_f32, __half * __restrict__ out_f16,
                                     int32_t nm, int32_t dd, int32_t B_slot, int32_t D, float eps) {
    const int32_t idx = blockIdx.x;
    if (idx >= nm * dd) return;
    const int32_t s_idx   = idx / dd;
    const int32_t j       = idx - s_idx * dd;
    const int32_t src_row = s_idx * B_slot + 1 + j;
    const float * xr      = x + static_cast<size_t>(src_row) * D;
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
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < static_cast<int>(blockDim.x >> 5) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) sm[0] = rsqrtf(t / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    float  * of = out_f32 ? out_f32 + static_cast<size_t>(idx) * D : nullptr;
    __half * oh = out_f16 ? out_f16 + static_cast<size_t>(idx) * D : nullptr;
    for (int32_t c = threadIdx.x; c < D; c += blockDim.x) {
        const float y = xr[c] * inv * w[c];
        if (of) of[c] = y;
        if (oh) oh[c] = __float2half(y);
    }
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

// Fused Q/K/V small-N FP16xFP16->F32 GEMM: bit-identical to three k_gemm_f16_smalln launches,
// eliminates 2 launches/layer and packs the smaller K/V grids into the Q wave. Requires MQ, MKV % 8 == 0.
template <int N_STATIC>
__global__ void k_gemm_f16_qkv_smalln(const __half * __restrict__ Wq,
                                      const __half * __restrict__ Wk,
                                      const __half * __restrict__ Wv,
                                      const __half * __restrict__ X_nk,
                                      float * __restrict__ Yq,
                                      float * __restrict__ Yk,
                                      float * __restrict__ Yv,
                                      int32_t MQ, int32_t MKV, int32_t N_dyn, int32_t K) {
    const int32_t N     = (N_STATIC > 0) ? N_STATIC : N_dyn;
    const int32_t warp  = threadIdx.x >> 5;
    const int32_t lane  = threadIdx.x & 31;
    const int32_t m_all = (blockIdx.x * 4 + warp) * 2;
    const __half * W_mk;
    float * Y_nm;
    int32_t M_out, m0;
    if (m_all < MQ) {
        W_mk = Wq; Y_nm = Yq; M_out = MQ; m0 = m_all;
    } else if (m_all < MQ + MKV) {
        W_mk = Wk; Y_nm = Yk; M_out = MKV; m0 = m_all - MQ;
    } else {
        W_mk = Wv; Y_nm = Yv; M_out = MKV; m0 = m_all - MQ - MKV;
    }
    if (m0 >= M_out) return;

    const int32_t K8 = K >> 3;
    const uint4 * W0 = reinterpret_cast<const uint4 *>(W_mk + static_cast<size_t>(m0) * K);
    const uint4 * W1 = reinterpret_cast<const uint4 *>(W_mk + static_cast<size_t>(m0 + 1) * K);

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

        const uint4 wv1 = W1[k8];
        const __half2 * wh1 = reinterpret_cast<const __half2 *>(&wv1);
        const float2 b0 = __half22float2(wh1[0]);
        const float2 b1 = __half22float2(wh1[1]);
        const float2 b2 = __half22float2(wh1[2]);
        const float2 b3 = __half22float2(wh1[3]);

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

    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        if (n >= N) break;
        float v0 = acc0[n];
        for (int off = 16; off > 0; off >>= 1) v0 += __shfl_xor_sync(0xffffffffu, v0, off);
        if (lane == 0) Y_nm[static_cast<size_t>(n) * M_out + m0] = v0;
        float v1 = acc1[n];
        for (int off = 16; off > 0; off >>= 1) v1 += __shfl_xor_sync(0xffffffffu, v1, off);
        if (lane == 0) Y_nm[static_cast<size_t>(n) * M_out + m0 + 1] = v1;
    }
}

// Fused all-layer inject K/V small-N FP16xFP16->F32 GEMM: computes all 2*L layer k_proj/v_proj matrices sharing one
// ws_inj_h16 input in a single full-GPU launch (bit-identical to 2*L k_gemm_f16_smalln launches).
constexpr int32_t kInjMaxMat = 16;
struct inj_kv_ptrs {
    const __half * w[kInjMaxMat];
};

template <int N_STATIC>
__global__ void k_gemm_f16_inj_kv_all(inj_kv_ptrs wp, const __half * __restrict__ X_nk,
                                      float * __restrict__ Y_all,
                                      int32_t n_mats, int32_t M_each, int32_t N_dyn, int32_t K) {
    const int32_t N     = (N_STATIC > 0) ? N_STATIC : N_dyn;
    const int32_t warp  = threadIdx.x >> 5;
    const int32_t lane  = threadIdx.x & 31;
    const int32_t m_all = (blockIdx.x * 4 + warp) * 2;
    const int32_t mi    = m_all / M_each;
    const int32_t m0    = m_all - mi * M_each;
    if (mi >= n_mats || m0 >= M_each) return;

    const __half * W_mk = wp.w[mi];
    float * Y_nm        = Y_all + static_cast<size_t>(mi) * N * M_each;
    const int32_t K8    = K >> 3;
    const uint4 * W0    = reinterpret_cast<const uint4 *>(W_mk + static_cast<size_t>(m0) * K);
    const uint4 * W1    = reinterpret_cast<const uint4 *>(W_mk + static_cast<size_t>(m0 + 1) * K);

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

        const uint4 wv1 = W1[k8];
        const __half2 * wh1 = reinterpret_cast<const __half2 *>(&wv1);
        const float2 b0 = __half22float2(wh1[0]);
        const float2 b1 = __half22float2(wh1[1]);
        const float2 b2 = __half22float2(wh1[2]);
        const float2 b3 = __half22float2(wh1[3]);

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

    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        if (n >= N) break;
        float v0 = acc0[n];
        for (int off = 16; off > 0; off >>= 1) v0 += __shfl_xor_sync(0xffffffffu, v0, off);
        if (lane == 0) Y_nm[static_cast<size_t>(n) * M_each + m0] = v0;
        float v1 = acc1[n];
        for (int off = 16; off > 0; off >>= 1) v1 += __shfl_xor_sync(0xffffffffu, v1, off);
        if (lane == 0) Y_nm[static_cast<size_t>(n) * M_each + m0 + 1] = v1;
    }
}

// Fused Gate + Up + SiLU->FP16 small-N GEMM: 1 output row per warp (reading gate row m and up row m),
// bit-identical to k_gemm_f16_smalln(gate) + k_gemm_f16_smalln(up) + k_silu_mul_to_f16 while avoiding
// ws_gate/ws_up global traffic and 2 kernel launches per layer.
template <int N_STATIC>
__global__ void k_gemm_f16_glu_smalln(const __half * __restrict__ Wg,
                                      const __half * __restrict__ Wu,
                                      const __half * __restrict__ X_nk,
                                      __half * __restrict__ act16,
                                      int32_t M, int32_t N_dyn, int32_t K) {
    const int32_t N    = (N_STATIC > 0) ? N_STATIC : N_dyn;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t m    = blockIdx.x * 4 + warp;
    if (m >= M) return;

    const int32_t K8 = K >> 3;
    const uint4 * W0 = reinterpret_cast<const uint4 *>(Wg + static_cast<size_t>(m) * K);
    const uint4 * W1 = reinterpret_cast<const uint4 *>(Wu + static_cast<size_t>(m) * K);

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

        const uint4 wv1 = W1[k8];
        const __half2 * wh1 = reinterpret_cast<const __half2 *>(&wv1);
        const float2 b0 = __half22float2(wh1[0]);
        const float2 b1 = __half22float2(wh1[1]);
        const float2 b2 = __half22float2(wh1[2]);
        const float2 b3 = __half22float2(wh1[3]);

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

    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        if (n >= N) break;
        float g = acc0[n];
        for (int off = 16; off > 0; off >>= 1) g += __shfl_xor_sync(0xffffffffu, g, off);
        float u = acc1[n];
        for (int off = 16; off > 0; off >>= 1) u += __shfl_xor_sync(0xffffffffu, u, off);
        if (lane == 0) {
            const float s = g / (1.0f + expf(-g));
            act16[static_cast<size_t>(n) * M + m] = __float2half(s * u);
        }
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

// Quantize activations X [N][K] FP16 -> int8 [N][K] + F32 per-32 scales [N][K/32] + optional per-32 d*sum(q).
// K % 32 == 0: every row and block start is 64-byte (X) / 32-byte (xq) aligned.
__global__ void k_quant_x_q8(const __half * __restrict__ X, int8_t * __restrict__ xq, float * __restrict__ xs,
                             float * __restrict__ xsum, int32_t N, int32_t K) {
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
    int32_t  qsum = 0;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
        uint32_t p = 0;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            int32_t q = __float2int_rn(v[k * 4 + j] * id);
            q = max(-127, min(127, q));
            qsum += q;
            p |= (static_cast<uint32_t>(q) & 0xffu) << (8 * j);
        }
        pk[k] = p;
    }
    uint4 * dst = reinterpret_cast<uint4 *>(xq + static_cast<size_t>(n) * K + static_cast<size_t>(b) * kQ8Block);
    dst[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    dst[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
    xs[static_cast<size_t>(n) * nb + b] = d;
    if (xsum != nullptr) {
        xsum[static_cast<size_t>(n) * nb + b] = d * static_cast<float>(qsum);
    }
}

// Single-weight-read Q8 x Q8 -> F32 GEMM/GLU for N = 9..16 (stages 16x1024 int8 + scales = 18 KiB in LDS).
constexpr int32_t kQ8Tile16 = 1024;

template <int R, bool GLU>
__global__ void __launch_bounds__(256)
k_gemm_q8_smalln_b16(const int8_t * __restrict__ Wa, const __half * __restrict__ Sa,
                     const int8_t * __restrict__ Wb, const __half * __restrict__ Sb,
                     const int8_t * __restrict__ Xq, const float * __restrict__ Xs,
                     float * __restrict__ Y_nm, __half * __restrict__ A_nm, int32_t M, int32_t N, int32_t K) {
    constexpr int RM   = GLU ? R / 2 : R;
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t m0   = (blockIdx.x * 8 + warp) * RM;
    const int32_t nb   = K / kQ8Block;
    __shared__ int4  x_lds[16 * (kQ8Tile16 / 16)];
    __shared__ float xs_lds[16 * (kQ8Tile16 / kQ8Block)];

    const int8_t * wr[R];
    const __half * sr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int  m = min(m0 + (r % RM), M - 1);
        const bool b = GLU && r >= RM;
        wr[r] = (b ? Wb : Wa) + static_cast<size_t>(m) * K;
        sr[r] = (b ? Sb : Sa) + static_cast<size_t>(m) * nb;
    }
    float acc[R][16];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int n = 0; n < 16; ++n) acc[r][n] = 0.0f;
    }

    for (int32_t kt0 = 0; kt0 < K; kt0 += kQ8Tile16) {
        const int32_t tl  = min(kQ8Tile16, K - kt0);
        const int32_t c16 = tl / 16;
        const int32_t c32 = tl / kQ8Block;
        __syncthreads();
        for (int32_t i = threadIdx.x; i < N * c16; i += 256) {
            const int32_t n = i / c16;
            const int32_t j = i - n * c16;
            x_lds[n * (kQ8Tile16 / 16) + j] = *reinterpret_cast<const int4 *>(Xq + static_cast<size_t>(n) * K + kt0 + j * 16);
        }
        for (int32_t i = threadIdx.x; i < N * c32; i += 256) {
            const int32_t n = i / c32;
            const int32_t j = i - n * c32;
            xs_lds[n * (kQ8Tile16 / kQ8Block) + j] = Xs[static_cast<size_t>(n) * nb + kt0 / kQ8Block + j];
        }
        __syncthreads();
        if (lane < c32) {
            const int32_t kb = kt0 / kQ8Block + lane;
            int4  w0[R], w1[R];
            float s[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int4 * p = reinterpret_cast<const int4 *>(wr[r] + static_cast<size_t>(kb) * kQ8Block);
                w0[r] = p[0];
                w1[r] = p[1];
                s[r]  = __half2float(sr[r][kb]);
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                if (n >= N) break;
                const int4  x0 = x_lds[n * (kQ8Tile16 / 16) + lane * 2];
                const int4  x1 = x_lds[n * (kQ8Tile16 / 16) + lane * 2 + 1];
                const float xs = xs_lds[n * (kQ8Tile16 / kQ8Block) + lane];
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
    for (int r = 0; r < RM; ++r) {
        const int32_t m = m0 + r;
        for (int n = 0; n < N; ++n) {
            float va = acc[r][n];
            for (int off = 16; off > 0; off >>= 1) va += __shfl_xor_sync(0xffffffffu, va, off);
            if constexpr (GLU) {
                float vb = acc[r + RM][n];
                for (int off = 16; off > 0; off >>= 1) vb += __shfl_xor_sync(0xffffffffu, vb, off);
                if (lane == 0 && m < M) {
                    A_nm[static_cast<size_t>(n) * M + m] = __float2half((va / (1.0f + expf(-va))) * vb);
                }
            } else {
                if (lane == 0 && m < M) {
                    Y_nm[static_cast<size_t>(n) * M + m] = va;
                }
            }
        }
    }
}

// Native GGUF Q4_K (144 B / 256 weights) single-weight-read small-N (1..16) GEMM & fused SwiGLU.
// 4 warps per block, 1 output row per warp (GLU: 1 gate+up pair per warp). Reads each Q4_K superblock ONCE for all N rows!
__device__ __forceinline__ void df_decode_k4_scales(uint32_t s_lo, uint32_t s_mid, uint32_t s_hi, int32_t chunk,
                                                    int32_t sh0, int32_t sh1, uint32_t & s0, uint32_t & m0,
                                                    uint32_t & s1, uint32_t & m1) {
    if (chunk < 2) {
        s0 = (s_lo >> (8 * sh0)) & 63u;
        m0 = (s_mid >> (8 * sh0)) & 63u;
        s1 = (s_lo >> (8 * sh1)) & 63u;
        m1 = (s_mid >> (8 * sh1)) & 63u;
    } else {
        const int32_t j0 = sh0 - 4, j1 = sh1 - 4;
        s0 = ((s_hi >> (8 * j0)) & 0xFu) | (((s_lo >> (8 * j0 + 6)) & 3u) << 4);
        m0 = ((s_hi >> (8 * j0 + 4)) & 0xFu) | (((s_mid >> (8 * j0 + 6)) & 3u) << 4);
        s1 = ((s_hi >> (8 * j1)) & 0xFu) | (((s_lo >> (8 * j1 + 6)) & 3u) << 4);
        m1 = ((s_hi >> (8 * j1 + 4)) & 0xFu) | (((s_mid >> (8 * j1 + 6)) & 3u) << 4);
    }
}

template <int MAXN, bool GLU>
__global__ void __launch_bounds__(256)
k_gemm_q4k_smalln(const uint8_t * __restrict__ Wa, const uint8_t * __restrict__ Wb,
                  const int8_t * __restrict__ Xq, const float * __restrict__ Xs, const float * __restrict__ Xsum,
                  float * __restrict__ Y_nm, __half * __restrict__ A_nm, int32_t M, int32_t N, int32_t K) {
    __shared__ uint2 s_xq[MAXN][16][4];
    __shared__ float s_xs[MAXN][16];
    __shared__ float s_xsum[MAXN][16];

    const int32_t tid   = threadIdx.x;
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t m0    = GLU ? (blockIdx.x * 8 + warp) : ((blockIdx.x * 8 + warp) * 2);
    const bool    v0    = (m0 < M);
    const bool    v1    = GLU ? v0 : (m0 + 1 < M);

    const int32_t nsb   = K >> 8;
    const int32_t nb    = K >> 5;
    const int32_t rb    = nsb * 144;
    const int32_t sub   = lane & 15;
    const int32_t chunk = sub >> 2;
    const int32_t i2    = sub & 3;
    const int32_t sh0   = 2 * chunk;
    const int32_t sh1   = 2 * chunk + 1;
    const int32_t half  = lane >> 4;
    const int32_t kb0   = (half << 3) + sh0;
    const float   m_w   = (i2 == 0) ? -1.0f : 0.0f;

    const uint8_t * row_a = v0 ? (Wa + static_cast<size_t>(m0) * rb) : nullptr;
    const uint8_t * row_b = GLU ? (v0 ? (Wb + static_cast<size_t>(m0) * rb) : nullptr)
                                : (v1 ? (Wa + static_cast<size_t>(m0 + 1) * rb) : row_a);
    float acc_a[MAXN];
    float acc_b[MAXN];
#pragma unroll
    for (int n = 0; n < MAXN; ++n) {
        acc_a[n] = 0.0f;
        acc_b[n] = 0.0f;
    }

    for (int32_t sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int32_t nsb_t  = min(2, nsb - sb0);
        const int32_t nblk_t = nsb_t * 8;
        const int32_t total  = N * nblk_t;
        if (tid < total) {
            const int32_t n    = tid / nblk_t;
            const int32_t kb   = tid - n * nblk_t;
            const int32_t gkb  = sb0 * 8 + kb;
            const uint2 * xsrc = reinterpret_cast<const uint2 *>(Xq + static_cast<size_t>(n) * K + static_cast<size_t>(gkb) * 32);
            s_xq[n][kb][0]     = xsrc[0];
            s_xq[n][kb][1]     = xsrc[1];
            s_xq[n][kb][2]     = xsrc[2];
            s_xq[n][kb][3]     = xsrc[3];
            const size_t soff  = static_cast<size_t>(n) * nb + gkb;
            s_xs[n][kb]        = Xs[soff];
            s_xsum[n][kb]      = Xsum[soff];
        }
        __syncthreads();

        const int32_t sb = sb0 + half;
        if (v0 && sb < nsb) {
            const uint8_t * bp_a = row_a + sb * 144;
            const uint4     ha   = *reinterpret_cast<const uint4 *>(bp_a);
            const float     da   = __half2float(__ushort_as_half(static_cast<uint16_t>(ha.x & 0xFFFFu)));
            const float     dma  = __half2float(__ushort_as_half(static_cast<uint16_t>(ha.x >> 16))) * m_w;
            uint32_t        s0a, m0a, s1a, m1a;
            df_decode_k4_scales(ha.y, ha.z, ha.w, chunk, sh0, sh1, s0a, m0a, s1a, m1a);
            const float   ds0a = da * static_cast<float>(s0a), dm0a = dma * static_cast<float>(m0a);
            const float   ds1a = da * static_cast<float>(s1a), dm1a = dma * static_cast<float>(m1a);
            const uint2   ua   = *reinterpret_cast<const uint2 *>(bp_a + 16 + 8 * sub);
            const int32_t w0aa = static_cast<int32_t>(ua.x & 0x0f0f0f0fu);
            const int32_t w0ba = static_cast<int32_t>(ua.y & 0x0f0f0f0fu);
            const int32_t w1aa = static_cast<int32_t>((ua.x >> 4) & 0x0f0f0f0fu);
            const int32_t w1ba = static_cast<int32_t>((ua.y >> 4) & 0x0f0f0f0fu);

            const uint8_t * bp_b = row_b + sb * 144;
            const uint4     hb   = *reinterpret_cast<const uint4 *>(bp_b);
            const float     db   = __half2float(__ushort_as_half(static_cast<uint16_t>(hb.x & 0xFFFFu)));
            const float     dmb  = __half2float(__ushort_as_half(static_cast<uint16_t>(hb.x >> 16))) * m_w;
            uint32_t        s0b, m0b, s1b, m1b;
            df_decode_k4_scales(hb.y, hb.z, hb.w, chunk, sh0, sh1, s0b, m0b, s1b, m1b);
            const float   ds0b = db * static_cast<float>(s0b), dm0b = dmb * static_cast<float>(m0b);
            const float   ds1b = db * static_cast<float>(s1b), dm1b = dmb * static_cast<float>(m1b);
            const uint2   ub   = *reinterpret_cast<const uint2 *>(bp_b + 16 + 8 * sub);
            const int32_t w0ab = static_cast<int32_t>(ub.x & 0x0f0f0f0fu);
            const int32_t w0bb = static_cast<int32_t>(ub.y & 0x0f0f0f0fu);
            const int32_t w1ab = static_cast<int32_t>((ub.x >> 4) & 0x0f0f0f0fu);
            const int32_t w1bb = static_cast<int32_t>((ub.y >> 4) & 0x0f0f0f0fu);

#pragma unroll
            for (int n = 0; n < MAXN; ++n) {
                const int   nn   = n < N ? n : (N - 1);
                const uint2 xv0  = s_xq[nn][kb0][i2];
                const uint2 xv1  = s_xq[nn][kb0 + 1][i2];
                const float xd0  = s_xs[nn][kb0];
                const float xd1  = s_xs[nn][kb0 + 1];
                const float xsu0 = s_xsum[nn][kb0];
                const float xsu1 = s_xsum[nn][kb0 + 1];
                const int32_t dp0a = __dp4a(w0aa, static_cast<int32_t>(xv0.x), __dp4a(w0ba, static_cast<int32_t>(xv0.y), 0));
                const int32_t dp1a = __dp4a(w1aa, static_cast<int32_t>(xv1.x), __dp4a(w1ba, static_cast<int32_t>(xv1.y), 0));
                const int32_t dp0b = __dp4a(w0ab, static_cast<int32_t>(xv0.x), __dp4a(w0bb, static_cast<int32_t>(xv0.y), 0));
                const int32_t dp1b = __dp4a(w1ab, static_cast<int32_t>(xv1.x), __dp4a(w1bb, static_cast<int32_t>(xv1.y), 0));
                float aa = fmaf(ds0a * xd0, static_cast<float>(dp0a), acc_a[n]);
                aa       = fmaf(ds1a * xd1, static_cast<float>(dp1a), aa);
                acc_a[n] = fmaf(dm0a, xsu0, fmaf(dm1a, xsu1, aa));
                float ab = fmaf(ds0b * xd0, static_cast<float>(dp0b), acc_b[n]);
                ab       = fmaf(ds1b * xd1, static_cast<float>(dp1b), ab);
                acc_b[n] = fmaf(dm0b, xsu0, fmaf(dm1b, xsu1, ab));
            }
        }
        __syncthreads();
    }

    if (v0) {
#pragma unroll
        for (int n = 0; n < MAXN; ++n) {
            float va = acc_a[n];
            float vb = acc_b[n];
            for (int off = 16; off > 0; off >>= 1) va += __shfl_xor_sync(0xffffffffu, va, off);
            for (int off = 16; off > 0; off >>= 1) vb += __shfl_xor_sync(0xffffffffu, vb, off);
            if (lane == 0 && n < N) {
                if constexpr (GLU) {
                    A_nm[static_cast<size_t>(n) * M + m0] = __float2half((va / (1.0f + expf(-va))) * vb);
                } else {
                    Y_nm[static_cast<size_t>(n) * M + m0] = va;
                    if (v1) Y_nm[static_cast<size_t>(n) * M + m0 + 1] = vb;
                }
            }
        }
    }
}

// Native GGUF Q4_0 (18 B / 32 weights) single-weight-read small-N (1..16) GEMM & fused SwiGLU.
template <int MAXN, bool GLU>
__global__ void __launch_bounds__(128)
k_gemm_q40_smalln(const uint8_t * __restrict__ Wa, const uint8_t * __restrict__ Wb,
                  const int8_t * __restrict__ Xq, const float * __restrict__ Xs, const float * __restrict__ Xsum,
                  float * __restrict__ Y_nm, __half * __restrict__ A_nm, int32_t M, int32_t N, int32_t K) {
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const int32_t m    = blockIdx.x * 4 + warp;
    if (m >= M) return;

    const int32_t nb = K >> 5;
    const int32_t rb = nb * 18;
    const int32_t i2 = lane & 1;
    const uint8_t * row_a = Wa + static_cast<size_t>(m) * rb;
    const uint8_t * row_b = GLU ? (Wb + static_cast<size_t>(m) * rb) : nullptr;
    float acc_a[MAXN];
    float acc_b[GLU ? MAXN : 1];
#pragma unroll
    for (int n = 0; n < MAXN; ++n) {
        acc_a[n] = 0.0f;
        if constexpr (GLU) acc_b[n] = 0.0f;
    }

    for (int32_t blk = lane >> 1; blk < nb; blk += 16) {
        const uint8_t * bp_a = row_a + blk * 18;
        const float     dwa  = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(bp_a)));
        const uint2     ua   = fn::ld2::u64(bp_a + 2 + 8 * i2);
        const int32_t   w0aa = static_cast<int32_t>(ua.x & 0x0f0f0f0fu);
        const int32_t   w0ba = static_cast<int32_t>(ua.y & 0x0f0f0f0fu);
        const int32_t   w1aa = static_cast<int32_t>((ua.x >> 4) & 0x0f0f0f0fu);
        const int32_t   w1ba = static_cast<int32_t>((ua.y >> 4) & 0x0f0f0f0fu);

        float   dwb = 0.0f;
        int32_t w0ab = 0, w0bb = 0, w1ab = 0, w1bb = 0;
        if constexpr (GLU) {
            const uint8_t * bp_b = row_b + blk * 18;
            dwb = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(bp_b)));
            const uint2 ub = fn::ld2::u64(bp_b + 2 + 8 * i2);
            w0ab = static_cast<int32_t>(ub.x & 0x0f0f0f0fu);
            w0bb = static_cast<int32_t>(ub.y & 0x0f0f0f0fu);
            w1ab = static_cast<int32_t>((ub.x >> 4) & 0x0f0f0f0fu);
            w1bb = static_cast<int32_t>((ub.y >> 4) & 0x0f0f0f0fu);
        }

#pragma unroll
        for (int n = 0; n < MAXN; ++n) {
            const int     nn   = n < N ? n : (N - 1);
            const uint2 * xw   = reinterpret_cast<const uint2 *>(Xq + static_cast<size_t>(nn) * K + static_cast<size_t>(blk) * 32);
            const uint2   x0   = xw[i2];
            const uint2   x1   = xw[i2 + 2];
            const size_t  soff = static_cast<size_t>(nn) * nb + blk;
            const float   xd   = Xs[soff];
            int32_t dpa = __dp4a(w0aa, static_cast<int32_t>(x0.x), __dp4a(w0ba, static_cast<int32_t>(x0.y), 0));
            dpa         = __dp4a(w1aa, static_cast<int32_t>(x1.x), __dp4a(w1ba, static_cast<int32_t>(x1.y), dpa));
            acc_a[n]    = fmaf(dwa * xd, static_cast<float>(dpa), acc_a[n]);
            if (i2 == 0) acc_a[n] = fmaf(-8.0f * dwa, Xsum[soff], acc_a[n]);
            if constexpr (GLU) {
                int32_t dpb = __dp4a(w0ab, static_cast<int32_t>(x0.x), __dp4a(w0bb, static_cast<int32_t>(x0.y), 0));
                dpb         = __dp4a(w1ab, static_cast<int32_t>(x1.x), __dp4a(w1bb, static_cast<int32_t>(x1.y), dpb));
                acc_b[n]    = fmaf(dwb * xd, static_cast<float>(dpb), acc_b[n]);
                if (i2 == 0) acc_b[n] = fmaf(-8.0f * dwb, Xsum[soff], acc_b[n]);
            }
        }
    }

#pragma unroll
    for (int n = 0; n < MAXN; ++n) {
        float va = acc_a[n];
        for (int off = 16; off > 0; off >>= 1) va += __shfl_xor_sync(0xffffffffu, va, off);
        if constexpr (GLU) {
            float vb = acc_b[n];
            for (int off = 16; off > 0; off >>= 1) vb += __shfl_xor_sync(0xffffffffu, vb, off);
            if (lane == 0 && n < N) A_nm[static_cast<size_t>(n) * M + m] = __float2half((va / (1.0f + expf(-va))) * vb);
        } else {
            if (lane == 0 && n < N) Y_nm[static_cast<size_t>(n) * M + m] = va;
        }
    }
}

__global__ void __launch_bounds__(256)
k_dequant_q4k_rows(const uint8_t * __restrict__ src, __half * __restrict__ dst, int32_t M, int32_t K) {
    const int32_t nsb = K >> 8;
    const int32_t gsb = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (gsb >= M * nsb) return;
    const int32_t   r    = gsb / nsb;
    const int32_t   sb   = gsb % nsb;
    const int32_t   lane = threadIdx.x & 31;
    const uint8_t * bp   = src + (static_cast<size_t>(r) * nsb + sb) * 144;
    const uint4     hdr  = *reinterpret_cast<const uint4 *>(bp);
    const float     d    = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu)));
    const float     dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16)));
    __half *        out  = dst + static_cast<size_t>(r) * K + sb * 256;
#pragma unroll
    for (int32_t chunk = 0; chunk < 4; ++chunk) {
        uint32_t s0, m0, s1, m1;
        df_decode_k4_scales(hdr.y, hdr.z, hdr.w, chunk, 2 * chunk, 2 * chunk + 1, s0, m0, s1, m1);
        const float   ds0 = d * static_cast<float>(s0), dm0 = dmin * static_cast<float>(m0);
        const float   ds1 = d * static_cast<float>(s1), dm1 = dmin * static_cast<float>(m1);
        const uint8_t q   = bp[16 + 32 * chunk + lane];
        out[64 * chunk + lane]      = __float2half_rn(fmaf(ds0, static_cast<float>(q & 0xF), -dm0));
        out[64 * chunk + 32 + lane] = __float2half_rn(fmaf(ds1, static_cast<float>(q >> 4), -dm1));
    }
}

__global__ void __launch_bounds__(256)
k_dequant_q40_rows(const uint8_t * __restrict__ src, __half * __restrict__ dst, int32_t M, int32_t K) {
    const int32_t nb  = K >> 5;
    const int32_t blk = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (blk >= M * nb) return;
    const int32_t   r    = blk / nb;
    const int32_t   b    = blk % nb;
    const int32_t   lane = threadIdx.x & 31;
    const uint8_t * bp   = src + (static_cast<size_t>(r) * nb + b) * 18;
    const float     d    = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(bp)));
    const uint8_t   byte = bp[2 + (lane & 15)];
    const int32_t   q    = (lane < 16) ? (byte & 0xF) : (byte >> 4);
    dst[static_cast<size_t>(r) * K + b * 32 + lane] = __float2half_rn(d * static_cast<float>(q - 8));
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

// ---- Volta+ HMMA.884 (mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32) small-N drafter GEMMs ----
// Uses FP16 activations directly with FP32 accumulation (zero activation quantization error, zero CVT/F2F bottleneck):
// - Q8_0 packed weight layout (M % 8 == 0, K % 32 == 0, nb = K / 32):
//     qp[(tm * nb + kb) * 32 + lane] = 8 int8 weights for row tm*8 + ra, block kb, quarter q*8..q*8+7
//     sp[(tm * nb + kb) * 8 + ra]    = FP16 scale for row tm*8 + ra, block kb
//   where ra = (lane & 3) | ((lane >> 2) & 4), q = (lane >> 2) & 3.
// - Small FP16 weight layout (M <= 1024, e.g. conv_proj & sel_hidden_w): unmodified row-major W_mk via warp SMEM transpose.
struct inj_q8p_ptrs {
    const int2   * qp[kInjMaxMat];
    const __half * sp[kInjMaxMat];
};

#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
__device__ __forceinline__ void df2_mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, "
        "{%10, %11}, {%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) b0; (void) b1;
#endif
}

// Fast exact int8x4 -> half2x2 dequantization on FP16/INT pipes (zero CVT/I2F instructions).
__device__ __forceinline__ void df2_unpack_i8x4_h2(int32_t w4, __half2 d2, uint32_t & h01_u, uint32_t & h23_u) {
    const uint32_t u    = static_cast<uint32_t>(w4) ^ 0x80808080u;
    const uint32_t p01  = __byte_perm(u, 0x64646464u, 0x4140u); // FP16(1024 + (q + 128)) = FP16(1152 + q)
    const uint32_t p23  = __byte_perm(u, 0x64646464u, 0x4342u);
    const __half2  bias = __half2half2(__ushort_as_half(0x6480u)); // FP16(1152.0)
    const __half2  h01  = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p01), bias), d2);
    const __half2  h23  = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&p23), bias), d2);
    h01_u = *reinterpret_cast<const uint32_t *>(&h01);
    h23_u = *reinterpret_cast<const uint32_t *>(&h23);
}

__device__ __forceinline__ void df2_hmma_store_4w(float (&acc)[8], float (&s_red)[4][8][8],
                                                  float * __restrict__ Y_nm, int32_t M, int32_t N,
                                                  int32_t tm, int32_t warp, int32_t lane) {
    const int32_t q  = (lane >> 2) & 3;
    const int32_t ra = (lane & 3) | ((lane >> 2) & 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
    }
    if (q == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) s_red[warp][ra][i] = acc[i];
    }
    __syncthreads();
    if (warp == 0 && q == 0) {
        const int32_t lr = ((lane & 16) ? 4 : 0) | (lane & 1);
        const int32_t cc = 2 * ((lane >> 1) & 1);
        const int32_t m0 = tm * 8;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = s_red[0][ra][i] + s_red[1][ra][i] + s_red[2][ra][i] + s_red[3][ra][i];
        }
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int32_t row = lr + 2 * rh;
            if (row < N) {
                float * yr = Y_nm + static_cast<size_t>(row) * M + m0;
                yr[cc + 0] = v[2 * rh + 0];
                yr[cc + 1] = v[2 * rh + 1];
                yr[cc + 4] = v[2 * rh + 4];
                yr[cc + 5] = v[2 * rh + 5];
            }
        }
    }
}

// Packed Q8_0 weights x FP16 activations -> F32 via Volta+ HMMA.884 (1 tile = 8 rows/CTA, 4-warp K-split).
// Zero SMEM staging and zero K-loop barriers: each lane loads its own row ra (and ra+8 when TWO_N) via __ldg.
template <bool TWO_N>
__global__ void __launch_bounds__(128)
k_gemm_q8h_smalln(const int2 * __restrict__ Wqp, const __half * __restrict__ Wsp,
                  const __half * __restrict__ X_nk, float * __restrict__ Y_nm,
                  int32_t M, int32_t N, int32_t K) {
    const int32_t tid  = threadIdx.x;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t q    = (lane >> 2) & 3;
    const int32_t ra   = (lane & 3) | ((lane >> 2) & 4);
    const int32_t tm   = blockIdx.x;
    const int32_t nb   = K >> 5;
    const bool    vx0  = (ra < N);
    const bool    vx1  = TWO_N && (ra + 8 < N);
    const __half * xr0 = vx0 ? (X_nk + static_cast<size_t>(ra) * K + q * 8) : nullptr;
    const __half * xr1 = vx1 ? (X_nk + static_cast<size_t>(ra + 8) * K + q * 8) : nullptr;

    __shared__ float s_red[4][8][8];

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const size_t tile_base = static_cast<size_t>(tm) * nb;
#pragma unroll 4
    for (int32_t kb = warp; kb < nb; kb += 4) {
        const size_t  blk = tile_base + kb;
        const int2    w   = __ldg(Wqp + blk * 32 + lane);
        const __half2 d2  = __half2half2(__ldg(Wsp + blk * 8 + ra));
        uint32_t b0, b1, b2, b3;
        df2_unpack_i8x4_h2(w.x, d2, b0, b1);
        df2_unpack_i8x4_h2(w.y, d2, b2, b3);
        const uint4 xv0 = vx0 ? __ldg(reinterpret_cast<const uint4 *>(xr0 + static_cast<size_t>(kb) * 32))
                              : make_uint4(0u, 0u, 0u, 0u);
        df2_mma884(acc0, xv0.x, xv0.y, b0, b1);
        df2_mma884(acc0, xv0.z, xv0.w, b2, b3);
        if constexpr (TWO_N) {
            const uint4 xv1 = vx1 ? __ldg(reinterpret_cast<const uint4 *>(xr1 + static_cast<size_t>(kb) * 32))
                                  : make_uint4(0u, 0u, 0u, 0u);
            df2_mma884(acc1, xv1.x, xv1.y, b0, b1);
            df2_mma884(acc1, xv1.z, xv1.w, b2, b3);
        }
    }
    df2_hmma_store_4w(acc0, s_red, Y_nm, M, min(N, 8), tm, warp, lane);
    if constexpr (TWO_N) {
        __syncthreads();
        df2_hmma_store_4w(acc1, s_red, Y_nm + static_cast<size_t>(8) * M, M, N - 8, tm, warp, lane);
    }
}

template <bool TWO_N>
__global__ void __launch_bounds__(128)
k_gemm_q8h_qkv_smalln(const int2 * __restrict__ Qqp, const __half * __restrict__ Qsp,
                      const int2 * __restrict__ Kqp, const __half * __restrict__ Ksp,
                      const int2 * __restrict__ Vqp, const __half * __restrict__ Vsp,
                      const __half * __restrict__ X_nk,
                      float * __restrict__ Yq, float * __restrict__ Yk, float * __restrict__ Yv,
                      int32_t MQ, int32_t MKV, int32_t N, int32_t K) {
    const int32_t tid   = threadIdx.x;
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t q     = (lane >> 2) & 3;
    const int32_t ra    = (lane & 3) | ((lane >> 2) & 4);
    const int32_t t_all = blockIdx.x;
    const int32_t tq    = MQ >> 3;
    const int32_t tkv   = MKV >> 3;
    const int2   * Wqp;
    const __half * Wsp;
    float        * Y_nm;
    int32_t        M_out, tm;
    if (t_all < tq) {
        Wqp = Qqp; Wsp = Qsp; Y_nm = Yq; M_out = MQ;  tm = t_all;
    } else if (t_all < tq + tkv) {
        Wqp = Kqp; Wsp = Ksp; Y_nm = Yk; M_out = MKV; tm = t_all - tq;
    } else {
        Wqp = Vqp; Wsp = Vsp; Y_nm = Yv; M_out = MKV; tm = t_all - tq - tkv;
    }
    const int32_t nb  = K >> 5;
    const bool    vx0 = (ra < N);
    const bool    vx1 = TWO_N && (ra + 8 < N);
    const __half * xr0 = vx0 ? (X_nk + static_cast<size_t>(ra) * K + q * 8) : nullptr;
    const __half * xr1 = vx1 ? (X_nk + static_cast<size_t>(ra + 8) * K + q * 8) : nullptr;

    __shared__ float s_red[4][8][8];

    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const size_t tile_base = static_cast<size_t>(tm) * nb;
#pragma unroll 4
    for (int32_t kb = warp; kb < nb; kb += 4) {
        const size_t  blk = tile_base + kb;
        const int2    w   = __ldg(Wqp + blk * 32 + lane);
        const __half2 d2  = __half2half2(__ldg(Wsp + blk * 8 + ra));
        uint32_t b0, b1, b2, b3;
        df2_unpack_i8x4_h2(w.x, d2, b0, b1);
        df2_unpack_i8x4_h2(w.y, d2, b2, b3);
        const uint4 xv0 = vx0 ? __ldg(reinterpret_cast<const uint4 *>(xr0 + static_cast<size_t>(kb) * 32))
                              : make_uint4(0u, 0u, 0u, 0u);
        df2_mma884(acc0, xv0.x, xv0.y, b0, b1);
        df2_mma884(acc0, xv0.z, xv0.w, b2, b3);
        if constexpr (TWO_N) {
            const uint4 xv1 = vx1 ? __ldg(reinterpret_cast<const uint4 *>(xr1 + static_cast<size_t>(kb) * 32))
                                  : make_uint4(0u, 0u, 0u, 0u);
            df2_mma884(acc1, xv1.x, xv1.y, b0, b1);
            df2_mma884(acc1, xv1.z, xv1.w, b2, b3);
        }
    }
    df2_hmma_store_4w(acc0, s_red, Y_nm, M_out, min(N, 8), tm, warp, lane);
    if constexpr (TWO_N) {
        __syncthreads();
        df2_hmma_store_4w(acc1, s_red, Y_nm + static_cast<size_t>(8) * M_out, M_out, N - 8, tm, warp, lane);
    }
}

__global__ void __launch_bounds__(128)
k_gemm_q8h_inj_kv_all(inj_q8p_ptrs wp, const __half * __restrict__ X_nk, float * __restrict__ Y_all,
                      int32_t n_mats, int32_t M_each, int32_t N, int32_t K) {
    const int32_t tid    = threadIdx.x;
    const int32_t warp   = tid >> 5;
    const int32_t lane   = tid & 31;
    const int32_t q      = (lane >> 2) & 3;
    const int32_t ra     = (lane & 3) | ((lane >> 2) & 4);
    const int32_t t_each = M_each >> 3;
    const int32_t t_all  = blockIdx.x;
    const int32_t mi     = t_all / t_each;
    const int32_t tm     = t_all - mi * t_each;
    if (mi >= n_mats) return;

    const int2   * Wqp  = wp.qp[mi];
    const __half * Wsp  = wp.sp[mi];
    float        * Y_nm = Y_all + static_cast<size_t>(mi) * N * M_each;
    const int32_t  nb   = K >> 5;
    const bool     vx   = (ra < N);
    const __half * xr   = vx ? (X_nk + static_cast<size_t>(ra) * K + q * 8) : nullptr;

    __shared__ float s_red[4][8][8];

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const size_t tile_base = static_cast<size_t>(tm) * nb;
#pragma unroll 4
    for (int32_t kb = warp; kb < nb; kb += 4) {
        const size_t  blk = tile_base + kb;
        const int2    w   = __ldg(Wqp + blk * 32 + lane);
        const __half2 d2  = __half2half2(__ldg(Wsp + blk * 8 + ra));
        const uint4   xv  = vx ? __ldg(reinterpret_cast<const uint4 *>(xr + static_cast<size_t>(kb) * 32))
                               : make_uint4(0u, 0u, 0u, 0u);
        uint32_t b0, b1, b2, b3;
        df2_unpack_i8x4_h2(w.x, d2, b0, b1);
        df2_unpack_i8x4_h2(w.y, d2, b2, b3);
        df2_mma884(acc, xv.x, xv.y, b0, b1);
        df2_mma884(acc, xv.z, xv.w, b2, b3);
    }
    df2_hmma_store_4w(acc, s_red, Y_nm, M_each, N, tm, warp, lane);
}

// Fused packed-Q8 Gate + Up + SiLU -> FP16 via Volta+ HMMA.884 (4 warps/CTA = 32 rows/CTA, 0 SMEM, 0 barriers!).
template <bool TWO_N>
__global__ void __launch_bounds__(128)
k_gemm_q8h_glu_smalln(const int2 * __restrict__ Gqp, const __half * __restrict__ Gsp,
                      const int2 * __restrict__ Uqp, const __half * __restrict__ Usp,
                      const __half * __restrict__ X_nk, __half * __restrict__ act16,
                      int32_t M, int32_t N, int32_t K) {
    const int32_t tid  = threadIdx.x;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t q    = (lane >> 2) & 3;
    const int32_t ra   = (lane & 3) | ((lane >> 2) & 4);
    const int32_t tm   = blockIdx.x * 4 + warp;
    const int32_t nb   = K >> 5;
    const bool    vx0  = (ra < N);
    const bool    vx1  = TWO_N && (ra + 8 < N);
    const __half * xr0 = vx0 ? (X_nk + static_cast<size_t>(ra) * K + q * 8) : nullptr;
    const __half * xr1 = vx1 ? (X_nk + static_cast<size_t>(ra + 8) * K + q * 8) : nullptr;

    float acc_g0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_g1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc_u1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const size_t tile_base = static_cast<size_t>(tm) * nb;
#pragma unroll 4
    for (int32_t kb = 0; kb < nb; ++kb) {
        const size_t  blk = tile_base + kb;
        const int2    wg  = __ldg(Gqp + blk * 32 + lane);
        const __half2 dg  = __half2half2(__ldg(Gsp + blk * 8 + ra));
        const int2    wu  = __ldg(Uqp + blk * 32 + lane);
        const __half2 du  = __half2half2(__ldg(Usp + blk * 8 + ra));
        uint32_t bg0, bg1, bg2, bg3, bu0, bu1, bu2, bu3;
        df2_unpack_i8x4_h2(wg.x, dg, bg0, bg1);
        df2_unpack_i8x4_h2(wg.y, dg, bg2, bg3);
        df2_unpack_i8x4_h2(wu.x, du, bu0, bu1);
        df2_unpack_i8x4_h2(wu.y, du, bu2, bu3);
        const uint4 xv0 = vx0 ? __ldg(reinterpret_cast<const uint4 *>(xr0 + static_cast<size_t>(kb) * 32))
                              : make_uint4(0u, 0u, 0u, 0u);
        df2_mma884(acc_g0, xv0.x, xv0.y, bg0, bg1);
        df2_mma884(acc_g0, xv0.z, xv0.w, bg2, bg3);
        df2_mma884(acc_u0, xv0.x, xv0.y, bu0, bu1);
        df2_mma884(acc_u0, xv0.z, xv0.w, bu2, bu3);
        if constexpr (TWO_N) {
            const uint4 xv1 = vx1 ? __ldg(reinterpret_cast<const uint4 *>(xr1 + static_cast<size_t>(kb) * 32))
                                  : make_uint4(0u, 0u, 0u, 0u);
            df2_mma884(acc_g1, xv1.x, xv1.y, bg0, bg1);
            df2_mma884(acc_g1, xv1.z, xv1.w, bg2, bg3);
            df2_mma884(acc_u1, xv1.x, xv1.y, bu0, bu1);
            df2_mma884(acc_u1, xv1.z, xv1.w, bu2, bu3);
        }
    }

    auto store_glu = [&](float (&ag)[8], float (&au)[8], __half * dst, int32_t n_lim) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 8);
            ag[i] += __shfl_xor_sync(0xffffffffu, ag[i], 4);
            au[i] += __shfl_xor_sync(0xffffffffu, au[i], 8);
            au[i] += __shfl_xor_sync(0xffffffffu, au[i], 4);
        }
        if (q == 0) {
            const int32_t lr = ((lane & 16) ? 4 : 0) | (lane & 1);
            const int32_t cc = 2 * ((lane >> 1) & 1);
            const int32_t m0 = tm * 8;
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const int32_t row = lr + 2 * rh;
                if (row < n_lim) {
                    __half * ar = dst + static_cast<size_t>(row) * M + m0;
                    const int idx[4] = {2 * rh + 0, 2 * rh + 1, 2 * rh + 4, 2 * rh + 5};
                    const int col[4] = {cc + 0, cc + 1, cc + 4, cc + 5};
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float g = ag[idx[c]];
                        ar[col[c]] = __float2half((g / (1.0f + expf(-g))) * au[idx[c]]);
                    }
                }
            }
        }
    };
    store_glu(acc_g0, acc_u0, act16, min(N, 8));
    if constexpr (TWO_N) {
        store_glu(acc_g1, acc_u1, act16 + static_cast<size_t>(8) * M, N - 8);
    }
}

// Pure FP16 weights x FP16 activations -> F32 via Volta+ HMMA.884 (unmodified row-major W_mk, zero K-loop barriers).
__device__ __forceinline__ uint4 df2_load_w_f16_tile(const __half * __restrict__ W_mk, int32_t K,
                                                     int32_t tm, int32_t kb, int32_t warp, int32_t lane,
                                                     uint4 (&s_w)[4][32]) {
    const int32_t lr    = lane >> 2; // 0..7
    const int32_t lq    = lane & 3;  // 0..3
    const int32_t dst_l = ((lr & 4) << 2) | (lq << 2) | (lr & 3);
    s_w[warp][dst_l] = __ldg(reinterpret_cast<const uint4 *>(
        W_mk + static_cast<size_t>(tm * 8 + lr) * K + static_cast<size_t>(kb) * 32 + lq * 8));
    __syncwarp();
    const uint4 v = s_w[warp][lane];
    __syncwarp();
    return v;
}

__global__ void __launch_bounds__(128)
k_gemm_f16h_smalln(const __half * __restrict__ W_mk, const __half * __restrict__ X_nk,
                   float * __restrict__ Y_nm, int32_t M, int32_t N, int32_t K) {
    const int32_t tid  = threadIdx.x;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t q    = (lane >> 2) & 3;
    const int32_t ra   = (lane & 3) | ((lane >> 2) & 4);
    const int32_t tm   = blockIdx.x;
    const int32_t nb   = K >> 5;
    const bool    vx   = (ra < N);
    const __half * xr  = vx ? (X_nk + static_cast<size_t>(ra) * K + q * 8) : nullptr;

    __shared__ uint4 s_w[4][32];
    __shared__ float s_red[4][8][8];

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 4
    for (int32_t kb = warp; kb < nb; kb += 4) {
        const uint4 wv = df2_load_w_f16_tile(W_mk, K, tm, kb, warp, lane, s_w);
        const uint4 xv = vx ? __ldg(reinterpret_cast<const uint4 *>(xr + static_cast<size_t>(kb) * 32))
                            : make_uint4(0u, 0u, 0u, 0u);
        df2_mma884(acc, xv.x, xv.y, wv.x, wv.y);
        df2_mma884(acc, xv.z, xv.w, wv.z, wv.w);
    }
    df2_hmma_store_4w(acc, s_red, Y_nm, M, N, tm, warp, lane);
}
#endif // !FNFL_HIP && !FNFL_PASCAL

// Dequantize packed 8-row-tile Q8_0 (HMMA.884 lane order) -> FP16 [rows][K] for large-N prefill inject.
__global__ void __launch_bounds__(256)
k_dequant_q8p_rows(const int2 * __restrict__ Wqp, const __half * __restrict__ Wsp,
                   __half * __restrict__ out, int32_t rows, int32_t K) {
    const int32_t nb   = K >> 5;
    const int32_t nblk = (rows >> 3) * nb;
    const int32_t idx  = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (idx >= nblk) return;
    const int32_t lane = threadIdx.x & 31;
    const int32_t ra   = (lane & 3) | ((lane >> 2) & 4);
    const int32_t qi   = (lane >> 2) & 3;
    const int32_t tm   = idx / nb;
    const int32_t kb   = idx - tm * nb;
    const int2    w    = Wqp[static_cast<size_t>(idx) * 32 + lane];
    const float   sc   = __half2float(Wsp[static_cast<size_t>(idx) * 8 + ra]);
    const int8_t * qb  = reinterpret_cast<const int8_t *>(&w);
    __half2 h[4];
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
        h[j].x = __float2half(static_cast<float>(qb[2 * j + 0]) * sc);
        h[j].y = __float2half(static_cast<float>(qb[2 * j + 1]) * sc);
    }
    *reinterpret_cast<uint4 *>(out + static_cast<size_t>(tm * 8 + ra) * K + kb * 32 + qi * 8) =
        *reinterpret_cast<const uint4 *>(h);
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
// Single-slot uses S=16 striped splits (256 CTAs on 72 SMs); multi-slot uses S=8 splits.
// Each lane holds 4 dims of head_dim=128 (d = lane*4 .. lane*4+3) with 16-token tile softmax.
constexpr int32_t kAttnSplitsSingle = 16;
constexpr int32_t kAttnSplitsMulti  = 8;
constexpr int32_t kAttnSplits       = kAttnSplitsSingle; // max splits for workspace allocation
constexpr int32_t kAttnTile         = 16;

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
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    constexpr double kTwoPi    = 6.283185307179586476925286766559;
#pragma unroll
    for (int32_t u = 0; u < 4; ++u) {
        const float inv = sInvF[d0 + u];
        float ang = static_cast<float>(dp) * inv;
        if (ang > 16.0f || ang < -16.0f) {
            const double ad = static_cast<double>(dp) * static_cast<double>(inv);
            ang = static_cast<float>(ad - rint(ad * kInvTwoPi) * kTwoPi);
        }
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

// ---- 2-level hierarchical far-KV index (far_capacity > k_far_capacity, up to k_far_hier_capacity tokens) ----
// Level 2 (VRAM): per super-chunk slot s (child chunk slots 16 s .. 16 s + 15) and KV head:
//   sup_mean = mean of the valid child mean keys, sup_out = the valid child mean key furthest from sup_mean (the
//   "outlier" child: a needle chunk shows up here exactly instead of being diluted 16x by the mean),
//   sup_max / sup_min = per-dim envelope of the valid child mean keys; sup_cpos / sup_cmin = max / min child position.
// Level 1 (mapped pinned host RAM, or VRAM): the existing far_k_q / far_v_q / scales / far_pos / far_ksum arrays.
// Super score: max(q.mean + gamma * sum_d max(q_d (max_d - mean_d), q_d (min_d - mean_d)), q.out). With gamma = 0 it
// never exceeds the best child score and equals it for an outlier child; gamma = 1 makes it the exact box upper bound.

// Recompute summaries for super slots s0 .. s0 + n_touch - 1 (mod n_super); 1 block per (kvh, super), 128 threads.
// guard >= 0: only supers whose sup_cpos >= guard (after truncate_slot). Reads far_cpos (layer 0 writes it first).
__global__ void k_far_update_super(const __half * __restrict__ far_ksum, const int64_t * __restrict__ far_cpos,
                                   __half * __restrict__ sup_mean, __half * __restrict__ sup_out,
                                   __half * __restrict__ sup_max, __half * __restrict__ sup_min,
                                   const int64_t * __restrict__ sup_cpos,
                                   int64_t s0, int32_t n_touch, int32_t n_super, int32_t n_kv, int64_t guard) {
    const int32_t kvh = blockIdx.x;
    const int32_t si  = blockIdx.y;
    const int32_t d   = threadIdx.x; // 0..127
    if (kvh >= n_kv || si >= n_touch) return;
    const int32_t sslot = static_cast<int32_t>((s0 + si) % n_super);
    if (guard >= 0 && sup_cpos[sslot] < guard) return;

    __shared__ int8_t s_ok[k_far_super_children];
    __shared__ float  s_dev[4][k_far_super_children];
    if (d < k_far_super_children) {
        s_ok[d] = far_cpos[static_cast<size_t>(sslot) * k_far_super_children + d] >= 0 ? 1 : 0;
    }
    __syncthreads();

    float v[k_far_super_children];
    float acc = 0.0f, mx = -FLT_MAX, mn = FLT_MAX;
    int32_t cnt = 0;
#pragma unroll
    for (int32_t j = 0; j < k_far_super_children; ++j) {
        v[j] = 0.0f;
        if (s_ok[j]) {
            const size_t c = static_cast<size_t>(sslot) * k_far_super_children + j;
            v[j] = __half2float(far_ksum[(c * n_kv + kvh) * 128 + d]);
            acc += v[j];
            mx = fmaxf(mx, v[j]);
            mn = fminf(mn, v[j]);
            ++cnt;
        }
    }
    const float mean = cnt > 0 ? acc / static_cast<float>(cnt) : 0.0f;
    const int32_t warp = d >> 5;
    const int32_t lane = d & 31;
#pragma unroll
    for (int32_t j = 0; j < k_far_super_children; ++j) {
        float e = s_ok[j] ? (v[j] - mean) * (v[j] - mean) : 0.0f;
        for (int32_t off = 16; off > 0; off >>= 1) {
            e += __shfl_xor_sync(0xffffffffu, e, off);
        }
        if (lane == 0) s_dev[warp][j] = e;
    }
    __syncthreads();
    int32_t best = -1;
    float   best_e = -1.0f;
    for (int32_t j = 0; j < k_far_super_children; ++j) {
        const float e = s_dev[0][j] + s_dev[1][j] + s_dev[2][j] + s_dev[3][j];
        if (s_ok[j] && e > best_e) {
            best_e = e;
            best = j;
        }
    }
    float out = 0.0f;
#pragma unroll
    for (int32_t j = 0; j < k_far_super_children; ++j) {
        if (j == best) out = v[j];
    }
    const size_t o = (static_cast<size_t>(sslot) * n_kv + kvh) * 128 + d;
    sup_mean[o] = __float2half(mean);
    sup_out[o]  = __float2half(cnt > 0 ? out : 0.0f);
    sup_max[o]  = __float2half(cnt > 0 ? mx : 0.0f);
    sup_min[o]  = __float2half(cnt > 0 ? mn : 0.0f);
}

// Super positions from the child chunk positions (1 thread per super; shared by every layer, written once).
__global__ void k_far_super_pos(const int64_t * __restrict__ far_cpos, int64_t * __restrict__ sup_cpos,
                                int64_t * __restrict__ sup_cmin, int64_t s0, int32_t n_touch, int32_t n_super,
                                int64_t guard) {
    const int32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_touch) return;
    const int32_t sslot = static_cast<int32_t>((s0 + i) % n_super);
    if (guard >= 0 && sup_cpos[sslot] < guard) return;
    int64_t mx = -1, mn = INT64_MAX;
    for (int32_t j = 0; j < k_far_super_children; ++j) {
        const int64_t p = far_cpos[static_cast<size_t>(sslot) * k_far_super_children + j];
        if (p >= 0) {
            mx = p > mx ? p : mx;
            mn = p < mn ? p : mn;
        }
    }
    sup_cpos[sslot] = mx;
    sup_cmin[sslot] = mx >= 0 ? mn : -1;
}

// GQA-group mean query of KV head kvh into s_qm[128] (threads 0..127; caller syncs).
__device__ __forceinline__ void far_query_mean(const float * __restrict__ Q, int32_t n_q, int32_t n_kv, int32_t kvh,
                                               float * s_qm) {
    const int32_t tid = threadIdx.x;
    if (tid < 128) {
        const int32_t gqa = n_q / n_kv;
        float sum = 0.0f;
        for (int32_t g = 0; g < gqa; ++g) {
            sum += Q[static_cast<size_t>(kvh * gqa + g) * 128 + tid];
        }
        s_qm[tid] = sum / static_cast<float>(gqa);
    }
}

__device__ __forceinline__ float far_dot4(const float4 & q, const __half * p) {
    const uint2 kh = *reinterpret_cast<const uint2 *>(p);
    const __half2 * kh2 = reinterpret_cast<const __half2 *>(&kh);
    const float2 k0 = __half22float2(kh2[0]);
    const float2 k1 = __half22float2(kh2[1]);
    return q.x * k0.x + q.y * k0.y + q.z * k1.x + q.w * k1.y;
}

__device__ __forceinline__ float far_warp_sum(float v) {
    for (int32_t off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// far_cut as in k_far_score_chunks: chunks fully older than the part of the window the far chunks displace.
__device__ __forceinline__ bool far_active(int32_t top_k, int32_t win, int64_t pos0, const int64_t * pos0_dev,
                                           int64_t & far_cut) {
    const int64_t p0_eff = pos0_dev ? *pos0_dev : pos0;
    const int32_t k_lim = min(top_k, k_far_max_select);
    if (p0_eff <= win || k_lim <= 0) return false;
    far_cut = p0_eff - max(0, win - k_lim * k_far_chunk);
    return true;
}

// Stage 1: score every super-chunk (1 warp per super, dim3(n_kv, blocks) x 256 threads). Ineligible = -FLT_MAX.
__global__ void k_far_score_super(const float * __restrict__ Q,
                                  const __half * __restrict__ sup_mean, const __half * __restrict__ sup_out,
                                  const __half * __restrict__ sup_max, const __half * __restrict__ sup_min,
                                  const int64_t * __restrict__ sup_cmin,
                                  float * __restrict__ out_scores, // [n_kv][n_super]
                                  int32_t n_q, int32_t n_kv, int32_t n_super, float gamma,
                                  int32_t top_k, int32_t win, int64_t pos0, const int64_t * pos0_dev) {
    const int32_t kvh = blockIdx.x;
    if (kvh >= n_kv) return;
    int64_t far_cut = 0;
    if (!far_active(top_k, win, pos0, pos0_dev, far_cut)) return;
    __shared__ float s_qm[128];
    far_query_mean(Q, n_q, n_kv, kvh, s_qm);
    __syncthreads();
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const float4 qv = *reinterpret_cast<const float4 *>(s_qm + lane * 4);
    for (int32_t s = blockIdx.y * 8 + warp; s < n_super; s += gridDim.y * 8) {
        const int64_t cmin = sup_cmin[s];
        float sc = -FLT_MAX;
        if (cmin >= 0 && cmin < far_cut) {
            const size_t o = (static_cast<size_t>(s) * n_kv + kvh) * 128 + lane * 4;
            float dm = far_dot4(qv, sup_mean + o);
            if (gamma > 0.0f) {
                const uint2 mh = *reinterpret_cast<const uint2 *>(sup_mean + o);
                const uint2 xh = *reinterpret_cast<const uint2 *>(sup_max + o);
                const uint2 nh = *reinterpret_cast<const uint2 *>(sup_min + o);
                const __half * m = reinterpret_cast<const __half *>(&mh);
                const __half * x = reinterpret_cast<const __half *>(&xh);
                const __half * n = reinterpret_cast<const __half *>(&nh);
                const float qq[4] = {qv.x, qv.y, qv.z, qv.w};
                float b = 0.0f;
#pragma unroll
                for (int32_t u = 0; u < 4; ++u) {
                    const float mu = __half2float(m[u]);
                    b += fmaxf(qq[u] * (__half2float(x[u]) - mu), qq[u] * (__half2float(n[u]) - mu));
                }
                dm += gamma * b;
            }
            const float dm_s = far_warp_sum(dm);
            const float do_s = far_warp_sum(far_dot4(qv, sup_out + o));
            sc = fmaxf(dm_s, do_s);
        }
        if (lane == 0) {
            out_scores[static_cast<size_t>(kvh) * n_super + s] = sc;
        }
    }
}

// Stage 2: score the 16 children of each selected super (1 warp per candidate). Candidate j of KV head kvh is child
// chunk slot sup_sel[kvh][j / 16] * 16 + j % 16; out_cand holds that slot (-1 past the selection).
__global__ void k_far_score_children(const float * __restrict__ Q,
                                     const __half * __restrict__ far_ksum, const int64_t * __restrict__ far_cpos,
                                     const int32_t * __restrict__ sup_sel, const int32_t * __restrict__ sup_nsel,
                                     float * __restrict__ out_scores, int32_t * __restrict__ out_cand,
                                     int32_t cand_stride, int32_t n_cand_max,
                                     int32_t n_q, int32_t n_kv,
                                     int32_t top_k, int32_t win, int64_t pos0, const int64_t * pos0_dev) {
    const int32_t kvh = blockIdx.x;
    if (kvh >= n_kv) return;
    int64_t far_cut = 0;
    if (!far_active(top_k, win, pos0, pos0_dev, far_cut)) return;
    __shared__ float s_qm[128];
    far_query_mean(Q, n_q, n_kv, kvh, s_qm);
    __syncthreads();
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const float4 qv = *reinterpret_cast<const float4 *>(s_qm + lane * 4);
    const int32_t n_cand = sup_nsel[kvh] * k_far_super_children;
    for (int32_t j = blockIdx.y * 8 + warp; j < n_cand_max; j += gridDim.y * 8) {
        float   sc = -FLT_MAX;
        int32_t c  = -1;
        if (j < n_cand) {
            c = sup_sel[kvh * k_far_hier_max_select + j / k_far_super_children] * k_far_super_children +
                j % k_far_super_children;
            const int64_t cp = far_cpos[c];
            if (cp >= 0 && cp < far_cut) {
                sc = far_warp_sum(far_dot4(qv, far_ksum + (static_cast<size_t>(c) * n_kv + kvh) * 128 + lane * 4));
            }
        }
        if (lane == 0) {
            out_scores[static_cast<size_t>(kvh) * cand_stride + j] = sc;
            out_cand[static_cast<size_t>(kvh) * cand_stride + j]   = c;
        }
    }
}

// Single-level exact scan over every chunk mean key at any capacity (the brute-force baseline).
__global__ void k_far_score_flat(const float * __restrict__ Q,
                                 const __half * __restrict__ far_ksum, const int64_t * __restrict__ far_cpos,
                                 float * __restrict__ out_scores, // [n_kv][n_chunks]
                                 int32_t n_q, int32_t n_kv, int32_t n_chunks,
                                 int32_t top_k, int32_t win, int64_t pos0, const int64_t * pos0_dev) {
    const int32_t kvh = blockIdx.x;
    if (kvh >= n_kv) return;
    int64_t far_cut = 0;
    if (!far_active(top_k, win, pos0, pos0_dev, far_cut)) return;
    __shared__ float s_qm[128];
    far_query_mean(Q, n_q, n_kv, kvh, s_qm);
    __syncthreads();
    const int32_t warp = threadIdx.x >> 5;
    const int32_t lane = threadIdx.x & 31;
    const float4 qv = *reinterpret_cast<const float4 *>(s_qm + lane * 4);
    for (int32_t c = blockIdx.y * 8 + warp; c < n_chunks; c += gridDim.y * 8) {
        const int64_t cp = far_cpos[c];
        float sc = -FLT_MAX;
        if (cp >= 0 && cp < far_cut) {
            sc = far_warp_sum(far_dot4(qv, far_ksum + (static_cast<size_t>(c) * n_kv + kvh) * 128 + lane * 4));
        }
        if (lane == 0) {
            out_scores[static_cast<size_t>(kvh) * n_chunks + c] = sc;
        }
    }
}

// Order-preserving uint32 key of a score; 0 = ineligible (-FLT_MAX / NaN).
__device__ __forceinline__ uint32_t far_score_key(float v) {
    if (!(v > -1e37f)) return 0u;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Block-wide inclusive scan over 256 threads (8 warps of 32).
__device__ __forceinline__ int32_t far_block_scan256(int32_t v, int32_t * s_w) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
#pragma unroll
    for (int32_t off = 1; off < 32; off <<= 1) {
        const int32_t n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) s_w[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int32_t w = lane < 8 ? s_w[lane] : 0;
#pragma unroll
        for (int32_t off = 1; off < 8; off <<= 1) {
            const int32_t n = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += n;
        }
        if (lane < 8) s_w[lane] = w;
    }
    __syncthreads();
    v += warp > 0 ? s_w[warp - 1] : 0;
    __syncthreads();
    return v;
}

constexpr int32_t kFarTopkThreads = 256;
constexpr int32_t kFarTopkSmem    = 4096;

// Exact top-k_sel (<= k_far_hier_max_select) of scores[row][0 .. n) by 4-pass MSB radix select (1 block per row).
// Ties at the threshold go to the lowest index. Output ids: idx_map[row][i] when given, else i; ascending by
// sort_pos[id] when given (the order k_far_gather_rerope lays far chunks out in), else selection order.
__global__ void __launch_bounds__(kFarTopkThreads)
k_far_topk_radix(const float * __restrict__ scores, int32_t n, int32_t stride,
                 const int32_t * __restrict__ idx_map, const int64_t * __restrict__ sort_pos,
                 int32_t * __restrict__ out_sel, int32_t out_stride, int32_t * __restrict__ out_nsel,
                 int32_t k_sel, int32_t win, int64_t pos0, const int64_t * pos0_dev) {
    const int32_t row = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int64_t p0_eff = pos0_dev ? *pos0_dev : pos0;
    k_sel = min(k_sel, k_far_hier_max_select);
    if (p0_eff <= win || k_sel <= 0 || n <= 0) {
        if (tid == 0) out_nsel[row] = 0;
        return;
    }
    const float * sc = scores + static_cast<size_t>(row) * stride;
    __shared__ uint32_t s_keys[kFarTopkSmem];
    __shared__ int32_t  s_hist[256];
    __shared__ int32_t  s_w[8];
    __shared__ int32_t  s_out[k_far_hier_max_select];
    __shared__ uint32_t s_bin;
    __shared__ int32_t  s_rem;
    __shared__ int32_t  s_tot;
    const bool use_s = n <= kFarTopkSmem;
    if (use_s) {
        for (int32_t i = tid; i < n; i += kFarTopkThreads) s_keys[i] = far_score_key(sc[i]);
        __syncthreads();
    }
    auto key_at = [&](int32_t i) -> uint32_t { return use_s ? s_keys[i] : far_score_key(sc[i]); };

    uint32_t prefix = 0, mask = 0;
    int32_t  k = k_sel, rem = k_sel;
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0;
        __syncthreads();
        for (int32_t i = tid; i < n; i += kFarTopkThreads) {
            const uint32_t key = key_at(i);
            if (key != 0u && (key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 255u], 1);
        }
        __syncthreads();
        const int32_t c    = s_hist[255 - tid]; // bins from the top
        const int32_t incl = far_block_scan256(c, s_w);
        if (shift == 24) {
            if (tid == kFarTopkThreads - 1) s_tot = incl; // every eligible key
            __syncthreads();
            k   = min(k_sel, s_tot);
            rem = k;
            if (k == 0) {
                if (tid == 0) out_nsel[row] = 0;
                return;
            }
        }
        const int32_t excl = incl - c;
        if (excl < rem && rem <= incl) {
            s_bin = static_cast<uint32_t>(255 - tid);
            s_rem = rem - excl;
        }
        __syncthreads();
        prefix |= s_bin << shift;
        mask   |= 255u << shift;
        rem     = s_rem;
        __syncthreads();
    }

    // prefix = the k-th largest key; take every key above it and the first `rem` equal keys by index.
    const int32_t per = (n + kFarTopkThreads - 1) / kFarTopkThreads;
    const int32_t i0  = min(n, tid * per);
    const int32_t i1  = min(n, i0 + per);
    int32_t n_gt = 0, n_eq = 0;
    for (int32_t i = i0; i < i1; ++i) {
        const uint32_t key = key_at(i);
        n_gt += key > prefix ? 1 : 0;
        n_eq += key == prefix ? 1 : 0;
    }
    int32_t o_gt = far_block_scan256(n_gt, s_w) - n_gt;
    int32_t o_eq = far_block_scan256(n_eq, s_w) - n_eq;
    const int32_t gt_total = k - rem;
    for (int32_t i = i0; i < i1; ++i) {
        const uint32_t key = key_at(i);
        if (key > prefix) {
            s_out[o_gt++] = i;
        } else if (key == prefix) {
            if (o_eq < rem) s_out[gt_total + o_eq] = i;
            ++o_eq;
        }
    }
    __syncthreads();
    // map + order in parallel: thread i < k places its id at its rank by (sort_pos, id)
    __shared__ int32_t s_ids[k_far_hier_max_select];
    __shared__ int64_t s_ps[k_far_hier_max_select];
    if (tid < k) {
        const int32_t id = idx_map ? idx_map[static_cast<size_t>(row) * stride + s_out[tid]] : s_out[tid];
        s_ids[tid] = id;
        s_ps[tid]  = sort_pos ? sort_pos[id] : 0;
    }
    __syncthreads();
    if (tid < k) {
        int32_t rank = tid;
        if (sort_pos) {
            const int64_t p = s_ps[tid];
            const int32_t id = s_ids[tid];
            rank = 0;
            for (int32_t j = 0; j < k; ++j) {
                rank += (s_ps[j] < p || (s_ps[j] == p && s_ids[j] < id)) ? 1 : 0;
            }
        }
        out_sel[static_cast<size_t>(row) * out_stride + rank] = s_ids[tid];
    }
    if (tid == 0) out_nsel[row] = k;
}

// Device pointers of one layer's far archive (+ the 2-level summaries when allocated).
struct far_view {
    int8_t  * k_q = nullptr; // [cap][n_kv][128]
    int8_t  * v_q = nullptr;
    __half  * k_s = nullptr; // [cap][n_kv]
    __half  * v_s = nullptr;
    int64_t * pos = nullptr; // [cap] (shared by the layers)
    __half  * ksum = nullptr; // [n_chunks][n_kv][128]
    int64_t * cpos = nullptr; // [n_chunks] (shared)
    __half  * sup_mean = nullptr; // [n_super][n_kv][128]
    __half  * sup_out  = nullptr;
    __half  * sup_max  = nullptr;
    __half  * sup_min  = nullptr;
    int64_t * sup_cpos = nullptr; // [n_super] (shared)
    int64_t * sup_cmin = nullptr;
    int32_t   cap = 0, n_chunks = 0, n_super = 0, n_kv = 0;
};

// Retrieval scratch (VRAM).
struct far_hier_ws {
    float   * sup_scores  = nullptr; // [n_kv][n_super]
    int32_t * sup_sel     = nullptr; // [n_kv][k_far_hier_max_select]
    int32_t * sup_nsel    = nullptr; // [n_kv]
    float   * cand_scores = nullptr; // [n_kv][k_far_super_children * k_far_hier_max_select]
    int32_t * cand        = nullptr; // [n_kv][k_far_super_children * k_far_hier_max_select]
};
constexpr int32_t kFarCandStride = k_far_super_children * k_far_hier_max_select; // 1024

// Super-chunk summaries + positions for the supers covering chunks [c0, c0 + n_chunks_touch).
void far_launch_super_update(const far_view & v, bool layer0, int64_t c0, int32_t n_chunks_touch, cudaStream_t s) {
    const int64_t s0 = c0 / k_far_super_children;
    const int64_t s1 = (c0 + n_chunks_touch - 1) / k_far_super_children;
    const int32_t ns = static_cast<int32_t>(std::min<int64_t>(s1 - s0 + 1, v.n_super));
    if (layer0) {
        k_far_super_pos<<<(ns + 127) / 128, 128, 0, s>>>(v.cpos, v.sup_cpos, v.sup_cmin, s0, ns, v.n_super, -1);
    }
    k_far_update_super<<<dim3(v.n_kv, ns), 128, 0, s>>>(v.ksum, v.cpos, v.sup_mean, v.sup_out, v.sup_max, v.sup_min,
                                                        v.sup_cpos, s0, ns, v.n_super, v.n_kv, -1);
}

// After a truncate to n_keep (far_cpos already truncated): recompute every super that held a position >= n_keep.
// Called once per layer; the super positions (shared by the layers and the guard) are rewritten after the last one.
void far_launch_super_truncate(const far_view & v, bool last_layer, int64_t n_keep, cudaStream_t s) {
    k_far_update_super<<<dim3(v.n_kv, v.n_super), 128, 0, s>>>(v.ksum, v.cpos, v.sup_mean, v.sup_out, v.sup_max,
                                                               v.sup_min, v.sup_cpos, 0, v.n_super, v.n_super, v.n_kv,
                                                               n_keep);
    if (last_layer) {
        k_far_super_pos<<<(v.n_super + 127) / 128, 128, 0, s>>>(v.cpos, v.sup_cpos, v.sup_cmin, 0, v.n_super,
                                                                v.n_super, n_keep);
    }
}

// Stage 1 + stage 2 into out_sel [n_kv][k_far_max_select] / out_nsel [n_kv] (the layout k_far_gather_rerope reads).
void far_launch_hier_select(const far_view & v, const far_hier_ws & w, const float * Q, int32_t n_q, int32_t top_k,
                            int32_t n_super_sel, float gamma, int32_t win, int64_t pos, const int64_t * pos_dev,
                            int32_t * out_sel, int32_t * out_nsel, cudaStream_t s) {
    const int32_t S  = std::max(1, std::min(n_super_sel, k_far_hier_max_select));
    const int32_t g1 = std::max(1, std::min(128, (v.n_super + 31) / 32));
    k_far_score_super<<<dim3(v.n_kv, g1), 256, 0, s>>>(Q, v.sup_mean, v.sup_out, v.sup_max, v.sup_min, v.sup_cmin,
                                                       w.sup_scores, n_q, v.n_kv, v.n_super, gamma,
                                                       top_k, win, pos, pos_dev);
    k_far_topk_radix<<<v.n_kv, kFarTopkThreads, 0, s>>>(w.sup_scores, v.n_super, v.n_super, nullptr, nullptr,
                                                        w.sup_sel, k_far_hier_max_select, w.sup_nsel,
                                                        S, win, pos, pos_dev);
    const int32_t n_cand = S * k_far_super_children;
    k_far_score_children<<<dim3(v.n_kv, (n_cand + 7) / 8), 256, 0, s>>>(Q, v.ksum, v.cpos, w.sup_sel, w.sup_nsel,
                                                                        w.cand_scores, w.cand, kFarCandStride, n_cand,
                                                                        n_q, v.n_kv, top_k, win, pos, pos_dev);
    k_far_topk_radix<<<v.n_kv, kFarTopkThreads, 0, s>>>(w.cand_scores, n_cand, kFarCandStride, w.cand, v.cpos,
                                                        out_sel, k_far_max_select, out_nsel,
                                                        std::min(top_k, k_far_max_select), win, pos, pos_dev);
}

// Process one 16-token shared-memory tile (sK/sV/sValid) for a single Q-head warp:
// 4-way interleaved warp dot reductions hide shuffle latency, then a single tile-level max + __expf rescale
// avoids 15/16 of per-token rescalings and slow non-FTZ libdevice expf calls.
__device__ __forceinline__ void attn_tile_step(
    const float4 qv, const __half (&sK)[kAttnTile][128], const __half (&sV)[kAttnTile][128],
    const int8_t (&sValid)[kAttnTile], int32_t nt, int32_t lane,
    float & m_max, float & l_sum, float & a0, float & a1, float & a2, float & a3) {
    constexpr float scale = 0.08838834764831845f; // 1 / sqrt(128)
    float sc[kAttnTile];
    float m_tile = -FLT_MAX;

#pragma unroll
    for (int32_t t0 = 0; t0 < kAttnTile; t0 += 4) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const bool v0 = (t0 + 0 < nt) && (sValid[t0 + 0] != 0);
        const bool v1 = (t0 + 1 < nt) && (sValid[t0 + 1] != 0);
        const bool v2 = (t0 + 2 < nt) && (sValid[t0 + 2] != 0);
        const bool v3 = (t0 + 3 < nt) && (sValid[t0 + 3] != 0);
        if (v0) {
            const uint2 kh = *reinterpret_cast<const uint2 *>(&sK[t0 + 0][lane * 4]);
            const __half2 * kh2 = reinterpret_cast<const __half2 *>(&kh);
            const float2 k0 = __half22float2(kh2[0]);
            const float2 k1 = __half22float2(kh2[1]);
            d0 = fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, fmaf(qv.z, k1.x, qv.w * k1.y)));
        }
        if (v1) {
            const uint2 kh = *reinterpret_cast<const uint2 *>(&sK[t0 + 1][lane * 4]);
            const __half2 * kh2 = reinterpret_cast<const __half2 *>(&kh);
            const float2 k0 = __half22float2(kh2[0]);
            const float2 k1 = __half22float2(kh2[1]);
            d1 = fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, fmaf(qv.z, k1.x, qv.w * k1.y)));
        }
        if (v2) {
            const uint2 kh = *reinterpret_cast<const uint2 *>(&sK[t0 + 2][lane * 4]);
            const __half2 * kh2 = reinterpret_cast<const __half2 *>(&kh);
            const float2 k0 = __half22float2(kh2[0]);
            const float2 k1 = __half22float2(kh2[1]);
            d2 = fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, fmaf(qv.z, k1.x, qv.w * k1.y)));
        }
        if (v3) {
            const uint2 kh = *reinterpret_cast<const uint2 *>(&sK[t0 + 3][lane * 4]);
            const __half2 * kh2 = reinterpret_cast<const __half2 *>(&kh);
            const float2 k0 = __half22float2(kh2[0]);
            const float2 k1 = __half22float2(kh2[1]);
            d3 = fmaf(qv.x, k0.x, fmaf(qv.y, k0.y, fmaf(qv.z, k1.x, qv.w * k1.y)));
        }
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, off);
            d1 += __shfl_xor_sync(0xffffffffu, d1, off);
            d2 += __shfl_xor_sync(0xffffffffu, d2, off);
            d3 += __shfl_xor_sync(0xffffffffu, d3, off);
        }
        sc[t0 + 0] = v0 ? (d0 * scale) : -FLT_MAX;
        sc[t0 + 1] = v1 ? (d1 * scale) : -FLT_MAX;
        sc[t0 + 2] = v2 ? (d2 * scale) : -FLT_MAX;
        sc[t0 + 3] = v3 ? (d3 * scale) : -FLT_MAX;
        m_tile = fmaxf(m_tile, fmaxf(fmaxf(sc[t0 + 0], sc[t0 + 1]), fmaxf(sc[t0 + 2], sc[t0 + 3])));
    }

    if (m_tile == -FLT_MAX) return;
    if (m_tile > m_max) {
        if (m_max != -FLT_MAX) {
            const float alpha = __expf(m_max - m_tile);
            l_sum *= alpha;
            a0 *= alpha;
            a1 *= alpha;
            a2 *= alpha;
            a3 *= alpha;
        }
        m_max = m_tile;
    }

#pragma unroll
    for (int32_t t = 0; t < kAttnTile; ++t) {
        if (t < nt && sValid[t] != 0) {
            const float p = __expf(sc[t] - m_max);
            const uint2 vh = *reinterpret_cast<const uint2 *>(&sV[t][lane * 4]);
            const __half2 * vh2 = reinterpret_cast<const __half2 *>(&vh);
            const float2 v0 = __half22float2(vh2[0]);
            const float2 v1 = __half22float2(vh2[1]);
            l_sum += p;
            a0 = fmaf(p, v0.x, a0);
            a1 = fmaf(p, v0.y, a1);
            a2 = fmaf(p, v1.x, a2);
            a3 = fmaf(p, v1.y, a3);
        }
    }
}

__device__ __forceinline__ void attn_blk_token_step(
    const float4 qv, const float4 kv_k, const float4 kv_v,
    float & m_max, float & l_sum, float & a0, float & a1, float & a2, float & a3) {
    constexpr float scale = 0.08838834764831845f;
    float dot = fmaf(qv.x, kv_k.x, fmaf(qv.y, kv_k.y, fmaf(qv.z, kv_k.z, qv.w * kv_k.w)));
    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    const float sc = dot * scale;
    if (sc > m_max) {
        if (m_max != -FLT_MAX) {
            const float alpha = __expf(m_max - sc);
            l_sum *= alpha;
            a0 *= alpha;
            a1 *= alpha;
            a2 *= alpha;
            a3 *= alpha;
        }
        m_max = sc;
        l_sum += 1.0f;
        a0 += kv_v.x;
        a1 += kv_v.y;
        a2 += kv_v.z;
        a3 += kv_v.w;
    } else {
        const float p = __expf(sc - m_max);
        l_sum += p;
        a0 = fmaf(p, kv_v.x, a0);
        a1 = fmaf(p, kv_v.y, a1);
        a2 = fmaf(p, kv_v.z, a2);
        a3 = fmaf(p, kv_v.w, a3);
    }
}

template <int SPLITS>
__global__ void k_block_gqa_attn_split(const float * __restrict__ Q,
                                       const __half * __restrict__ K_ring, const __half * __restrict__ V_ring,
                                       const int64_t * __restrict__ pos_ring,
                                       const float * __restrict__ K_blk, const float * __restrict__ V_blk,
                                       float * __restrict__ part_o,  // [B, n_q, SPLITS, 128]
                                       float * __restrict__ part_ml, // [B, n_q, SPLITS, 2] (m, l)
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

    const float4 qv = (warp < gqa)
        ? *reinterpret_cast<const float4 *>(Q + (static_cast<size_t>(bi) * n_q + qh) * 128 + lane * 4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    __shared__ __half sK[kAttnTile][128];
    __shared__ __half sV[kAttnTile][128];
    __shared__ int8_t sValid[kAttnTile];

    const int32_t kv_stride = n_kv * 128;
    const int32_t n_far_active = (far_nsel != nullptr) ? far_nsel[kvh] : 0;
    const int64_t local_min_pos = (n_far_active > 0) ? (p0_eff - (win - n_far_active * k_far_chunk)) : (qpos - win + 1);

    // 1. Sliding-window context ring in striped 16-token tiles across SPLITS
    for (int32_t j0 = sp * kAttnTile; j0 < win; j0 += SPLITS * kAttnTile) {
        const int32_t nt = min(kAttnTile, win - j0);
        int32_t v_me = 0;
        if (tid < nt) {
            const int64_t kpos = pos_ring[j0 + tid];
            v_me = (kpos >= 0 && kpos < p0_eff && kpos >= local_min_pos) ? 1 : 0;
            sValid[tid] = static_cast<int8_t>(v_me);
        }
        if (!__syncthreads_or(v_me)) {
            continue;
        }

        const int32_t lt = tid >> 4;
        const int32_t lc = (tid & 15) << 3;
        if (lt < nt && sValid[lt]) {
            const size_t off = static_cast<size_t>(j0 + lt) * kv_stride + kvh * 128 + lc;
            *reinterpret_cast<uint4 *>(&sK[lt][lc]) = *reinterpret_cast<const uint4 *>(K_ring + off);
            *reinterpret_cast<uint4 *>(&sV[lt][lc]) = *reinterpret_cast<const uint4 *>(V_ring + off);
        }
        __syncthreads();

        if (warp < gqa) {
            attn_tile_step(qv, sK, sV, sValid, nt, lane, m_max, l_sum, a0, a1, a2, a3);
        }
        __syncthreads();
    }

    // 1b. Pre-gathered, delta-RoPE'd far chunks in [n_kv][K*16][128] FP16 (pure uint4 loads!)
    if (n_far_active > 0) {
        const size_t kvh_base = static_cast<size_t>(kvh) * k_far_max_select * k_far_chunk;
        for (int32_t fi = sp; fi < n_far_active; fi += SPLITS) {
            const size_t frow0 = kvh_base + static_cast<size_t>(fi) * k_far_chunk;
            int32_t v_me = 0;
            if (tid < k_far_chunk) {
                const int8_t fv = far_valid[frow0 + tid];
                sValid[tid] = fv;
                v_me = fv != 0 ? 1 : 0;
            }
            if (!__syncthreads_or(v_me)) {
                continue;
            }
            const int32_t lt = tid >> 4;
            const int32_t lc = (tid & 15) << 3;
            if (sValid[lt]) {
                const size_t off = (frow0 + lt) * 128 + lc;
                *reinterpret_cast<uint4 *>(&sK[lt][lc]) = *reinterpret_cast<const uint4 *>(far_k16 + off);
                *reinterpret_cast<uint4 *>(&sV[lt][lc]) = *reinterpret_cast<const uint4 *>(far_v16 + off);
            }
            __syncthreads();
            if (warp < gqa) {
                attn_tile_step(qv, sK, sV, sValid, k_far_chunk, lane, m_max, l_sum, a0, a1, a2, a3);
            }
            __syncthreads();
        }
    }

    // 2. Stripe the B non-causal block tokens across splits (F32 K_blk, V_blk)
    if (warp < gqa) {
        for (int32_t j = sp; j < B; j += SPLITS) {
            const size_t off = static_cast<size_t>(j) * kv_stride + kvh * 128 + lane * 4;
            const float4 kv_k = *reinterpret_cast<const float4 *>(K_blk + off);
            const float4 kv_v = *reinterpret_cast<const float4 *>(V_blk + off);
            attn_blk_token_step(qv, kv_k, kv_v, m_max, l_sum, a0, a1, a2, a3);
        }
        const size_t base = (static_cast<size_t>(bi) * n_q + qh) * SPLITS + sp;
        *reinterpret_cast<float4 *>(part_o + base * 128 + lane * 4) = make_float4(a0, a1, a2, a3);
        if (lane == 0) {
            part_ml[base * 2 + 0] = m_max;
            part_ml[base * 2 + 1] = l_sum;
        }
    }
}

// Multi-slot split GQA attention: each slot s_idx = bi / B_slot attends only to its own KV ring, far chunks, and
// B_slot non-causal block tokens (zero cross-slot leakage, shares attn_tile_step with k_block_gqa_attn_split).
template <int SPLITS>
__global__ void k_block_gqa_attn_split_multi(const float * __restrict__ Q,
                                             multi_attn_slots ma,
                                             const float * __restrict__ K_blk, const float * __restrict__ V_blk,
                                             float * __restrict__ part_o,
                                             float * __restrict__ part_ml,
                                             int32_t nm, int32_t B_slot, int32_t n_q, int32_t n_kv, int32_t win) {
    const int32_t kvh = blockIdx.x;
    const int32_t bi  = blockIdx.y;
    const int32_t sp  = blockIdx.z;
    if (bi >= nm * B_slot) return;
    const int32_t s_idx  = bi / B_slot;
    const int32_t bi_loc = bi - s_idx * B_slot;
    const int32_t tid  = threadIdx.x;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t gqa  = n_q / n_kv;
    const int32_t qh   = kvh * gqa + warp;
    const int64_t p0_eff = ma.pos0[s_idx];
    const int64_t qpos   = p0_eff + bi_loc;

    const float4 qv = (warp < gqa)
        ? *reinterpret_cast<const float4 *>(Q + (static_cast<size_t>(bi) * n_q + qh) * 128 + lane * 4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    __shared__ __half sK[kAttnTile][128];
    __shared__ __half sV[kAttnTile][128];
    __shared__ int8_t sValid[kAttnTile];

    const int32_t kv_stride   = n_kv * 128;
    const __half  * K_ring    = ma.k_ring[s_idx];
    const __half  * V_ring    = ma.v_ring[s_idx];
    const int64_t * pos_ring  = ma.pos_ring[s_idx];
    const __half  * far_k16   = ma.far_k16[s_idx];
    const __half  * far_v16   = ma.far_v16[s_idx];
    const int8_t  * far_valid = ma.far_valid[s_idx];
    const int32_t * far_nsel  = ma.far_nsel[s_idx];
    const int32_t n_far_active = (far_nsel != nullptr) ? far_nsel[kvh] : 0;
    const int64_t local_min_pos = (n_far_active > 0) ? (p0_eff - (win - n_far_active * k_far_chunk)) : (qpos - win + 1);

    for (int32_t j0 = sp * kAttnTile; j0 < win; j0 += SPLITS * kAttnTile) {
        const int32_t nt = min(kAttnTile, win - j0);
        int32_t v_me = 0;
        if (tid < nt) {
            const int64_t kpos = pos_ring[j0 + tid];
            v_me = (kpos >= 0 && kpos < p0_eff && kpos >= local_min_pos) ? 1 : 0;
            sValid[tid] = static_cast<int8_t>(v_me);
        }
        if (!__syncthreads_or(v_me)) continue;
        const int32_t lt = tid >> 4;
        const int32_t lc = (tid & 15) << 3;
        if (lt < nt && sValid[lt]) {
            const size_t off = static_cast<size_t>(j0 + lt) * kv_stride + kvh * 128 + lc;
            *reinterpret_cast<uint4 *>(&sK[lt][lc]) = *reinterpret_cast<const uint4 *>(K_ring + off);
            *reinterpret_cast<uint4 *>(&sV[lt][lc]) = *reinterpret_cast<const uint4 *>(V_ring + off);
        }
        __syncthreads();
        if (warp < gqa) {
            attn_tile_step(qv, sK, sV, sValid, nt, lane, m_max, l_sum, a0, a1, a2, a3);
        }
        __syncthreads();
    }

    if (n_far_active > 0) {
        const size_t kvh_base = static_cast<size_t>(kvh) * k_far_max_select * k_far_chunk;
        for (int32_t fi = sp; fi < n_far_active; fi += SPLITS) {
            const size_t frow0 = kvh_base + static_cast<size_t>(fi) * k_far_chunk;
            int32_t v_me = 0;
            if (tid < k_far_chunk) {
                const int8_t fv = far_valid[frow0 + tid];
                sValid[tid] = fv;
                v_me = fv != 0 ? 1 : 0;
            }
            if (!__syncthreads_or(v_me)) continue;
            const int32_t lt = tid >> 4;
            const int32_t lc = (tid & 15) << 3;
            if (sValid[lt]) {
                const size_t off = (frow0 + lt) * 128 + lc;
                *reinterpret_cast<uint4 *>(&sK[lt][lc]) = *reinterpret_cast<const uint4 *>(far_k16 + off);
                *reinterpret_cast<uint4 *>(&sV[lt][lc]) = *reinterpret_cast<const uint4 *>(far_v16 + off);
            }
            __syncthreads();
            if (warp < gqa) {
                attn_tile_step(qv, sK, sV, sValid, k_far_chunk, lane, m_max, l_sum, a0, a1, a2, a3);
            }
            __syncthreads();
        }
    }

    if (warp < gqa) {
        const int32_t j0 = s_idx * B_slot;
        for (int32_t j = sp; j < B_slot; j += SPLITS) {
            const size_t off = static_cast<size_t>(j0 + j) * kv_stride + kvh * 128 + lane * 4;
            const float4 kv_k = *reinterpret_cast<const float4 *>(K_blk + off);
            const float4 kv_v = *reinterpret_cast<const float4 *>(V_blk + off);
            attn_blk_token_step(qv, kv_k, kv_v, m_max, l_sum, a0, a1, a2, a3);
        }
        const size_t base = (static_cast<size_t>(bi) * n_q + qh) * SPLITS + sp;
        *reinterpret_cast<float4 *>(part_o + base * 128 + lane * 4) = make_float4(a0, a1, a2, a3);
        if (lane == 0) {
            part_ml[base * 2 + 0] = m_max;
            part_ml[base * 2 + 1] = l_sum;
        }
    }
}

template <int SPLITS>
__global__ void k_block_gqa_attn_merge(const float * __restrict__ part_o,
                                       const float * __restrict__ part_ml,
                                       float * __restrict__ out,
                                       int32_t B, int32_t n_q,
                                       __half * __restrict__ out16 = nullptr) {
    const int32_t qh = blockIdx.x;
    const int32_t bi = blockIdx.y;
    const int32_t d  = threadIdx.x; // 0..127
    if (qh >= n_q || bi >= B || d >= 128) return;
    const size_t base0 = (static_cast<size_t>(bi) * n_q + qh) * SPLITS;

    float m_all = -FLT_MAX;
#pragma unroll
    for (int32_t sp = 0; sp < SPLITS; ++sp) {
        const float l = part_ml[(base0 + sp) * 2 + 1];
        if (l > 0.0f) {
            m_all = fmaxf(m_all, part_ml[(base0 + sp) * 2 + 0]);
        }
    }
    float l_all = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int32_t sp = 0; sp < SPLITS; ++sp) {
        const float m = part_ml[(base0 + sp) * 2 + 0];
        const float l = part_ml[(base0 + sp) * 2 + 1];
        if (l > 0.0f) {
            const float w = __expf(m - m_all);
            l_all += l * w;
            acc   = fmaf(part_o[(base0 + sp) * 128 + d], w, acc);
        }
    }
    const float val = (l_all > 0.0f) ? (acc / l_all) : 0.0f;
    const size_t idx = (static_cast<size_t>(bi) * n_q + qh) * 128 + d;
    if (out != nullptr)   out[idx]   = val;
    if (out16 != nullptr) out16[idx] = __float2half(val);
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

[[maybe_unused]] __global__ void k_f32_to_f16(const float * __restrict__ in, __half * __restrict__ out, int32_t n) {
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

// Fast 1-barrier stage-1 top-16 for partitions with <= 2048 elements (8 per thread, covers 2-card 248K vocab).
// Each of the 8 warps extracts its exact sorted top-16 using warp shuffles (0 CTA barriers), syncs once, then
// warp 0 runs an exact 16-step 8-way k-way merge. Bitwise identical to k_top16_stage1_ref.
__global__ void __launch_bounds__(kTop16Threads)
k_top16_stage1_fast8(const float * __restrict__ logits, int32_t rows, int32_t n_cols, int32_t id_offset,
                     float * __restrict__ part_v, int32_t * __restrict__ part_id) {
    const int32_t p = blockIdx.x;
    const int32_t r = blockIdx.y;
    if (r >= rows) return;
    const int32_t chunk = (n_cols + kTop16Parts - 1) / kTop16Parts;
    const int32_t c0 = p * chunk;
    const int32_t c1 = min(n_cols, c0 + chunk);
    const float * row_ptr = logits + static_cast<size_t>(r) * n_cols;
    const int32_t tid  = threadIdx.x;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    __shared__ float   sw_v[kTop16Warps][16];
    __shared__ int32_t sw_i[kTop16Warps][16];

    const int32_t wbase = c0 + warp * 256;
    float cache[8];
#pragma unroll
    for (int32_t u = 0; u < 8; ++u) {
        const int32_t c = wbase + u * 32 + lane;
        cache[u] = c < c1 ? row_ptr[c] : __int_as_float(0x7fc00000);
    }

    float   last_v = 0.0f;
    int32_t last_i = 0;
#pragma unroll
    for (int32_t k = 0; k < 16; ++k) {
        float   bv = -FLT_MAX;
        int32_t bi = 0x7fffffff;
#pragma unroll
        for (int32_t u = 0; u < 8; ++u) {
            const int32_t gid = id_offset + wbase + u * 32 + lane;
            const float   v   = cache[u];
            if (k > 0 && !better_cand(last_v, last_i, v, gid)) continue;
            if (better_cand(v, gid, bv, bi)) {
                bv = v;
                bi = gid;
            }
        }
        warp_best_cand(bv, bi);
        last_v = bv;
        last_i = bi;
        if (lane == 0) {
            sw_v[warp][k] = bv;
            sw_i[warp][k] = bi;
        }
    }
    __syncthreads();

    if (warp == 0) {
        int32_t ptr = 0;
        float   cv  = lane < kTop16Warps ? sw_v[lane][0] : -FLT_MAX;
        int32_t ci  = lane < kTop16Warps ? sw_i[lane][0] : 0x7fffffff;
        float   my_v = -FLT_MAX;
        int32_t my_i = 0x7fffffff;
#pragma unroll
        for (int32_t k = 0; k < 16; ++k) {
            float   bv = cv;
            int32_t bi = ci;
            int32_t bw = lane;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (better_cand(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            bv = __shfl_sync(0xffffffffu, bv, 0);
            bi = __shfl_sync(0xffffffffu, bi, 0);
            bw = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == k) {
                my_v = bv;
                my_i = bi;
            }
            if (lane == bw && lane < kTop16Warps) {
                ++ptr;
                cv = ptr < 16 ? sw_v[lane][ptr] : -FLT_MAX;
                ci = ptr < 16 ? sw_i[lane][ptr] : 0x7fffffff;
            }
        }
        if (lane < 16) {
            const size_t dst = (static_cast<size_t>(r) * kTop16Parts + p) * 16 + lane;
            part_v[dst]  = my_v;
            part_id[dst] = my_i;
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

// ---- Part A: Lossless draft-only Q4_0 lm_head + fused per-CTA top-16 reduction ----
// Inspired by sunjeewa/amperegen: build a compact block-32 symmetric Q4_0 copy of the target lm_head (18 bytes / 32
// weights, split layout: q4_qs [M][K/2] + q4_d [M][K/32] FP16) for speculative drafting only (target verification
// continues to run the exact target lm_head, keeping generation 100% lossless), and fuse Q4_0 x Q8_1 __dp4a with
// per-CTA warp-register top-16 reduction to eliminate the full [rows][M] F32 logits write/read buffer.

constexpr int32_t kQ4Block        = 32;
constexpr int32_t kQ4HeadWarps    = 8;
constexpr int32_t kQ4HeadThreads  = kQ4HeadWarps * 32; // 256
constexpr int32_t kQ4Top16Parts   = 240; // divides 80 SMs/CUs (V100, 6900 XT) and 30 SMs (Pascal); 240*16/256 = 15
constexpr int32_t kQ4MaxSmemBytes = 36864; // <= 36 KiB dynamic SMEM (+ 1.2 KiB static < 48 KiB Pascal sm_61 limit)

__device__ __forceinline__ float load_f16_unaligned(const uint8_t * p) {
    const uint16_t bits = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ void decode_k4_scale_min(int32_t j, const uint8_t * q, uint32_t & sc, uint32_t & mn) {
    if (j < 4) {
        sc = q[j] & 63u;
        mn = q[j + 4] & 63u;
    } else {
        sc = (q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Quantize one target lm_head shard [M][K] into split Q4_0: q4_qs [M][K/2] (GGML nibble order: lo = 0..15, hi = 16..31)
// and q4_d [M][K/32] FP16 scales. 1 thread per 32-weight block.
template <int32_t SRC_FMT>
__global__ void __launch_bounds__(256)
k_quant_lm_head_q4_0(const uint8_t * __restrict__ src, uint8_t * __restrict__ q4_qs, __half * __restrict__ q4_d,
                     int32_t M, int32_t K) {
    const int32_t nb  = K / kQ4Block;
    const size_t  idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t  tot = static_cast<size_t>(M) * nb;
    if (idx >= tot) return;

    const int32_t m  = static_cast<int32_t>(idx / static_cast<size_t>(nb));
    const int32_t kb = static_cast<int32_t>(idx - static_cast<size_t>(m) * nb);

    float w[32];
    if constexpr (SRC_FMT == static_cast<int32_t>(lm_head_src_fmt::dp2_q8_0)) {
        const int32_t tile = m >> 3;
        const int32_t row  = m & 7;
        const int32_t step = kb >> 3;
        const int32_t b_in = kb & 7;
        const int32_t nq   = min(4, (K - 256 * step) / 64);
        const int32_t q    = b_in >> 1;
        const int32_t hb   = b_in & 1;
        const int32_t li   = row * nq + q;
        const size_t  rb   = static_cast<size_t>(nb) * 34;
        const uint8_t * p  = src + static_cast<size_t>(tile) * 8 * rb + static_cast<size_t>(step) * 2176;
        const uint8_t * q0 = p + static_cast<size_t>(hb * 2 + 0) * 128 * nq + 16 * li;
        const uint8_t * q1 = p + static_cast<size_t>(hb * 2 + 1) * 128 * nq + 16 * li;
        const float     d  = load_f16_unaligned(p + static_cast<size_t>(512) * nq + 4 * li + 2 * hb);
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
            w[j]      = d * static_cast<float>(static_cast<int8_t>(q0[j]));
            w[j + 16] = d * static_cast<float>(static_cast<int8_t>(q1[j]));
        }
    } else if constexpr (SRC_FMT == static_cast<int32_t>(lm_head_src_fmt::dp2_q6_k)) {
        const int32_t tile = m >> 3;
        const int32_t row  = m & 7;
        const int32_t step = kb >> 3;
        const int32_t b_in = kb & 7;
        const int32_t n    = b_in >> 2;
        const int32_t i    = b_in & 3;
        const size_t  rb   = static_cast<size_t>(K / 256) * 210;
        const uint8_t * p  = src + static_cast<size_t>(tile) * 8 * rb + static_cast<size_t>(step) * 1680;
        const float     d  = load_f16_unaligned(p + 1664 + 2 * row);
        const int8_t  * sc = reinterpret_cast<const int8_t *>(p + 1536 + 16 * row);
        const int32_t li0  = 4 * row + 2 * n;
        const int32_t li1  = li0 + 1;
        const uint8_t * ql0 = p + ((i & 1) ? 512 : 0) + 16 * li0;
        const uint8_t * ql1 = p + ((i & 1) ? 512 : 0) + 16 * li1;
        const uint8_t * qh0 = p + 1024 + 16 * li0;
        const uint8_t * qh1 = p + 1024 + 16 * li1;
        const float     s0  = d * static_cast<float>(sc[8 * n + 2 * i + 0]);
        const float     s1  = d * static_cast<float>(sc[8 * n + 2 * i + 1]);
        const int32_t   sh_l = (i >= 2) ? 4 : 0;
        const int32_t   sh_h = 2 * i;
#pragma unroll
        for (int32_t l = 0; l < 16; ++l) {
            const int32_t qv0 = static_cast<int32_t>(((ql0[l] >> sh_l) & 0x0fu) | (((qh0[l] >> sh_h) & 3u) << 4)) - 32;
            const int32_t qv1 = static_cast<int32_t>(((ql1[l] >> sh_l) & 0x0fu) | (((qh1[l] >> sh_h) & 3u) << 4)) - 32;
            w[l]      = s0 * static_cast<float>(qv0);
            w[l + 16] = s1 * static_cast<float>(qv1);
        }
    } else if constexpr (SRC_FMT == static_cast<int32_t>(lm_head_src_fmt::dp2_q5_k)) {
        const int32_t tile = m >> 3;
        const int32_t row  = m & 7;
        const int32_t step = kb >> 3;
        const int32_t b_in = kb & 7;
        const int32_t q    = b_in >> 1;
        const int32_t hb   = b_in & 1;
        const int32_t li   = 4 * row + q;
        const size_t  rb   = static_cast<size_t>(K / 256) * 176;
        const uint8_t * p  = src + static_cast<size_t>(tile) * 8 * rb + static_cast<size_t>(step) * 1408;
        const uint8_t * qs0 = p + 16 * li;
        const uint8_t * qs1 = p + 512 + 16 * li;
        const uint8_t * qh0 = p + 1024 + 16 * row;
        const uint8_t * qh1 = p + 1152 + 16 * row;
        const uint8_t * hd  = p + 1280 + 16 * row;
        const float     d    = load_f16_unaligned(hd);
        const float     dmin = load_f16_unaligned(hd + 2);
        uint32_t sc = 0, mn = 0;
        decode_k4_scale_min(b_in, hd + 4, sc, mn);
        const float f_sc = d * static_cast<float>(sc);
        const float m_sc = dmin * static_cast<float>(mn);
        const int32_t hbit = b_in;
#pragma unroll
        for (int32_t l = 0; l < 16; ++l) {
            const uint32_t n0 = hb ? (qs0[l] >> 4) : (qs0[l] & 0x0fu);
            const uint32_t n1 = hb ? (qs1[l] >> 4) : (qs1[l] & 0x0fu);
            const uint32_t b0 = (qh0[l] >> hbit) & 1u;
            const uint32_t b1 = (qh1[l] >> hbit) & 1u;
            w[l]      = f_sc * static_cast<float>(n0 | (b0 << 4)) - m_sc;
            w[l + 16] = f_sc * static_cast<float>(n1 | (b1 << 4)) - m_sc;
        }
    } else if constexpr (SRC_FMT == static_cast<int32_t>(lm_head_src_fmt::raw_q8_0)) {
        const uint8_t * blk = src + (static_cast<size_t>(m) * nb + kb) * 34;
        const float d = load_f16_unaligned(blk);
#pragma unroll
        for (int32_t j = 0; j < 32; ++j) {
            w[j] = d * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
        }
    } else if constexpr (SRC_FMT == static_cast<int32_t>(lm_head_src_fmt::raw_q6_k)) {
        const int32_t step = kb >> 3;
        const int32_t b_in = kb & 7;
        const int32_t n    = b_in >> 2;
        const int32_t i    = b_in & 3;
        const uint8_t * sb = src + (static_cast<size_t>(m) * (K / 256) + step) * 210;
        const float     d  = load_f16_unaligned(sb + 208);
        const int8_t  * sc = reinterpret_cast<const int8_t *>(sb + 192);
        const uint8_t * ql = sb + 64 * n + ((i & 1) ? 32 : 0);
        const uint8_t * qh = sb + 128 + 32 * n;
        const float     s0 = d * static_cast<float>(sc[8 * n + 2 * i + 0]);
        const float     s1 = d * static_cast<float>(sc[8 * n + 2 * i + 1]);
        const int32_t sh_l = (i >= 2) ? 4 : 0;
        const int32_t sh_h = 2 * i;
#pragma unroll
        for (int32_t l = 0; l < 16; ++l) {
            const int32_t qv0 = static_cast<int32_t>(((ql[l] >> sh_l) & 0x0fu) | (((qh[l] >> sh_h) & 3u) << 4)) - 32;
            const int32_t qv1 = static_cast<int32_t>(((ql[l + 16] >> sh_l) & 0x0fu) | (((qh[l + 16] >> sh_h) & 3u) << 4)) - 32;
            w[l]      = s0 * static_cast<float>(qv0);
            w[l + 16] = s1 * static_cast<float>(qv1);
        }
    } else if constexpr (SRC_FMT == static_cast<int32_t>(lm_head_src_fmt::raw_q5_k)) {
        const int32_t step = kb >> 3;
        const int32_t b_in = kb & 7;
        const int32_t q    = b_in >> 1;
        const int32_t hb   = b_in & 1;
        const uint8_t * sb = src + (static_cast<size_t>(m) * (K / 256) + step) * 176;
        const float     d    = load_f16_unaligned(sb);
        const float     dmin = load_f16_unaligned(sb + 2);
        uint32_t sc = 0, mn = 0;
        decode_k4_scale_min(b_in, sb + 4, sc, mn);
        const float f_sc = d * static_cast<float>(sc);
        const float m_sc = dmin * static_cast<float>(mn);
        const uint8_t * qh = sb + 16;
        const uint8_t * qs = sb + 48 + 32 * q;
#pragma unroll
        for (int32_t l = 0; l < 32; ++l) {
            const uint32_t nib = hb ? (qs[l] >> 4) : (qs[l] & 0x0fu);
            const uint32_t hib = (qh[l] >> b_in) & 1u;
            w[l] = f_sc * static_cast<float>(nib | (hib << 4)) - m_sc;
        }
    } else {
        // Dense F32 [M][K]
        const float * row = reinterpret_cast<const float *>(src) + static_cast<size_t>(m) * K + static_cast<size_t>(kb) * kQ4Block;
#pragma unroll
        for (int32_t j = 0; j < 32; ++j) {
            w[j] = row[j];
        }
    }

    // Symmetric Q4_0 block quantization (signed scale d = max_v / -8 so max-abs maps to -8, using all 16 levels -8..7).
    float max_abs = 0.0f;
    float max_val = 0.0f;
#pragma unroll
    for (int32_t j = 0; j < 32; ++j) {
        const float av = fabsf(w[j]);
        if (av > max_abs) {
            max_abs = av;
            max_val = w[j];
        }
    }
    const __half dh = __float2half(max_val * (-0.125f));
    const float  dq = __half2float(dh);
    const float  id = (dq != 0.0f) ? (1.0f / dq) : 0.0f;
    uint8_t * dst_qs = q4_qs + idx * 16;
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        int32_t q0 = __float2int_rn(w[j] * id) + 8;
        int32_t q1 = __float2int_rn(w[j + 16] * id) + 8;
        q0 = max(0, min(15, q0));
        q1 = max(0, min(15, q1));
        dst_qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
    q4_d[idx] = dh;
}

// Fused Q4_0 x Q8_1 (fn::act codes/scales) lm_head + per-CTA warp-register exact top-16 reduction.
// Stage 1: kQ4Top16Parts CTAs, 8 warps/CTA. Each warp maintains its own sorted top-16 in lanes 0..15 across all
// N_STATIC draft rows with zero per-row barriers; epilogue reduces the 8 warps' 128 candidates to exact top-16 per CTA.
template <int32_t N_STATIC, bool STAGED>
__global__ void __launch_bounds__(kQ4HeadThreads)
k_q4_lm_head_top16(const uint8_t * __restrict__ q4_qs, const __half * __restrict__ q4_d,
                   const int8_t * __restrict__ x_codes, const float * __restrict__ x_scales,
                   int32_t M, int32_t K, int32_t id_offset,
                   float * __restrict__ part_v, int32_t * __restrict__ part_i) {
    extern __shared__ uint8_t smem[];
    __shared__ float   s_red_v[128];
    __shared__ int32_t s_red_i[128];
    __shared__ float   wv[2][kQ4HeadWarps];
    __shared__ int32_t wi[2][kQ4HeadWarps];

    const int32_t p    = blockIdx.x;
    const int32_t tid  = threadIdx.x;
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t nb   = K / kQ4Block;
    const int32_t k16  = K / 16;
    const float   neg_inf = __int_as_float(static_cast<int32_t>(0xff800000u));

    int4  * x_lds   = reinterpret_cast<int4 *>(smem);
    float * xd_lds  = reinterpret_cast<float *>(x_lds + (STAGED ? N_STATIC * k16 : 0));
    float * xs8_lds = xd_lds + (STAGED ? N_STATIC * nb : 0);

    if constexpr (STAGED) {
        const int4 * xc4 = reinterpret_cast<const int4 *>(x_codes);
        for (int32_t i = tid; i < N_STATIC * k16; i += kQ4HeadThreads) {
            x_lds[i] = xc4[i];
        }
        const float2 * xs2 = reinterpret_cast<const float2 *>(x_scales);
        for (int32_t i = tid; i < N_STATIC * nb; i += kQ4HeadThreads) {
            const float2 ds = xs2[i];
            xd_lds[i]  = ds.x;
            xs8_lds[i] = -8.0f * ds.y;
        }
        __syncthreads();
    }

    float   top_v[N_STATIC];
    int32_t top_i[N_STATIC];
#pragma unroll
    for (int32_t n = 0; n < N_STATIC; ++n) {
        top_v[n] = neg_inf;
        top_i[n] = 0x7fffffff;
    }

    const int32_t chunk = (M + kQ4Top16Parts - 1) / kQ4Top16Parts;
    const int32_t m_beg = p * chunk;
    const int32_t m_end = min(M, m_beg + chunk);

    for (int32_t m = m_beg + warp; m < m_end; m += kQ4HeadWarps) {
        const uint4  * wq_row = reinterpret_cast<const uint4 *>(q4_qs + static_cast<size_t>(m) * (K / 2));
        const __half * wd_row = q4_d + static_cast<size_t>(m) * nb;
        float acc[N_STATIC];
#pragma unroll
        for (int32_t n = 0; n < N_STATIC; ++n) acc[n] = 0.0f;

        for (int32_t kb = lane; kb < nb; kb += 32) {
            const uint4   wq  = wq_row[kb];
            const float   dw  = __half2float(wd_row[kb]);
            const int32_t lo0 = static_cast<int32_t>(wq.x & 0x0f0f0f0fu);
            const int32_t lo1 = static_cast<int32_t>(wq.y & 0x0f0f0f0fu);
            const int32_t lo2 = static_cast<int32_t>(wq.z & 0x0f0f0f0fu);
            const int32_t lo3 = static_cast<int32_t>(wq.w & 0x0f0f0f0fu);
            const int32_t hi0 = static_cast<int32_t>((wq.x >> 4) & 0x0f0f0f0fu);
            const int32_t hi1 = static_cast<int32_t>((wq.y >> 4) & 0x0f0f0f0fu);
            const int32_t hi2 = static_cast<int32_t>((wq.z >> 4) & 0x0f0f0f0fu);
            const int32_t hi3 = static_cast<int32_t>((wq.w >> 4) & 0x0f0f0f0fu);

#pragma unroll
            for (int32_t n = 0; n < N_STATIC; ++n) {
                int4  x0, x1;
                float dx, sx8;
                if constexpr (STAGED) {
                    x0  = x_lds[n * k16 + kb * 2 + 0];
                    x1  = x_lds[n * k16 + kb * 2 + 1];
                    dx  = xd_lds[n * nb + kb];
                    sx8 = xs8_lds[n * nb + kb];
                } else {
                    const int4 * xr = reinterpret_cast<const int4 *>(x_codes + static_cast<size_t>(n) * K);
                    x0 = xr[kb * 2 + 0];
                    x1 = xr[kb * 2 + 1];
                    const float2 ds = reinterpret_cast<const float2 *>(x_scales)[static_cast<size_t>(n) * nb + kb];
                    dx  = ds.x;
                    sx8 = -8.0f * ds.y;
                }
                int32_t dot = __dp4a(lo0, x0.x, 0);
                dot = __dp4a(lo1, x0.y, dot);
                dot = __dp4a(lo2, x0.z, dot);
                dot = __dp4a(lo3, x0.w, dot);
                dot = __dp4a(hi0, x1.x, dot);
                dot = __dp4a(hi1, x1.y, dot);
                dot = __dp4a(hi2, x1.z, dot);
                dot = __dp4a(hi3, x1.w, dot);
                acc[n] = fmaf(dw, fmaf(dx, static_cast<float>(dot), sx8), acc[n]);
            }
        }

        const int32_t gid = id_offset + m;
#pragma unroll
        for (int32_t n = 0; n < N_STATIC; ++n) {
            float v = acc[n];
#pragma unroll
            for (int32_t off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            const float   min_v = __shfl_sync(0xffffffffu, top_v[n], 15);
            const int32_t min_i = __shfl_sync(0xffffffffu, top_i[n], 15);
            if (better_cand(v, gid, min_v, min_i)) {
                const bool     beat = (lane < 16) && better_cand(v, gid, top_v[n], top_i[n]);
                const uint32_t mask = __ballot_sync(0xffffffffu, beat) & 0xffffu;
                const int32_t  pos  = __ffs(static_cast<int32_t>(mask)) - 1;
                const float    pv   = __shfl_up_sync(0xffffffffu, top_v[n], 1);
                const int32_t  pi   = __shfl_up_sync(0xffffffffu, top_i[n], 1);
                if (lane == pos) {
                    top_v[n] = v;
                    top_i[n] = gid;
                } else if (lane > pos && lane < 16) {
                    top_v[n] = pv;
                    top_i[n] = pi;
                }
            }
        }
    }

    // Epilogue: merge the 8 warps' 128 candidates per draft row into this CTA's exact top-16.
#pragma unroll
    for (int32_t n = 0; n < N_STATIC; ++n) {
        if (lane < 16) {
            s_red_v[warp * 16 + lane] = top_v[n];
            s_red_i[warp * 16 + lane] = top_i[n];
        }
        __syncthreads();

        const float   cv = (tid < 128) ? s_red_v[tid] : neg_inf;
        const int32_t ci = (tid < 128) ? s_red_i[tid] : 0x7fffffff;
        float   last_v = 0.0f, my_v = neg_inf;
        int32_t last_i = 0,    my_i = 0x7fffffff;
        for (int32_t k = 0; k < 16; ++k) {
            float   bv = neg_inf;
            int32_t bi = 0x7fffffff;
            if ((k == 0 || better_cand(last_v, last_i, cv, ci)) && better_cand(cv, ci, bv, bi)) {
                bv = cv;
                bi = ci;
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
            const size_t dst = (static_cast<size_t>(n) * kQ4Top16Parts + p) * 16 + tid;
            part_v[dst] = my_v;
            part_i[dst] = my_i;
        }
        __syncthreads();
    }
}

// Stage 2 for k_q4_lm_head_top16: 1 block per draft row reduces kQ4Top16Parts * 16 = 3840 candidates -> exact top-16.
__global__ void __launch_bounds__(kTop16Threads)
k_q4_top16_stage2(const float * __restrict__ part_v, const int32_t * __restrict__ part_i,
                  int32_t rows, float * __restrict__ out_v, int32_t * __restrict__ out_i) {
    constexpr int32_t kTotal = kQ4Top16Parts * 16;
    constexpr int32_t kPer   = kTotal / kTop16Threads; // 15
    static_assert(kPer * kTop16Threads == kTotal, "kQ4Top16Parts * 16 must divide 256");

    const int32_t r = blockIdx.x;
    if (r >= rows) return;
    const float *   pv      = part_v + static_cast<size_t>(r) * kTotal;
    const int32_t * pi      = part_i + static_cast<size_t>(r) * kTotal;
    const int32_t   tid     = threadIdx.x;
    const float     neg_inf = __int_as_float(static_cast<int32_t>(0xff800000u));

    __shared__ float   wv[2][kTop16Warps];
    __shared__ int32_t wi[2][kTop16Warps];

    float   cv[kPer];
    int32_t ci[kPer];
#pragma unroll
    for (int32_t u = 0; u < kPer; ++u) {
        cv[u] = pv[tid + u * kTop16Threads];
        ci[u] = pi[tid + u * kTop16Threads];
    }

    float   last_v = 0.0f, my_v = neg_inf;
    int32_t last_i = 0,    my_i = 0x7fffffff;
    for (int32_t k = 0; k < 16; ++k) {
        float   bv = neg_inf;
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
        const bool none = (my_i == 0x7fffffff);
        out_v[static_cast<size_t>(r) * 16 + tid] = none ? -FLT_MAX : my_v;
        out_i[static_cast<size_t>(r) * 16 + tid] = none ? 0 : my_i;
    }
}

// ---- Part B: Zero-VRAM pinned-mapped host-RAM GPU CandidateSelector walk + TP2 top-16 merge ----
// Inspired by sunjeewa/amperegen: keep the ~254 MiB BF16 predecessor/successor codebooks in zero-copy pinned mapped
// host RAM (0 MiB VRAM), merge Card 0 + Card 1 top-16 on GPU, and walk all d_want draft positions in a single
// 256-thread block (16 candidates x 16 lanes over rank 256 -> only 17 rows x 512 B = 8.7 KiB/step over PCIe).

// 1-warp (32-lane) exact bitonic merge of two cards' top-16 lists [d_want][16] -> global top-16 [d_want][16].
__global__ void __launch_bounds__(32)
k_merge_top16(const float * __restrict__ v0, const int32_t * __restrict__ i0,
              const float * __restrict__ v1, const int32_t * __restrict__ i1,
              float * __restrict__ out_v, int32_t * __restrict__ out_i,
              int32_t d_want) {
    const int32_t r    = blockIdx.x;
    const int32_t lane = threadIdx.x;
    if (r >= d_want) return;

    float   val = (lane < 16) ? v0[r * 16 + lane] : v1[r * 16 + (lane - 16)];
    int32_t id  = (lane < 16) ? i0[r * 16 + lane] : i1[r * 16 + (lane - 16)];

#pragma unroll
    for (int32_t size = 2; size <= 32; size <<= 1) {
        const bool dir = ((lane & size) == 0);
#pragma unroll
        for (int32_t stride = size >> 1; stride > 0; stride >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, val, stride);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, id, stride);
            const bool partner_hi   = ((lane & stride) == 0);
            const bool want_better  = (dir == partner_hi);
            const bool o_is_better  = better_cand(ov, oi, val, id);
            const bool me_is_better = better_cand(val, id, ov, oi);
            if (want_better ? o_is_better : me_is_better) {
                val = ov;
                id  = oi;
            }
        }
    }
    if (lane < 16) {
        out_v[r * 16 + lane] = val;
        out_i[r * 16 + lane] = id;
    }
}

constexpr int32_t kSelMaxRank = 512;

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __int_as_float(static_cast<int32_t>(static_cast<uint32_t>(b) << 16));
}

// 1 block of 256 threads (16 candidates x 16 lanes over selector_rank <= 512, R % 8 == 0):
// Reads pred_cb_dev / succ_cb_dev directly from zero-copy pinned mapped host memory (0 MiB VRAM).
__global__ void __launch_bounds__(256)
k_dflash_selector_walk_greedy(const uint16_t * __restrict__ pred_cb_dev,
                              const uint16_t * __restrict__ succ_cb_dev,
                              const float * __restrict__ hp_dev,
                              const float * __restrict__ top16_v_dev,
                              const int32_t * __restrict__ top16_i_dev,
                              int32_t anchor_tok, int32_t d_want, int32_t R, int32_t V,
                              float softcap_post,
                              int32_t * __restrict__ out_prop, float * __restrict__ out_probs) {
    const int32_t tid  = threadIdx.x; // 0..255
    const int32_t cand = tid >> 4;    // 0..15
    const int32_t lid  = tid & 15;    // 0..15 (16 lanes per candidate)

    __shared__ float   s_cond[kSelMaxRank];
    __shared__ float   s_scores[16];
    __shared__ float   s_cvals[16];
    __shared__ int32_t s_cids[16];
    __shared__ int32_t s_pred;

    if (tid == 0) {
        s_pred = anchor_tok;
    }
    __syncthreads();

    const int32_t n8 = R >> 3;
    for (int32_t i = 0; i < d_want; ++i) {
        const int32_t pred = s_pred;
        if (pred < 0 || pred >= V) {
            if (tid == 0) {
                for (int32_t j = i; j < d_want; ++j) {
                    out_prop[j] = -1;
                    if (out_probs != nullptr) out_probs[j] = 0.0f;
                }
            }
            return;
        }

        // Load pred row (coalesced across 256 threads) and compute cond[r] = pred_cb[pred, r] * hp[i, r]
        const uint16_t * a_row = pred_cb_dev + static_cast<size_t>(pred) * R;
        const float    * hpi   = hp_dev + static_cast<size_t>(i) * R;
        for (int32_t r = tid; r < R; r += 256) {
            s_cond[r] = bf16_u16_to_f32(a_row[r]) * hpi[r];
        }
        if (tid < 16) {
            s_cvals[tid] = top16_v_dev[static_cast<size_t>(i) * 16 + tid];
            s_cids[tid]  = top16_i_dev[static_cast<size_t>(i) * 16 + tid];
        }
        __syncthreads();

        const int32_t cid = s_cids[cand];
        float dot = 0.0f;
        if (cid >= 0 && cid < V) {
            const uint4 * b_row4 = reinterpret_cast<const uint4 *>(succ_cb_dev + static_cast<size_t>(cid) * R);
            for (int32_t g = lid; g < n8; g += 16) {
                const uint4   bv = b_row4[g];
                const int32_t r0 = g * 8;
                const float4  c0 = *reinterpret_cast<const float4 *>(s_cond + r0);
                const float4  c1 = *reinterpret_cast<const float4 *>(s_cond + r0 + 4);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.x & 0xffffu) << 16)), c0.x, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.x & 0xffff0000u)),     c0.y, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.y & 0xffffu) << 16)), c0.z, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.y & 0xffff0000u)),     c0.w, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.z & 0xffffu) << 16)), c1.x, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.z & 0xffff0000u)),     c1.y, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.w & 0xffffu) << 16)), c1.z, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.w & 0xffff0000u)),     c1.w, dot);
            }
        }
        // Half-warp reduction across the 16 lanes of each candidate (lanes 0..15 and 16..31 never cross).
#pragma unroll
        for (int32_t off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lid == 0) {
            float sc = -FLT_MAX;
            if (cid >= 0 && cid < V) {
                sc = s_cvals[cand] + dot;
                if (softcap_post > 0.0f) {
                    sc = softcap_post * tanhf(sc / softcap_post);
                }
                if (!isfinite(sc)) {
                    sc = (sc > 0.0f) ? FLT_MAX : -FLT_MAX;
                }
            }
            s_scores[cand] = sc;
        }
        __syncthreads();

        if (tid == 0) {
            int32_t best_j  = -1;
            float   best_sc = -FLT_MAX;
            for (int32_t k = 0; k < 16; ++k) {
                if (s_cids[k] < 0 || s_cids[k] >= V) continue;
                if (best_j < 0 || s_scores[k] > best_sc) {
                    best_sc = s_scores[k];
                    best_j  = k;
                }
            }
            if (best_j < 0) {
                out_prop[i] = -1;
                if (out_probs != nullptr) out_probs[i] = 0.0f;
                s_pred = -1;
            } else {
                if (out_probs != nullptr) {
                    float sum = 0.0f;
                    for (int32_t k = 0; k < 16; ++k) {
                        if (s_cids[k] >= 0 && s_cids[k] < V) {
                            sum += expf(s_scores[k] - best_sc);
                        }
                    }
                    out_probs[i] = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
                }
                const int32_t chosen = s_cids[best_j];
                out_prop[i] = chosen;
                s_pred      = chosen;
            }
        }
        __syncthreads();
    }
}

// Parallel multi-slot greedy selector walk: 1 block of 256 threads per slot (blockIdx.x = 0..nm-1).
struct joint_sel_greedy_args {
    int32_t anchor[kMaxJointSlots];
};

__global__ void __launch_bounds__(256)
k_dflash_selector_walk_greedy_joint(const uint16_t * __restrict__ pred_cb_dev,
                                    const uint16_t * __restrict__ succ_cb_dev,
                                    const float * __restrict__ hp_dev,
                                    const float * __restrict__ top16_v_dev,
                                    const int32_t * __restrict__ top16_i_dev,
                                    joint_sel_greedy_args ja, int32_t nm, int32_t dd,
                                    int32_t R, int32_t V, float softcap_post,
                                    int32_t * __restrict__ out_prop, float * __restrict__ out_probs) {
    const int32_t s_idx = blockIdx.x;
    if (s_idx >= nm) return;
    const size_t row_off = static_cast<size_t>(s_idx) * dd;
    const float   * hp_s = hp_dev + row_off * R;
    const float   * tv_s = top16_v_dev + row_off * 16;
    const int32_t * ti_s = top16_i_dev + row_off * 16;
    int32_t * prop_s  = out_prop + row_off;
    float   * probs_s = out_probs != nullptr ? (out_probs + row_off) : nullptr;

    const int32_t tid  = threadIdx.x;
    const int32_t cand = tid >> 4;
    const int32_t lid  = tid & 15;

    __shared__ float   s_cond[kSelMaxRank];
    __shared__ float   s_scores[16];
    __shared__ float   s_cvals[16];
    __shared__ int32_t s_cids[16];
    __shared__ int32_t s_pred;

    if (tid == 0) s_pred = ja.anchor[s_idx];
    __syncthreads();

    const int32_t n8 = R >> 3;
    for (int32_t i = 0; i < dd; ++i) {
        const int32_t pred = s_pred;
        if (pred < 0 || pred >= V) {
            if (tid == 0) {
                for (int32_t j = i; j < dd; ++j) {
                    prop_s[j] = -1;
                    if (probs_s != nullptr) probs_s[j] = 0.0f;
                }
            }
            return;
        }
        const uint16_t * a_row = pred_cb_dev + static_cast<size_t>(pred) * R;
        const float    * hpi   = hp_s + static_cast<size_t>(i) * R;
        for (int32_t r = tid; r < R; r += 256) {
            s_cond[r] = bf16_u16_to_f32(a_row[r]) * hpi[r];
        }
        if (tid < 16) {
            s_cvals[tid] = tv_s[static_cast<size_t>(i) * 16 + tid];
            s_cids[tid]  = ti_s[static_cast<size_t>(i) * 16 + tid];
        }
        __syncthreads();

        const int32_t cid = s_cids[cand];
        float dot = 0.0f;
        if (cid >= 0 && cid < V) {
            const uint4 * b_row4 = reinterpret_cast<const uint4 *>(succ_cb_dev + static_cast<size_t>(cid) * R);
            for (int32_t g = lid; g < n8; g += 16) {
                const uint4   bv = b_row4[g];
                const int32_t r0 = g * 8;
                const float4  c0 = *reinterpret_cast<const float4 *>(s_cond + r0);
                const float4  c1 = *reinterpret_cast<const float4 *>(s_cond + r0 + 4);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.x & 0xffffu) << 16)), c0.x, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.x & 0xffff0000u)),     c0.y, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.y & 0xffffu) << 16)), c0.z, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.y & 0xffff0000u)),     c0.w, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.z & 0xffffu) << 16)), c1.x, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.z & 0xffff0000u)),     c1.y, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.w & 0xffffu) << 16)), c1.z, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.w & 0xffff0000u)),     c1.w, dot);
            }
        }
#pragma unroll
        for (int32_t off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lid == 0) {
            float sc = -FLT_MAX;
            if (cid >= 0 && cid < V) {
                sc = s_cvals[cand] + dot;
                if (softcap_post > 0.0f) sc = softcap_post * tanhf(sc / softcap_post);
                if (!isfinite(sc)) sc = (sc > 0.0f) ? FLT_MAX : -FLT_MAX;
            }
            s_scores[cand] = sc;
        }
        __syncthreads();

        if (tid == 0) {
            int32_t best_j  = -1;
            float   best_sc = -FLT_MAX;
            for (int32_t k = 0; k < 16; ++k) {
                if (s_cids[k] < 0 || s_cids[k] >= V) continue;
                if (best_j < 0 || s_scores[k] > best_sc) {
                    best_sc = s_scores[k];
                    best_j  = k;
                }
            }
            if (best_j < 0) {
                prop_s[i] = -1;
                if (probs_s != nullptr) probs_s[i] = 0.0f;
                s_pred = -1;
            } else {
                if (probs_s != nullptr) {
                    float sum = 0.0f;
                    for (int32_t k = 0; k < 16; ++k) {
                        if (s_cids[k] >= 0 && s_cids[k] < V) {
                            sum += expf(s_scores[k] - best_sc);
                        }
                    }
                    probs_s[i] = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
                }
                const int32_t chosen = s_cids[best_j];
                prop_s[i] = chosen;
                s_pred    = chosen;
            }
        }
        __syncthreads();
    }
}

// Compact top-16 proposal packet (132 B per row) for fast P2P transfer to Card 1.
struct df2_q_pkt {
    int32_t n;
    int32_t id[selector_k];
    float   q[selector_k];
};

__host__ __device__ __forceinline__ double df2_next_u01(uint64_t & rng_state) {
    uint64_t x = rng_state ? rng_state : 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return static_cast<double>((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}

// 1 block of 256 threads on dev0: runs the sampled CandidateSelector walk over top-16, writes Card 0's fn::samp::qlist
// directly, and optionally emits compact df2_q_pkt for Card 1 unpack. Target verify reads the exact F32 q[] written
// here, so speculative rejection sampling preserves the exact target distribution.
__global__ void __launch_bounds__(256)
k_dflash_selector_walk_sampled(const uint16_t * __restrict__ pred_cb_dev,
                               const uint16_t * __restrict__ succ_cb_dev,
                               const float * __restrict__ hp_dev,
                               const float * __restrict__ top16_v_dev,
                               const int32_t * __restrict__ top16_i_dev,
                               int32_t anchor_tok, int32_t d_want, int32_t R, int32_t V,
                               float softcap_post,
                               float temp, float top_p, float min_p, int32_t top_k, uint64_t rng_state,
                               int32_t * __restrict__ out_prop, float * __restrict__ out_probs,
                               fn::samp::qlist * __restrict__ out_qlist_c0,
                               df2_q_pkt * __restrict__ out_pkt_c0) {
    const int32_t tid  = threadIdx.x; // 0..255
    const int32_t cand = tid >> 4;    // 0..15
    const int32_t lid  = tid & 15;    // 0..15

    __shared__ float   s_cond[kSelMaxRank];
    __shared__ float   s_scores[16];
    __shared__ float   s_cvals[16];
    __shared__ int32_t s_cids[16];
    __shared__ int32_t s_pred;

    if (tid == 0) {
        s_pred = anchor_tok;
    }
    __syncthreads();

    const int32_t n8    = R >> 3;
    const float   inv_t = 1.0f / fmaxf(temp, 1e-6f);
    uint64_t      rng   = rng_state;

    for (int32_t i = 0; i < d_want; ++i) {
        const int32_t pred = s_pred;
        if (pred < 0 || pred >= V) {
            if (tid == 0) {
                for (int32_t j = i; j < d_want; ++j) {
                    out_prop[j] = -1;
                    if (out_probs != nullptr) out_probs[j] = 0.0f;
                    if (out_qlist_c0 != nullptr) out_qlist_c0[j].n = 0;
                    if (out_pkt_c0 != nullptr) out_pkt_c0[j].n = 0;
                }
            }
            return;
        }

        const uint16_t * a_row = pred_cb_dev + static_cast<size_t>(pred) * R;
        const float    * hpi   = hp_dev + static_cast<size_t>(i) * R;
        for (int32_t r = tid; r < R; r += 256) {
            s_cond[r] = bf16_u16_to_f32(a_row[r]) * hpi[r];
        }
        if (tid < 16) {
            s_cvals[tid] = top16_v_dev[static_cast<size_t>(i) * 16 + tid];
            s_cids[tid]  = top16_i_dev[static_cast<size_t>(i) * 16 + tid];
        }
        __syncthreads();

        const int32_t cid = s_cids[cand];
        float dot = 0.0f;
        if (cid >= 0 && cid < V) {
            const uint4 * b_row4 = reinterpret_cast<const uint4 *>(succ_cb_dev + static_cast<size_t>(cid) * R);
            for (int32_t g = lid; g < n8; g += 16) {
                const uint4   bv = b_row4[g];
                const int32_t r0 = g * 8;
                const float4  c0 = *reinterpret_cast<const float4 *>(s_cond + r0);
                const float4  c1 = *reinterpret_cast<const float4 *>(s_cond + r0 + 4);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.x & 0xffffu) << 16)), c0.x, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.x & 0xffff0000u)),     c0.y, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.y & 0xffffu) << 16)), c0.z, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.y & 0xffff0000u)),     c0.w, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.z & 0xffffu) << 16)), c1.x, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.z & 0xffff0000u)),     c1.y, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.w & 0xffffu) << 16)), c1.z, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.w & 0xffff0000u)),     c1.w, dot);
            }
        }
#pragma unroll
        for (int32_t off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lid == 0) {
            float sc = -FLT_MAX;
            if (cid >= 0 && cid < V) {
                sc = s_cvals[cand] + dot;
                if (softcap_post > 0.0f) {
                    sc = softcap_post * tanhf(sc / softcap_post);
                }
                if (!isfinite(sc)) {
                    sc = (sc > 0.0f) ? FLT_MAX : -FLT_MAX;
                }
            }
            s_scores[cand] = sc;
        }
        __syncthreads();

        if (tid == 0) {
            int32_t raw_ord[16];
            int32_t n_raw = 0;
            for (int32_t k = 0; k < 16; ++k) {
                if (s_cids[k] >= 0 && s_cids[k] < V) {
                    raw_ord[n_raw++] = k;
                }
            }
            // Stable insertion sort descending by score
            for (int32_t k = 1; k < n_raw; ++k) {
                const int32_t key = raw_ord[k];
                const float   ksc = s_scores[key];
                int32_t       j   = k - 1;
                while (j >= 0 && s_scores[raw_ord[j]] < ksc) {
                    raw_ord[j + 1] = raw_ord[j];
                    --j;
                }
                raw_ord[j + 1] = key;
            }
            // Deduplicate token IDs (keeping highest-scored entry) so q_list never holds duplicate IDs
            int32_t ord[16];
            int32_t n_valid = 0;
            for (int32_t k = 0; k < n_raw; ++k) {
                const int32_t tok = s_cids[raw_ord[k]];
                bool seen = false;
                for (int32_t p = 0; p < n_valid; ++p) {
                    if (s_cids[ord[p]] == tok) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) {
                    ord[n_valid++] = raw_ord[k];
                }
            }
            if (top_k > 0 && top_k < n_valid) {
                n_valid = top_k;
            }

            float   probs[16];
            int32_t toks[16];
            int32_t n_keep = 0;
            if (n_valid == 0) {
                n_keep   = 1;
                toks[0]  = 0;
                probs[0] = 1.0f;
            } else {
                const double max_sc = static_cast<double>(s_scores[ord[0]]);
                const double inv_td = static_cast<double>(inv_t);
                double sum = 0.0;
                for (int32_t k = 0; k < n_valid; ++k) {
                    const double w = exp((static_cast<double>(s_scores[ord[k]]) - max_sc) * inv_td);
                    probs[k] = static_cast<float>(w);
                    sum += w;
                }
                if (sum > 0.0 && isfinite(sum)) {
                    const float inv_sum0 = static_cast<float>(1.0 / sum);
                    for (int32_t k = 0; k < n_valid; ++k) probs[k] *= inv_sum0;
                } else {
                    probs[0] = 1.0f;
                    for (int32_t k = 1; k < n_valid; ++k) probs[k] = 0.0f;
                }

                const float p_max = probs[0];
                float cum = 0.0f;
                for (int32_t k = 0; k < n_valid; ++k) {
                    if (n_keep > 0 && min_p > 0.0f && probs[k] < min_p * p_max) break;
                    ++n_keep;
                    cum += probs[k];
                    if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
                }
                if (n_keep < 1) n_keep = 1;
                if (cum > 0.0f && isfinite(cum)) {
                    const float renorm = 1.0f / cum;
                    for (int32_t k = 0; k < n_keep; ++k) {
                        probs[k] *= renorm;
                        toks[k] = s_cids[ord[k]];
                    }
                } else {
                    n_keep   = 1;
                    probs[0] = 1.0f;
                    toks[0]  = s_cids[ord[0]];
                }
            }

            double s_f32 = 0.0;
            for (int32_t k = 0; k < n_keep; ++k) s_f32 += static_cast<double>(probs[k]);
            if (out_qlist_c0 != nullptr) out_qlist_c0[i].n = n_keep;
            if (out_pkt_c0 != nullptr)   out_pkt_c0[i].n   = n_keep;
            for (int32_t k = 0; k < n_keep; ++k) {
                if (out_qlist_c0 != nullptr) {
                    out_qlist_c0[i].id[k] = toks[k];
                    out_qlist_c0[i].q[k]  = probs[k];
                }
                if (out_pkt_c0 != nullptr) {
                    out_pkt_c0[i].id[k] = toks[k];
                    out_pkt_c0[i].q[k]  = probs[k];
                }
            }
            double  u        = df2_next_u01(rng) * s_f32;
            int32_t pick_ord = n_keep - 1;
            for (int32_t k = 0; k < n_keep; ++k) {
                u -= static_cast<double>(probs[k]);
                if (u < 0.0) {
                    pick_ord = k;
                    break;
                }
            }
            const int32_t pick = toks[pick_ord];
            out_prop[i] = pick;
            // Report pre-draw mode probability probs[0] (independent of the drawn token pick) so causal EV truncation
            // stays mathematically unbiased under temperature > 0.
            if (out_probs != nullptr) out_probs[i] = probs[0];
            s_pred = pick;
        }
        __syncthreads();
    }
}

// Parallel multi-slot mixed greedy/sampled selector walk: 1 block of 256 threads per slot (blockIdx.x = 0..nm-1).
struct joint_sel_sampled_args {
    int32_t           anchor[kMaxJointSlots];
    uint8_t           sampled[kMaxJointSlots];
    uint8_t           send_c1[kMaxJointSlots];
    float             temp[kMaxJointSlots];
    float             top_p[kMaxJointSlots];
    float             min_p[kMaxJointSlots];
    int32_t           top_k[kMaxJointSlots];
    uint64_t          rng0[kMaxJointSlots];
    fn::samp::qlist * ql0[kMaxJointSlots];
};

__global__ void __launch_bounds__(256)
k_dflash_selector_walk_sampled_joint(const uint16_t * __restrict__ pred_cb_dev,
                                     const uint16_t * __restrict__ succ_cb_dev,
                                     const float * __restrict__ hp_dev,
                                     const float * __restrict__ top16_v_dev,
                                     const int32_t * __restrict__ top16_i_dev,
                                     joint_sel_sampled_args ja, int32_t nm, int32_t dd,
                                     int32_t R, int32_t V, float softcap_post,
                                     int32_t * __restrict__ out_prop, float * __restrict__ out_probs,
                                     df2_q_pkt * __restrict__ out_pkt_c0) {
    const int32_t s_idx = blockIdx.x;
    if (s_idx >= nm) return;
    const size_t row_off = static_cast<size_t>(s_idx) * dd;
    const float   * hp_s = hp_dev + row_off * R;
    const float   * tv_s = top16_v_dev + row_off * 16;
    const int32_t * ti_s = top16_i_dev + row_off * 16;
    int32_t         * prop_s  = out_prop + row_off;
    float           * probs_s = out_probs != nullptr ? (out_probs + row_off) : nullptr;
    fn::samp::qlist * ql0_s   = ja.ql0[s_idx];
    df2_q_pkt       * pkt_s   = (ja.send_c1[s_idx] && out_pkt_c0 != nullptr) ? (out_pkt_c0 + row_off) : nullptr;
    const bool        is_samp = ja.sampled[s_idx] != 0;

    const int32_t tid   = threadIdx.x;
    const int32_t cand  = tid >> 4;
    const int32_t lid   = tid & 15;
    const float   inv_t = is_samp ? (1.0f / fmaxf(ja.temp[s_idx], 1e-6f)) : 1.0f;
    const float   top_p = ja.top_p[s_idx];
    const float   min_p = ja.min_p[s_idx];
    const int32_t top_k = ja.top_k[s_idx];
    uint64_t      rng   = ja.rng0[s_idx];

    __shared__ float   s_cond[kSelMaxRank];
    __shared__ float   s_scores[16];
    __shared__ float   s_cvals[16];
    __shared__ int32_t s_cids[16];
    __shared__ int32_t s_pred;

    if (tid == 0) s_pred = ja.anchor[s_idx];
    __syncthreads();

    const int32_t n8 = R >> 3;
    for (int32_t i = 0; i < dd; ++i) {
        const int32_t pred = s_pred;
        if (pred < 0 || pred >= V) {
            if (tid == 0) {
                for (int32_t j = i; j < dd; ++j) {
                    prop_s[j] = -1;
                    if (probs_s != nullptr) probs_s[j] = 0.0f;
                    if (ql0_s != nullptr) ql0_s[j].n = 0;
                    if (pkt_s != nullptr) pkt_s[j].n = 0;
                }
            }
            return;
        }
        const uint16_t * a_row = pred_cb_dev + static_cast<size_t>(pred) * R;
        const float    * hpi   = hp_s + static_cast<size_t>(i) * R;
        for (int32_t r = tid; r < R; r += 256) {
            s_cond[r] = bf16_u16_to_f32(a_row[r]) * hpi[r];
        }
        if (tid < 16) {
            s_cvals[tid] = tv_s[static_cast<size_t>(i) * 16 + tid];
            s_cids[tid]  = ti_s[static_cast<size_t>(i) * 16 + tid];
        }
        __syncthreads();

        const int32_t cid = s_cids[cand];
        float dot = 0.0f;
        if (cid >= 0 && cid < V) {
            const uint4 * b_row4 = reinterpret_cast<const uint4 *>(succ_cb_dev + static_cast<size_t>(cid) * R);
            for (int32_t g = lid; g < n8; g += 16) {
                const uint4   bv = b_row4[g];
                const int32_t r0 = g * 8;
                const float4  c0 = *reinterpret_cast<const float4 *>(s_cond + r0);
                const float4  c1 = *reinterpret_cast<const float4 *>(s_cond + r0 + 4);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.x & 0xffffu) << 16)), c0.x, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.x & 0xffff0000u)),     c0.y, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.y & 0xffffu) << 16)), c0.z, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.y & 0xffff0000u)),     c0.w, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.z & 0xffffu) << 16)), c1.x, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.z & 0xffff0000u)),     c1.y, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>((bv.w & 0xffffu) << 16)), c1.z, dot);
                dot = fmaf(__int_as_float(static_cast<int32_t>(bv.w & 0xffff0000u)),     c1.w, dot);
            }
        }
#pragma unroll
        for (int32_t off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (lid == 0) {
            float sc = -FLT_MAX;
            if (cid >= 0 && cid < V) {
                sc = s_cvals[cand] + dot;
                if (softcap_post > 0.0f) sc = softcap_post * tanhf(sc / softcap_post);
                if (!isfinite(sc)) sc = (sc > 0.0f) ? FLT_MAX : -FLT_MAX;
            }
            s_scores[cand] = sc;
        }
        __syncthreads();

        if (tid == 0) {
            if (!is_samp) {
                int32_t best_j  = 0;
                float   best_sc = s_scores[0];
                for (int32_t k = 1; k < 16; ++k) {
                    if (s_scores[k] > best_sc) { best_sc = s_scores[k]; best_j = k; }
                }
                if (probs_s != nullptr) {
                    float sum = 0.0f;
                    for (int32_t k = 0; k < 16; ++k) sum += expf(s_scores[k] - best_sc);
                    probs_s[i] = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                }
                const int32_t chosen = s_cids[best_j];
                prop_s[i] = chosen;
                s_pred    = chosen;
            } else {
                int32_t raw_ord[16];
                int32_t n_raw = 0;
                for (int32_t k = 0; k < 16; ++k) {
                    if (s_cids[k] >= 0 && s_cids[k] < V) raw_ord[n_raw++] = k;
                }
                for (int32_t k = 1; k < n_raw; ++k) {
                    const int32_t key = raw_ord[k];
                    const float   ksc = s_scores[key];
                    int32_t j = k - 1;
                    while (j >= 0 && s_scores[raw_ord[j]] < ksc) {
                        raw_ord[j + 1] = raw_ord[j];
                        --j;
                    }
                    raw_ord[j + 1] = key;
                }
                int32_t ord[16];
                int32_t n_valid = 0;
                for (int32_t k = 0; k < n_raw; ++k) {
                    const int32_t tok = s_cids[raw_ord[k]];
                    bool seen = false;
                    for (int32_t p = 0; p < n_valid; ++p) {
                        if (s_cids[ord[p]] == tok) { seen = true; break; }
                    }
                    if (!seen) ord[n_valid++] = raw_ord[k];
                }
                if (top_k > 0 && top_k < n_valid) n_valid = top_k;

                float   probs[16];
                int32_t toks[16];
                int32_t n_keep = 0;
                if (n_valid == 0) {
                    n_keep = 1; toks[0] = 0; probs[0] = 1.0f;
                } else {
                    const double max_sc = static_cast<double>(s_scores[ord[0]]);
                    const double inv_td = static_cast<double>(inv_t);
                    double sum = 0.0;
                    for (int32_t k = 0; k < n_valid; ++k) {
                        const double w = exp((static_cast<double>(s_scores[ord[k]]) - max_sc) * inv_td);
                        probs[k] = static_cast<float>(w);
                        sum += w;
                    }
                    if (sum > 0.0 && isfinite(sum)) {
                        const float inv_sum0 = static_cast<float>(1.0 / sum);
                        for (int32_t k = 0; k < n_valid; ++k) probs[k] *= inv_sum0;
                    } else {
                        probs[0] = 1.0f;
                        for (int32_t k = 1; k < n_valid; ++k) probs[k] = 0.0f;
                    }
                    const float p_max = probs[0];
                    float cum = 0.0f;
                    for (int32_t k = 0; k < n_valid; ++k) {
                        if (n_keep > 0 && min_p > 0.0f && probs[k] < min_p * p_max) break;
                        ++n_keep;
                        cum += probs[k];
                        if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
                    }
                    if (n_keep < 1) n_keep = 1;
                    if (cum > 0.0f && isfinite(cum)) {
                        const float renorm = 1.0f / cum;
                        for (int32_t k = 0; k < n_keep; ++k) {
                            probs[k] *= renorm;
                            toks[k] = s_cids[ord[k]];
                        }
                    } else {
                        n_keep = 1; probs[0] = 1.0f; toks[0] = s_cids[ord[0]];
                    }
                }
                double s_f32 = 0.0;
                for (int32_t k = 0; k < n_keep; ++k) s_f32 += static_cast<double>(probs[k]);
                if (ql0_s != nullptr) ql0_s[i].n = n_keep;
                if (pkt_s != nullptr) pkt_s[i].n = n_keep;
                for (int32_t k = 0; k < n_keep; ++k) {
                    if (ql0_s != nullptr) { ql0_s[i].id[k] = toks[k]; ql0_s[i].q[k] = probs[k]; }
                    if (pkt_s != nullptr) { pkt_s[i].id[k] = toks[k]; pkt_s[i].q[k] = probs[k]; }
                }
                double  u        = df2_next_u01(rng) * s_f32;
                int32_t pick_ord = n_keep - 1;
                for (int32_t k = 0; k < n_keep; ++k) {
                    u -= static_cast<double>(probs[k]);
                    if (u < 0.0) { pick_ord = k; break; }
                }
                const int32_t pick = toks[pick_ord];
                prop_s[i] = pick;
                if (probs_s != nullptr) probs_s[i] = probs[0];
                s_pred = pick;
            }
        }
        __syncthreads();
    }
}

// 1 warp per row on Card 1: unpacks compact top-16 packets into fn::samp::qlist.
__global__ void __launch_bounds__(32)
k_unpack_q_list(const df2_q_pkt * __restrict__ pkt, fn::samp::qlist * __restrict__ dst, int32_t rows) {
    const int32_t r    = blockIdx.x;
    const int32_t lane = threadIdx.x;
    if (r >= rows) return;
    const int32_t n = pkt[r].n;
    if (lane == 0) {
        dst[r].n = n;
    }
    if (lane < n && lane < selector_k) {
        dst[r].id[lane] = pkt[r].id[lane];
        dst[r].q[lane]  = pkt[r].q[lane];
    }
}

bool launch_q4_lm_head_top16(const uint8_t * q4_qs, const __half * q4_d, int32_t n_vocab, int32_t k,
                             int32_t rows, const int8_t * x_codes, const float * x_scales,
                             int32_t id_offset, float * part_v, int32_t * part_i,
                             float * out_vals_dev, int32_t * out_ids_dev, cudaStream_t cs, std::string & err) {
    if (rows < 1 || rows > max_draft_out) {
        return fail(err, "dflash2: q4_lm_head_top16 rows outside 1..max_draft_out");
    }
    if (n_vocab < 1 || k < kQ4Block || (k % kQ4Block) != 0) {
        return fail(err, "dflash2: q4_lm_head_top16 invalid shape");
    }
    const size_t row_bytes = static_cast<size_t>(k) + static_cast<size_t>(k / kQ4Block) * 8;
    const int32_t max_chunk = (rows > 8 || static_cast<size_t>(rows) * row_bytes > static_cast<size_t>(kQ4MaxSmemBytes))
                                  ? std::max(1, std::min(8, static_cast<int32_t>(kQ4MaxSmemBytes / row_bytes)))
                                  : rows;
    for (int32_t r0 = 0; r0 < rows; r0 += max_chunk) {
        const int32_t rc           = std::min(max_chunk, rows - r0);
        const size_t  staged_bytes = static_cast<size_t>(rc) * row_bytes;
        const bool    use_staged   = (staged_bytes <= static_cast<size_t>(kQ4MaxSmemBytes));
        const size_t  smem_bytes   = use_staged ? staged_bytes : 0;
        const int8_t * xc = x_codes + static_cast<size_t>(r0) * k;
        const float  * xs = x_scales + static_cast<size_t>(r0) * (k / kQ4Block) * 2;
        float        * pv = part_v + static_cast<size_t>(r0) * kQ4Top16Parts * 16;
        int32_t      * pi = part_i + static_cast<size_t>(r0) * kQ4Top16Parts * 16;
        float        * ov = out_vals_dev + static_cast<size_t>(r0) * 16;
        int32_t      * oi = out_ids_dev + static_cast<size_t>(r0) * 16;

        auto dispatch = [&](auto n_tag) {
            constexpr int32_t N_S = decltype(n_tag)::value;
            if (use_staged) {
                k_q4_lm_head_top16<N_S, true><<<kQ4Top16Parts, kQ4HeadThreads, smem_bytes, cs>>>(
                    q4_qs, q4_d, xc, xs, n_vocab, k, id_offset, pv, pi);
            } else {
                k_q4_lm_head_top16<N_S, false><<<kQ4Top16Parts, kQ4HeadThreads, 0, cs>>>(
                    q4_qs, q4_d, xc, xs, n_vocab, k, id_offset, pv, pi);
            }
        };
        switch (rc) {
            case 1: dispatch(std::integral_constant<int32_t, 1>{}); break;
            case 2: dispatch(std::integral_constant<int32_t, 2>{}); break;
            case 3: dispatch(std::integral_constant<int32_t, 3>{}); break;
            case 4: dispatch(std::integral_constant<int32_t, 4>{}); break;
            case 5: dispatch(std::integral_constant<int32_t, 5>{}); break;
            case 6: dispatch(std::integral_constant<int32_t, 6>{}); break;
            case 7: dispatch(std::integral_constant<int32_t, 7>{}); break;
            case 8: dispatch(std::integral_constant<int32_t, 8>{}); break;
            default: return fail(err, "dflash2: q4_lm_head_top16 unsupported rows");
        }
        k_q4_top16_stage2<<<rc, kTop16Threads, 0, cs>>>(pv, pi, rc, ov, oi);
    }
    return cu_ok(cudaGetLastError(), "q4_lm_head_top16", err);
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

    // One linear weight [M][K]: FP16, packed 8-row-tile Q8, row-major Q8, or native GGUF Q4_K / Q4_0
    struct wmat {
        __half  * f16 = nullptr; // [M][K] FP16
        int8_t  * q   = nullptr; // [M][K] int8 (fallback when M % 8 != 0)
        __half  * s   = nullptr; // [M][K/32] FP16 scales
        int2    * qp  = nullptr; // [(M/8) * (K/32) * 32] packed 8-row-tile Q8
        __half  * sp  = nullptr; // [(M/8) * (K/32) * 8] packed 8-row-tile FP16 scales
        uint8_t * q4k = nullptr; // [M][K/256 * 144] native GGUF Q4_K
        uint8_t * q40 = nullptr; // [M][K/32 * 18] native GGUF Q4_0
        int32_t   M   = 0;
        int32_t   K   = 0;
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
    float  * final_norm  = nullptr;  // [D] F32
    float  * tok_norm    = nullptr;  // optional [D] F32 (token_embd_norm.weight)
    __half * sel_hidden_w = nullptr; // [rank, D] FP16
    float  * inv_freq = nullptr;     // [64] F32
    std::vector<layer_w> layers;

    // Host-resident BF16 candidate selector codebooks (254 MiB host RAM, 0 VRAM).
    // When CHINOOK_DFLASH2_GPU_SEL is enabled and cudaHostAllocMapped + cudaHostGetDevicePointer succeed,
    // pred_cb_pinned / succ_cb_pinned hold zero-copy mapped host memory read directly by GPU (0 MiB VRAM);
    // otherwise pred_cb / succ_cb fallback vectors are used. pred_cb_host / succ_cb_host always point to the active buffer.
    std::vector<uint16_t> pred_cb; // [V, rank] fallback
    std::vector<uint16_t> succ_cb; // [V, rank] fallback
    uint16_t * pred_cb_pinned = nullptr;
    uint16_t * succ_cb_pinned = nullptr;
    uint16_t * pred_cb_dev    = nullptr;
    uint16_t * succ_cb_dev    = nullptr;
    uint16_t * pred_cb_host   = nullptr;
    uint16_t * succ_cb_host   = nullptr;
    bool       gpu_sel_ready  = false;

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
        // Hierarchical path only (cfg.far_hier): far_k_q / far_v_q / far_k_s / far_v_s / far_pos / far_ksum above are
        // device pointers into mapped pinned host RAM; far_cpos and the super-chunk summaries below are in VRAM.
        __half  * far_sup_mean = nullptr; // [n_layers][n_super][n_kv][128] FP16
        __half  * far_sup_out  = nullptr; // [n_layers][n_super][n_kv][128] FP16
        __half  * far_sup_max  = nullptr; // [n_layers][n_super][n_kv][128] FP16
        __half  * far_sup_min  = nullptr; // [n_layers][n_super][n_kv][128] FP16
        int64_t * far_sup_cpos = nullptr; // [n_super] int64
        int64_t * far_sup_cmin = nullptr; // [n_super] int64
        float   * rec_x[2][max_taps]   = {}; // [max_rec_rows][4][F] F32 on card c
        float   * rec_inj[2][max_taps] = {}; // [max_rec_rows][4] F32 on card c
        float   * rec_out[2][max_taps] = {}; // [max_rec_rows][F] F32 on card c
        float   * mixed_buf[max_taps]  = {}; // [max_rec_rows][D] F32 on dev0 (block-input)
        cudaGraphExec_t block_exec[2][max_draft_out + 1] = {};
        cudaGraphExec_t block_exec_rows[2][max_draft_out + 1] = {};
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
    float  * d_joint_hidden = nullptr; // [max_draft_out][D] F32 on dev0 (multi-slot joint draft)
    float  * d_joint_hp     = nullptr; // [max_draft_out][rank] F32 on dev0 (multi-slot joint draft)
    float  * d_block_in     = nullptr; // [B][D] F32 on dev0 (run_block_rows graph-stable input)
    // Quantized weight path scratch (allocated when cfg.q8_weights || cfg.q4_weights)
    int8_t * ws_xq   = nullptr;        // [ws_batch_cap][k_max] int8 activations
    float  * ws_xs   = nullptr;        // [ws_batch_cap][k_max / 32] F32 scales
    float  * ws_xsum = nullptr;        // [ws_batch_cap][k_max / 32] F32 d*sum(q) for Q4_K / Q4_0
    __half * ws_deq  = nullptr;        // [k_deq_elems] FP16 dequant chunk for large-N prefill inject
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
    float  * d_embd_half1   = nullptr; // [joint_slots * F] F32 on dev1
    float  * d_embd_h1_c0   = nullptr; // [joint_slots * F] F32 on dev0 (batched P2P recv)
    int32_t  ws_batch_cap   = 0;       // max rows allocated in ws_h..ws_hp
    int32_t  ws_joint_slots = 1;       // per-slot far/embd capacity (1..kMaxJointSlots)
    float  * d_tap_h0       = nullptr; // [max_taps][max_rec_rows][F] F32 on dev0
    float  * d_tap_h1_c1    = nullptr; // [max_taps][max_rec_rows][F] F32 on dev1
    float  * d_tap_h1_c0    = nullptr; // [max_taps][max_rec_rows][F] F32 on dev0 (P2P recv)
    int8_t  * d_lm_codes[2]  = {nullptr, nullptr}; // [max_draft_out][D] I8
    float   * d_lm_scales[2] = {nullptr, nullptr}; // [max_draft_out][D/32][2] F32
    float   * d_lm_t16_v[2]  = {nullptr, nullptr}; // [max_draft_out][16] F32
    int32_t * d_lm_t16_i[2]  = {nullptr, nullptr}; // [max_draft_out][16] I32
    cudaEvent_t ev_c0 = nullptr;
    cudaEvent_t ev_c1 = nullptr;
    cudaEvent_t ev_tap_c0 = nullptr;
    int64_t * d_pos = nullptr;
    float   * ws_far_scores = nullptr; // [n_kv][k_far_max_chunks]
    int32_t * ws_far_sel    = nullptr; // [n_kv][k_far_max_select]
    int32_t * ws_far_nsel   = nullptr; // [n_kv]
    __half  * ws_far_k16   = nullptr; // [n_kv][k_far_max_select * k_far_chunk][128] FP16 (256 KiB)
    __half  * ws_far_v16   = nullptr; // [n_kv][k_far_max_select * k_far_chunk][128] FP16 (256 KiB)
    int8_t  * ws_far_valid = nullptr; // [n_kv][k_far_max_select * k_far_chunk]
    far_hier_ws ws_far_hier;           // stage 1 / stage 2 scratch (cfg.far_hier only)
    std::vector<void *> hallocs;       // mapped pinned host allocations (hierarchical far archives)
    size_t   bytes_host_far = 0;

    template <typename T>
    bool halloc_mapped(T ** dev_ptr, size_t count, const char * what, std::string & err) {
        void * h = nullptr;
        void * d = nullptr;
        if (!cu_ok(cudaHostAlloc(&h, count * sizeof(T), cudaHostAllocMapped), what, err)) {
            return false;
        }
        hallocs.push_back(h);
        if (!cu_ok(cudaHostGetDevicePointer(&d, h, 0), what, err)) {
            return false;
        }
        bytes_host_far += count * sizeof(T);
        *dev_ptr = static_cast<T *>(d);
        return true;
    }

    far_view far_layer_view(const slot_kv & sk, int32_t l) const {
        far_view v;
        const int32_t NKV = cfg.n_kv_heads;
        v.cap      = cfg.far_capacity;
        v.n_chunks = v.cap / k_far_chunk;
        v.n_super  = v.cap / k_far_super_chunk;
        v.n_kv     = NKV;
        const size_t fl_q = static_cast<size_t>(v.cap) * NKV * 128;
        const size_t fl_s = static_cast<size_t>(v.cap) * NKV;
        const size_t fl_c = static_cast<size_t>(v.n_chunks) * NKV * 128;
        const size_t fl_p = static_cast<size_t>(v.n_super) * NKV * 128;
        v.k_q  = sk.far_k_q + l * fl_q;
        v.v_q  = sk.far_v_q + l * fl_q;
        v.k_s  = sk.far_k_s + l * fl_s;
        v.v_s  = sk.far_v_s + l * fl_s;
        v.pos  = sk.far_pos;
        v.ksum = sk.far_ksum + l * fl_c;
        v.cpos = sk.far_cpos;
        if (sk.far_sup_mean != nullptr) {
            v.sup_mean = sk.far_sup_mean + l * fl_p;
            v.sup_out  = sk.far_sup_out + l * fl_p;
            v.sup_max  = sk.far_sup_max + l * fl_p;
            v.sup_min  = sk.far_sup_min + l * fl_p;
            v.sup_cpos = sk.far_sup_cpos;
            v.sup_cmin = sk.far_sup_cmin;
        }
        return v;
    }
    uint16_t * host_prompt_taps[2][max_taps] = {}; // pinned [k_prompt_tap_rows][D] FP16 when retrieval enabled
    bool       lane_use_host[2] = {false, false};
    float   * h_hp_pinned = nullptr;
    int32_t * h_sel_prop_pinned  = nullptr; // [max_draft_out] pinned host output for GPU selector
    float   * h_sel_probs_pinned = nullptr; // [max_draft_out] pinned host output for GPU selector
    int32_t * d_sel_prop         = nullptr; // [max_draft_out] on dev0
    float   * d_sel_probs        = nullptr; // [max_draft_out] on dev0
    float   * d_lm_t16_v1_c0     = nullptr; // [max_draft_out][16] on dev0 (Card 1 P2P recv)
    int32_t * d_lm_t16_i1_c0     = nullptr; // [max_draft_out][16] on dev0 (Card 1 P2P recv)
    float   * d_lm_t16_mv        = nullptr; // [max_draft_out][16] on dev0 (merged top-16)
    int32_t * d_lm_t16_mi        = nullptr; // [max_draft_out][16] on dev0 (merged top-16)
    float   * h_lm_t16_v_pinned[2] = {nullptr, nullptr}; // [max_draft_out][16] pinned host
    int32_t * h_lm_t16_i_pinned[2] = {nullptr, nullptr}; // [max_draft_out][16] pinned host
    df2_q_pkt * d_q_pkt[2]       = {nullptr, nullptr};   // [max_draft_out] compact q_list packets per card

    // Part A: optional draft-only Q4_0 lm_head copies per card (freed independently in free_q4_lm_head / destroy).
    uint8_t * q4_lm_qs[2]    = {nullptr, nullptr}; // [n_vocab_card][k/2] on card c
    __half  * q4_lm_d[2]     = {nullptr, nullptr}; // [n_vocab_card][k/32] FP16 scales on card c
    float   * q4_part_v[2]   = {nullptr, nullptr}; // [max_draft_out][kQ4Top16Parts][16] on card c
    int32_t * q4_part_i[2]   = {nullptr, nullptr}; // [max_draft_out][kQ4Top16Parts][16] on card c
    int32_t   q4_lm_vocab    = 0;
    int32_t   q4_lm_k        = 0;
    bool      q4_lm_has_c1   = false;
    bool      q4_lm_ready    = false;

    void free_q4_lm_head() {
        for (int32_t c = 0; c < 2; ++c) {
            if (q4_lm_qs[c] || q4_lm_d[c] || q4_part_v[c] || q4_part_i[c]) {
                (void) cudaSetDevice(c == 0 ? dev : dev1);
                if (q4_lm_qs[c])  { (void) cudaFree(q4_lm_qs[c]);  q4_lm_qs[c]  = nullptr; }
                if (q4_lm_d[c])   { (void) cudaFree(q4_lm_d[c]);   q4_lm_d[c]   = nullptr; }
                if (q4_part_v[c]) { (void) cudaFree(q4_part_v[c]); q4_part_v[c] = nullptr; }
                if (q4_part_i[c]) { (void) cudaFree(q4_part_i[c]); q4_part_i[c] = nullptr; }
            }
        }
        q4_lm_vocab  = 0;
        q4_lm_k      = 0;
        q4_lm_has_c1 = false;
        q4_lm_ready  = false;
    }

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

    bool use_fused_fp16 = true;
    bool use_hmma       = false;

    bool gemm_f16_cublas(const __half * W_mk, const __half * X_nk, float * Y_nm,
                         int32_t M, int32_t N, int32_t K, cudaStream_t s, std::string & err) {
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

    bool gemm_f16_f32(const __half * W_mk, const __half * X_nk, float * Y_nm,
                      int32_t M, int32_t N, int32_t K, cudaStream_t s, std::string & err) {
#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
        if (use_hmma && M <= 1024 && N >= 1 && N <= max_block && (M & 7) == 0 && (K & 31) == 0) {
            const int32_t grid = M >> 3;
            for (int32_t n0 = 0; n0 < N; n0 += 8) {
                const int32_t nc  = std::min(8, N - n0);
                const __half * xn = X_nk + static_cast<size_t>(n0) * K;
                float        * yn = Y_nm + static_cast<size_t>(n0) * M;
                k_gemm_f16h_smalln<<<grid, 128, 0, s>>>(W_mk, xn, yn, M, nc, K);
            }
            return cu_ok(cudaGetLastError(), "k_gemm_f16h_smalln", err);
        }
#endif
        if (N >= 1 && N <= max_block && (K & 7) == 0 && cfg.hidden_size >= 4096) {
            const int32_t grid = (M + kQ8Warps - 1) / kQ8Warps;
            for (int32_t n0 = 0; n0 < N; n0 += 8) {
                const int32_t nc = std::min(8, N - n0);
                const __half * xn = X_nk + static_cast<size_t>(n0) * K;
                float        * yn = Y_nm + static_cast<size_t>(n0) * M;
                if (nc == 8) {
                    k_gemm_f16_smalln_lds<8><<<grid, kQ8Warps * 32, 0, s>>>(W_mk, xn, yn, M, 8, K);
                } else {
                    k_gemm_f16_smalln_lds<0><<<grid, kQ8Warps * 32, 0, s>>>(W_mk, xn, yn, M, nc, K);
                }
            }
            return cu_ok(cudaGetLastError(), "k_gemm_f16_smalln_lds", err);
        }
        if (N >= 1 && N <= max_block && (K & 7) == 0) {
            const int32_t grid = (M + 7) / 8;
            for (int32_t n0 = 0; n0 < N; n0 += 8) {
                const int32_t nc = std::min(8, N - n0);
                const __half * xn = X_nk + static_cast<size_t>(n0) * K;
                float        * yn = Y_nm + static_cast<size_t>(n0) * M;
                if (nc == 8) {
                    k_gemm_f16_smalln<8><<<grid, 128, 0, s>>>(W_mk, xn, yn, M, 8, K);
                } else if (nc == 4) {
                    k_gemm_f16_smalln<4><<<grid, 128, 0, s>>>(W_mk, xn, yn, M, 4, K);
                } else {
                    k_gemm_f16_smalln<0><<<grid, 128, 0, s>>>(W_mk, xn, yn, M, nc, K);
                }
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

    // Quantize X [N][K] FP16 into ws_xq / ws_xs / ws_xsum for the small-N Q8/Q4 GEMM.
    void quant_x(const __half * X_nk, int32_t N, int32_t K, cudaStream_t s, bool reuse_xq) {
        if (reuse_xq && xq_src == X_nk && xq_n == N && xq_k == K) {
            return;
        }
        const int32_t nblk = N * (K / kQ8Block);
        k_quant_x_q8<<<(nblk + 127) / 128, 128, 0, s>>>(X_nk, ws_xq, ws_xs, ws_xsum, N, K);
        xq_src = X_nk;
        xq_n   = N;
        xq_k   = K;
    }

#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
    bool gemm_w_q8h(const wmat & W, const __half * X_nk, float * Y_nm,
                    int32_t M, int32_t N, int32_t K, cudaStream_t s, std::string & err) {
        const int32_t grid = M >> 3;
        for (int32_t n0 = 0; n0 < N; n0 += 16) {
            const int32_t  nc = std::min(16, N - n0);
            const __half * xn = X_nk + static_cast<size_t>(n0) * K;
            float        * yn = Y_nm + static_cast<size_t>(n0) * M;
            if (nc <= 8) {
                k_gemm_q8h_smalln<false><<<grid, 128, 0, s>>>(W.qp, W.sp, xn, yn, M, nc, K);
            } else {
                k_gemm_q8h_smalln<true><<<grid, 128, 0, s>>>(W.qp, W.sp, xn, yn, M, nc, K);
            }
        }
        return cu_ok(cudaGetLastError(), "k_gemm_q8h_smalln", err);
    }

    bool gemm_qkv_q8h(const wmat & Q, const wmat & K_w, const wmat & V, const __half * X_nk,
                      float * Yq, float * Yk, float * Yv, int32_t MQ, int32_t MKV, int32_t N, int32_t K,
                      cudaStream_t s, std::string & err) {
        const int32_t grid = (MQ + 2 * MKV) >> 3;
        for (int32_t n0 = 0; n0 < N; n0 += 16) {
            const int32_t  nc = std::min(16, N - n0);
            const __half * xn = X_nk + static_cast<size_t>(n0) * K;
            float        * qn = Yq + static_cast<size_t>(n0) * MQ;
            float        * kn = Yk + static_cast<size_t>(n0) * MKV;
            float        * vn = Yv + static_cast<size_t>(n0) * MKV;
            if (nc <= 8) {
                k_gemm_q8h_qkv_smalln<false><<<grid, 128, 0, s>>>(Q.qp, Q.sp, K_w.qp, K_w.sp, V.qp, V.sp,
                                                                  xn, qn, kn, vn, MQ, MKV, nc, K);
            } else {
                k_gemm_q8h_qkv_smalln<true><<<grid, 128, 0, s>>>(Q.qp, Q.sp, K_w.qp, K_w.sp, V.qp, V.sp,
                                                                 xn, qn, kn, vn, MQ, MKV, nc, K);
            }
        }
        return cu_ok(cudaGetLastError(), "k_gemm_q8h_qkv_smalln", err);
    }

    bool gemm_glu_q8h(const wmat & G, const wmat & U, const __half * X_nk, __half * act16,
                      int32_t M, int32_t N, int32_t K, cudaStream_t s, std::string & err) {
        const int32_t grid = M >> 5;
        for (int32_t n0 = 0; n0 < N; n0 += 16) {
            const int32_t  nc = std::min(16, N - n0);
            const __half * xn = X_nk + static_cast<size_t>(n0) * K;
            __half       * an = act16 + static_cast<size_t>(n0) * M;
            if (nc <= 8) {
                k_gemm_q8h_glu_smalln<false><<<grid, 128, 0, s>>>(G.qp, G.sp, U.qp, U.sp, xn, an, M, nc, K);
            } else {
                k_gemm_q8h_glu_smalln<true><<<grid, 128, 0, s>>>(G.qp, G.sp, U.qp, U.sp, xn, an, M, nc, K);
            }
        }
        return cu_ok(cudaGetLastError(), "k_gemm_q8h_glu_smalln", err);
    }
#endif

    bool gemm_qkv(const wmat & Q, const wmat & K_w, const wmat & V, const __half * X_nk,
                  float * Yq, float * Yk, float * Yv, int32_t MQ, int32_t MKV, int32_t N, int32_t K,
                  cudaStream_t s, std::string & err, bool reuse_xq = false) {
#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
        if (use_hmma && Q.qp != nullptr && K_w.qp != nullptr && V.qp != nullptr &&
            N >= 1 && N <= ws_batch_cap && (MQ & 7) == 0 && (MKV & 7) == 0 && (K & 31) == 0 &&
            Q.M == MQ && Q.K == K && K_w.M == MKV && K_w.K == K && V.M == MKV && V.K == K) {
            xq_src = nullptr;
            return gemm_qkv_q8h(Q, K_w, V, X_nk, Yq, Yk, Yv, MQ, MKV, N, K, s, err);
        }
#endif
        if (use_fused_fp16 && cfg.hidden_size < 4096 &&
            N >= 1 && N <= max_block && (MQ & 7) == 0 && (MKV & 7) == 0 && (K & 7) == 0 &&
            Q.f16 != nullptr && Q.q == nullptr && Q.qp == nullptr && Q.q4k == nullptr && Q.q40 == nullptr &&
            K_w.f16 != nullptr && K_w.q == nullptr && K_w.qp == nullptr && K_w.q4k == nullptr && K_w.q40 == nullptr &&
            V.f16 != nullptr && V.q == nullptr && V.qp == nullptr && V.q4k == nullptr && V.q40 == nullptr &&
            Q.M == MQ && Q.K == K && K_w.M == MKV && K_w.K == K && V.M == MKV && V.K == K) {
            xq_src = nullptr;
            const int32_t grid = (MQ + 2 * MKV) / 8;
            for (int32_t n0 = 0; n0 < N; n0 += 8) {
                const int32_t nc  = std::min(8, N - n0);
                const __half * xn = X_nk + static_cast<size_t>(n0) * K;
                float        * qn = Yq + static_cast<size_t>(n0) * MQ;
                float        * kn = Yk + static_cast<size_t>(n0) * MKV;
                float        * vn = Yv + static_cast<size_t>(n0) * MKV;
                if (nc == 8) {
                    k_gemm_f16_qkv_smalln<8><<<grid, 128, 0, s>>>(Q.f16, K_w.f16, V.f16, xn, qn, kn, vn, MQ, MKV, 8, K);
                } else if (nc == 4) {
                    k_gemm_f16_qkv_smalln<4><<<grid, 128, 0, s>>>(Q.f16, K_w.f16, V.f16, xn, qn, kn, vn, MQ, MKV, 4, K);
                } else {
                    k_gemm_f16_qkv_smalln<0><<<grid, 128, 0, s>>>(Q.f16, K_w.f16, V.f16, xn, qn, kn, vn, MQ, MKV, nc, K);
                }
            }
            return cu_ok(cudaGetLastError(), "k_gemm_f16_qkv_smalln", err);
        }
        return gemm_w(Q, X_nk, Yq, MQ, N, K, s, err, reuse_xq) &&
               gemm_w(K_w, X_nk, Yk, MKV, N, K, s, err, true) &&
               gemm_w(V, X_nk, Yv, MKV, N, K, s, err, true);
    }

    bool gemm_glu(const wmat & G, const wmat & U, const __half * X_nk, float * gate_f32, float * up_f32,
                  __half * act16, int32_t M, int32_t N, int32_t K, cudaStream_t s, std::string & err,
                  bool reuse_xq = false) {
#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
        if (use_hmma && G.qp != nullptr && U.qp != nullptr && (M & 31) == 0 && (K & 31) == 0 &&
            G.M == M && G.K == K && U.M == M && U.K == K && N >= 1 && N <= ws_batch_cap) {
            xq_src = nullptr;
            return gemm_glu_q8h(G, U, X_nk, act16, M, N, K, s, err);
        }
#endif
        if (use_fused_fp16 && cfg.hidden_size < 4096 &&
            N >= 1 && N <= max_block && (K & 7) == 0 &&
            G.f16 != nullptr && G.q == nullptr && G.qp == nullptr && G.q4k == nullptr && G.q40 == nullptr &&
            U.f16 != nullptr && U.q == nullptr && U.qp == nullptr && U.q4k == nullptr && U.q40 == nullptr &&
            G.M == M && G.K == K && U.M == M && U.K == K) {
            xq_src = nullptr;
            const int32_t grid = (M + 3) / 4;
            for (int32_t n0 = 0; n0 < N; n0 += 8) {
                const int32_t nc  = std::min(8, N - n0);
                const __half * xn = X_nk + static_cast<size_t>(n0) * K;
                __half       * an = act16 + static_cast<size_t>(n0) * M;
                if (nc == 8) {
                    k_gemm_f16_glu_smalln<8><<<grid, 128, 0, s>>>(G.f16, U.f16, xn, an, M, 8, K);
                } else if (nc == 4) {
                    k_gemm_f16_glu_smalln<4><<<grid, 128, 0, s>>>(G.f16, U.f16, xn, an, M, 4, K);
                } else {
                    k_gemm_f16_glu_smalln<0><<<grid, 128, 0, s>>>(G.f16, U.f16, xn, an, M, nc, K);
                }
            }
            return cu_ok(cudaGetLastError(), "k_gemm_f16_glu_smalln", err);
        }
        if (G.M == M && G.K == K && U.M == M && U.K == K && N >= 1 && N <= max_block && K <= k_max) {
            if (G.q4k != nullptr && U.q4k != nullptr && (K & 255) == 0) {
                quant_x(X_nk, N, K, s, reuse_xq);
                const int32_t grid = (M + 7) / 8;
                if (N <= 4) {
                    k_gemm_q4k_smalln<4, true><<<grid, 256, 0, s>>>(G.q4k, U.q4k, ws_xq, ws_xs, ws_xsum, nullptr, act16, M, N, K);
                } else if (N <= 8) {
                    k_gemm_q4k_smalln<8, true><<<grid, 256, 0, s>>>(G.q4k, U.q4k, ws_xq, ws_xs, ws_xsum, nullptr, act16, M, N, K);
                } else {
                    k_gemm_q4k_smalln<16, true><<<grid, 256, 0, s>>>(G.q4k, U.q4k, ws_xq, ws_xs, ws_xsum, nullptr, act16, M, N, K);
                }
                return cu_ok(cudaGetLastError(), "k_gemm_q4k_smalln glu", err);
            }
            if (G.q40 != nullptr && U.q40 != nullptr && (K & 31) == 0) {
                quant_x(X_nk, N, K, s, reuse_xq);
                const int32_t grid = (M + 3) / 4;
                if (N <= 8) {
                    k_gemm_q40_smalln<8, true><<<grid, 128, 0, s>>>(G.q40, U.q40, ws_xq, ws_xs, ws_xsum, nullptr, act16, M, N, K);
                } else {
                    k_gemm_q40_smalln<16, true><<<grid, 128, 0, s>>>(G.q40, U.q40, ws_xq, ws_xs, ws_xsum, nullptr, act16, M, N, K);
                }
                return cu_ok(cudaGetLastError(), "k_gemm_q40_smalln glu", err);
            }
            if (G.q != nullptr && U.q != nullptr) {
                quant_x(X_nk, N, K, s, reuse_xq);
                const int32_t grid = (M + kQ8Warps - 1) / kQ8Warps;
                if (N <= 8) {
                    if (N == 8) {
                        k_gemm_q8_smalln<2, 8, true><<<grid, kQ8Warps * 32, 0, s>>>(G.q, G.s, U.q, U.s, ws_xq, ws_xs,
                                                                                   nullptr, act16, M, 8, K);
                    } else {
                        k_gemm_q8_smalln<2, 0, true><<<grid, kQ8Warps * 32, 0, s>>>(G.q, G.s, U.q, U.s, ws_xq, ws_xs,
                                                                                   nullptr, act16, M, N, K);
                    }
                } else {
                    k_gemm_q8_smalln_b16<2, true><<<grid, 256, 0, s>>>(G.q, G.s, U.q, U.s, ws_xq, ws_xs,
                                                                       nullptr, act16, M, N, K);
                }
                return cu_ok(cudaGetLastError(), "k_gemm_q8_smalln glu", err);
            }
        }
        if (!gemm_w(G, X_nk, gate_f32, M, N, K, s, err, reuse_xq) || !gemm_w(U, X_nk, up_f32, M, N, K, s, err, true)) {
            return false;
        }
        k_silu_mul_to_f16<<<(N * M + 255) / 256, 256, 0, s>>>(gate_f32, up_f32, act16, N * M);
        return cu_ok(cudaGetLastError(), "k_silu_mul_to_f16", err);
    }

    // Y[N][M] = X[N][K] @ W^T for FP16, packed Q8, Q8, Q4_K, or Q4_0 weights.
    bool gemm_w(const wmat & W, const __half * X_nk, float * Y_nm, int32_t M, int32_t N, int32_t K, cudaStream_t s,
                std::string & err, bool reuse_xq = false) {
        if (W.M != M || W.K != K) {
            return fail(err, "dflash2: gemm shape mismatch (" + std::to_string(M) + "x" + std::to_string(K) +
                             " vs weight " + std::to_string(W.M) + "x" + std::to_string(W.K) + ")");
        }
        if (W.q == nullptr && W.qp == nullptr && W.q4k == nullptr && W.q40 == nullptr) {
            if (!reuse_xq) xq_src = nullptr;
            return gemm_f16_f32(W.f16, X_nk, Y_nm, M, N, K, s, err);
        }
#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
        if (use_hmma && W.qp != nullptr && N >= 1 && N <= ws_batch_cap && (M & 7) == 0 && (K & 31) == 0) {
            xq_src = nullptr;
            return gemm_w_q8h(W, X_nk, Y_nm, M, N, K, s, err);
        }
#endif
        if (N >= 1 && N <= max_block && K <= k_max) {
            quant_x(X_nk, N, K, s, reuse_xq);
            if (W.q4k != nullptr && (K & 255) == 0) {
                const int32_t grid = (M + 15) / 16;
                if (N <= 4) {
                    k_gemm_q4k_smalln<4, false><<<grid, 256, 0, s>>>(W.q4k, nullptr, ws_xq, ws_xs, ws_xsum, Y_nm, nullptr, M, N, K);
                } else if (N <= 8) {
                    k_gemm_q4k_smalln<8, false><<<grid, 256, 0, s>>>(W.q4k, nullptr, ws_xq, ws_xs, ws_xsum, Y_nm, nullptr, M, N, K);
                } else {
                    k_gemm_q4k_smalln<16, false><<<grid, 256, 0, s>>>(W.q4k, nullptr, ws_xq, ws_xs, ws_xsum, Y_nm, nullptr, M, N, K);
                }
                return cu_ok(cudaGetLastError(), "k_gemm_q4k_smalln", err);
            }
            if (W.q40 != nullptr && (K & 31) == 0) {
                const int32_t grid = (M + 3) / 4;
                if (N <= 8) {
                    k_gemm_q40_smalln<8, false><<<grid, 128, 0, s>>>(W.q40, nullptr, ws_xq, ws_xs, ws_xsum, Y_nm, nullptr, M, N, K);
                } else {
                    k_gemm_q40_smalln<16, false><<<grid, 128, 0, s>>>(W.q40, nullptr, ws_xq, ws_xs, ws_xsum, Y_nm, nullptr, M, N, K);
                }
                return cu_ok(cudaGetLastError(), "k_gemm_q40_smalln", err);
            }
            if (W.q != nullptr) {
                const int32_t grid = (M + kQ8Warps - 1) / kQ8Warps;
                if (N <= 8) {
                    if (N == 8) {
                        k_gemm_q8_smalln<1, 8, false><<<grid, kQ8Warps * 32, 0, s>>>(W.q, W.s, W.q, W.s, ws_xq, ws_xs,
                                                                                    Y_nm, nullptr, M, 8, K);
                    } else {
                        k_gemm_q8_smalln<1, 0, false><<<grid, kQ8Warps * 32, 0, s>>>(W.q, W.s, W.q, W.s, ws_xq, ws_xs,
                                                                                    Y_nm, nullptr, M, N, K);
                    }
                } else {
                    k_gemm_q8_smalln_b16<1, false><<<grid, 256, 0, s>>>(W.q, W.s, W.q, W.s, ws_xq, ws_xs,
                                                                        Y_nm, nullptr, M, N, K);
                }
                return cu_ok(cudaGetLastError(), "k_gemm_q8_smalln", err);
            }
        }
        // Large N (prefill inject): dequantize row chunks into ws_deq and run FP16 GEMM per chunk (ldc = M)
        xq_src = nullptr;
        if (!cb_ok(cublasSetStream(cublas, s), "set stream", err)) {
            return false;
        }
        const int32_t rows_per = static_cast<int32_t>(std::max<size_t>(8, std::min<size_t>(static_cast<size_t>(M),
                                                       k_deq_elems / static_cast<size_t>(K))) & ~size_t(7));
        const float alpha = 1.0f, beta = 0.0f;
        for (int32_t m0 = 0; m0 < M; m0 += rows_per) {
            const int32_t mc = std::min(rows_per, M - m0);
            if (W.q4k != nullptr) {
                const int32_t nsb = mc * (K >> 8);
                k_dequant_q4k_rows<<<(nsb + 7) / 8, 256, 0, s>>>(
                    W.q4k + static_cast<size_t>(m0) * (K >> 8) * 144, ws_deq, mc, K);
            } else if (W.q40 != nullptr) {
                const int32_t nb = mc * (K >> 5);
                k_dequant_q40_rows<<<(nb + 7) / 8, 256, 0, s>>>(
                    W.q40 + static_cast<size_t>(m0) * (K >> 5) * 18, ws_deq, mc, K);
            } else if (W.qp != nullptr) {
                const int32_t nb   = K >> 5;
                const int32_t nblk = (mc >> 3) * nb;
                k_dequant_q8p_rows<<<(nblk + 7) / 8, 256, 0, s>>>(
                    W.qp + static_cast<size_t>(m0 >> 3) * nb * 32,
                    W.sp + static_cast<size_t>(m0 >> 3) * nb * 8, ws_deq, mc, K);
            } else {
                const size_t n8 = static_cast<size_t>(mc) * K / 8;
                k_dequant_q8_rows<<<static_cast<unsigned>((n8 + 255) / 256), 256, 0, s>>>(
                    W.q + static_cast<size_t>(m0) * K, W.s + static_cast<size_t>(m0) * (K / kQ8Block), ws_deq, mc, K);
            }
            if (!cb_ok(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, mc, N, K,
                                    &alpha,
                                    ws_deq, CUDA_R_16F, K,
                                    X_nk, CUDA_R_16F, K,
                                    &beta,
                                    Y_nm + m0, CUDA_R_32F, M,
                                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                       "cublasGemmEx quant chunk", err)) {
                return false;
            }
        }
        return cu_ok(cudaGetLastError(), "gemm_w quant", err);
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
    I.xq_src = nullptr;

    auto & sk = I.slots[static_cast<size_t>(slot)];
    const size_t layer_kv_el = static_cast<size_t>(W) * NKV * 128;
    const dim3 g_rope(NKV, n_rows);
    const dim3 g_st((NKV * 128 + 255) / 256, n_rows);

    // 2. For each draft layer, project K, V, apply k_norm + RoPE, store in W=2048 ring
    const int32_t MKV = NKV * 128;
    static const bool fused_inj = env_flag_default_on("CHINOOK_DFLASH2_FUSED_INJ");
    bool use_all_kv_q8p = fused_inj && n_rows >= 1 && n_rows <= 8 && D <= I.k_max &&
                          2 * L <= kInjMaxMat && 2 * L * n_rows <= W && (MKV & 7) == 0 && (D & 31) == 0;
    inj_q8p_ptrs q8p_ptrs = {};
    if (use_all_kv_q8p) {
        for (int32_t l = 0; l < L; ++l) {
            const auto & lw = I.layers[static_cast<size_t>(l)];
            if (lw.k_proj.qp == nullptr || lw.v_proj.qp == nullptr ||
                lw.k_proj.M != MKV || lw.k_proj.K != D || lw.v_proj.M != MKV || lw.v_proj.K != D) {
                use_all_kv_q8p = false;
                break;
            }
            q8p_ptrs.qp[2 * l + 0] = lw.k_proj.qp;
            q8p_ptrs.sp[2 * l + 0] = lw.k_proj.sp;
            q8p_ptrs.qp[2 * l + 1] = lw.v_proj.qp;
            q8p_ptrs.sp[2 * l + 1] = lw.v_proj.sp;
        }
    }
    bool use_all_kv = !use_all_kv_q8p && fused_inj && I.use_fused_fp16 && D < 4096 && n_rows >= 1 && n_rows <= 8 &&
                      2 * L <= kInjMaxMat && 2 * L * n_rows <= W && (MKV & 7) == 0 && (D & 7) == 0;
    inj_kv_ptrs kv_ptrs = {};
    if (use_all_kv) {
        for (int32_t l = 0; l < L; ++l) {
            const auto & lw = I.layers[static_cast<size_t>(l)];
            if (lw.k_proj.f16 == nullptr || lw.k_proj.q != nullptr || lw.k_proj.qp != nullptr || lw.k_proj.q4k != nullptr || lw.k_proj.q40 != nullptr ||
                lw.v_proj.f16 == nullptr || lw.v_proj.q != nullptr || lw.v_proj.qp != nullptr || lw.v_proj.q4k != nullptr || lw.v_proj.q40 != nullptr ||
                lw.k_proj.M != MKV || lw.k_proj.K != D || lw.v_proj.M != MKV || lw.v_proj.K != D) {
                use_all_kv = false;
                break;
            }
            kv_ptrs.w[2 * l + 0] = lw.k_proj.f16;
            kv_ptrs.w[2 * l + 1] = lw.v_proj.f16;
        }
    }
    if (use_all_kv_q8p) {
#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
        const int32_t grid = (2 * L * MKV) >> 3;
        k_gemm_q8h_inj_kv_all<<<grid, 128, 0, s>>>(q8p_ptrs, I.ws_inj_h16, I.ws_inj_kv, 2 * L, MKV, n_rows, D);
        if (!cu_ok(cudaGetLastError(), "k_gemm_q8h_inj_kv_all", err)) {
            return false;
        }
        use_all_kv = true;
#else
        use_all_kv = false;
#endif
    } else if (use_all_kv) {
        const int32_t grid = (2 * L * MKV) / 8;
        if (n_rows == 8) {
            k_gemm_f16_inj_kv_all<8><<<grid, 128, 0, s>>>(kv_ptrs, I.ws_inj_h16, I.ws_inj_kv, 2 * L, MKV, 8, D);
        } else if (n_rows == 4) {
            k_gemm_f16_inj_kv_all<4><<<grid, 128, 0, s>>>(kv_ptrs, I.ws_inj_h16, I.ws_inj_kv, 2 * L, MKV, 4, D);
        } else {
            k_gemm_f16_inj_kv_all<0><<<grid, 128, 0, s>>>(kv_ptrs, I.ws_inj_h16, I.ws_inj_kv, 2 * L, MKV, n_rows, D);
        }
        if (!cu_ok(cudaGetLastError(), "k_gemm_f16_inj_kv_all", err)) {
            return false;
        }
    }

    for (int32_t l = 0; l < L; ++l) {
        const auto & lw = I.layers[static_cast<size_t>(l)];
        float * k_buf = use_all_kv ? (I.ws_inj_kv + static_cast<size_t>(2 * l + 0) * n_rows * MKV) : I.ws_inj_kv;
        float * v_buf = use_all_kv ? (I.ws_inj_kv + static_cast<size_t>(2 * l + 1) * n_rows * MKV) : I.ws_inj_kv;
        if (!use_all_kv) {
            if (!I.gemm_w(lw.k_proj, I.ws_inj_h16, k_buf, MKV, n_rows, D, s, err)) {
                return false;
            }
        }
        k_head_norm_rope<<<g_rope, 128, 0, s>>>(k_buf, lw.k_norm, I.inv_freq, nullptr, I.ws_inj_k16,
                                                n_rows, NKV, pos0, I.cfg.rms_eps);
        if (!use_all_kv) {
            if (!I.gemm_w(lw.v_proj, I.ws_inj_h16, v_buf, MKV, n_rows, D, s, err, true)) {
                return false;
            }
        }
        k_kv_ring_store<<<g_st, 256, 0, s>>>(I.ws_inj_k16, v_buf,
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
                I.ws_inj_k16, v_buf,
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
            if (I.cfg.far_hier) {
                far_launch_super_update(I.far_layer_view(sk, l), l == 0, c0, nt_c, s);
            }
        }
    }
    return cu_ok(cudaGetLastError(), "inject_common", err);
}

};

// The block rows a draft of d_want tokens runs: the anchor and d_want masks, filled up to the block kernels' next row
// class (4, 8, 16; a class costs the same however full), at most the trained block. Masks past d_want only inform the
// drafted rows through the block's attention: dropping them changes which tokens are proposed, never what the verify
// accepts. A function of d_want alone, so the graphs keyed by d_want stay valid.
// CHINOOK_DFLASH2_BLOCK_MIN: the fewest rows run (4 .. the trained block; default 8. 4 drafts faster still but loses
// more in acceptance than it saves; 16 runs the whole trained block every draft).
static int32_t block_rows_for(int32_t d_want, int32_t block_size) {
    static const int32_t floor_rows = [] {
        const char * e = std::getenv("CHINOOK_DFLASH2_BLOCK_MIN");
        return e != nullptr && *e != '\0' ? int32_t(std::min(std::max(std::strtol(e, nullptr, 10), 4L), long(max_block))) : 8;
    }();
    int32_t rows = 4;
    while (rows < block_size && (rows < d_want + 1 || rows < floor_rows)) rows *= 2;
    return std::min(rows, block_size);
}

// Shared block forward. Block input: block_rows_f32 ([B][D] F32 on dev0) when non-null, else [anchor, mask, ...].
bool engine::impl::run_block_any(int32_t slot, int64_t pos, const float * anchor_embd_f32, const float * mask_embd_f32,
                                 const float * block_rows_f32, int32_t d_want, float * out_hidden_f32,
                                 float * out_hp_host, void * stream, std::string & err) {
    impl & I = *this;
    if (!I.ok) return fail(err, "dflash2: not initialized");
    if (slot < 0 || slot >= I.n_slots) return fail(err, "dflash2: run_block invalid slot");
    if (d_want < 1 || d_want >= I.cfg.block_size || d_want > max_draft_out) {
        return fail(err, "dflash2: d_want outside 1..min(block_size-1, max_draft_out)");
    }
    const int32_t B   = block_rows_for(d_want, I.cfg.block_size);
    const int32_t D   = I.cfg.hidden_size;
    const int32_t FFN = I.cfg.intermediate;
    const int32_t NQ  = I.cfg.n_q_heads;
    const int32_t NKV = I.cfg.n_kv_heads;
    const int32_t W   = I.cfg.sliding_window;
    const int32_t L   = I.cfg.n_layers;
    const int32_t R   = I.cfg.selector_rank;
    const int32_t QD  = NQ * 128;
    const int32_t conv_out = 2 * I.cfg.conv_kernel * (D / I.cfg.conv_group);
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);

    auto & sk = I.slots[static_cast<size_t>(slot)];
    // Graph replay only when every pointer is an engine-owned buffer (the captured graph bakes them in)
    const bool own_bufs = ((block_rows_f32 != nullptr)
                               ? (block_rows_f32 == I.d_block_in)
                               : (anchor_embd_f32 == I.d_anchor_embd && mask_embd_f32 == I.d_mask_embd)) &&
                          out_hidden_f32  == I.d_draft_hidden &&
                          (out_hp_host == I.h_hp_pinned || out_hp_host == nullptr) &&
                          d_want >= 1 && d_want <= max_draft_out;
#ifdef FNFL_HIP
    static const bool hip_graph_env = [] {
        const char * e = std::getenv("CHINOOK_DFLASH2_HIP_GRAPH");
        if (e == nullptr || *e == '\0') return true;
        std::string v(e);
        for (char & ch : v) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        return !(v == "0" || v == "off" || v == "false" || v == "no");
    }();
    const bool quant_fit = (!I.cfg.q8_weights && !I.cfg.q4_weights) || (D <= I.k_max && QD <= I.k_max && FFN <= I.k_max);
    const bool blas_free = B <= max_block && (D % 8) == 0 && (QD % 8) == 0 && (FFN % 8) == 0 && quant_fit;
    const bool can_graph = hip_graph_env && blas_free && own_bufs && !I.graph_off;
#else
    const bool can_graph = own_bufs && !I.graph_off;
#endif
    const bool use_far_mode = (I.cfg.retrieve_chunks > 0 && sk.far_k_q != nullptr && pos > W);
    cudaGraphExec_t * exec_cache = (block_rows_f32 != nullptr)
                                       ? sk.block_exec_rows[use_far_mode ? 1 : 0]
                                       : sk.block_exec[use_far_mode ? 1 : 0];

    auto enqueue_body = [&](const int64_t * pos_dev_ptr, std::string & err) -> bool {
        // 1. Fill block embeddings [anchor, MASK, ..., MASK] (or copy the caller's rows)
        if (block_rows_f32 != nullptr) {
            k_copy_f32<<<(B * D + 255) / 256, 256, 0, s>>>(I.ws_h, block_rows_f32, B * D);
        } else {
            k_fill_block_embd<<<dim3((D + 255) / 256, B), 256, 0, s>>>(anchor_embd_f32, mask_embd_f32, I.ws_h, B, D);
        }
        if (I.tok_norm != nullptr) {
            k_rms_norm_f32<<<B, 256, 0, s>>>(I.ws_h, I.tok_norm, I.ws_h, nullptr, B, D, I.cfg.rms_eps);
        }

        const size_t layer_kv_el = static_cast<size_t>(W) * NKV * 128;
        const dim3 g_conv((D + 255) / 256, B);
        const dim3 g_qkrope(NQ + NKV, B);
        const dim3 g_attn(NQ, B);

        // 2. 5 DFlash2 layers (layer 0 in_norm runs once; subsequent norms fuse into previous conv(side=1))
        if (L > 0) {
            k_rms_norm_f32<<<B, 256, 0, s>>>(I.ws_h, I.layers[0].in_norm, I.ws_x, I.ws_x16, B, D, I.cfg.rms_eps);
        }
        for (int32_t l = 0; l < L; ++l) {
            const auto & lw = I.layers[static_cast<size_t>(l)];

            // -- Attention sublayer --
            if (!I.gemm_f16_f32(lw.attn_conv_proj, I.ws_x16, I.ws_dyn, conv_out, B, D, s, err)) return false;
            k_dflash2_conv<<<g_conv, 256, 0, s>>>(I.ws_x, I.ws_dyn, lw.attn_conv_base, nullptr, I.ws_x16,
                                                  B, D, I.cfg.conv_group, 0);
            I.xq_src = nullptr;

            if (!I.gemm_qkv(lw.q_proj, lw.k_proj, lw.v_proj, I.ws_x16,
                            I.ws_q, I.ws_k, I.ws_v, NQ * 128, NKV * 128, B, D, s, err)) {
                return false;
            }
            k_head_norm_rope_qk<<<g_qkrope, 128, 0, s>>>(I.ws_q, lw.q_norm, I.ws_q_r,
                                                         I.ws_k, lw.k_norm, I.ws_k_r,
                                                         I.inv_freq, B, NQ, NKV, pos, I.cfg.rms_eps, pos_dev_ptr);

            const __half  * fk16 = nullptr;
            const __half  * fv16 = nullptr;
            const int8_t  * fval = nullptr;
            const int32_t * fnsel = nullptr;
            if (use_far_mode) {
                const int32_t fc = I.cfg.far_capacity;
                const int32_t n_fc = fc / k_far_chunk;
                const size_t fl_q = static_cast<size_t>(fc) * NKV * 128;
                const size_t fl_s = static_cast<size_t>(fc) * NKV;
                const size_t fl_c = static_cast<size_t>(n_fc) * NKV * 128;
                if (I.cfg.far_hier) {
                    far_launch_hier_select(I.far_layer_view(sk, l), I.ws_far_hier, I.ws_q_r, NQ,
                                           I.cfg.retrieve_chunks, I.cfg.far_super_select, I.cfg.far_super_gamma,
                                           W, pos, pos_dev_ptr, I.ws_far_sel, I.ws_far_nsel, s);
                } else {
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
                }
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
            k_block_gqa_attn_split<kAttnSplitsSingle><<<dim3(NKV, B, kAttnSplitsSingle), 256, 0, s>>>(
                I.ws_q_r,
                sk.k_ring + static_cast<size_t>(l) * layer_kv_el,
                sk.v_ring + static_cast<size_t>(l) * layer_kv_el,
                sk.pos_ring,
                I.ws_k_r, I.ws_v, I.ws_attn_po, I.ws_attn_ml,
                B, NQ, NKV, W, pos, pos_dev_ptr,
                fk16, fv16, fval, fnsel);
            k_block_gqa_attn_merge<kAttnSplitsSingle><<<g_attn, 128, 0, s>>>(
                I.ws_attn_po, I.ws_attn_ml, nullptr, B, NQ, I.ws_attn16);

            // attention output is [B][NQ * 128] (== D on Qwen4 only; 4096 vs D = 5120 on Qwen3.8-27B)
            if (!I.gemm_w(lw.o_proj, I.ws_attn16, I.ws_o, D, B, QD, s, err)) return false;
            k_dflash2_conv1_add_rms_norm<<<B, 256, 0, s>>>(I.ws_o, I.ws_dyn, lw.attn_conv_base, I.ws_h,
                                                           lw.post_norm, I.ws_x, I.ws_x16,
                                                           B, D, I.cfg.conv_group, I.cfg.rms_eps);

            // -- MLP sublayer --
            if (!I.gemm_f16_f32(lw.mlp_conv_proj, I.ws_x16, I.ws_dyn, conv_out, B, D, s, err)) return false;
            k_dflash2_conv<<<g_conv, 256, 0, s>>>(I.ws_x, I.ws_dyn, lw.mlp_conv_base, nullptr, I.ws_x16,
                                                  B, D, I.cfg.conv_group, 0);
            I.xq_src = nullptr;

            if (!I.gemm_glu(lw.gate_proj, lw.up_proj, I.ws_x16, I.ws_gate, I.ws_up, I.ws_act16, FFN, B, D, s, err)) {
                return false;
            }
            if (!I.gemm_w(lw.down_proj, I.ws_act16, I.ws_o, D, B, FFN, s, err)) return false;
            if (l + 1 < L) {
                k_dflash2_conv1_add_rms_norm<<<B, 256, 0, s>>>(I.ws_o, I.ws_dyn, lw.mlp_conv_base, I.ws_h,
                                                               I.layers[static_cast<size_t>(l + 1)].in_norm,
                                                               I.ws_x, I.ws_x16,
                                                               B, D, I.cfg.conv_group, I.cfg.rms_eps);
            } else {
                k_dflash2_conv<<<g_conv, 256, 0, s>>>(I.ws_o, I.ws_dyn, lw.mlp_conv_base, I.ws_h, nullptr,
                                                      B, D, I.cfg.conv_group, 1, true);
            }
        }

        // 3. Final RMSNorm on rows 1..d_want -> out_hidden_f32 & FP16 for hidden_projection
        k_rms_norm_f32<<<d_want, 256, 0, s>>>(I.ws_h + D, I.final_norm, out_hidden_f32, I.ws_x16, d_want, D, I.cfg.rms_eps);

        // 4. candidate_selector.hidden_projection: [d_want, D] -> [d_want, rank] F32
        // Note: optional out_hp_host D2H runs outside the captured graph so greedy/sampled replay shares graphs safely.
        if (!I.gemm_f16_f32(I.sel_hidden_w, I.ws_x16, I.ws_hp, R, d_want, D, s, err)) return false;
        return true;
    };

    auto copy_hp_host = [&]() -> bool {
        if (out_hp_host == nullptr) return true;
        return cu_ok(cudaMemcpyAsync(out_hp_host, I.ws_hp, static_cast<size_t>(d_want) * R * sizeof(float),
                                     cudaMemcpyDeviceToHost, s),
                     "hp D2H", err);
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
                return enqueue_body(nullptr, err) && copy_hp_host();
            }
            exec_cache[d_want] = exec;
        }
        k_set_i64<<<1, 1, 0, s>>>(I.d_pos, pos);
        if (!cu_ok(cudaGraphLaunch(exec_cache[d_want], s), "df2 graph launch", err)) {
            return false;
        }
        return copy_hp_host();
    }

    const bool ok_eager = enqueue_body(nullptr, err) && copy_hp_host();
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
bool engine::far_hierarchical() const { return p_ ? p_->cfg.far_hier : false; }
size_t engine::far_host_bytes() const { return p_ ? p_->bytes_host_far : 0; }
bool    engine::q8_weights() const { return p_ && p_->cfg.q8_weights; }
bool    engine::q4_weights() const { return p_ && p_->cfg.q4_weights; }
bool    engine::has_tok_norm() const { return p_ && p_->cfg.has_tok_norm; }
size_t  engine::weight_bytes() const { return p_ ? p_->bytes_w : 0; }
size_t  engine::workspace_bytes() const { return p_ ? (p_->bytes_dev0 - p_->bytes_w) : 0; }

size_t engine::slot_state_bytes() const {
    if (!ready()) return 0;
    const config & c = p_->cfg;
    const size_t kv_bytes = static_cast<size_t>(c.n_layers) * c.sliding_window * c.n_kv_heads * 128 * sizeof(uint16_t);
    const size_t pos_bytes = static_cast<size_t>(c.sliding_window) * sizeof(int64_t);
    return 2 * kv_bytes + pos_bytes;
}

bool engine::save_slot_state(int32_t slot, void * dst, size_t bytes, void * stream0, std::string & err) const {
    if (!ready() || slot < 0 || slot >= p_->n_slots) return fail(err, "dflash2: save_slot_state invalid slot");
    const size_t need = slot_state_bytes();
    if (bytes < need) return fail(err, "dflash2: save_slot_state buffer too small");
    const impl & I = *p_;
    const auto & sk = I.slots[static_cast<size_t>(slot)];
    const size_t kv_bytes = static_cast<size_t>(I.cfg.n_layers) * I.cfg.sliding_window * I.cfg.n_kv_heads * 128 * sizeof(uint16_t);
    const size_t pos_bytes = static_cast<size_t>(I.cfg.sliding_window) * sizeof(int64_t);
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice save_slot_state", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream0);
    uint8_t * out = static_cast<uint8_t *>(dst);
    if (!cu_ok(cudaMemcpyAsync(out, sk.k_ring, kv_bytes, cudaMemcpyDeviceToHost, s), "save k_ring", err) ||
        !cu_ok(cudaMemcpyAsync(out + kv_bytes, sk.v_ring, kv_bytes, cudaMemcpyDeviceToHost, s), "save v_ring", err) ||
        !cu_ok(cudaMemcpyAsync(out + 2 * kv_bytes, sk.pos_ring, pos_bytes, cudaMemcpyDeviceToHost, s), "save pos_ring", err) ||
        !cu_ok(cudaStreamSynchronize(s), "save_slot_state sync", err)) {
        return false;
    }
    // Zero invalid ring slots (pos < 0) so prior prompts or uninitialized VRAM never leak into persisted blobs.
    const int64_t * pos_h = reinterpret_cast<const int64_t *>(out + 2 * kv_bytes);
    const int32_t   W     = I.cfg.sliding_window;
    const size_t    row_b = static_cast<size_t>(I.cfg.n_kv_heads) * 128 * sizeof(uint16_t);
    const size_t    lay_b = static_cast<size_t>(W) * row_b;
    for (int32_t r = 0; r < W; ++r) {
        if (pos_h[r] >= 0) continue;
        for (int32_t l = 0; l < I.cfg.n_layers; ++l) {
            std::memset(out + static_cast<size_t>(l) * lay_b + static_cast<size_t>(r) * row_b, 0, row_b);
            std::memset(out + kv_bytes + static_cast<size_t>(l) * lay_b + static_cast<size_t>(r) * row_b, 0, row_b);
        }
    }
    return true;
}

bool engine::load_slot_state(int32_t slot, const void * src, size_t bytes, void * stream0, std::string & err) {
    if (!ready() || slot < 0 || slot >= p_->n_slots) return fail(err, "dflash2: load_slot_state invalid slot");
    const size_t need = slot_state_bytes();
    if (bytes < need) return fail(err, "dflash2: load_slot_state buffer too small");
    impl & I = *p_;
    auto & sk = I.slots[static_cast<size_t>(slot)];
    const size_t kv_bytes = static_cast<size_t>(I.cfg.n_layers) * I.cfg.sliding_window * I.cfg.n_kv_heads * 128 * sizeof(uint16_t);
    const size_t pos_bytes = static_cast<size_t>(I.cfg.sliding_window) * sizeof(int64_t);
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice load_slot_state", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream0);
    const uint8_t * in = static_cast<const uint8_t *>(src);
    return cu_ok(cudaMemcpyAsync(sk.k_ring, in, kv_bytes, cudaMemcpyHostToDevice, s), "load k_ring", err) &&
           cu_ok(cudaMemcpyAsync(sk.v_ring, in + kv_bytes, kv_bytes, cudaMemcpyHostToDevice, s), "load v_ring", err) &&
           cu_ok(cudaMemcpyAsync(sk.pos_ring, in + 2 * kv_bytes, pos_bytes, cudaMemcpyHostToDevice, s), "load pos_ring", err) &&
           cu_ok(cudaStreamSynchronize(s), "load_slot_state sync", err);
}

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
float *   engine::lm_top16_v_pinned(int32_t c) const  { return p_->h_lm_t16_v_pinned[c]; }
int32_t * engine::lm_top16_id_pinned(int32_t c) const { return p_->h_lm_t16_i_pinned[c]; }
void *    engine::sync_event_c0() const { return p_->ev_c0; }
void *    engine::sync_event_c1() const { return p_->ev_c1; }
float *   engine::hp_pinned_host() const { return p_->h_hp_pinned; }

void engine::destroy() {
    if (!p_) return;
    (void) cudaSetDevice(p_->dev);
    for (auto & sk : p_->slots) {
        for (int32_t m = 0; m < 2; ++m) {
            for (int32_t d = 0; d <= max_draft_out; ++d) {
                if (sk.block_exec[m][d]) { (void) cudaGraphExecDestroy(sk.block_exec[m][d]); sk.block_exec[m][d] = nullptr; }
                if (sk.block_exec_rows[m][d]) { (void) cudaGraphExecDestroy(sk.block_exec_rows[m][d]); sk.block_exec_rows[m][d] = nullptr; }
            }
        }
    }
    if (p_->h_hp_pinned) { (void) cudaFreeHost(p_->h_hp_pinned); p_->h_hp_pinned = nullptr; }
    if (p_->h_sel_prop_pinned) { (void) cudaFreeHost(p_->h_sel_prop_pinned); p_->h_sel_prop_pinned = nullptr; }
    if (p_->h_sel_probs_pinned) { (void) cudaFreeHost(p_->h_sel_probs_pinned); p_->h_sel_probs_pinned = nullptr; }
    for (int32_t c = 0; c < 2; ++c) {
        if (p_->h_lm_t16_v_pinned[c]) { (void) cudaFreeHost(p_->h_lm_t16_v_pinned[c]); p_->h_lm_t16_v_pinned[c] = nullptr; }
        if (p_->h_lm_t16_i_pinned[c]) { (void) cudaFreeHost(p_->h_lm_t16_i_pinned[c]); p_->h_lm_t16_i_pinned[c] = nullptr; }
    }
    if (p_->pred_cb_pinned) { (void) cudaFreeHost(p_->pred_cb_pinned); p_->pred_cb_pinned = nullptr; }
    if (p_->succ_cb_pinned) { (void) cudaFreeHost(p_->succ_cb_pinned); p_->succ_cb_pinned = nullptr; }
    p_->pred_cb_dev = nullptr;
    p_->succ_cb_dev = nullptr;
    p_->pred_cb_host = nullptr;
    p_->succ_cb_host = nullptr;
    p_->gpu_sel_ready = false;
    p_->free_q4_lm_head();
    (void) cudaSetDevice(p_->dev);
    for (int32_t lane = 0; lane < 2; ++lane) {
        for (int32_t k = 0; k < max_taps; ++k) {
            if (p_->host_prompt_taps[lane][k]) {
                (void) cudaFreeHost(p_->host_prompt_taps[lane][k]);
                p_->host_prompt_taps[lane][k] = nullptr;
            }
        }
    }
    for (void * h : p_->hallocs) {
        (void) cudaFreeHost(h);
    }
    p_->hallocs.clear();
    p_->bytes_host_far = 0;
    if (p_->ev_c0) { (void) cudaEventDestroy(p_->ev_c0); p_->ev_c0 = nullptr; }
    if (p_->ev_tap_c0) { (void) cudaEventDestroy(p_->ev_tap_c0); p_->ev_tap_c0 = nullptr; }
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
                  int32_t dev1, int32_t retrieve_chunks, int32_t prompt_lanes, int32_t far_capacity) {
    destroy();
    p_ = std::make_unique<impl>();
    struct init_guard {
        engine * self;
        bool     armed = true;
        ~init_guard() {
            if (armed) self->destroy();
        }
    } guard{this};
    impl & I = *p_;
    I.dev = device;
    I.dev1 = (dev1 >= 0) ? dev1 : device;
    I.n_slots = n_slots;
    I.use_fused_fp16 = env_flag_default_on("CHINOOK_DFLASH2_FUSED_FP16");
    I.prompt_lanes = (prompt_lanes <= 1) ? 1 : 2;
    if (n_slots < 1) {
        return fail(err, "dflash2: n_slots must be >= 1");
    }

    const bool is_gguf = model_path.size() >= 5 &&
                         model_path.compare(model_path.size() - 5, 5, ".gguf") == 0;
    std::string dir = model_path;
    std::string st_path = model_path;
    fnfl_gguf_dir gdir;
    int gfd = -1;
    const uint8_t * gbase = nullptr;
    size_t gsize = 0;
    struct gguf_unmap {
        int & fd;
        const uint8_t *& base;
        size_t & sz;
        ~gguf_unmap() {
            if (base != nullptr && base != MAP_FAILED) munmap(const_cast<uint8_t *>(base), sz);
            if (fd >= 0) close(fd);
        }
    } gguard{gfd, gbase, gsize};
    std::unordered_map<std::string, fnfl_gguf_tensor> gtmap;

    if (is_gguf) {
        I.cfg.from_gguf = true;
        if (!fnfl_gguf_read_dir(model_path, gdir, err)) return false;
        std::string garch;
        if (!fnfl_gguf_read_string(model_path, "general.architecture", garch) || garch != "dflash") {
            return fail(err, "dflash2: GGUF general.architecture is '" + garch + "', expected 'dflash'");
        }
        struct stat st{};
        gfd = ::open(model_path.c_str(), O_RDONLY);
        if (gfd < 0 || fstat(gfd, &st) != 0) return fail(err, "dflash2: cannot open GGUF " + model_path);
        void * gm = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, gfd, 0);
        if (gm == MAP_FAILED) return fail(err, "dflash2: mmap failed on " + model_path);
        gbase = static_cast<const uint8_t *>(gm);
        gsize = static_cast<size_t>(st.st_size);
        for (const auto & t : gdir.tensors) {
            if (t.offset > gsize || t.bytes > gsize - t.offset) {
                return fail(err, "dflash2: GGUF tensor " + t.name + " exceeds file size");
            }
            gtmap[t.name] = t;
        }

        auto rd_i = [&](const char * k, int32_t def) -> int32_t {
            const int64_t v = fnfl_gguf_read_int(model_path, k);
            return v >= 0 ? static_cast<int32_t>(v) : def;
        };
        auto rd_f = [&](const char * k, float def) -> float {
            double v = 0.0;
            return fnfl_gguf_read_float(model_path, k, v) ? static_cast<float>(v) : def;
        };
        I.cfg.n_layers       = rd_i("dflash.block_count", 5);
        I.cfg.hidden_size    = rd_i("dflash.embedding_length", 0);
        I.cfg.intermediate   = rd_i("dflash.feed_forward_length", 0);
        I.cfg.n_q_heads      = rd_i("dflash.attention.head_count", 0);
        I.cfg.n_kv_heads     = rd_i("dflash.attention.head_count_kv", 0);
        I.cfg.head_dim       = rd_i("dflash.attention.key_length", 128);
        I.cfg.sliding_window = rd_i("dflash.attention.sliding_window", 2048);
        I.cfg.block_size     = rd_i("dflash.block_size", 16);
        I.cfg.conv_kernel    = rd_i("dflash.conv_kernel_size", 2);
        I.cfg.conv_group     = rd_i("dflash.conv_group_size", 16);
        I.cfg.selector_rank  = rd_i("dflash.selector_rank", 256);
        I.cfg.selector_top_k = rd_i("dflash.selector_top_k", 16);
        I.cfg.mask_token_id  = rd_i("tokenizer.ggml.mask_token_id", -1);
        I.cfg.rms_eps        = rd_f("dflash.attention.layer_norm_rms_epsilon", 1e-5f);
        I.cfg.rope_theta     = rd_f("dflash.rope.freq_base", 500000.0f);
        I.cfg.logit_scale    = rd_f("dflash.logit_scale", 0.0f);
        I.cfg.softcap        = rd_f("dflash.final_logit_softcapping", 0.0f);
        {
            std::vector<bool> sb;
            if (fnfl_gguf_read_bools(model_path, "dflash.selector_softcap_after_correction", sb) && !sb.empty()) {
                I.cfg.softcap_post = sb[0];
            }
        }
        // Vocab size from selector_predecessor.weight ne[1] (shape [rank, vocab])
        auto it_pred = gtmap.find("selector_predecessor.weight");
        if (it_pred == gtmap.end()) {
            return fail(err, "dflash2: GGUF missing selector_predecessor.weight (not a DFlash2 drafter)");
        }
        if (it_pred->second.ne[0] != I.cfg.selector_rank || it_pred->second.ne[1] <= 0) {
            return fail(err, "dflash2: GGUF selector_predecessor.weight shape mismatch");
        }
        I.cfg.vocab_size = static_cast<int32_t>(it_pred->second.ne[1]);
        std::vector<int64_t> tl_ids;
        if (!fnfl_gguf_read_ints(model_path, "dflash.target_layers", tl_ids) || tl_ids.empty()) {
            return fail(err, "dflash2: GGUF missing dflash.target_layers");
        }
        I.cfg.target_layer_ids.clear();
        for (int64_t v : tl_ids) I.cfg.target_layer_ids.push_back(static_cast<int32_t>(v));
        // Upstream llama.cpp GGUF converter stores layer-input indices (HF target_layer_ids + 1), so tap_pre defaults
        // to true for GGUF unless explicitly overridden via CHINOOK_DFLASH2_TAP_PRE=0.
        if (const char * tpe = std::getenv("CHINOOK_DFLASH2_TAP_PRE"); tpe != nullptr && *tpe != '\0') {
            tap_pre = !(std::strcmp(tpe, "0") == 0 || std::strcmp(tpe, "off") == 0 || std::strcmp(tpe, "false") == 0);
        } else {
            tap_pre = true;
        }
    } else {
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
    }
    I.cfg.tap_pre = tap_pre;
    I.cfg.retrieve_chunks = std::max(0, std::min(retrieve_chunks, k_far_max_select));
    I.cfg.far_capacity = k_far_capacity;
    I.cfg.far_hier = false;
    {
        const int64_t want = far_capacity > 0 ? far_capacity : env_int64("CHINOOK_DFLASH2_FAR_CAP", 0);
        if (I.cfg.retrieve_chunks > 0 && want > k_far_capacity) {
            const int64_t cap = (want + k_far_super_chunk - 1) / k_far_super_chunk * k_far_super_chunk;
            I.cfg.far_capacity = static_cast<int32_t>(std::min<int64_t>(cap, k_far_hier_capacity));
            I.cfg.far_hier     = true;
        }
        const int64_t sel = env_int64("CHINOOK_DFLASH2_FAR_SUPER", k_far_hier_def_select);
        I.cfg.far_super_select = static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(sel, k_far_hier_max_select)));
    }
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

    std::ifstream sf;
    std::map<std::string, st_tensor> header;
    uint64_t data_start = 0;
    if (!is_gguf) {
        sf.open(st_path, std::ios::binary);
        if (!sf) {
            return fail(err, "dflash2: cannot open " + st_path);
        }
        if (!read_safetensors_header(sf, header, data_start, err)) {
            return false;
        }
    }

    if (!cu_ok(cudaSetDevice(device), "cudaSetDevice", err)) {
        return false;
    }
#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
    {
        int cc_maj = 0;
        if (cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && cc_maj >= 7) {
            I.use_hmma = env_flag_default_on("CHINOOK_DFLASH2_HMMA");
        }
    }
#endif
    if (!is_gguf) {
        const char * q8e = std::getenv("CHINOOK_DFLASH2_Q8");
        if (q8e != nullptr && *q8e != '\0') {
            I.cfg.q8_weights = !(std::strcmp(q8e, "0") == 0 || std::strcmp(q8e, "off") == 0 ||
                                 std::strcmp(q8e, "false") == 0 || std::strcmp(q8e, "no") == 0);
        } else {
            I.cfg.q8_weights = (I.cfg.hidden_size >= 4096) || (I.use_hmma && I.cfg.hidden_size >= 2048);
        }
    } else {
        // Inspect fc.weight format in GGUF to determine native Q4_K / Q4_0 / Q8_0 / FP16 storage
        auto it_fc = gtmap.find("fc.weight");
        if (it_fc == gtmap.end()) return fail(err, "dflash2: GGUF missing fc.weight");
        const std::string & ftype = it_fc->second.type_name;
        if (ftype == "q4_K" || ftype == "Q4_K" || ftype == "q4_0" || ftype == "Q4_0") {
            I.cfg.q4_weights = true;
            I.cfg.q8_weights = false;
        } else if (ftype == "q8_0" || ftype == "Q8_0") {
            I.cfg.q8_weights = true;
            I.cfg.q4_weights = false;
        } else {
            const char * q8e = std::getenv("CHINOOK_DFLASH2_Q8");
            if (q8e != nullptr && *q8e != '\0') {
                I.cfg.q8_weights = !(std::strcmp(q8e, "0") == 0 || std::strcmp(q8e, "off") == 0 ||
                                     std::strcmp(q8e, "false") == 0 || std::strcmp(q8e, "no") == 0);
            } else {
                I.cfg.q8_weights = (I.cfg.hidden_size >= 4096) || (I.use_hmma && I.cfg.hidden_size >= 2048);
            }
            I.cfg.q4_weights = false;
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

    // Helper to upload quantized [M][K] int8 + [M][K/32] FP16 scales into HMMA.884 8-row tiles (qp/sp) on Volta+.
    auto upload_q8_packed = [&](const std::string & name, impl::wmat & W, int32_t M, int32_t K,
                                const std::vector<int8_t> & q, const std::vector<__half> & sc) -> bool {
        const size_t nb = static_cast<size_t>(K) / kQ8Block;
        const size_t b0 = I.bytes_dev0;
        if (I.use_hmma && (M & 7) == 0 && (K & 31) == 0) {
            const size_t ntiles = static_cast<size_t>(M) >> 3;
            std::vector<int2>   qp(ntiles * nb * 32);
            std::vector<__half> sp(ntiles * nb * 8);
            for (size_t tm = 0; tm < ntiles; ++tm) {
                for (size_t kb = 0; kb < nb; ++kb) {
                    const size_t blk = tm * nb + kb;
                    for (size_t r = 0; r < 8; ++r) {
                        sp[blk * 8 + r] = sc[(tm * 8 + r) * nb + kb];
                    }
                    for (size_t lane = 0; lane < 32; ++lane) {
                        const size_t ra  = (lane & 3u) | ((lane >> 2) & 4u);
                        const size_t qi  = (lane >> 2) & 3u;
                        const size_t row = tm * 8 + ra;
                        std::memcpy(&qp[blk * 32 + lane],
                                    q.data() + row * static_cast<size_t>(K) + kb * 32 + qi * 8, 8);
                    }
                }
            }
            if (!I.dalloc(&W.qp, qp.size(), name.c_str(), err) || !I.dalloc(&W.sp, sp.size(), name.c_str(), err)) {
                return false;
            }
            I.bytes_w += I.bytes_dev0 - b0;
            return cu_ok(cudaMemcpy(W.qp, qp.data(), qp.size() * sizeof(int2), cudaMemcpyHostToDevice), name.c_str(), err) &&
                   cu_ok(cudaMemcpy(W.sp, sp.data(), sp.size() * sizeof(__half), cudaMemcpyHostToDevice), name.c_str(), err);
        }
        if (!I.dalloc(&W.q, q.size(), name.c_str(), err) || !I.dalloc(&W.s, sc.size(), name.c_str(), err)) {
            return false;
        }
        I.bytes_w += I.bytes_dev0 - b0;
        return cu_ok(cudaMemcpy(W.q, q.data(), q.size(), cudaMemcpyHostToDevice), name.c_str(), err) &&
               cu_ok(cudaMemcpy(W.s, sc.data(), sc.size() * sizeof(__half), cudaMemcpyHostToDevice), name.c_str(), err);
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
        return upload_q8_packed(name, W, M, K, q, sc);
    };

    auto read_bf16_into = [&](const std::string & name, uint16_t * dst, size_t want_numel) -> bool {
        auto it = header.find(name);
        if (it == header.end()) {
            return fail(err, "dflash2: missing tensor " + name);
        }
        const st_tensor & t = it->second;
        if (t.dtype != "BF16") {
            return fail(err, "dflash2: expected BF16 for " + name + ", got " + t.dtype);
        }
        const uint64_t bytes = t.b - t.a;
        if (!check_numel(name, static_cast<size_t>(bytes / 2), want_numel)) {
            return false;
        }
        sf.seekg(static_cast<std::streamoff>(data_start + t.a), std::ios::beg);
        sf.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(bytes));
        if (!sf) {
            return fail(err, "dflash2: read failed for " + name);
        }
        return true;
    };

    const int32_t gD   = I.cfg.hidden_size;
    const int32_t gF   = I.cfg.intermediate;
    const int32_t gQD  = I.cfg.n_q_heads * 128;
    const int32_t gKVD = I.cfg.n_kv_heads * 128;
    const int32_t gCO  = 2 * I.cfg.conv_kernel * (gD / I.cfg.conv_group);
    const size_t  gV   = static_cast<size_t>(I.cfg.vocab_size);
    const size_t  gR   = static_cast<size_t>(I.cfg.selector_rank);

    // Helper lambdas for GGUF loading (dequantize any GGUF tensor to F32/FP16/BF16 or upload Q4_K/Q4_0/Q8_0 natively)
    auto gguf_numel = [](const fnfl_gguf_tensor & t) -> size_t {
        size_t n = 1;
        for (int d = 0; d < 4; ++d) n *= static_cast<size_t>(std::max<int64_t>(1, t.ne[d]));
        return n;
    };
    auto gguf_dequant_f32 = [&](const std::string & name, std::vector<float> & out, size_t want) -> bool {
        auto it = gtmap.find(name);
        if (it == gtmap.end()) return fail(err, "dflash2: GGUF missing tensor " + name);
        const fnfl_gguf_tensor & t = it->second;
        const size_t numel = gguf_numel(t);
        if (!check_numel(name, numel, want)) return false;
        const auto qf = fn::qwen35::qfmt_from_name(t.type_name);
        if (qf == fn::qwen35::qfmt::unknown) {
            return fail(err, "dflash2: unsupported GGUF type '" + t.type_name + "' for " + name);
        }
        const int64_t cols = std::max<int64_t>(1, t.ne[0]);
        const int64_t rows = static_cast<int64_t>(numel / static_cast<size_t>(cols));
        const int64_t rb   = fn::qwen35::qfmt_row_bytes(qf, cols);
        if (rb <= 0 || static_cast<uint64_t>(rows) > t.bytes / static_cast<uint64_t>(rb)) {
            return fail(err, "dflash2: GGUF tensor " + name + " payload truncated or misaligned");
        }
        out.resize(numel);
        const uint8_t * base = gbase + t.offset;
        for (int64_t r = 0; r < rows; ++r) {
            fn::qwen35::host::dequant_row(base + static_cast<size_t>(r) * rb, qf, static_cast<int32_t>(cols),
                                          out.data() + static_cast<size_t>(r) * cols);
        }
        return true;
    };
    auto gguf_upload_f32 = [&](const std::string & name, float ** dst, size_t want) -> bool {
        std::vector<float> f;
        if (!gguf_dequant_f32(name, f, want)) return false;
        const size_t b0 = I.bytes_dev0;
        if (!I.dalloc(dst, f.size(), name.c_str(), err)) return false;
        I.bytes_w += I.bytes_dev0 - b0;
        return cu_ok(cudaMemcpy(*dst, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice), name.c_str(), err);
    };
    auto gguf_upload_f16 = [&](const std::string & name, __half ** dst, size_t want) -> bool {
        std::vector<float> f;
        if (!gguf_dequant_f32(name, f, want)) return false;
        std::vector<__half> h(f.size());
        for (size_t i = 0; i < f.size(); ++i) h[i] = __float2half_rn(f[i]);
        const size_t b0 = I.bytes_dev0;
        if (!I.dalloc(dst, h.size(), name.c_str(), err)) return false;
        I.bytes_w += I.bytes_dev0 - b0;
        return cu_ok(cudaMemcpy(*dst, h.data(), h.size() * sizeof(__half), cudaMemcpyHostToDevice), name.c_str(), err);
    };
    auto gguf_read_bf16_into = [&](const std::string & name, uint16_t * dst, size_t want) -> bool {
        auto it = gtmap.find(name);
        if (it == gtmap.end()) return fail(err, "dflash2: GGUF missing tensor " + name);
        const fnfl_gguf_tensor & t = it->second;
        const size_t numel = gguf_numel(t);
        if (!check_numel(name, numel, want)) return false;
        if (t.type_name == "bf16" || t.type_name == "BF16") {
            if (t.bytes < numel * sizeof(uint16_t)) {
                return fail(err, "dflash2: GGUF BF16 tensor " + name + " truncated");
            }
            std::memcpy(dst, gbase + t.offset, numel * sizeof(uint16_t));
            return true;
        }
        std::vector<float> f;
        if (!gguf_dequant_f32(name, f, want)) return false;
        for (size_t i = 0; i < numel; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &f[i], sizeof(u));
            dst[i] = static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        return true;
    };
    auto gguf_upload_w = [&](const std::string & name, impl::wmat & W, int32_t M, int32_t K) -> bool {
        W.M = M;
        W.K = K;
        auto it = gtmap.find(name);
        if (it == gtmap.end()) return fail(err, "dflash2: GGUF missing tensor " + name);
        const fnfl_gguf_tensor & t = it->second;
        if (t.ne[0] != K || t.ne[1] != M || t.ne[2] > 1 || t.ne[3] > 1) {
            return fail(err, "dflash2: GGUF matrix " + name + " shape [" + std::to_string(t.ne[0]) + "," +
                             std::to_string(t.ne[1]) + "] != expected [" + std::to_string(K) + "," +
                             std::to_string(M) + "]");
        }
        if ((t.type_name == "q4_K" || t.type_name == "Q4_K") && (K & 255) == 0) {
            const size_t bytes = static_cast<size_t>(M) * (static_cast<size_t>(K) / 256) * 144;
            if (t.bytes < bytes) return fail(err, "dflash2: GGUF Q4_K tensor " + name + " truncated");
            const size_t b0 = I.bytes_dev0;
            if (!I.dalloc(&W.q4k, bytes, name.c_str(), err)) return false;
            I.bytes_w += I.bytes_dev0 - b0;
            I.cfg.q4_weights = true;
            return cu_ok(cudaMemcpy(W.q4k, gbase + t.offset, bytes, cudaMemcpyHostToDevice), name.c_str(), err);
        }
        if ((t.type_name == "q4_0" || t.type_name == "Q4_0") && (K & 31) == 0) {
            const size_t bytes = static_cast<size_t>(M) * (static_cast<size_t>(K) / 32) * 18;
            if (t.bytes < bytes) return fail(err, "dflash2: GGUF Q4_0 tensor " + name + " truncated");
            const size_t b0 = I.bytes_dev0;
            if (!I.dalloc(&W.q40, bytes, name.c_str(), err)) return false;
            I.bytes_w += I.bytes_dev0 - b0;
            I.cfg.q4_weights = true;
            return cu_ok(cudaMemcpy(W.q40, gbase + t.offset, bytes, cudaMemcpyHostToDevice), name.c_str(), err);
        }
        if ((t.type_name == "q8_0" || t.type_name == "Q8_0") && (K % kQ8Block) == 0) {
            const size_t nb = static_cast<size_t>(K) / kQ8Block;
            if (t.bytes < static_cast<size_t>(M) * nb * 34) {
                return fail(err, "dflash2: GGUF Q8_0 tensor " + name + " truncated");
            }
            std::vector<int8_t> q(static_cast<size_t>(M) * K);
            std::vector<__half> sc(static_cast<size_t>(M) * nb);
            const uint8_t * src = gbase + t.offset;
            for (size_t r = 0; r < static_cast<size_t>(M); ++r) {
                for (size_t b = 0; b < nb; ++b) {
                    const uint8_t * blk = src + (r * nb + b) * 34;
                    uint16_t dh = 0;
                    std::memcpy(&dh, blk, 2);
                    sc[r * nb + b] = __ushort_as_half(dh);
                    std::memcpy(q.data() + r * static_cast<size_t>(K) + b * kQ8Block, blk + 2, kQ8Block);
                }
            }
            I.cfg.q8_weights = true;
            return upload_q8_packed(name, W, M, K, q, sc);
        }
        // Fallback: quantize BF16/FP16/F32 GGUF weights to packed Q8 when q8_weights is enabled, else upload FP16
        if (I.cfg.q8_weights && (K % kQ8Block) == 0) {
            std::vector<float> f;
            if (!gguf_dequant_f32(name, f, static_cast<size_t>(M) * K)) return false;
            const size_t nb = static_cast<size_t>(K) / kQ8Block;
            std::vector<int8_t> q(f.size());
            std::vector<__half> sc(static_cast<size_t>(M) * nb);
            for (size_t r = 0; r < static_cast<size_t>(M); ++r) {
                for (size_t b = 0; b < nb; ++b) {
                    const size_t o = r * static_cast<size_t>(K) + b * kQ8Block;
                    float amax = 0.0f;
                    for (int32_t j = 0; j < kQ8Block; ++j) amax = std::max(amax, std::fabs(f[o + j]));
                    const __half dh = __float2half(amax / 127.0f);
                    const float  d  = __half2float(dh);
                    const float  id = d > 0.0f ? 1.0f / d : 0.0f;
                    for (int32_t j = 0; j < kQ8Block; ++j) {
                        const float v = std::nearbyint(f[o + j] * id);
                        q[o + j] = static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, v)));
                    }
                    sc[r * nb + b] = dh;
                }
            }
            return upload_q8_packed(name, W, M, K, q, sc);
        }
        return gguf_upload_f16(name, &W.f16, static_cast<size_t>(M) * K);
    };

    if (is_gguf) {
        if (!gguf_upload_w("fc.weight", I.fc_w, gD, nt * gD) ||
            !gguf_upload_f32("enc.output_norm.weight", &I.hidden_norm, gD) ||
            !gguf_upload_f32("output_norm.weight", &I.final_norm, gD) ||
            !gguf_upload_f16("selector_hidden.weight", &I.sel_hidden_w, gR * gD)) {
            return false;
        }
        if (gtmap.find("token_embd_norm.weight") != gtmap.end()) {
            if (!gguf_upload_f32("token_embd_norm.weight", &I.tok_norm, gD)) return false;
            I.cfg.has_tok_norm = true;
        }
    } else {
        if (!upload_w("fc.weight", I.fc_w, gD, nt * gD) ||
            !upload_f32("hidden_norm.weight", &I.hidden_norm, gD) ||
            !upload_f32("norm.weight", &I.final_norm, gD) ||
            !upload_f16("candidate_selector.hidden_projection.weight", &I.sel_hidden_w, gR * gD)) {
            return false;
        }
    }

    // Allocate predecessor & successor codebooks (~242.5 MiB BF16). Always start with zero-VRAM pinned mapped host
    // memory when CHINOOK_DFLASH2_GPU_SEL is enabled so gpu_sel_ready is guaranteed even under tight VRAM; optional
    // promotion to Card 0 VRAM happens at the end of init() after all mandatory DFlash2 buffers are allocated.
    {
        const size_t cb_numel = gV * gR;
        const size_t cb_bytes = cb_numel * sizeof(uint16_t);
        const bool   want_gpu_sel = env_flag_default_on("CHINOOK_DFLASH2_GPU_SEL") &&
                                    I.cfg.selector_rank <= kSelMaxRank && (I.cfg.selector_rank % 8) == 0;
        if (want_gpu_sel) {
            void * p0 = nullptr;
            void * p1 = nullptr;
            void * d0 = nullptr;
            void * d1 = nullptr;
            cudaError_t e0 = cudaHostAlloc(&p0, cb_bytes, cudaHostAllocMapped);
            cudaError_t e1 = (e0 == cudaSuccess) ? cudaHostGetDevicePointer(&d0, p0, 0) : e0;
            cudaError_t e2 = (e1 == cudaSuccess) ? cudaHostAlloc(&p1, cb_bytes, cudaHostAllocMapped) : e1;
            cudaError_t e3 = (e2 == cudaSuccess) ? cudaHostGetDevicePointer(&d1, p1, 0) : e2;
            if (e3 == cudaSuccess && d0 != nullptr && d1 != nullptr) {
                I.pred_cb_pinned = static_cast<uint16_t *>(p0);
                I.succ_cb_pinned = static_cast<uint16_t *>(p1);
                I.pred_cb_dev    = static_cast<uint16_t *>(d0);
                I.succ_cb_dev    = static_cast<uint16_t *>(d1);
                I.pred_cb_host   = I.pred_cb_pinned;
                I.succ_cb_host   = I.succ_cb_pinned;
                I.gpu_sel_ready  = true;
            } else {
                if (p0) (void) cudaFreeHost(p0);
                if (p1) (void) cudaFreeHost(p1);
                (void) cudaGetLastError();
                std::fprintf(stderr, "FNFL dflash2: pinned-mapped codebooks unavailable (%s), using CPU selector\n",
                             cudaGetErrorString(e3));
            }
        }
        if (!I.gpu_sel_ready) {
            I.pred_cb.resize(cb_numel);
            I.succ_cb.resize(cb_numel);
            I.pred_cb_host = I.pred_cb.data();
            I.succ_cb_host = I.succ_cb.data();
        }
        if (is_gguf) {
            if (!gguf_read_bf16_into("selector_predecessor.weight", I.pred_cb_host, cb_numel) ||
                !gguf_read_bf16_into("selector_successor.weight", I.succ_cb_host, cb_numel)) {
                return false;
            }
        } else {
            if (!read_bf16_into("candidate_selector.predecessor_codebook", I.pred_cb_host, cb_numel) ||
                !read_bf16_into("candidate_selector.successor_codebook", I.succ_cb_host, cb_numel)) {
                return false;
            }
        }
    }

    I.layers.resize(static_cast<size_t>(I.cfg.n_layers));
    for (int32_t l = 0; l < I.cfg.n_layers; ++l) {
        impl::layer_w & lw = I.layers[static_cast<size_t>(l)];
        if (is_gguf) {
            const std::string p = "blk." + std::to_string(l) + ".";
            if (!gguf_upload_f32(p + "attn_norm.weight", &lw.in_norm, gD) ||
                !gguf_upload_f32(p + "ffn_norm.weight", &lw.post_norm, gD) ||
                !gguf_upload_w(p + "attn_q.weight", lw.q_proj, gQD, gD) ||
                !gguf_upload_w(p + "attn_k.weight", lw.k_proj, gKVD, gD) ||
                !gguf_upload_w(p + "attn_v.weight", lw.v_proj, gKVD, gD) ||
                !gguf_upload_w(p + "attn_output.weight", lw.o_proj, gD, gQD) ||
                !gguf_upload_f32(p + "attn_q_norm.weight", &lw.q_norm, 128) ||
                !gguf_upload_f32(p + "attn_k_norm.weight", &lw.k_norm, 128) ||
                !gguf_upload_w(p + "ffn_gate.weight", lw.gate_proj, gF, gD) ||
                !gguf_upload_w(p + "ffn_up.weight", lw.up_proj, gF, gD) ||
                !gguf_upload_w(p + "ffn_down.weight", lw.down_proj, gD, gF) ||
                !gguf_upload_f32(p + "attn_conv_base", &lw.attn_conv_base, static_cast<size_t>(4) * gD) ||
                !gguf_upload_f16(p + "attn_conv_proj.weight", &lw.attn_conv_proj, static_cast<size_t>(gCO) * gD) ||
                !gguf_upload_f32(p + "ffn_conv_base", &lw.mlp_conv_base, static_cast<size_t>(4) * gD) ||
                !gguf_upload_f16(p + "ffn_conv_proj.weight", &lw.mlp_conv_proj, static_cast<size_t>(gCO) * gD)) {
                return false;
            }
        } else {
            const std::string p = "layers." + std::to_string(l) + ".";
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
        if (I.cfg.retrieve_chunks > 0 && I.cfg.far_hier) {
            const int32_t fc   = I.cfg.far_capacity;
            const int32_t n_fc = fc / k_far_chunk;
            const int32_t n_sp = fc / k_far_super_chunk;
            const size_t  sp_el = static_cast<size_t>(L) * n_sp * NKV * 128;
            // Place far_pos (8 B/tok) in VRAM when headroom allows to eliminate a dependent PCIe read in gather_rerope;
            // keep L1 archive (far_k_q/v_q/k_s/v_s) in mapped host RAM unless CHINOOK_DFLASH2_FAR_L1_VRAM=1.
            size_t free_b = 0, total_b = 0;
            const size_t pos_bytes = static_cast<size_t>(fc) * sizeof(int64_t);
            const size_t l1_bytes  = static_cast<size_t>(L) * fc * NKV * (256 + 4);
            const size_t rem_slots = static_cast<size_t>(n_slots - s);
            const size_t headroom  = size_t(4096) << 20;
            const bool have_mem    = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
            const bool l1_vram     = env_flag_default_off("CHINOOK_DFLASH2_FAR_L1_VRAM") &&
                                     have_mem && free_b > rem_slots * (l1_bytes + pos_bytes) + headroom;
            const bool pos_vram    = have_mem && free_b > rem_slots * pos_bytes + (size_t(2048) << 20);
            auto alloc_l1_q = [&](int8_t ** ptr, size_t el, const char * tag) -> bool {
                if (l1_vram) {
                    std::string verr;
                    if (I.dalloc(ptr, el, tag, verr)) return true;
                    (void) cudaGetLastError();
                }
                return I.halloc_mapped(ptr, el, tag, err);
            };
            auto alloc_l1_s = [&](__half ** ptr, size_t el, const char * tag) -> bool {
                if (l1_vram) {
                    std::string verr;
                    if (I.dalloc(ptr, el, tag, verr)) return true;
                    (void) cudaGetLastError();
                }
                return I.halloc_mapped(ptr, el, tag, err);
            };
            auto alloc_pos = [&](int64_t ** ptr, size_t el, const char * tag) -> bool {
                if (pos_vram) {
                    std::string verr;
                    if (I.dalloc(ptr, el, tag, verr)) return true;
                    (void) cudaGetLastError();
                }
                return I.halloc_mapped(ptr, el, tag, err);
            };
            if (!alloc_l1_q(&sk.far_k_q, static_cast<size_t>(L) * fc * NKV * 128, "far_k_q") ||
                !alloc_l1_q(&sk.far_v_q, static_cast<size_t>(L) * fc * NKV * 128, "far_v_q") ||
                !alloc_l1_s(&sk.far_k_s, static_cast<size_t>(L) * fc * NKV,       "far_k_s") ||
                !alloc_l1_s(&sk.far_v_s, static_cast<size_t>(L) * fc * NKV,       "far_v_s") ||
                !alloc_pos(&sk.far_pos,  static_cast<size_t>(fc),                 "far_pos") ||
                !I.dalloc(&sk.far_cpos,     static_cast<size_t>(n_fc), "far_cpos", err) ||
                !I.dalloc(&sk.far_sup_mean, sp_el, "far_sup_mean", err) ||
                !I.dalloc(&sk.far_sup_out,  sp_el, "far_sup_out", err) ||
                !I.dalloc(&sk.far_sup_max,  sp_el, "far_sup_max", err) ||
                !I.dalloc(&sk.far_sup_min,  sp_el, "far_sup_min", err) ||
                !I.dalloc(&sk.far_sup_cpos, static_cast<size_t>(n_sp), "far_sup_cpos", err) ||
                !I.dalloc(&sk.far_sup_cmin, static_cast<size_t>(n_sp), "far_sup_cmin", err)) {
                return false;
            }
            k_pos_ring_reset<<<(fc + 255) / 256, 256>>>(sk.far_pos, fc);
            k_pos_ring_reset<<<(n_fc + 255) / 256, 256>>>(sk.far_cpos, n_fc);
            k_pos_ring_reset<<<(n_sp + 255) / 256, 256>>>(sk.far_sup_cpos, n_sp);
            k_pos_ring_reset<<<(n_sp + 255) / 256, 256>>>(sk.far_sup_cmin, n_sp);
        } else if (I.cfg.retrieve_chunks > 0) {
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
    const int32_t jslots =
        (n_slots > 1 && D < 4096 && !I.cfg.q4_weights && joint_batch_enabled())
            ? std::min(n_slots, kMaxJointSlots)
            : 1;
    const int32_t B_ws   = (jslots > 1) ? std::max(B, jslots * B) : B;
    I.ws_joint_slots = jslots;
    I.ws_batch_cap   = B_ws;

    if (I.cfg.retrieve_chunks > 0) {
        const size_t frows = static_cast<size_t>(NKV) * k_far_max_select * k_far_chunk;
        if (!I.dalloc(&I.ws_far_scores, static_cast<size_t>(NKV) * k_far_max_chunks, "ws_far_scores", err) ||
            !I.dalloc(&I.ws_far_sel,    static_cast<size_t>(NKV) * k_far_max_select, "ws_far_sel", err) ||
            !I.dalloc(&I.ws_far_nsel,   static_cast<size_t>(jslots) * NKV, "ws_far_nsel", err) ||
            !I.dalloc(&I.ws_far_k16,    static_cast<size_t>(jslots) * frows * 128, "ws_far_k16", err) ||
            !I.dalloc(&I.ws_far_v16,    static_cast<size_t>(jslots) * frows * 128, "ws_far_v16", err) ||
            !I.dalloc(&I.ws_far_valid,  static_cast<size_t>(jslots) * frows, "ws_far_valid", err)) {
            return false;
        }
        if (I.cfg.far_hier) {
            const int32_t n_sp = I.cfg.far_capacity / k_far_super_chunk;
            far_hier_ws & w = I.ws_far_hier;
            if (!I.dalloc(&w.sup_scores,  static_cast<size_t>(NKV) * n_sp, "ws_far_sup_scores", err) ||
                !I.dalloc(&w.sup_sel,     static_cast<size_t>(NKV) * k_far_hier_max_select, "ws_far_sup_sel", err) ||
                !I.dalloc(&w.sup_nsel,    static_cast<size_t>(NKV), "ws_far_sup_nsel", err) ||
                !I.dalloc(&w.cand_scores, static_cast<size_t>(NKV) * kFarCandStride, "ws_far_cand_scores", err) ||
                !I.dalloc(&w.cand,        static_cast<size_t>(NKV) * kFarCandStride, "ws_far_cand", err)) {
                return false;
            }
        }
    }

    // Workspaces
    if (!I.dalloc(&I.ws_feats_f16, static_cast<size_t>(W) * nt * D, "ws_feats_f16", err) ||
        !I.dalloc(&I.ws_inj_h,     static_cast<size_t>(W) * D, "ws_inj_h", err) ||
        !I.dalloc(&I.ws_inj_h16,   static_cast<size_t>(W) * D, "ws_inj_h16", err) ||
        !I.dalloc(&I.ws_inj_kv,    static_cast<size_t>(W) * NKV * 128, "ws_inj_kv", err) ||
        !I.dalloc(&I.ws_inj_k16,   static_cast<size_t>(W) * NKV * 128, "ws_inj_k16", err) ||
        !I.dalloc(&I.ws_h,         static_cast<size_t>(B_ws) * D, "ws_h", err) ||
        !I.dalloc(&I.ws_x,         static_cast<size_t>(B_ws) * D, "ws_x", err) ||
        !I.dalloc(&I.ws_x16,       static_cast<size_t>(B_ws) * D, "ws_x16", err) ||
        !I.dalloc(&I.ws_dyn,       static_cast<size_t>(B_ws) * conv_out, "ws_dyn", err) ||
        !I.dalloc(&I.ws_q,         static_cast<size_t>(B_ws) * NQ * 128, "ws_q", err) ||
        !I.dalloc(&I.ws_k,         static_cast<size_t>(B_ws) * NKV * 128, "ws_k", err) ||
        !I.dalloc(&I.ws_v,         static_cast<size_t>(B_ws) * NKV * 128, "ws_v", err) ||
        !I.dalloc(&I.ws_q_r,       static_cast<size_t>(B_ws) * NQ * 128, "ws_q_r", err) ||
        !I.dalloc(&I.ws_k_r,       static_cast<size_t>(B_ws) * NKV * 128, "ws_k_r", err) ||
        !I.dalloc(&I.ws_attn_po,   static_cast<size_t>(B_ws) * NQ * kAttnSplits * 128, "ws_attn_po", err) ||
        !I.dalloc(&I.ws_attn_ml,   static_cast<size_t>(B_ws) * NQ * kAttnSplits * 2,   "ws_attn_ml", err) ||
        !I.dalloc(&I.ws_attn16,    static_cast<size_t>(B_ws) * AD, "ws_attn16", err) ||
        !I.dalloc(&I.ws_o,         static_cast<size_t>(B_ws) * D, "ws_o", err) ||
        !I.dalloc(&I.ws_gate,      static_cast<size_t>(B_ws) * FFN, "ws_gate", err) ||
        !I.dalloc(&I.ws_up,        static_cast<size_t>(B_ws) * FFN, "ws_up", err) ||
        !I.dalloc(&I.ws_act16,     static_cast<size_t>(B_ws) * FFN, "ws_act16", err) ||
        !I.dalloc(&I.ws_hp,        static_cast<size_t>(B_ws) * R, "ws_hp", err) ||
        !I.dalloc(&I.d_mask_embd,    static_cast<size_t>(D), "d_mask_embd", err) ||
        !I.dalloc(&I.d_anchor_embd,  static_cast<size_t>(jslots) * D, "d_anchor_embd", err) ||
        !I.dalloc(&I.d_embd_h1_c0,   static_cast<size_t>(jslots) * (D / 2), "d_embd_h1_c0", err) ||
        !I.dalloc(&I.d_draft_hidden, static_cast<size_t>(max_draft_out) * D, "d_draft_hidden", err) ||
        !I.dalloc(&I.d_joint_hidden, static_cast<size_t>(max_draft_out) * D, "d_joint_hidden", err) ||
        !I.dalloc(&I.d_joint_hp,     static_cast<size_t>(max_draft_out) * R, "d_joint_hp", err) ||
        !I.dalloc(&I.d_block_in,     static_cast<size_t>(B) * D, "d_block_in", err) ||
        !I.dalloc(&I.d_tap_h0,       static_cast<size_t>(nt) * max_rec_rows * (D / 2), "d_tap_h0", err) ||
        !I.dalloc(&I.d_tap_h1_c0,    static_cast<size_t>(nt) * max_rec_rows * (D / 2), "d_tap_h1_c0", err) ||
        !I.dalloc(&I.d_pos,          1, "d_pos", err) ||
        !I.dalloc(&I.d_sel_prop,     static_cast<size_t>(max_draft_out), "d_sel_prop", err) ||
        !I.dalloc(&I.d_sel_probs,    static_cast<size_t>(max_draft_out), "d_sel_probs", err) ||
        !I.dalloc(&I.d_lm_t16_v1_c0, static_cast<size_t>(max_draft_out) * selector_k, "d_lm_t16_v1_c0", err) ||
        !I.dalloc(&I.d_lm_t16_i1_c0, static_cast<size_t>(max_draft_out) * selector_k, "d_lm_t16_i1_c0", err) ||
        !I.dalloc(&I.d_lm_t16_mv,    static_cast<size_t>(max_draft_out) * selector_k, "d_lm_t16_mv", err) ||
        !I.dalloc(&I.d_lm_t16_mi,    static_cast<size_t>(max_draft_out) * selector_k, "d_lm_t16_mi", err) ||
        !cu_ok(cudaHostAlloc(reinterpret_cast<void **>(&I.h_hp_pinned), static_cast<size_t>(max_draft_out) * R * sizeof(float), cudaHostAllocPortable), "h_hp_pinned", err) ||
        !cu_ok(cudaHostAlloc(reinterpret_cast<void **>(&I.h_sel_prop_pinned), static_cast<size_t>(max_draft_out) * sizeof(int32_t), cudaHostAllocPortable), "h_sel_prop_pinned", err) ||
        !cu_ok(cudaHostAlloc(reinterpret_cast<void **>(&I.h_sel_probs_pinned), static_cast<size_t>(max_draft_out) * sizeof(float), cudaHostAllocPortable), "h_sel_probs_pinned", err)) {
        return false;
    }
    if (I.cfg.q8_weights || I.cfg.q4_weights) {
        I.k_max = std::max(std::max(nt * D, FFN), AD);
        const int32_t xq_rows = std::max(max_block, B_ws);
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice dev0", err) ||
            !I.dalloc(&I.ws_xq,   static_cast<size_t>(xq_rows) * I.k_max, "ws_xq", err) ||
            !I.dalloc(&I.ws_xs,   static_cast<size_t>(xq_rows) * (I.k_max / kQ8Block), "ws_xs", err) ||
            !I.dalloc(&I.ws_xsum, static_cast<size_t>(xq_rows) * (I.k_max / kQ8Block), "ws_xsum", err) ||
            !I.dalloc(&I.ws_deq,  impl::k_deq_elems, "ws_deq", err)) {
            return false;
        }
    }
    if (!I.dalloc_on(I.dev1, &I.d_embd_half1, static_cast<size_t>(jslots) * (D / 2), "d_embd_half1", err) ||
        !I.dalloc_on(I.dev1, &I.d_tap_h1_c1,  static_cast<size_t>(nt) * max_rec_rows * (D / 2), "d_tap_h1_c1", err)) {
        return false;
    }
    for (int32_t c = 0; c < 2; ++c) {
        const int32_t d = (c == 0) ? I.dev : I.dev1;
        if (!I.dalloc_on(d, &I.d_lm_codes[c],  static_cast<size_t>(max_draft_out) * D, "lm_codes", err) ||
            !I.dalloc_on(d, &I.d_lm_scales[c], static_cast<size_t>(max_draft_out) * (D / 32) * 2, "lm_scales", err) ||
            !I.dalloc_on(d, &I.d_lm_t16_v[c],  static_cast<size_t>(max_draft_out) * selector_k, "lm_t16_v", err) ||
            !I.dalloc_on(d, &I.d_lm_t16_i[c],  static_cast<size_t>(max_draft_out) * selector_k, "lm_t16_i", err) ||
            !I.dalloc_on(d, &I.d_q_pkt[c],     static_cast<size_t>(max_draft_out), "d_q_pkt", err) ||
            !cu_ok(cudaHostAlloc(reinterpret_cast<void **>(&I.h_lm_t16_v_pinned[c]),
                                 static_cast<size_t>(max_draft_out) * selector_k * sizeof(float),
                                 cudaHostAllocPortable), "h_lm_t16_v_pinned", err) ||
            !cu_ok(cudaHostAlloc(reinterpret_cast<void **>(&I.h_lm_t16_i_pinned[c]),
                                 static_cast<size_t>(max_draft_out) * selector_k * sizeof(int32_t),
                                 cudaHostAllocPortable), "h_lm_t16_i_pinned", err)) {
            return false;
        }
    }
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice dev0", err) ||
        !cu_ok(cudaEventCreateWithFlags(&I.ev_c0, cudaEventDisableTiming), "ev_c0", err) ||
        !cu_ok(cudaEventCreateWithFlags(&I.ev_tap_c0, cudaEventDisableTiming), "ev_tap_c0", err) ||
        !cu_ok(cudaSetDevice(I.dev1), "setDevice dev1", err) ||
        !cu_ok(cudaEventCreateWithFlags(&I.ev_c1, cudaEventDisableTiming), "ev_c1", err) ||
        !cu_ok(cudaSetDevice(I.dev), "setDevice dev0", err)) {
        return false;
    }

    // Place hierarchical far_ksum after DFlash2's own dev0 buffers, leaving generous headroom for later target/cache/graph allocations.
    if (I.cfg.retrieve_chunks > 0 && I.cfg.far_hier) {
        const int32_t fc   = I.cfg.far_capacity;
        const int32_t n_fc = fc / k_far_chunk;
        const size_t  ksum_el    = static_cast<size_t>(L) * n_fc * NKV * 128;
        const size_t  ksum_bytes = ksum_el * sizeof(__half);
        const char *  env_v      = std::getenv("CHINOOK_DFLASH2_FAR_KSUM_VRAM");
        const bool    forced_on  = env_flag_default_off("CHINOOK_DFLASH2_FAR_KSUM_VRAM");
        const bool    auto_mode  = (env_v == nullptr);
        bool          ksum_vram  = forced_on;
        if (auto_mode) {
            size_t free_b = 0, total_b = 0;
            const size_t total_ksum = static_cast<size_t>(n_slots) * ksum_bytes;
            const size_t headroom   = (n_slots > 1 ? size_t(2048) : size_t(1536)) << 20;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > total_ksum + headroom) {
                ksum_vram = true;
            }
        }
        for (int32_t s = 0; s < n_slots; ++s) {
            impl::slot_kv & sk = I.slots[static_cast<size_t>(s)];
            if (ksum_vram) {
                std::string ksum_err;
                if (I.dalloc(&sk.far_ksum, ksum_el, "far_ksum", ksum_err)) {
                    continue;
                }
                if (!auto_mode) {
                    err = ksum_err;
                    return false;
                }
                (void) cudaGetLastError();
                ksum_vram = false;
            }
            if (!I.halloc_mapped(&sk.far_ksum, ksum_el, "far_ksum (host)", err)) {
                return false;
            }
        }
    }

    // Optionally promote selector codebooks (~242.5 MiB) to Card 0 VRAM AFTER all mandatory DFlash2 weights, KV
    // rings, workspaces, and far_ksum are allocated. On any allocation/copy failure, roll back immediately and keep
    // the already-working zero-VRAM mapped pinned host pointers.
    if (I.gpu_sel_ready) {
        const size_t cb_numel = gV * gR;
        const size_t cb_bytes = cb_numel * sizeof(uint16_t);
        const char * env_sv   = std::getenv("CHINOOK_DFLASH2_SEL_VRAM");
        const bool   auto_sv  = (env_sv == nullptr || *env_sv == '\0');
        bool         want_vram = false;
        if (auto_sv) {
            size_t free_b = 0, total_b = 0;
            const size_t headroom = size_t(4096) << 20; // leave >= 4 GiB for target graphs, cache & KV
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > 2 * cb_bytes + headroom) {
                want_vram = true;
            }
        } else {
            want_vram = env_flag_default_off("CHINOOK_DFLASH2_SEL_VRAM");
        }
        if (want_vram) {
            void * d0 = nullptr;
            void * d1 = nullptr;
            cudaError_t e0 = cudaMalloc(&d0, cb_bytes);
            cudaError_t e1 = (e0 == cudaSuccess) ? cudaMalloc(&d1, cb_bytes) : e0;
            cudaError_t e2 = (e1 == cudaSuccess) ? cudaMemcpy(d0, I.pred_cb_host, cb_bytes, cudaMemcpyHostToDevice) : e1;
            cudaError_t e3 = (e2 == cudaSuccess) ? cudaMemcpy(d1, I.succ_cb_host, cb_bytes, cudaMemcpyHostToDevice) : e2;
            if (e3 == cudaSuccess) {
                I.allocs.push_back(d0);
                I.allocs.push_back(d1);
                I.bytes_dev0 += 2 * cb_bytes;
                I.pred_cb_dev = static_cast<uint16_t *>(d0);
                I.succ_cb_dev = static_cast<uint16_t *>(d1);
            } else {
                if (d0 != nullptr) (void) cudaFree(d0);
                if (d1 != nullptr) (void) cudaFree(d1);
                (void) cudaGetLastError();
                std::fprintf(stderr, "FNFL dflash2: VRAM codebooks unavailable (%s), keeping mapped host selector\n",
                             cudaGetErrorString(e3));
            }
        }
    }

    if (!cu_ok(cudaDeviceSynchronize(), "init sync", err)) {
        return false;
    }
    I.ok = true;
    guard.armed = false;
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
        if (sk.far_sup_cpos != nullptr) {
            const int32_t n_sp = fc / k_far_super_chunk;
            k_pos_ring_reset<<<(n_sp + 255) / 256, 256, 0, s>>>(sk.far_sup_cpos, n_sp);
            k_pos_ring_reset<<<(n_sp + 255) / 256, 256, 0, s>>>(sk.far_sup_cmin, n_sp);
        }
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
        if (sk.far_sup_cpos != nullptr) {
            for (int32_t l = 0; l < p_->cfg.n_layers; ++l) {
                far_launch_super_truncate(p_->far_layer_view(sk, l), l == p_->cfg.n_layers - 1, n_keep, s);
            }
        }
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

bool engine::draft_block_hidden(int32_t slot, int64_t pos, int32_t d_want, void * stream0, std::string & err,
                                bool copy_hp_to_host) {
    if (!ready()) return fail(err, "dflash2: not initialized");
    return p_->run_block_any(slot, pos, p_->d_anchor_embd, p_->d_mask_embd, nullptr, d_want, p_->d_draft_hidden,
                             copy_hp_to_host ? p_->h_hp_pinned : nullptr, stream0, err);
}

bool engine::run_block_joint_slot(int32_t slot, int64_t pos, int32_t d_want, int32_t row_off,
                                  void * stream0, std::string & err) {
    if (!ready()) return fail(err, "dflash2: not initialized");
    impl & I = *p_;
    if (d_want < 1 || d_want > max_draft_out || row_off < 0 || row_off > max_draft_out - d_want) {
        return fail(err, "dflash2: run_block_joint_slot row slice out of range");
    }
    if (!I.run_block_any(slot, pos, I.d_anchor_embd, I.d_mask_embd, nullptr, d_want, I.d_draft_hidden,
                         nullptr, stream0, err)) {
        return false;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream0);
    const size_t h_bytes  = static_cast<size_t>(d_want) * I.cfg.hidden_size * sizeof(float);
    const size_t hp_bytes = static_cast<size_t>(d_want) * I.cfg.selector_rank * sizeof(float);
    if (!cu_ok(cudaMemcpyAsync(I.d_joint_hidden + static_cast<size_t>(row_off) * I.cfg.hidden_size,
                               I.d_draft_hidden, h_bytes, cudaMemcpyDeviceToDevice, s), "joint hidden D2D", err) ||
        !cu_ok(cudaMemcpyAsync(I.d_joint_hp + static_cast<size_t>(row_off) * I.cfg.selector_rank,
                               I.ws_hp, hp_bytes, cudaMemcpyDeviceToDevice, s), "joint hp D2D", err)) {
        return false;
    }
    return true;
}

bool engine::run_block_joint_batched(int32_t nm, const int32_t * slots, const int64_t * positions,
                                     const int32_t * anchor_toks, int32_t dd,
                                     const uint8_t * embd0, const uint8_t * embd1,
                                     void * stream0, void * stream1, bool & used_batched, std::string & err) {
    used_batched = false;
    if (!ready()) return fail(err, "dflash2: not initialized");
    impl & I = *p_;
    static std::atomic<bool> blas_failed{false};
    if (blas_failed.load(std::memory_order_relaxed) || !joint_batch_enabled() ||
        nm < 2 || nm > I.ws_joint_slots || dd < 1 || dd >= I.cfg.block_size || nm > max_draft_out / dd ||
        I.cfg.q4_weights || I.cfg.hidden_size >= 4096 ||
        slots == nullptr || positions == nullptr || anchor_toks == nullptr || embd0 == nullptr || embd1 == nullptr) {
        return true; // caller falls back to sequential run_block_joint_slot
    }
    bool all_q8h = I.use_hmma && I.cfg.q8_weights;
    if (all_q8h) {
        for (int32_t l = 0; l < I.cfg.n_layers; ++l) {
            const auto & lw = I.layers[static_cast<size_t>(l)];
            if (lw.q_proj.qp == nullptr || lw.k_proj.qp == nullptr || lw.v_proj.qp == nullptr ||
                lw.o_proj.qp == nullptr || lw.gate_proj.qp == nullptr || lw.up_proj.qp == nullptr ||
                lw.down_proj.qp == nullptr) {
                all_q8h = false;
                break;
            }
        }
    }
    if (I.cfg.q8_weights && !all_q8h) {
        return true;
    }
    const int32_t B_slot = block_rows_for(dd, I.cfg.block_size);
    const int32_t B_tot  = nm * B_slot;
    if (B_tot > I.ws_batch_cap) {
        return true;
    }
    for (int32_t i = 0; i < nm; ++i) {
        if (slots[i] < 0 || slots[i] >= static_cast<int32_t>(I.slots.size()) ||
            anchor_toks[i] < 0 || anchor_toks[i] >= I.cfg.vocab_size || positions[i] < 0) {
            return fail(err, "dflash2: run_block_joint_batched invalid slot, anchor, or position");
        }
    }

    const int32_t D   = I.cfg.hidden_size;
    const int32_t F   = D / 2;
    const int32_t FFN = I.cfg.intermediate;
    const int32_t W   = I.cfg.sliding_window;
    const int32_t L   = I.cfg.n_layers;
    const int32_t NQ  = I.cfg.n_q_heads;
    const int32_t NKV = I.cfg.n_kv_heads;
    const int32_t QD  = NQ * 128;
    const int32_t R   = I.cfg.selector_rank;
    const int32_t conv_out = 2 * I.cfg.conv_kernel * (D / I.cfg.conv_group);
    const size_t  layer_kv_el = static_cast<size_t>(W) * NKV * 128;
    const size_t  frows       = static_cast<size_t>(NKV) * k_far_max_select * k_far_chunk;

    cudaStream_t s0 = static_cast<cudaStream_t>(stream0);
    cudaStream_t s1 = static_cast<cudaStream_t>(stream1);
    const bool need_ev = (I.dev1 != I.dev || s1 != s0);

    // 1. Batched anchor embedding gather across both cards (1 kernel/card + 1 P2P transfer + 1 sync)
    slot_tok4 toks = {};
    slot_pos4 sp   = {};
    for (int32_t i = 0; i < nm; ++i) {
        toks.tok[i] = anchor_toks[i];
        sp.p[i]     = positions[i];
    }
    const dim3 g_emb((F + 255) / 256, nm);
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0 batch emb", err)) return false;
    k_embed_gather_q8_multi<<<g_emb, 256, 0, s0>>>(embd0, toks, nm, F, I.d_anchor_embd);
    if (!cu_ok(cudaGetLastError(), "k_embed_gather_q8_multi c0", err)) return false;

    if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1 batch emb", err)) return false;
    k_embed_gather_q8_multi<<<g_emb, 256, 0, s1>>>(embd1, toks, nm, F, I.d_embd_half1);
    if (!cu_ok(cudaGetLastError(), "k_embed_gather_q8_multi c1", err)) return false;

    // Wait for any prior Card 0 fill to finish reading d_embd_h1_c0 before overwriting it on s1.
    if (need_ev && !cu_ok(cudaStreamWaitEvent(s1, I.ev_c0, 0), "batch embd s1 wait ev_c0", err)) return false;
    const size_t half_bytes = static_cast<size_t>(nm) * F * sizeof(float);
    if (I.dev1 == I.dev) {
        if (!cu_ok(cudaMemcpyAsync(I.d_embd_h1_c0, I.d_embd_half1, half_bytes, cudaMemcpyDeviceToDevice, s1),
                   "batch embd h1 D2D", err)) return false;
    } else {
        if (!cu_ok(cudaMemcpyPeerAsync(I.d_embd_h1_c0, I.dev, I.d_embd_half1, I.dev1, half_bytes, s1),
                   "batch embd h1 P2P", err)) return false;
    }
    if (need_ev && !cu_ok(cudaEventRecord(I.ev_c1, s1), "batch embd ev_c1", err)) return false;
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0 batch block", err)) return false;
    if (need_ev && !cu_ok(cudaStreamWaitEvent(s0, I.ev_c1, 0), "batch embd wait ev_c1", err)) return false;

    // 2. Fill [nm * B_slot][D] block input and run 5-layer Tensor Core batched pass
    const dim3 g_fill((D + 255) / 256, B_tot);
    k_fill_block_embd_multi<<<g_fill, 256, 0, s0>>>(I.d_anchor_embd, I.d_embd_h1_c0, I.d_mask_embd, I.ws_h,
                                                    nm, B_slot, D);
    if (need_ev && !cu_ok(cudaEventRecord(I.ev_c0, s0), "batch embd ev_c0", err)) return false;
    if (I.cfg.has_tok_norm && I.tok_norm != nullptr) {
        k_rms_norm_f32<<<B_tot, 256, 0, s0>>>(I.ws_h, I.tok_norm, I.ws_h, nullptr, B_tot, D, I.cfg.rms_eps);
    }

    auto blas_gemm = [&](const __half * W_mat, const __half * X_mat, float * Y_mat,
                         int32_t M_out, int32_t N_rows, int32_t K_in) -> bool {
        std::string berr;
        if (!I.gemm_f16_cublas(W_mat, X_mat, Y_mat, M_out, N_rows, K_in, s0, berr)) {
            blas_failed.store(true, std::memory_order_relaxed);
            (void) cudaStreamSynchronize(s0);
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };

    const dim3 g_conv((D + 255) / 256, B_tot);
    const dim3 g_qkrope(NQ + NKV, B_tot);
    const dim3 g_attn(NQ, B_tot);

    if (L > 0) {
        k_rms_norm_f32<<<B_tot, 256, 0, s0>>>(I.ws_h, I.layers[0].in_norm, I.ws_x, I.ws_x16, B_tot, D, I.cfg.rms_eps);
    }
    for (int32_t l = 0; l < L; ++l) {
        const auto & lw = I.layers[static_cast<size_t>(l)];

        // -- Attention sublayer --
        if (!blas_gemm(lw.attn_conv_proj, I.ws_x16, I.ws_dyn, conv_out, B_tot, D)) return true;
        k_dflash2_conv<<<g_conv, 256, 0, s0>>>(I.ws_x, I.ws_dyn, lw.attn_conv_base, nullptr, I.ws_x16,
                                               B_tot, D, I.cfg.conv_group, 0, false, B_slot);
#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
        if (all_q8h) {
            if (!I.gemm_qkv_q8h(lw.q_proj, lw.k_proj, lw.v_proj, I.ws_x16,
                                I.ws_q, I.ws_k, I.ws_v, QD, NKV * 128, B_tot, D, s0, err)) {
                return false;
            }
        } else
#endif
        {
            if (!blas_gemm(lw.q_proj.f16, I.ws_x16, I.ws_q, QD, B_tot, D) ||
                !blas_gemm(lw.k_proj.f16, I.ws_x16, I.ws_k, NKV * 128, B_tot, D) ||
                !blas_gemm(lw.v_proj.f16, I.ws_x16, I.ws_v, NKV * 128, B_tot, D)) {
                return true;
            }
        }
        k_head_norm_rope_qk_multi<<<g_qkrope, 128, 0, s0>>>(I.ws_q, lw.q_norm, I.ws_q_r,
                                                            I.ws_k, lw.k_norm, I.ws_k_r,
                                                            I.inv_freq, B_tot, B_slot, NQ, NKV, sp, I.cfg.rms_eps);

        multi_attn_slots ma = {};
        for (int32_t i = 0; i < nm; ++i) {
            const auto & sk = I.slots[static_cast<size_t>(slots[i])];
            ma.k_ring[i]   = sk.k_ring + static_cast<size_t>(l) * layer_kv_el;
            ma.v_ring[i]   = sk.v_ring + static_cast<size_t>(l) * layer_kv_el;
            ma.pos_ring[i] = sk.pos_ring;
            ma.pos0[i]     = positions[i];
            if (I.cfg.retrieve_chunks > 0 && sk.far_k_q != nullptr && positions[i] > W) {
                const int32_t fc   = I.cfg.far_capacity;
                const int32_t n_fc = fc / k_far_chunk;
                const size_t  fl_q = static_cast<size_t>(fc) * NKV * 128;
                const size_t  fl_s = static_cast<size_t>(fc) * NKV;
                const size_t  fl_c = static_cast<size_t>(n_fc) * NKV * 128;
                const float * q_slot = I.ws_q_r + static_cast<size_t>(i * B_slot) * NQ * 128;
                __half  * fk16  = I.ws_far_k16   + static_cast<size_t>(i) * frows * 128;
                __half  * fv16  = I.ws_far_v16   + static_cast<size_t>(i) * frows * 128;
                int8_t  * fval  = I.ws_far_valid + static_cast<size_t>(i) * frows;
                int32_t * fnsel = I.ws_far_nsel  + static_cast<size_t>(i) * NKV;
                if (I.cfg.far_hier) {
                    far_launch_hier_select(I.far_layer_view(sk, l), I.ws_far_hier, q_slot, NQ,
                                           I.cfg.retrieve_chunks, I.cfg.far_super_select, I.cfg.far_super_gamma,
                                           W, positions[i], nullptr, I.ws_far_sel, fnsel, s0);
                } else {
                    k_far_score_chunks<<<dim3(NKV, 32), 256, 0, s0>>>(
                        q_slot, sk.far_ksum + static_cast<size_t>(l) * fl_c, sk.far_cpos,
                        I.ws_far_scores, NQ, NKV, n_fc, I.cfg.retrieve_chunks, W, positions[i], nullptr);
                    k_far_topk_chunks<<<NKV, 256, 0, s0>>>(
                        I.ws_far_scores, sk.far_cpos, I.ws_far_sel, fnsel,
                        NKV, n_fc, I.cfg.retrieve_chunks, W, positions[i], nullptr);
                }
                k_far_gather_rerope<<<dim3(NKV, I.cfg.retrieve_chunks), 256, 0, s0>>>(
                    sk.far_k_q + static_cast<size_t>(l) * fl_q, sk.far_k_s + static_cast<size_t>(l) * fl_s,
                    sk.far_v_q + static_cast<size_t>(l) * fl_q, sk.far_v_s + static_cast<size_t>(l) * fl_s,
                    sk.far_pos, I.ws_far_sel, fnsel, I.inv_freq,
                    fk16, fv16, fval, NKV, W, positions[i], nullptr);
                ma.far_k16[i]   = fk16;
                ma.far_v16[i]   = fv16;
                ma.far_valid[i] = fval;
                ma.far_nsel[i]  = fnsel;
            }
        }
        k_block_gqa_attn_split_multi<kAttnSplitsMulti><<<dim3(NKV, B_tot, kAttnSplitsMulti), 256, 0, s0>>>(
            I.ws_q_r, ma, I.ws_k_r, I.ws_v, I.ws_attn_po, I.ws_attn_ml, nm, B_slot, NQ, NKV, W);
        k_block_gqa_attn_merge<kAttnSplitsMulti><<<g_attn, 128, 0, s0>>>(
            I.ws_attn_po, I.ws_attn_ml, nullptr, B_tot, NQ, I.ws_attn16);
#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
        if (all_q8h) {
            if (!I.gemm_w_q8h(lw.o_proj, I.ws_attn16, I.ws_o, D, B_tot, QD, s0, err)) return false;
        } else
#endif
        {
            if (!blas_gemm(lw.o_proj.f16, I.ws_attn16, I.ws_o, D, B_tot, QD)) return true;
        }
        k_dflash2_conv1_add_rms_norm<<<B_tot, 256, 0, s0>>>(I.ws_o, I.ws_dyn, lw.attn_conv_base, I.ws_h,
                                                            lw.post_norm, I.ws_x, I.ws_x16,
                                                            B_tot, D, I.cfg.conv_group, I.cfg.rms_eps, B_slot);

        // -- MLP sublayer --
        if (!blas_gemm(lw.mlp_conv_proj, I.ws_x16, I.ws_dyn, conv_out, B_tot, D)) return true;
        k_dflash2_conv<<<g_conv, 256, 0, s0>>>(I.ws_x, I.ws_dyn, lw.mlp_conv_base, nullptr, I.ws_x16,
                                               B_tot, D, I.cfg.conv_group, 0, false, B_slot);
#if !defined(FNFL_HIP) && !defined(FNFL_PASCAL)
        if (all_q8h) {
            if (!I.gemm_glu_q8h(lw.gate_proj, lw.up_proj, I.ws_x16, I.ws_act16, FFN, B_tot, D, s0, err) ||
                !I.gemm_w_q8h(lw.down_proj, I.ws_act16, I.ws_o, D, B_tot, FFN, s0, err)) {
                return false;
            }
        } else
#endif
        {
            if (!blas_gemm(lw.gate_proj.f16, I.ws_x16, I.ws_gate, FFN, B_tot, D) ||
                !blas_gemm(lw.up_proj.f16,   I.ws_x16, I.ws_up,   FFN, B_tot, D)) {
                return true;
            }
            k_silu_mul_to_f16<<<(B_tot * FFN + 255) / 256, 256, 0, s0>>>(I.ws_gate, I.ws_up, I.ws_act16, B_tot * FFN);
            if (!blas_gemm(lw.down_proj.f16, I.ws_act16, I.ws_o, D, B_tot, FFN)) return true;
        }
        if (l + 1 < L) {
            k_dflash2_conv1_add_rms_norm<<<B_tot, 256, 0, s0>>>(I.ws_o, I.ws_dyn, lw.mlp_conv_base, I.ws_h,
                                                                I.layers[static_cast<size_t>(l + 1)].in_norm,
                                                                I.ws_x, I.ws_x16,
                                                                B_tot, D, I.cfg.conv_group, I.cfg.rms_eps, B_slot);
        } else {
            k_dflash2_conv<<<g_conv, 256, 0, s0>>>(I.ws_o, I.ws_dyn, lw.mlp_conv_base, I.ws_h, nullptr,
                                                   B_tot, D, I.cfg.conv_group, 1, true, B_slot);
        }
    }

    // 3. Final RMSNorm extracting rows [s*B_slot+1 .. s*B_slot+dd] + selector hidden_projection
    const int32_t tot = nm * dd;
    k_rms_norm_f32_slots<<<tot, 256, 0, s0>>>(I.ws_h, I.final_norm, I.d_joint_hidden, I.ws_x16,
                                              nm, dd, B_slot, D, I.cfg.rms_eps);
    if (!I.gemm_f16_f32(I.sel_hidden_w, I.ws_x16, I.d_joint_hp, R, tot, D, s0, err)) return false;
    if (!cu_ok(cudaGetLastError(), "run_block_joint_batched", err)) return false;
    used_batched = true;
    return true;
}

float * engine::joint_hidden_dev() const {
    return p_ ? p_->d_joint_hidden : nullptr;
}

float * engine::joint_hp_dev() const {
    return p_ ? p_->d_joint_hp : nullptr;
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
    const uint16_t * A = p_->pred_cb_host;
    const uint16_t * B = p_->succ_cb_host;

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
            float sc = top16_vals_host[static_cast<size_t>(i) * K + k] + dot;
            if (p_->cfg.softcap_post && p_->cfg.softcap > 0.0f) {
                sc = p_->cfg.softcap * std::tanh(sc / p_->cfg.softcap);
            }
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

    // Card 1 half + P2P copy to Card 0. Serialize Card 1 writes to the shared d_tap_h1_c1 / d_tap_h1_c0
    // staging buffers behind the previous slot's interleave read on Card 0 (fixes multi-slot async WAR race).
    const bool cross_stream = (I.dev1 != I.dev || s1 != s0);
    if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1", err)) return false;
    if (cross_stream && !cu_ok(cudaStreamWaitEvent(s1, I.ev_tap_c0, 0), "s1 wait ev_tap_c0", err)) {
        return false;
    }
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
    if (cross_stream && !cu_ok(cudaEventRecord(I.ev_tap_c0, s0), "ev_tap_c0 record", err)) {
        return false;
    }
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
                                   int32_t * prop_out, int32_t * q_ids_out, float * q_probs_out,
                                   int32_t * q_n_out, int32_t top_k) const {
    if (!ready() || d_want < 1 || anchor_tok < 0 || anchor_tok >= p_->cfg.vocab_size) {
        return false;
    }
    const impl & I = *p_;
    const int32_t R = I.cfg.selector_rank;
    const int32_t K = I.cfg.selector_top_k;
    const int32_t V = I.cfg.vocab_size;
    const uint16_t * A = I.pred_cb_host;
    const uint16_t * B = I.succ_cb_host;
    const float inv_t = 1.0f / std::max(temp, 1e-6f);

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
        if (pred < 0 || pred >= V) {
            for (int32_t j = i; j < d_want; ++j) {
                prop_out[j] = -1;
                if (q_n_out) q_n_out[j] = 0;
            }
            break;
        }
        const float * hpi = hp_host + static_cast<size_t>(i) * R;
        const uint16_t * a_row = A + static_cast<size_t>(pred) * R;
        for (int32_t r = 0; r < R; ++r) {
            cond[static_cast<size_t>(r)] = bf16_to_f32(a_row[r]) * hpi[r];
        }
        std::vector<int32_t> raw_ord;
        raw_ord.reserve(static_cast<size_t>(K));
        for (int32_t k = 0; k < K; ++k) {
            const int32_t cid = top16_ids_host[static_cast<size_t>(i) * K + k];
            float sc = -FLT_MAX;
            if (cid >= 0 && cid < V) {
                float dot = 0.0f;
                const uint16_t * b_row = B + static_cast<size_t>(cid) * R;
                for (int32_t r = 0; r < R; ++r) {
                    dot += bf16_to_f32(b_row[r]) * cond[static_cast<size_t>(r)];
                }
                sc = top16_vals_host[static_cast<size_t>(i) * K + k] + dot;
                if (I.cfg.softcap_post && I.cfg.softcap > 0.0f) {
                    sc = I.cfg.softcap * std::tanh(sc / I.cfg.softcap);
                }
                if (!std::isfinite(sc)) {
                    sc = (sc > 0.0f) ? FLT_MAX : -FLT_MAX;
                }
                raw_ord.push_back(k);
            }
            scores[static_cast<size_t>(k)] = sc;
        }
        std::stable_sort(raw_ord.begin(), raw_ord.end(), [&](int32_t a, int32_t b) {
            return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
        });
        std::vector<int32_t> ord;
        ord.reserve(raw_ord.size());
        for (int32_t k : raw_ord) {
            const int32_t tok = top16_ids_host[static_cast<size_t>(i) * K + k];
            bool seen = false;
            for (int32_t prev : ord) {
                if (top16_ids_host[static_cast<size_t>(i) * K + prev] == tok) {
                    seen = true;
                    break;
                }
            }
            if (!seen) ord.push_back(k);
        }
        if (top_k > 0 && static_cast<int32_t>(ord.size()) > top_k) {
            ord.resize(static_cast<size_t>(top_k));
        }

        const int32_t n_valid = static_cast<int32_t>(ord.size());
        std::vector<int32_t> toks(static_cast<size_t>(std::max(1, K)));
        int32_t n_keep = 0;
        if (n_valid == 0) {
            n_keep   = 1;
            toks[0]  = 0;
            probs[0] = 1.0f;
        } else {
            const double max_sc = static_cast<double>(scores[static_cast<size_t>(ord[0])]);
            const double inv_td = static_cast<double>(inv_t);
            double sum = 0.0;
            for (int32_t k = 0; k < n_valid; ++k) {
                const int32_t idx = ord[static_cast<size_t>(k)];
                const double w = std::exp((static_cast<double>(scores[static_cast<size_t>(idx)]) - max_sc) * inv_td);
                probs[static_cast<size_t>(k)] = static_cast<float>(w);
                sum += w;
            }
            if (sum > 0.0 && std::isfinite(sum)) {
                const float inv_sum0 = static_cast<float>(1.0 / sum);
                for (int32_t k = 0; k < n_valid; ++k) probs[static_cast<size_t>(k)] *= inv_sum0;
            } else {
                probs[0] = 1.0f;
                for (int32_t k = 1; k < n_valid; ++k) probs[static_cast<size_t>(k)] = 0.0f;
            }

            // Apply min_p and top_p nucleus filtering so proposal support matches target sampler
            const float p_max = probs[0];
            float cum = 0.0f;
            for (int32_t k = 0; k < n_valid; ++k) {
                if (n_keep > 0 && min_p > 0.0f && probs[static_cast<size_t>(k)] < min_p * p_max) break;
                ++n_keep;
                cum += probs[static_cast<size_t>(k)];
                if (top_p > 0.0f && top_p < 1.0f && cum >= top_p) break;
            }
            if (n_keep < 1) n_keep = 1;
            if (cum > 0.0f && std::isfinite(cum)) {
                const float renorm = 1.0f / cum;
                for (int32_t k = 0; k < n_keep; ++k) {
                    probs[static_cast<size_t>(k)] *= renorm;
                    toks[static_cast<size_t>(k)] = top16_ids_host[static_cast<size_t>(i) * K + ord[static_cast<size_t>(k)]];
                }
            } else {
                n_keep   = 1;
                probs[0] = 1.0f;
                toks[0]  = top16_ids_host[static_cast<size_t>(i) * K + ord[0]];
            }
        }
        double s_f32 = 0.0;
        for (int32_t k = 0; k < n_keep; ++k) {
            s_f32 += static_cast<double>(probs[static_cast<size_t>(k)]);
            if (q_ids_out)   q_ids_out[static_cast<size_t>(i) * K + k]   = toks[static_cast<size_t>(k)];
            if (q_probs_out) q_probs_out[static_cast<size_t>(i) * K + k] = probs[static_cast<size_t>(k)];
        }
        if (q_n_out) q_n_out[i] = n_keep;
        double u = next_u01() * s_f32;
        int32_t pick_ord = n_keep - 1;
        for (int32_t k = 0; k < n_keep; ++k) {
            u -= static_cast<double>(probs[static_cast<size_t>(k)]);
            if (u < 0.0) {
                pick_ord = k;
                break;
            }
        }
        pred = toks[static_cast<size_t>(pick_ord)];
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
        if (s.pv || s.pi) {
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            if (s.pv) { (void) cudaFree(s.pv); s.pv = nullptr; }
            if (s.pi) { (void) cudaFree(s.pi); s.pi = nullptr; }
            s.cap = 0;
        }
        const int32_t cap = std::max(rows, 8);
        if (!cu_ok(cudaMalloc(&s.pv, static_cast<size_t>(cap) * kTop16Parts * 16 * sizeof(float)), "top16 pv", err)) {
            s.pv = nullptr;
            return false;
        }
        if (!cu_ok(cudaMalloc(&s.pi, static_cast<size_t>(cap) * kTop16Parts * 16 * sizeof(int32_t)), "top16 pi", err)) {
            (void) cudaFree(s.pv);
            s.pv = nullptr;
            s.pi = nullptr;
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
        if (chunk <= 8 * kTop16Threads) {
            k_top16_stage1_fast8<<<dim3(kTop16Parts, rows), kTop16Threads, 0, cs>>>(logits, rows, n_cols, id_offset,
                                                                                    s.pv, s.pi);
        } else if (chunk <= kTop16Cache * kTop16Threads) {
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

bool engine::init_draft_lm_head_q4(int32_t n_vocab_card, int32_t k, lm_head_src_fmt fmt,
                                   const uint8_t * w_dev0, const uint8_t * w_dev1,
                                   void * stream0, void * stream1, std::string & err) {
    if (!ready()) return fail(err, "dflash2: init_draft_lm_head_q4 not initialized");
    impl & I = *p_;
    I.free_q4_lm_head();

    if (!env_flag_default_off("CHINOOK_DFLASH2_Q4_HEAD")) {
        return true;
    }
    if (w_dev0 == nullptr || n_vocab_card < 1 || k < kQ4Block || (k % kQ4Block) != 0) {
        return true;
    }
    const bool is_dp2 = (fmt == lm_head_src_fmt::dp2_q8_0 || fmt == lm_head_src_fmt::dp2_q6_k ||
                         fmt == lm_head_src_fmt::dp2_q5_k);
    if (is_dp2 && (n_vocab_card % 8) != 0) {
        return true;
    }
    const bool need_k256 = (fmt == lm_head_src_fmt::dp2_q6_k || fmt == lm_head_src_fmt::dp2_q5_k ||
                            fmt == lm_head_src_fmt::raw_q6_k || fmt == lm_head_src_fmt::raw_q5_k);
    if (need_k256 && (k % 256) != 0) {
        return true;
    }
    if (fmt == lm_head_src_fmt::dp2_q8_0 && (k % 64) != 0) {
        return true;
    }

    const size_t nb         = static_cast<size_t>(k / kQ4Block);
    const size_t qs_bytes   = static_cast<size_t>(n_vocab_card) * static_cast<size_t>(k / 2);
    const size_t d_bytes    = static_cast<size_t>(n_vocab_card) * nb * sizeof(__half);
    const size_t part_el    = static_cast<size_t>(max_draft_out) * kQ4Top16Parts * selector_k;
    const size_t per_card_b = qs_bytes + d_bytes + part_el * (sizeof(float) + sizeof(int32_t));
    constexpr size_t kHeadroomBytes = size_t(256) << 20; // leave at least 256 MiB free per card

    const int32_t n_cards = (w_dev1 != nullptr) ? 2 : 1;
    const bool    same_dev = (n_cards == 2 && I.dev1 == I.dev);
    for (int32_t c = 0; c < n_cards; ++c) {
        if (c == 1 && same_dev) continue;
        const int32_t dev_id = (c == 0) ? I.dev : I.dev1;
        size_t free_b = 0, total_b = 0;
        if (cudaSetDevice(dev_id) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return true;
        }
        const size_t need_b = (c == 0 && same_dev) ? (2 * per_card_b) : per_card_b;
        if (free_b < need_b + kHeadroomBytes) {
            std::fprintf(stderr, "FNFL dflash2: skipping Q4_0 draft lm_head on dev %d (need %.1f MiB + 256 MiB headroom, free %.1f MiB)\n",
                         dev_id, static_cast<double>(need_b) / (1024.0 * 1024.0),
                         static_cast<double>(free_b) / (1024.0 * 1024.0));
            return true;
        }
    }

    const uint8_t * src_w[2] = {w_dev0, w_dev1};
    cudaStream_t    st[2]    = {static_cast<cudaStream_t>(stream0), static_cast<cudaStream_t>(stream1)};
    const size_t    tot_blk  = static_cast<size_t>(n_vocab_card) * nb;
    const unsigned  grid_q   = static_cast<unsigned>((tot_blk + 255) / 256);

    for (int32_t c = 0; c < n_cards; ++c) {
        const int32_t dev_id = (c == 0) ? I.dev : I.dev1;
        if (cudaSetDevice(dev_id) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&I.q4_lm_qs[c]), qs_bytes) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&I.q4_lm_d[c]), d_bytes) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&I.q4_part_v[c]), part_el * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&I.q4_part_i[c]), part_el * sizeof(int32_t)) != cudaSuccess) {
            const cudaError_t ce = cudaGetLastError();
            I.free_q4_lm_head();
            std::fprintf(stderr, "FNFL dflash2: Q4_0 draft lm_head alloc failed on dev %d (%s), falling back to target lm_head\n",
                         dev_id, cudaGetErrorString(ce));
            (void) cudaSetDevice(I.dev);
            return true;
        }
        switch (fmt) {
            case lm_head_src_fmt::dp2_q8_0:
                k_quant_lm_head_q4_0<static_cast<int32_t>(lm_head_src_fmt::dp2_q8_0)><<<grid_q, 256, 0, st[c]>>>(
                    src_w[c], I.q4_lm_qs[c], I.q4_lm_d[c], n_vocab_card, k);
                break;
            case lm_head_src_fmt::dp2_q6_k:
                k_quant_lm_head_q4_0<static_cast<int32_t>(lm_head_src_fmt::dp2_q6_k)><<<grid_q, 256, 0, st[c]>>>(
                    src_w[c], I.q4_lm_qs[c], I.q4_lm_d[c], n_vocab_card, k);
                break;
            case lm_head_src_fmt::dp2_q5_k:
                k_quant_lm_head_q4_0<static_cast<int32_t>(lm_head_src_fmt::dp2_q5_k)><<<grid_q, 256, 0, st[c]>>>(
                    src_w[c], I.q4_lm_qs[c], I.q4_lm_d[c], n_vocab_card, k);
                break;
            case lm_head_src_fmt::raw_q8_0:
                k_quant_lm_head_q4_0<static_cast<int32_t>(lm_head_src_fmt::raw_q8_0)><<<grid_q, 256, 0, st[c]>>>(
                    src_w[c], I.q4_lm_qs[c], I.q4_lm_d[c], n_vocab_card, k);
                break;
            case lm_head_src_fmt::raw_q6_k:
                k_quant_lm_head_q4_0<static_cast<int32_t>(lm_head_src_fmt::raw_q6_k)><<<grid_q, 256, 0, st[c]>>>(
                    src_w[c], I.q4_lm_qs[c], I.q4_lm_d[c], n_vocab_card, k);
                break;
            case lm_head_src_fmt::raw_q5_k:
                k_quant_lm_head_q4_0<static_cast<int32_t>(lm_head_src_fmt::raw_q5_k)><<<grid_q, 256, 0, st[c]>>>(
                    src_w[c], I.q4_lm_qs[c], I.q4_lm_d[c], n_vocab_card, k);
                break;
            case lm_head_src_fmt::f32:
                k_quant_lm_head_q4_0<static_cast<int32_t>(lm_head_src_fmt::f32)><<<grid_q, 256, 0, st[c]>>>(
                    src_w[c], I.q4_lm_qs[c], I.q4_lm_d[c], n_vocab_card, k);
                break;
        }
        if (!cu_ok(cudaGetLastError(), "k_quant_lm_head_q4_0", err)) {
            I.free_q4_lm_head();
            (void) cudaSetDevice(I.dev);
            return false;
        }
    }
    for (int32_t c = 0; c < n_cards; ++c) {
        const int32_t dev_id = (c == 0) ? I.dev : I.dev1;
        if (!cu_ok(cudaSetDevice(dev_id), "setDevice q4 sync", err) ||
            !cu_ok(cudaStreamSynchronize(st[c]), "q4 lm_head quant sync", err)) {
            I.free_q4_lm_head();
            (void) cudaSetDevice(I.dev);
            return false;
        }
    }
    (void) cudaSetDevice(I.dev);
    I.q4_lm_vocab  = n_vocab_card;
    I.q4_lm_k      = k;
    I.q4_lm_has_c1 = (n_cards == 2);
    I.q4_lm_ready  = true;
    return true;
}

bool engine::draft_lm_head_ready() const {
    return ready() && p_->q4_lm_ready;
}

bool engine::draft_lm_head_top16(int32_t card, int32_t rows, const int8_t * x_codes, const float * x_scales,
                                 int32_t id_offset, float * out_vals_dev, int32_t * out_ids_dev,
                                 void * stream, std::string & err) const {
    if (!draft_lm_head_ready()) {
        return fail(err, "dflash2: draft_lm_head_top16 not ready");
    }
    const impl & I = *p_;
    if (card < 0 || card > 1 || (card == 1 && !I.q4_lm_has_c1)) {
        return fail(err, "dflash2: draft_lm_head_top16 invalid card");
    }
    return launch_q4_lm_head_top16(I.q4_lm_qs[card], I.q4_lm_d[card], I.q4_lm_vocab, I.q4_lm_k,
                                   rows, x_codes, x_scales, id_offset,
                                   I.q4_part_v[card], I.q4_part_i[card],
                                   out_vals_dev, out_ids_dev, static_cast<cudaStream_t>(stream), err);
}

bool engine::q4_lm_head_top16(const uint8_t * q4_qs, const uint16_t * q4_d, int32_t n_vocab, int32_t k,
                              int32_t rows, const int8_t * x_codes, const float * x_scales,
                              int32_t id_offset, float * out_vals_dev, int32_t * out_ids_dev,
                              void * stream, std::string & err) {
    struct q4_scratch_t { float * pv = nullptr; int32_t * pi = nullptr; int32_t cap = 0; };
    static q4_scratch_t sc[8];
    int dev = 0;
    if (!cu_ok(cudaGetDevice(&dev), "getDevice", err)) return false;
    q4_scratch_t & s = sc[dev & 7];
    if (s.cap < rows) {
        if (s.pv || s.pi) {
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
            if (s.pv) { (void) cudaFree(s.pv); s.pv = nullptr; }
            if (s.pi) { (void) cudaFree(s.pi); s.pi = nullptr; }
            s.cap = 0;
        }
        const int32_t cap = std::max(rows, max_draft_out);
        const size_t  el  = static_cast<size_t>(cap) * kQ4Top16Parts * selector_k;
        if (!cu_ok(cudaMalloc(&s.pv, el * sizeof(float)), "q4 top16 pv", err)) {
            s.pv = nullptr;
            return false;
        }
        if (!cu_ok(cudaMalloc(&s.pi, el * sizeof(int32_t)), "q4 top16 pi", err)) {
            (void) cudaFree(s.pv);
            s.pv = nullptr;
            s.pi = nullptr;
            return false;
        }
        s.cap = cap;
    }
    return launch_q4_lm_head_top16(q4_qs, reinterpret_cast<const __half *>(q4_d), n_vocab, k,
                                   rows, x_codes, x_scales, id_offset, s.pv, s.pi,
                                   out_vals_dev, out_ids_dev, static_cast<cudaStream_t>(stream), err);
}

bool engine::gpu_selector_ready() const {
    return ready() && p_->gpu_sel_ready && p_->pred_cb_dev != nullptr && p_->succ_cb_dev != nullptr;
}

bool engine::select_tokens_greedy_gpu(int32_t anchor_tok, int32_t d_want,
                                      const float * top16_vals_dev, const int32_t * top16_ids_dev,
                                      void * stream0, int32_t * prop_out, float * probs_out,
                                      std::string & err) const {
    if (!gpu_selector_ready()) {
        return fail(err, "dflash2: GPU selector not ready");
    }
    if (d_want < 1 || d_want > max_draft_out || d_want >= p_->cfg.block_size ||
        anchor_tok < 0 || anchor_tok >= p_->cfg.vocab_size) {
        return fail(err, "dflash2: select_tokens_greedy_gpu invalid arguments");
    }
    const impl & I = *p_;
    cudaStream_t s0 = static_cast<cudaStream_t>(stream0);
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;

    const float softcap_post = I.cfg.softcap_post ? I.cfg.softcap : 0.0f;
    k_dflash_selector_walk_greedy<<<1, 256, 0, s0>>>(
        I.pred_cb_dev, I.succ_cb_dev, I.ws_hp, top16_vals_dev, top16_ids_dev,
        anchor_tok, d_want, I.cfg.selector_rank, I.cfg.vocab_size, softcap_post,
        I.d_sel_prop, probs_out != nullptr ? I.d_sel_probs : nullptr);
    if (!cu_ok(cudaGetLastError(), "k_dflash_selector_walk_greedy", err)) {
        return false;
    }
    if (!cu_ok(cudaMemcpyAsync(I.h_sel_prop_pinned, I.d_sel_prop, static_cast<size_t>(d_want) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s0), "sel prop D2H", err)) {
        return false;
    }
    if (probs_out != nullptr) {
        if (!cu_ok(cudaMemcpyAsync(I.h_sel_probs_pinned, I.d_sel_probs, static_cast<size_t>(d_want) * sizeof(float),
                                   cudaMemcpyDeviceToHost, s0), "sel probs D2H", err)) {
            return false;
        }
    }
    if (!cu_ok(cudaStreamSynchronize(s0), "sel greedy sync", err)) {
        return false;
    }
    std::memcpy(prop_out, I.h_sel_prop_pinned, static_cast<size_t>(d_want) * sizeof(int32_t));
    if (probs_out != nullptr) {
        std::memcpy(probs_out, I.h_sel_probs_pinned, static_cast<size_t>(d_want) * sizeof(float));
    }
    return true;
}

bool engine::merge_and_select_greedy_gpu_dev(int32_t anchor_tok, int32_t d_want, bool two_cards,
                                             const float * top16_v0_dev, const int32_t * top16_i0_dev,
                                             const float * top16_v1_dev, const int32_t * top16_i1_dev,
                                             void * stream0, void * stream1,
                                             int32_t * d_prop_out, float * d_probs_out, std::string & err) const {
    if (!gpu_selector_ready()) {
        return fail(err, "dflash2: GPU selector not ready");
    }
    if (d_want < 1 || d_want > max_draft_out || d_want >= p_->cfg.block_size ||
        anchor_tok < 0 || anchor_tok >= p_->cfg.vocab_size) {
        return fail(err, "dflash2: merge_and_select_greedy_gpu_dev invalid arguments");
    }
    const impl & I = *p_;
    cudaStream_t s0 = static_cast<cudaStream_t>(stream0);
    cudaStream_t s1 = static_cast<cudaStream_t>(stream1);
    const float * tv = top16_v0_dev;
    const int32_t * ti = top16_i0_dev;
    if (two_cards && top16_v1_dev != nullptr && top16_i1_dev != nullptr) {
        const size_t n_bytes = static_cast<size_t>(d_want) * selector_k * sizeof(float);
        if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1", err)) return false;
        if (I.dev1 == I.dev) {
            if (!cu_ok(cudaMemcpyAsync(I.d_lm_t16_v1_c0, top16_v1_dev, n_bytes, cudaMemcpyDeviceToDevice, s1), "t16 v1 D2D", err) ||
                !cu_ok(cudaMemcpyAsync(I.d_lm_t16_i1_c0, top16_i1_dev, n_bytes, cudaMemcpyDeviceToDevice, s1), "t16 i1 D2D", err)) {
                return false;
            }
        } else {
            if (!cu_ok(cudaMemcpyPeerAsync(I.d_lm_t16_v1_c0, I.dev, top16_v1_dev, I.dev1, n_bytes, s1), "t16 v1 P2P", err) ||
                !cu_ok(cudaMemcpyPeerAsync(I.d_lm_t16_i1_c0, I.dev, top16_i1_dev, I.dev1, n_bytes, s1), "t16 i1 P2P", err)) {
                return false;
            }
        }
        const bool need_ev = (I.dev1 != I.dev || s1 != s0);
        if (need_ev && !cu_ok(cudaEventRecord(I.ev_c1, s1), "t16 ev_c1 record", err)) return false;
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;
        if (need_ev && !cu_ok(cudaStreamWaitEvent(s0, I.ev_c1, 0), "t16 s0 wait ev_c1", err)) return false;
        k_merge_top16<<<d_want, 32, 0, s0>>>(top16_v0_dev, top16_i0_dev, I.d_lm_t16_v1_c0, I.d_lm_t16_i1_c0,
                                             I.d_lm_t16_mv, I.d_lm_t16_mi, d_want);
        if (!cu_ok(cudaGetLastError(), "k_merge_top16", err)) return false;
        tv = I.d_lm_t16_mv;
        ti = I.d_lm_t16_mi;
    } else {
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;
    }
    const float softcap_post = I.cfg.softcap_post ? I.cfg.softcap : 0.0f;
    k_dflash_selector_walk_greedy<<<1, 256, 0, s0>>>(
        I.pred_cb_dev, I.succ_cb_dev, I.ws_hp, tv, ti,
        anchor_tok, d_want, I.cfg.selector_rank, I.cfg.vocab_size, softcap_post,
        d_prop_out, d_probs_out);
    return cu_ok(cudaGetLastError(), "k_dflash_selector_walk_greedy_dev", err);
}

bool engine::merge_and_select_greedy_gpu_joint(int32_t nm, const int32_t * anchor_toks, int32_t dd, bool two_cards,
                                               const float * top16_v0_dev, const int32_t * top16_i0_dev,
                                               const float * top16_v1_dev, const int32_t * top16_i1_dev,
                                               void * stream0, void * stream1,
                                               int32_t * prop_out, float * probs_out, std::string & err) const {
    if (!gpu_selector_ready()) {
        return fail(err, "dflash2: GPU selector not ready");
    }
    if (nm < 1 || dd < 1 || nm > max_draft_out / dd || anchor_toks == nullptr || prop_out == nullptr ||
        top16_v0_dev == nullptr || top16_i0_dev == nullptr ||
        (two_cards && (top16_v1_dev == nullptr || top16_i1_dev == nullptr))) {
        return fail(err, "dflash2: merge_and_select_greedy_gpu_joint invalid arguments");
    }
    const int32_t tot = nm * dd;
    for (int32_t i = 0; i < nm; ++i) {
        if (anchor_toks[i] < 0 || anchor_toks[i] >= p_->cfg.vocab_size) {
            return fail(err, "dflash2: merge_and_select_greedy_gpu_joint invalid anchor token");
        }
    }
    const impl & I = *p_;
    cudaStream_t s0 = static_cast<cudaStream_t>(stream0);
    cudaStream_t s1 = static_cast<cudaStream_t>(stream1);
    const float   * tv = top16_v0_dev;
    const int32_t * ti = top16_i0_dev;
    if (two_cards && top16_v1_dev != nullptr && top16_i1_dev != nullptr) {
        const size_t n_bytes = static_cast<size_t>(tot) * selector_k * sizeof(float);
        if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1", err)) return false;
        if (I.dev1 == I.dev) {
            if (!cu_ok(cudaMemcpyAsync(I.d_lm_t16_v1_c0, top16_v1_dev, n_bytes, cudaMemcpyDeviceToDevice, s1), "t16 v1 D2D", err) ||
                !cu_ok(cudaMemcpyAsync(I.d_lm_t16_i1_c0, top16_i1_dev, n_bytes, cudaMemcpyDeviceToDevice, s1), "t16 i1 D2D", err)) {
                return false;
            }
        } else {
            if (!cu_ok(cudaMemcpyPeerAsync(I.d_lm_t16_v1_c0, I.dev, top16_v1_dev, I.dev1, n_bytes, s1), "t16 v1 P2P", err) ||
                !cu_ok(cudaMemcpyPeerAsync(I.d_lm_t16_i1_c0, I.dev, top16_i1_dev, I.dev1, n_bytes, s1), "t16 i1 P2P", err)) {
                return false;
            }
        }
        const bool need_ev = (I.dev1 != I.dev || s1 != s0);
        if (need_ev && !cu_ok(cudaEventRecord(I.ev_c1, s1), "t16 ev_c1 record", err)) return false;
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;
        if (need_ev && !cu_ok(cudaStreamWaitEvent(s0, I.ev_c1, 0), "t16 s0 wait ev_c1", err)) return false;
        k_merge_top16<<<tot, 32, 0, s0>>>(top16_v0_dev, top16_i0_dev, I.d_lm_t16_v1_c0, I.d_lm_t16_i1_c0,
                                          I.d_lm_t16_mv, I.d_lm_t16_mi, tot);
        if (!cu_ok(cudaGetLastError(), "k_merge_top16 joint", err)) return false;
        tv = I.d_lm_t16_mv;
        ti = I.d_lm_t16_mi;
    } else {
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;
    }
    const float softcap_post = I.cfg.softcap_post ? I.cfg.softcap : 0.0f;
    if (nm <= kMaxJointSlots) {
        joint_sel_greedy_args ja = {};
        for (int32_t i = 0; i < nm; ++i) ja.anchor[i] = anchor_toks[i];
        k_dflash_selector_walk_greedy_joint<<<nm, 256, 0, s0>>>(
            I.pred_cb_dev, I.succ_cb_dev, I.d_joint_hp, tv, ti,
            ja, nm, dd, I.cfg.selector_rank, I.cfg.vocab_size, softcap_post,
            I.d_sel_prop, probs_out != nullptr ? I.d_sel_probs : nullptr);
    } else {
        for (int32_t i = 0; i < nm; ++i) {
            const size_t row_off = static_cast<size_t>(i) * dd;
            k_dflash_selector_walk_greedy<<<1, 256, 0, s0>>>(
                I.pred_cb_dev, I.succ_cb_dev,
                I.d_joint_hp + row_off * I.cfg.selector_rank,
                tv + row_off * selector_k,
                ti + row_off * selector_k,
                anchor_toks[i], dd, I.cfg.selector_rank, I.cfg.vocab_size, softcap_post,
                I.d_sel_prop + row_off, probs_out != nullptr ? (I.d_sel_probs + row_off) : nullptr);
        }
    }
    if (!cu_ok(cudaGetLastError(), "k_dflash_selector_walk_greedy joint", err)) {
        return false;
    }
    if (!cu_ok(cudaMemcpyAsync(I.h_sel_prop_pinned, I.d_sel_prop, static_cast<size_t>(tot) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s0), "sel joint prop D2H", err)) {
        return false;
    }
    if (probs_out != nullptr) {
        if (!cu_ok(cudaMemcpyAsync(I.h_sel_probs_pinned, I.d_sel_probs, static_cast<size_t>(tot) * sizeof(float),
                                   cudaMemcpyDeviceToHost, s0), "sel joint probs D2H", err)) {
            return false;
        }
    }
    if (!cu_ok(cudaStreamSynchronize(s0), "sel joint greedy sync", err)) {
        return false;
    }
    std::memcpy(prop_out, I.h_sel_prop_pinned, static_cast<size_t>(tot) * sizeof(int32_t));
    if (probs_out != nullptr) {
        std::memcpy(probs_out, I.h_sel_probs_pinned, static_cast<size_t>(tot) * sizeof(float));
    }
    return true;
}

bool engine::merge_and_select_greedy_gpu(int32_t anchor_tok, int32_t d_want, bool two_cards,
                                         const float * top16_v0_dev, const int32_t * top16_i0_dev,
                                         const float * top16_v1_dev, const int32_t * top16_i1_dev,
                                         void * stream0, void * stream1,
                                         int32_t * prop_out, float * probs_out, std::string & err) const {
    if (!gpu_selector_ready()) {
        return fail(err, "dflash2: GPU selector not ready");
    }
    if (!two_cards || top16_v1_dev == nullptr || top16_i1_dev == nullptr) {
        return select_tokens_greedy_gpu(anchor_tok, d_want, top16_v0_dev, top16_i0_dev, stream0, prop_out, probs_out, err);
    }
    if (d_want < 1 || d_want > max_draft_out || d_want >= p_->cfg.block_size ||
        anchor_tok < 0 || anchor_tok >= p_->cfg.vocab_size) {
        return fail(err, "dflash2: merge_and_select_greedy_gpu invalid arguments");
    }
    const impl & I = *p_;
    cudaStream_t s0 = static_cast<cudaStream_t>(stream0);
    cudaStream_t s1 = static_cast<cudaStream_t>(stream1);
    const size_t n_bytes = static_cast<size_t>(d_want) * selector_k * sizeof(float);

    if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1", err)) return false;
    if (I.dev1 == I.dev) {
        if (!cu_ok(cudaMemcpyAsync(I.d_lm_t16_v1_c0, top16_v1_dev, n_bytes, cudaMemcpyDeviceToDevice, s1), "t16 v1 D2D", err) ||
            !cu_ok(cudaMemcpyAsync(I.d_lm_t16_i1_c0, top16_i1_dev, n_bytes, cudaMemcpyDeviceToDevice, s1), "t16 i1 D2D", err)) {
            return false;
        }
    } else {
        if (!cu_ok(cudaMemcpyPeerAsync(I.d_lm_t16_v1_c0, I.dev, top16_v1_dev, I.dev1, n_bytes, s1), "t16 v1 P2P", err) ||
            !cu_ok(cudaMemcpyPeerAsync(I.d_lm_t16_i1_c0, I.dev, top16_i1_dev, I.dev1, n_bytes, s1), "t16 i1 P2P", err)) {
            return false;
        }
    }
    const bool need_ev = (I.dev1 != I.dev || s1 != s0);
    if (need_ev) {
        if (!cu_ok(cudaEventRecord(I.ev_c1, s1), "t16 ev_c1 record", err)) return false;
    }
    if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;
    if (need_ev) {
        if (!cu_ok(cudaStreamWaitEvent(s0, I.ev_c1, 0), "t16 s0 wait ev_c1", err)) return false;
    }
    k_merge_top16<<<d_want, 32, 0, s0>>>(top16_v0_dev, top16_i0_dev, I.d_lm_t16_v1_c0, I.d_lm_t16_i1_c0,
                                         I.d_lm_t16_mv, I.d_lm_t16_mi, d_want);
    if (!cu_ok(cudaGetLastError(), "k_merge_top16", err)) {
        return false;
    }
    return select_tokens_greedy_gpu(anchor_tok, d_want, I.d_lm_t16_mv, I.d_lm_t16_mi, stream0, prop_out, probs_out, err);
}

bool engine::merge_and_select_sampled_gpu(int32_t anchor_tok, int32_t d_want, bool two_cards,
                                          const float * top16_v0_dev, const int32_t * top16_i0_dev,
                                          const float * top16_v1_dev, const int32_t * top16_i1_dev,
                                          float temp, float top_p, float min_p, uint64_t & rng_state,
                                          fn::samp::qlist * q_list_c0, fn::samp::qlist * q_list_c1,
                                          void * stream0, void * stream1,
                                          int32_t * prop_out, float * probs_out, std::string & err,
                                          int32_t top_k) const {
    if (!gpu_selector_ready()) {
        return fail(err, "dflash2: GPU selector not ready");
    }
    const bool has_qlist = (q_list_c0 != nullptr || q_list_c1 != nullptr);
    if (d_want < 1 || d_want > max_draft_out || d_want >= p_->cfg.block_size ||
        (has_qlist && d_want > fn::samp::max_drafts) ||
        anchor_tok < 0 || anchor_tok >= p_->cfg.vocab_size ||
        prop_out == nullptr || top16_v0_dev == nullptr || top16_i0_dev == nullptr ||
        (two_cards && (top16_v1_dev == nullptr || top16_i1_dev == nullptr))) {
        return fail(err, "dflash2: merge_and_select_sampled_gpu invalid arguments");
    }
    const impl & I = *p_;
    cudaStream_t s0 = static_cast<cudaStream_t>(stream0);
    cudaStream_t s1 = static_cast<cudaStream_t>(stream1);
    const bool need_ev = (I.dev1 != I.dev || s1 != s0);
    const bool send_c1 = (q_list_c1 != nullptr && q_list_c1 != q_list_c0);
    const float   * tv = top16_v0_dev;
    const int32_t * ti = top16_i0_dev;
    if (two_cards) {
        const size_t n_bytes = static_cast<size_t>(d_want) * selector_k * sizeof(float);
        if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1", err)) return false;
        if (I.dev1 == I.dev) {
            if (!cu_ok(cudaMemcpyAsync(I.d_lm_t16_v1_c0, top16_v1_dev, n_bytes, cudaMemcpyDeviceToDevice, s1), "t16 v1 D2D", err) ||
                !cu_ok(cudaMemcpyAsync(I.d_lm_t16_i1_c0, top16_i1_dev, n_bytes, cudaMemcpyDeviceToDevice, s1), "t16 i1 D2D", err)) {
                return false;
            }
        } else {
            if (!cu_ok(cudaMemcpyPeerAsync(I.d_lm_t16_v1_c0, I.dev, top16_v1_dev, I.dev1, n_bytes, s1), "t16 v1 P2P", err) ||
                !cu_ok(cudaMemcpyPeerAsync(I.d_lm_t16_i1_c0, I.dev, top16_i1_dev, I.dev1, n_bytes, s1), "t16 i1 P2P", err)) {
                return false;
            }
        }
        if (need_ev && !cu_ok(cudaEventRecord(I.ev_c1, s1), "t16 ev_c1 record", err)) return false;
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;
        if (need_ev && !cu_ok(cudaStreamWaitEvent(s0, I.ev_c1, 0), "t16 s0 wait ev_c1", err)) return false;
        k_merge_top16<<<d_want, 32, 0, s0>>>(top16_v0_dev, top16_i0_dev, I.d_lm_t16_v1_c0, I.d_lm_t16_i1_c0,
                                             I.d_lm_t16_mv, I.d_lm_t16_mi, d_want);
        if (!cu_ok(cudaGetLastError(), "k_merge_top16 sampled", err)) return false;
        tv = I.d_lm_t16_mv;
        ti = I.d_lm_t16_mi;
    } else {
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;
        if (send_c1 && need_ev && !cu_ok(cudaStreamWaitEvent(s0, I.ev_c1, 0), "q_pkt s0 wait ev_c1", err)) {
            return false;
        }
    }

    uint64_t rng_next = rng_state;
    const uint64_t rng0 = rng_next;
    for (int32_t j = 0; j < d_want; ++j) {
        (void) df2_next_u01(rng_next);
    }
    const float softcap_post = I.cfg.softcap_post ? I.cfg.softcap : 0.0f;
    k_dflash_selector_walk_sampled<<<1, 256, 0, s0>>>(
        I.pred_cb_dev, I.succ_cb_dev, I.ws_hp, tv, ti,
        anchor_tok, d_want, I.cfg.selector_rank, I.cfg.vocab_size, softcap_post,
        temp, top_p, min_p, top_k, rng0,
        I.d_sel_prop, probs_out != nullptr ? I.d_sel_probs : nullptr,
        q_list_c0, send_c1 ? I.d_q_pkt[0] : nullptr);
    if (!cu_ok(cudaGetLastError(), "k_dflash_selector_walk_sampled", err)) return false;

    if (send_c1) {
        const size_t p_bytes = static_cast<size_t>(d_want) * sizeof(df2_q_pkt);
        if (need_ev && !cu_ok(cudaEventRecord(I.ev_c0, s0), "q_pkt ev_c0 record", err)) return false;
        if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1 unpack", err)) return false;
        if (need_ev && !cu_ok(cudaStreamWaitEvent(s1, I.ev_c0, 0), "q_pkt s1 wait ev_c0", err)) return false;
        if (I.dev1 == I.dev) {
            if (!cu_ok(cudaMemcpyAsync(I.d_q_pkt[1], I.d_q_pkt[0], p_bytes, cudaMemcpyDeviceToDevice, s1), "q_pkt D2D", err)) {
                return false;
            }
        } else {
            if (!cu_ok(cudaMemcpyPeerAsync(I.d_q_pkt[1], I.dev1, I.d_q_pkt[0], I.dev, p_bytes, s1), "q_pkt P2P", err)) {
                return false;
            }
        }
        if (need_ev && !cu_ok(cudaEventRecord(I.ev_c1, s1), "q_pkt ev_c1 record", err)) return false;
        k_unpack_q_list<<<d_want, 32, 0, s1>>>(I.d_q_pkt[1], q_list_c1, d_want);
        if (!cu_ok(cudaGetLastError(), "k_unpack_q_list", err)) return false;
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0 sync", err)) return false;
    }

    if (!cu_ok(cudaMemcpyAsync(I.h_sel_prop_pinned, I.d_sel_prop, static_cast<size_t>(d_want) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s0), "sel sampled prop D2H", err)) {
        return false;
    }
    if (probs_out != nullptr) {
        if (!cu_ok(cudaMemcpyAsync(I.h_sel_probs_pinned, I.d_sel_probs, static_cast<size_t>(d_want) * sizeof(float),
                                   cudaMemcpyDeviceToHost, s0), "sel sampled probs D2H", err)) {
            return false;
        }
    }
    if (!cu_ok(cudaStreamSynchronize(s0), "sel sampled sync", err)) return false;
    rng_state = rng_next;
    std::memcpy(prop_out, I.h_sel_prop_pinned, static_cast<size_t>(d_want) * sizeof(int32_t));
    if (probs_out != nullptr) {
        std::memcpy(probs_out, I.h_sel_probs_pinned, static_cast<size_t>(d_want) * sizeof(float));
    }
    return true;
}

bool engine::merge_and_select_sampled_gpu_joint(int32_t nm, const int32_t * anchor_toks, int32_t dd, bool two_cards,
                                                const bool * slot_sampled,
                                                const float * temp, const float * top_p, const float * min_p,
                                                uint64_t * const * rng_states,
                                                fn::samp::qlist * const * q_list_c0, fn::samp::qlist * const * q_list_c1,
                                                const float * top16_v0_dev, const int32_t * top16_i0_dev,
                                                const float * top16_v1_dev, const int32_t * top16_i1_dev,
                                                void * stream0, void * stream1,
                                                int32_t * prop_out, float * probs_out, std::string & err,
                                                const int32_t * top_k) const {
    if (!gpu_selector_ready()) {
        return fail(err, "dflash2: GPU selector not ready");
    }
    if (nm < 1 || dd < 1 || nm > max_draft_out / dd || anchor_toks == nullptr || slot_sampled == nullptr ||
        temp == nullptr || top_p == nullptr || min_p == nullptr || rng_states == nullptr ||
        q_list_c0 == nullptr || q_list_c1 == nullptr || prop_out == nullptr ||
        top16_v0_dev == nullptr || top16_i0_dev == nullptr ||
        (two_cards && (top16_v1_dev == nullptr || top16_i1_dev == nullptr))) {
        return fail(err, "dflash2: merge_and_select_sampled_gpu_joint invalid arguments");
    }
    const int32_t tot = nm * dd;
    bool any_send_c1 = false;
    for (int32_t i = 0; i < nm; ++i) {
        if (anchor_toks[i] < 0 || anchor_toks[i] >= p_->cfg.vocab_size) {
            return fail(err, "dflash2: merge_and_select_sampled_gpu_joint invalid anchor token");
        }
        if (slot_sampled[i]) {
            if (rng_states[i] == nullptr) {
                return fail(err, "dflash2: merge_and_select_sampled_gpu_joint null rng_state");
            }
            if ((q_list_c0[i] != nullptr || q_list_c1[i] != nullptr) && dd > fn::samp::max_drafts) {
                return fail(err, "dflash2: merge_and_select_sampled_gpu_joint dd exceeds q_list capacity");
            }
            if (q_list_c1[i] != nullptr && q_list_c1[i] != q_list_c0[i]) {
                any_send_c1 = true;
            }
        }
    }
    const impl & I = *p_;
    cudaStream_t s0 = static_cast<cudaStream_t>(stream0);
    cudaStream_t s1 = static_cast<cudaStream_t>(stream1);
    const bool need_ev = (I.dev1 != I.dev || s1 != s0);
    const float   * tv = top16_v0_dev;
    const int32_t * ti = top16_i0_dev;
    if (two_cards) {
        const size_t n_bytes = static_cast<size_t>(tot) * selector_k * sizeof(float);
        if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1", err)) return false;
        if (I.dev1 == I.dev) {
            if (!cu_ok(cudaMemcpyAsync(I.d_lm_t16_v1_c0, top16_v1_dev, n_bytes, cudaMemcpyDeviceToDevice, s1), "t16 v1 D2D", err) ||
                !cu_ok(cudaMemcpyAsync(I.d_lm_t16_i1_c0, top16_i1_dev, n_bytes, cudaMemcpyDeviceToDevice, s1), "t16 i1 D2D", err)) {
                return false;
            }
        } else {
            if (!cu_ok(cudaMemcpyPeerAsync(I.d_lm_t16_v1_c0, I.dev, top16_v1_dev, I.dev1, n_bytes, s1), "t16 v1 P2P", err) ||
                !cu_ok(cudaMemcpyPeerAsync(I.d_lm_t16_i1_c0, I.dev, top16_i1_dev, I.dev1, n_bytes, s1), "t16 i1 P2P", err)) {
                return false;
            }
        }
        if (need_ev && !cu_ok(cudaEventRecord(I.ev_c1, s1), "t16 ev_c1 record", err)) return false;
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;
        if (need_ev && !cu_ok(cudaStreamWaitEvent(s0, I.ev_c1, 0), "t16 s0 wait ev_c1", err)) return false;
        k_merge_top16<<<tot, 32, 0, s0>>>(top16_v0_dev, top16_i0_dev, I.d_lm_t16_v1_c0, I.d_lm_t16_i1_c0,
                                          I.d_lm_t16_mv, I.d_lm_t16_mi, tot);
        if (!cu_ok(cudaGetLastError(), "k_merge_top16 joint sampled", err)) return false;
        tv = I.d_lm_t16_mv;
        ti = I.d_lm_t16_mi;
    } else {
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0", err)) return false;
        if (any_send_c1 && need_ev && !cu_ok(cudaStreamWaitEvent(s0, I.ev_c1, 0), "joint q_pkt s0 wait ev_c1", err)) {
            return false;
        }
    }

    uint64_t rng_next[max_draft_out] = {};
    const float softcap_post = I.cfg.softcap_post ? I.cfg.softcap : 0.0f;
    if (nm <= kMaxJointSlots) {
        joint_sel_sampled_args ja = {};
        for (int32_t i = 0; i < nm; ++i) {
            ja.anchor[i]  = anchor_toks[i];
            ja.sampled[i] = slot_sampled[i] ? 1 : 0;
            if (slot_sampled[i]) {
                rng_next[i]   = *rng_states[i];
                ja.rng0[i]    = rng_next[i];
                for (int32_t j = 0; j < dd; ++j) (void) df2_next_u01(rng_next[i]);
                ja.temp[i]    = temp[i];
                ja.top_p[i]   = top_p[i];
                ja.min_p[i]   = min_p[i];
                ja.top_k[i]   = (top_k != nullptr) ? top_k[i] : 0;
                ja.ql0[i]     = q_list_c0[i];
                ja.send_c1[i] = (q_list_c1[i] != nullptr && q_list_c1[i] != q_list_c0[i]) ? 1 : 0;
            }
        }
        k_dflash_selector_walk_sampled_joint<<<nm, 256, 0, s0>>>(
            I.pred_cb_dev, I.succ_cb_dev, I.d_joint_hp, tv, ti,
            ja, nm, dd, I.cfg.selector_rank, I.cfg.vocab_size, softcap_post,
            I.d_sel_prop, probs_out != nullptr ? I.d_sel_probs : nullptr,
            any_send_c1 ? I.d_q_pkt[0] : nullptr);
    } else {
        for (int32_t i = 0; i < nm; ++i) {
            const size_t row_off = static_cast<size_t>(i) * dd;
            if (!slot_sampled[i]) {
                k_dflash_selector_walk_greedy<<<1, 256, 0, s0>>>(
                    I.pred_cb_dev, I.succ_cb_dev,
                    I.d_joint_hp + row_off * I.cfg.selector_rank,
                    tv + row_off * selector_k,
                    ti + row_off * selector_k,
                    anchor_toks[i], dd, I.cfg.selector_rank, I.cfg.vocab_size, softcap_post,
                    I.d_sel_prop + row_off, probs_out != nullptr ? (I.d_sel_probs + row_off) : nullptr);
            } else {
                rng_next[i] = *rng_states[i];
                const uint64_t rng0 = rng_next[i];
                for (int32_t j = 0; j < dd; ++j) {
                    (void) df2_next_u01(rng_next[i]);
                }
                const bool send_c1 = (q_list_c1[i] != nullptr && q_list_c1[i] != q_list_c0[i]);
                const int32_t tk_i = (top_k != nullptr) ? top_k[i] : 0;
                k_dflash_selector_walk_sampled<<<1, 256, 0, s0>>>(
                    I.pred_cb_dev, I.succ_cb_dev,
                    I.d_joint_hp + row_off * I.cfg.selector_rank,
                    tv + row_off * selector_k,
                    ti + row_off * selector_k,
                    anchor_toks[i], dd, I.cfg.selector_rank, I.cfg.vocab_size, softcap_post,
                    temp[i], top_p[i], min_p[i], tk_i, rng0,
                    I.d_sel_prop + row_off, probs_out != nullptr ? (I.d_sel_probs + row_off) : nullptr,
                    q_list_c0[i], send_c1 ? (I.d_q_pkt[0] + row_off) : nullptr);
            }
        }
    }
    if (!cu_ok(cudaGetLastError(), "k_dflash_selector_walk_sampled joint", err)) return false;

    if (any_send_c1) {
        const size_t p_bytes = static_cast<size_t>(tot) * sizeof(df2_q_pkt);
        if (need_ev && !cu_ok(cudaEventRecord(I.ev_c0, s0), "joint q_pkt ev_c0", err)) return false;
        if (!cu_ok(cudaSetDevice(I.dev1), "setDevice c1 joint unpack", err)) return false;
        if (need_ev && !cu_ok(cudaStreamWaitEvent(s1, I.ev_c0, 0), "joint q_pkt s1 wait", err)) return false;
        if (I.dev1 == I.dev) {
            if (!cu_ok(cudaMemcpyAsync(I.d_q_pkt[1], I.d_q_pkt[0], p_bytes, cudaMemcpyDeviceToDevice, s1), "joint q_pkt D2D", err)) {
                return false;
            }
        } else {
            if (!cu_ok(cudaMemcpyPeerAsync(I.d_q_pkt[1], I.dev1, I.d_q_pkt[0], I.dev, p_bytes, s1), "joint q_pkt P2P", err)) {
                return false;
            }
        }
        if (need_ev && !cu_ok(cudaEventRecord(I.ev_c1, s1), "joint q_pkt ev_c1", err)) return false;
        for (int32_t i = 0; i < nm; ++i) {
            if (slot_sampled[i] && q_list_c1[i] != nullptr && q_list_c1[i] != q_list_c0[i]) {
                k_unpack_q_list<<<dd, 32, 0, s1>>>(I.d_q_pkt[1] + static_cast<size_t>(i) * dd, q_list_c1[i], dd);
            }
        }
        if (!cu_ok(cudaGetLastError(), "k_unpack_q_list joint", err)) return false;
        if (!cu_ok(cudaSetDevice(I.dev), "setDevice c0 sync", err)) return false;
    }

    if (!cu_ok(cudaMemcpyAsync(I.h_sel_prop_pinned, I.d_sel_prop, static_cast<size_t>(tot) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, s0), "sel joint sampled prop D2H", err)) {
        return false;
    }
    if (probs_out != nullptr) {
        if (!cu_ok(cudaMemcpyAsync(I.h_sel_probs_pinned, I.d_sel_probs, static_cast<size_t>(tot) * sizeof(float),
                                   cudaMemcpyDeviceToHost, s0), "sel joint sampled probs D2H", err)) {
            return false;
        }
    }
    if (!cu_ok(cudaStreamSynchronize(s0), "sel joint sampled sync", err)) return false;
    for (int32_t i = 0; i < nm; ++i) {
        if (slot_sampled[i]) {
            *rng_states[i] = rng_next[i];
        }
    }
    std::memcpy(prop_out, I.h_sel_prop_pinned, static_cast<size_t>(tot) * sizeof(int32_t));
    if (probs_out != nullptr) {
        std::memcpy(probs_out, I.h_sel_probs_pinned, static_cast<size_t>(tot) * sizeof(float));
    }
    return true;
}

// ---- Standalone far-KV index (fnfl-dflash2-test: 32K..1M retrieval checks and benchmarks) ----

struct far_index::impl {
    int32_t dev = 0, n_layers = 0, n_kv = 0, cap = 0, n_chunks = 0, n_super = 0;
    bool    host_l1 = false, host_ksum = false;
    int32_t S = k_far_hier_def_select;
    float   gamma = k_far_hier_def_gamma;
    int8_t  * k_q = nullptr, * v_q = nullptr;
    __half  * k_s = nullptr, * v_s = nullptr, * ksum = nullptr;
    int64_t * pos = nullptr, * cpos = nullptr;
    __half  * sup_mean = nullptr, * sup_out = nullptr, * sup_max = nullptr, * sup_min = nullptr;
    int64_t * sup_cpos = nullptr, * sup_cmin = nullptr;
    far_hier_ws w;
    float   * flat_scores = nullptr; // [n_kv][max(n_chunks, k_far_max_chunks)]
    int32_t * sel = nullptr, * nsel = nullptr;
    float   * inv_freq = nullptr;
    __half  * g_k16 = nullptr, * g_v16 = nullptr;
    int8_t  * g_valid = nullptr;
    std::vector<void *> dallocs, hallocs;
    size_t vram = 0, host = 0;

    template <typename T>
    bool dalloc(T ** ptr, size_t count, const char * what, std::string & err) {
        void * p = nullptr;
        if (!cu_ok(cudaMalloc(&p, count * sizeof(T)), what, err)) return false;
        dallocs.push_back(p);
        vram += count * sizeof(T);
        *ptr = static_cast<T *>(p);
        return true;
    }
    template <typename T>
    bool alloc_l1(bool on_host, T ** ptr, size_t count, const char * what, std::string & err) {
        if (!on_host) return dalloc(ptr, count, what, err);
        void * h = nullptr;
        void * d = nullptr;
        if (!cu_ok(cudaHostAlloc(&h, count * sizeof(T), cudaHostAllocMapped), what, err)) return false;
        hallocs.push_back(h);
        if (!cu_ok(cudaHostGetDevicePointer(&d, h, 0), what, err)) return false;
        host += count * sizeof(T);
        *ptr = static_cast<T *>(d);
        return true;
    }
    far_view view(int32_t l) const {
        far_view v;
        v.cap = cap; v.n_chunks = n_chunks; v.n_super = n_super; v.n_kv = n_kv;
        const size_t fl_q = static_cast<size_t>(cap) * n_kv * 128;
        const size_t fl_s = static_cast<size_t>(cap) * n_kv;
        const size_t fl_c = static_cast<size_t>(n_chunks) * n_kv * 128;
        const size_t fl_p = static_cast<size_t>(n_super) * n_kv * 128;
        v.k_q = k_q + l * fl_q; v.v_q = v_q + l * fl_q;
        v.k_s = k_s + l * fl_s; v.v_s = v_s + l * fl_s;
        v.pos = pos; v.ksum = ksum + l * fl_c; v.cpos = cpos;
        v.sup_mean = sup_mean + l * fl_p; v.sup_out = sup_out + l * fl_p;
        v.sup_max = sup_max + l * fl_p; v.sup_min = sup_min + l * fl_p;
        v.sup_cpos = sup_cpos; v.sup_cmin = sup_cmin;
        return v;
    }
    void release() {
        (void) cudaSetDevice(dev);
        for (void * p : dallocs) (void) cudaFree(p);
        for (void * h : hallocs) (void) cudaFreeHost(h);
        dallocs.clear();
        hallocs.clear();
        vram = host = 0;
    }
};

far_index::far_index() = default;
far_index::~far_index() { destroy(); }

void far_index::destroy() {
    if (p_) p_->release();
    p_.reset();
}

bool far_index::init(int32_t n_layers, int32_t n_kv, int32_t capacity, int32_t device, far_placement placement,
                     bool ksum_vram, std::string & err) {
    destroy();
    if (n_layers < 1 || n_kv < 1) return fail(err, "far_index: n_layers and n_kv must be >= 1");
    p_ = std::make_unique<impl>();
    impl & I = *p_;
    I.dev = device;
    const int64_t cap = (std::max<int64_t>(capacity, k_far_chunk) + k_far_super_chunk - 1) / k_far_super_chunk *
                        k_far_super_chunk;
    I.cap       = static_cast<int32_t>(std::min<int64_t>(cap, k_far_hier_capacity));
    I.n_chunks  = I.cap / k_far_chunk;
    I.n_super   = I.cap / k_far_super_chunk;
    I.n_layers  = n_layers;
    I.n_kv      = n_kv;
    I.host_l1   = placement == far_placement::host ||
                  (placement == far_placement::automatic && I.cap > k_far_capacity);
    I.host_ksum = I.host_l1 && !ksum_vram;
    if (!cu_ok(cudaSetDevice(device), "far_index setDevice", err)) return false;
    const size_t L = static_cast<size_t>(n_layers), NKV = static_cast<size_t>(n_kv);
    const size_t sp_el = L * I.n_super * NKV * 128;
    const size_t frows = NKV * k_far_max_select * k_far_chunk;
    if (!I.alloc_l1(I.host_l1, &I.k_q, L * I.cap * NKV * 128, "far_index k_q", err) ||
        !I.alloc_l1(I.host_l1, &I.v_q, L * I.cap * NKV * 128, "far_index v_q", err) ||
        !I.alloc_l1(I.host_l1, &I.k_s, L * I.cap * NKV, "far_index k_s", err) ||
        !I.alloc_l1(I.host_l1, &I.v_s, L * I.cap * NKV, "far_index v_s", err) ||
        !I.alloc_l1(I.host_l1, &I.pos, static_cast<size_t>(I.cap), "far_index pos", err) ||
        !I.alloc_l1(I.host_ksum, &I.ksum, L * I.n_chunks * NKV * 128, "far_index ksum", err) ||
        !I.dalloc(&I.cpos, static_cast<size_t>(I.n_chunks), "far_index cpos", err) ||
        !I.dalloc(&I.sup_mean, sp_el, "far_index sup_mean", err) ||
        !I.dalloc(&I.sup_out, sp_el, "far_index sup_out", err) ||
        !I.dalloc(&I.sup_max, sp_el, "far_index sup_max", err) ||
        !I.dalloc(&I.sup_min, sp_el, "far_index sup_min", err) ||
        !I.dalloc(&I.sup_cpos, static_cast<size_t>(I.n_super), "far_index sup_cpos", err) ||
        !I.dalloc(&I.sup_cmin, static_cast<size_t>(I.n_super), "far_index sup_cmin", err) ||
        !I.dalloc(&I.w.sup_scores, NKV * I.n_super, "far_index sup_scores", err) ||
        !I.dalloc(&I.w.sup_sel, NKV * k_far_hier_max_select, "far_index sup_sel", err) ||
        !I.dalloc(&I.w.sup_nsel, NKV, "far_index sup_nsel", err) ||
        !I.dalloc(&I.w.cand_scores, NKV * kFarCandStride, "far_index cand_scores", err) ||
        !I.dalloc(&I.w.cand, NKV * kFarCandStride, "far_index cand", err) ||
        !I.dalloc(&I.flat_scores, NKV * std::max(I.n_chunks, k_far_max_chunks), "far_index flat_scores", err) ||
        !I.dalloc(&I.sel, NKV * k_far_max_select, "far_index sel", err) ||
        !I.dalloc(&I.nsel, NKV, "far_index nsel", err) ||
        !I.dalloc(&I.inv_freq, 64, "far_index inv_freq", err) ||
        !I.dalloc(&I.g_k16, frows * 128, "far_index g_k16", err) ||
        !I.dalloc(&I.g_v16, frows * 128, "far_index g_v16", err) ||
        !I.dalloc(&I.g_valid, frows, "far_index g_valid", err)) {
        destroy();
        return false;
    }
    float inv_freq[64];
    for (int32_t j = 0; j < 64; ++j) {
        inv_freq[j] = static_cast<float>(1.0 / std::pow(1e7, static_cast<double>(2 * j) / 128.0));
    }
    if (!cu_ok(cudaMemcpy(I.inv_freq, inv_freq, sizeof(inv_freq), cudaMemcpyHostToDevice), "far_index inv_freq", err) ||
        !reset(nullptr, err) || !cu_ok(cudaDeviceSynchronize(), "far_index init sync", err)) {
        destroy();
        return false;
    }
    return true;
}

bool far_index::reset(void * stream, std::string & err) {
    if (!p_) return fail(err, "far_index: not initialized");
    impl & I = *p_;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!cu_ok(cudaSetDevice(I.dev), "far_index setDevice", err)) return false;
    k_pos_ring_reset<<<(I.cap + 255) / 256, 256, 0, s>>>(I.pos, I.cap);
    k_pos_ring_reset<<<(I.n_chunks + 255) / 256, 256, 0, s>>>(I.cpos, I.n_chunks);
    k_pos_ring_reset<<<(I.n_super + 255) / 256, 256, 0, s>>>(I.sup_cpos, I.n_super);
    k_pos_ring_reset<<<(I.n_super + 255) / 256, 256, 0, s>>>(I.sup_cmin, I.n_super);
    return cu_ok(cudaGetLastError(), "far_index reset", err);
}

bool far_index::truncate(int64_t n_keep, void * stream, std::string & err) {
    if (!p_) return fail(err, "far_index: not initialized");
    impl & I = *p_;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!cu_ok(cudaSetDevice(I.dev), "far_index setDevice", err)) return false;
    k_pos_ring_truncate<<<(I.cap + 255) / 256, 256, 0, s>>>(I.pos, I.cap, n_keep);
    k_pos_ring_truncate<<<(I.n_chunks + 255) / 256, 256, 0, s>>>(I.cpos, I.n_chunks, n_keep);
    for (int32_t l = 0; l < I.n_layers; ++l) {
        far_launch_super_truncate(I.view(l), l == I.n_layers - 1, n_keep, s);
    }
    return cu_ok(cudaGetLastError(), "far_index truncate", err);
}

bool far_index::write(int32_t layer, int64_t pos0, int32_t n_rows, const uint16_t * k16_dev, const float * v_dev,
                      void * stream, std::string & err) {
    if (!p_) return fail(err, "far_index: not initialized");
    impl & I = *p_;
    if (layer < 0 || layer >= I.n_layers || n_rows <= 0 || n_rows > 65535 || pos0 < 0) {
        return fail(err, "far_index: write bad layer / row range");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!cu_ok(cudaSetDevice(I.dev), "far_index setDevice", err)) return false;
    const far_view v = I.view(layer);
    k_far_store_int8<<<dim3(I.n_kv, n_rows), 128, 0, s>>>(reinterpret_cast<const __half *>(k16_dev), v_dev,
                                                          v.k_q, v.k_s, v.v_q, v.v_s, v.pos, layer == 0,
                                                          n_rows, I.n_kv, I.cap, pos0);
    const int64_t c0 = pos0 / k_far_chunk;
    const int64_t c1 = (pos0 + n_rows - 1) / k_far_chunk;
    const int32_t nt_c = static_cast<int32_t>(std::min<int64_t>(c1 - c0 + 1, I.n_chunks));
    k_far_update_ksum<<<dim3(I.n_kv, nt_c), 128, 0, s>>>(v.k_q, v.k_s, v.pos, v.ksum, v.cpos, layer == 0, c0, nt_c,
                                                         I.n_chunks, I.n_kv);
    far_launch_super_update(v, layer == 0, c0, nt_c, s);
    return cu_ok(cudaGetLastError(), "far_index write", err);
}

bool far_index::retrieve(int32_t layer, far_mode mode, const float * q_dev, int32_t n_q, int32_t top_k, int32_t win,
                         int64_t pos, bool gather, void * stream, std::string & err) {
    if (!p_) return fail(err, "far_index: not initialized");
    impl & I = *p_;
    if (layer < 0 || layer >= I.n_layers || n_q < I.n_kv || n_q % I.n_kv != 0) {
        return fail(err, "far_index: retrieve bad layer / n_q");
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (!cu_ok(cudaSetDevice(I.dev), "far_index setDevice", err)) return false;
    const far_view v = I.view(layer);
    const int32_t k = std::max(0, std::min(top_k, k_far_max_select));
    switch (mode) {
        case far_mode::resident:
            if (I.n_chunks > k_far_max_chunks) return fail(err, "far_index: resident mode needs capacity <= 32768");
            k_far_score_chunks<<<dim3(I.n_kv, 32), 256, 0, s>>>(q_dev, v.ksum, v.cpos, I.flat_scores, n_q, I.n_kv,
                                                                I.n_chunks, k, win, pos, nullptr);
            k_far_topk_chunks<<<I.n_kv, 256, 0, s>>>(I.flat_scores, v.cpos, I.sel, I.nsel, I.n_kv, I.n_chunks, k, win,
                                                     pos, nullptr);
            break;
        case far_mode::flat: {
            const int32_t g = std::max(1, std::min(256, (I.n_chunks + 31) / 32));
            k_far_score_flat<<<dim3(I.n_kv, g), 256, 0, s>>>(q_dev, v.ksum, v.cpos, I.flat_scores, n_q, I.n_kv,
                                                             I.n_chunks, k, win, pos, nullptr);
            k_far_topk_radix<<<I.n_kv, kFarTopkThreads, 0, s>>>(I.flat_scores, I.n_chunks, I.n_chunks, nullptr, v.cpos,
                                                                I.sel, k_far_max_select, I.nsel, k, win, pos, nullptr);
            break;
        }
        case far_mode::hier:
            far_launch_hier_select(v, I.w, q_dev, n_q, k, I.S, I.gamma, win, pos, nullptr, I.sel, I.nsel, s);
            break;
    }
    if (gather && k > 0) {
        k_far_gather_rerope<<<dim3(I.n_kv, k), 256, 0, s>>>(v.k_q, v.k_s, v.v_q, v.v_s, v.pos, I.sel, I.nsel,
                                                            I.inv_freq, I.g_k16, I.g_v16, I.g_valid, I.n_kv, win,
                                                            pos, nullptr);
    }
    return cu_ok(cudaGetLastError(), "far_index retrieve", err);
}

bool far_index::read_selection(std::vector<int32_t> & sel, std::vector<int32_t> & nsel, void * stream,
                               std::string & err) {
    if (!p_) return fail(err, "far_index: not initialized");
    impl & I = *p_;
    if (!cu_ok(cudaSetDevice(I.dev), "far_index setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    sel.assign(static_cast<size_t>(I.n_kv) * k_far_max_select, -1);
    nsel.assign(static_cast<size_t>(I.n_kv), 0);
    return cu_ok(cudaMemcpyAsync(sel.data(), I.sel, sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s),
                 "far_index read sel", err) &&
           cu_ok(cudaMemcpyAsync(nsel.data(), I.nsel, nsel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, s),
                 "far_index read nsel", err) &&
           cu_ok(cudaStreamSynchronize(s), "far_index read sync", err);
}

bool far_index::read_gather(std::vector<uint16_t> & k16, std::vector<uint16_t> & v16, std::vector<int8_t> & valid,
                            void * stream, std::string & err) {
    if (!p_) return fail(err, "far_index: not initialized");
    impl & I = *p_;
    if (!cu_ok(cudaSetDevice(I.dev), "far_index setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t rows = static_cast<size_t>(I.n_kv) * k_far_max_select * k_far_chunk;
    k16.resize(rows * 128);
    v16.resize(rows * 128);
    valid.resize(rows);
    return cu_ok(cudaMemcpyAsync(k16.data(), I.g_k16, k16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, s),
                 "far_index read k16", err) &&
           cu_ok(cudaMemcpyAsync(v16.data(), I.g_v16, v16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, s),
                 "far_index read v16", err) &&
           cu_ok(cudaMemcpyAsync(valid.data(), I.g_valid, valid.size(), cudaMemcpyDeviceToHost, s),
                 "far_index read valid", err) &&
           cu_ok(cudaStreamSynchronize(s), "far_index read sync", err);
}

bool far_index::read_chunk_means(int32_t layer, std::vector<uint16_t> & ksum, std::vector<int64_t> & cpos,
                                 void * stream, std::string & err) {
    if (!p_) return fail(err, "far_index: not initialized");
    impl & I = *p_;
    if (layer < 0 || layer >= I.n_layers) return fail(err, "far_index: read_chunk_means bad layer");
    if (!cu_ok(cudaSetDevice(I.dev), "far_index setDevice", err)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const far_view v = I.view(layer);
    ksum.resize(static_cast<size_t>(I.n_chunks) * I.n_kv * 128);
    cpos.resize(static_cast<size_t>(I.n_chunks));
    return cu_ok(cudaMemcpyAsync(ksum.data(), v.ksum, ksum.size() * sizeof(uint16_t), cudaMemcpyDefault, s),
                 "far_index read ksum", err) &&
           cu_ok(cudaMemcpyAsync(cpos.data(), v.cpos, cpos.size() * sizeof(int64_t), cudaMemcpyDeviceToHost, s),
                 "far_index read cpos", err) &&
           cu_ok(cudaStreamSynchronize(s), "far_index read sync", err);
}

void far_index::set_super_select(int32_t s) {
    if (p_) p_->S = std::max(1, std::min(s, k_far_hier_max_select));
}
void far_index::set_gamma(float g) {
    if (p_) p_->gamma = std::max(0.0f, std::min(g, 1.0f));
}
int32_t far_index::super_select() const { return p_ ? p_->S : 0; }
float   far_index::gamma() const { return p_ ? p_->gamma : 0.0f; }
int32_t far_index::capacity() const { return p_ ? p_->cap : 0; }
int32_t far_index::n_chunks() const { return p_ ? p_->n_chunks : 0; }
int32_t far_index::n_super() const { return p_ ? p_->n_super : 0; }
bool    far_index::level1_on_host() const { return p_ && p_->host_l1; }
bool    far_index::ksum_on_host() const { return p_ && p_->host_ksum; }
size_t  far_index::vram_bytes() const { return p_ ? p_->vram : 0; }
size_t  far_index::host_bytes() const { return p_ ? p_->host : 0; }

size_t far_index::bytes_per_retrieve(far_mode mode, int32_t top_k, bool gather) const {
    if (!p_) return 0;
    const impl & I = *p_;
    const size_t key = 128 * sizeof(uint16_t);
    const size_t nkv = static_cast<size_t>(I.n_kv);
    size_t b = 0;
    if (mode == far_mode::hier) {
        const size_t sup_arrays = I.gamma > 0.0f ? 4 : 2; // mean + outlier (+ max / min)
        b += static_cast<size_t>(I.n_super) * (nkv * key * sup_arrays + sizeof(int64_t));
        b += nkv * static_cast<size_t>(I.S) * k_far_super_children * (key + sizeof(int64_t));
    } else {
        b += static_cast<size_t>(I.n_chunks) * (nkv * key + sizeof(int64_t));
    }
    if (gather) {
        const size_t k = static_cast<size_t>(std::max(0, std::min(top_k, k_far_max_select)));
        // per row: int8 K + V (128 + 128), 2 FP16 scales, 1 int64 position
        b += nkv * k * k_far_chunk * (2 * 128 + 2 * sizeof(uint16_t) + sizeof(int64_t));
    }
    return b;
}

} // namespace fn::dflash2
