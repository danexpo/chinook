#pragma once

// Host-callable GPU kernel launchers of fn/inkling2/ (inkling2_kernels.cu). AMD ROCm HIP (RDNA2 Wave32, gfx1030),
// NVIDIA CUDA sm_70+, and Pascal sm_61 (FNFL_PASCAL: every kernel's shared memory <= 48 KiB, no sm_70-only
// intrinsics). Every decode launcher takes its positions and tokens from device memory, so a captured graph replays
// them. Activations are F32 throughout; weights stay in their GGUF blocks (decode GEMVs decode them in registers, the
// prefill GEMMs dequantize to FP16 for BLAS with F32 accumulation). With a card's Q8_1 scratch (q8_buf; the engine's
// FNFL_INK_DP4A, default on) the decode GEMVs of the q8_capable formats quantize x per row to Q8_1 and use dp4a.

#include "fn/inkling2/inkling2_types.h"

#include <cstdint>

namespace fn::inkling2::kern {

// the grid tables a card's kernels read (k_grid_bytes): built on the host, copied to the card once; false when the
// IQ1_S table's checksum does not match ggml's
bool build_grids(uint8_t * host_out /* k_grid_bytes */);

// ---- Q8_1 activations for the dp4a decode GEMVs (ggml's block_q8_1: 32 int8 codes q = round(x / d), d = amax / 127,
// with the FP16 pair {d, d * sum(q)}; 36 bytes) ----
constexpr int32_t k_q8_blk_bytes = 36;
// a card's Q8_1 scratch (fixed device memory, one stream): nullptr / 0 bytes: the exact F32 path
struct q8_buf {
    uint8_t * p     = nullptr;
    int64_t   bytes = 0;
};
// bytes of n rows of K (a multiple of 32) values as Q8_1 blocks
inline int64_t q8_bytes(int32_t n, int32_t K) {
    return static_cast<int64_t>(n) * (K / 32) * k_q8_blk_bytes;
}
// the weight formats with a Q8_1 x dp4a GEMV (Q8_0, Q4_0, Q5_0, IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K; NVFP4 opt-in via
// FNFL_INK_NVFP4_DP4A=1); every other format keeps the exact F32 path
bool q8_capable(qfmt f);

// ---- Dense products ----
// y[b * ldy + r] = W[r] . x[b] (* W.scale) for r < W.rows, b < B <= k_max_b (any format; F32 activations). q8: the
// card's Q8_1 scratch; when set and the format is q8_capable, x is quantized per row to Q8_1 (row b the same codes for
// every B) and the products are dp4a dot products (the scratch is overwritten: one stream a card)
void gemv(const qmat & w, const float * x, int32_t ldx, float * y, int32_t ldy, int32_t B, const uint8_t * grids,
          void * stream, q8_buf q8 = {});

// several GEMVs over the same B (and ldx) in as few launches as their formats allow (one launch per format and
// width, up to k_gemv_jobs matrices each): every row the bitwise same sums as gemv (with the same q8; each distinct x
// is quantized once, in one launch)
constexpr int32_t k_gemv_jobs = 8;
struct gemv_job {
    const qmat *  w   = nullptr;
    const float * x   = nullptr;
    float *       y   = nullptr;
    int32_t       ldy = 0;
};
void gemv_multi(const gemv_job * jobs, int32_t n, int32_t ldx, int32_t B, const uint8_t * grids, void * stream,
                q8_buf q8 = {});

struct gemm_scratch {
    void *     blas        = nullptr;
    uint16_t * w_f16       = nullptr;
    size_t     w_f16_elems = 0;
    uint16_t * a_f16       = nullptr;
    float *    a_scale     = nullptr;
    q8_buf     q8;                    // the GEMV path's (T <= k_max_b) Q8_1 scratch
};
// T rows: T <= k_max_b the GEMV; else BLAS (quantized / F16 / BF16: dequant to FP16, activation rows scaled into the
// FP16 range; F32: an F32 GEMM). Never inside a graph capture with T > k_max_b
void matmul(const gemm_scratch & s, const qmat & w, const float * x, int32_t ldx, float * y, int32_t ldy, int32_t T,
            const uint8_t * grids, void * stream);

// ---- Elementwise / row helpers ----
// out[b * ldo + i] = table[tok[b] - vocab_off][i] when the token is in [vocab_off, vocab_off + table.rows), else 0
void embed_rows(const qmat & table, int32_t vocab_off, const int32_t * d_tok, int32_t B, float * out, int32_t ldo,
                const uint8_t * grids, void * stream);
// y = x * rsqrt(mean(x^2) + eps) * w (w nullptr: unweighted); y may be x
void rms_rows(const float * x, int32_t ldx, const float * w, float eps, float * y, int32_t ldy, int32_t B, int32_t n,
              void * stream);
// y = a + b (rows of n, contiguous)
void add_rows(float * y, const float * a, const float * b, int32_t B, int32_t n, void * stream);
void copy_rows(float * dst, const float * src, int32_t B, int32_t n, void * stream);

// in-place sum of buf [B, D] over the two cards (p2p nullptr: one card, nothing to do)
void all_reduce(const p2p_card * p2p, float * buf, int32_t B, int32_t D, void * stream);

// ---- Block attention residuals (depth mix) ----
// out[q][b] = sum_s softmax_s(query[q] . rms(state_s[b]) / sqrt(D)) * (norm_values ? rms(state_s[b]) : state_s[b])
// norm_out[q] != nullptr: also norm_out[q][b] = rms_rows(out[q][b]) * norm_w[q] (bitwise rms_rows' result)
struct mix_args {
    int32_t       n_states = 0;
    const float * states[k_max_states] = {}; // [B, D] each
    const float * query = nullptr;          // [nq, D]
    int32_t       nq    = 1;
    float *       out[4] = {};               // [B, D] each
    int32_t       D     = 0;
    bool          norm_values = true;
    float *       norm_out[4] = {};          // [B, D] each, or nullptr
    const float * norm_w[4]   = {};
    float         norm_eps    = 1e-6f;
};
void mix(const mix_args & a, int32_t B, void * stream);

// loop controllers: g2 = [rms(cur); rms(msg)] (eps 1e-6); out = cur - tanh(forget) cur + tanh(gain) msg
void ctrl_prep(const float * cur, const float * msg, float * g2, int32_t B, int32_t D, void * stream);
void ctrl_apply(const float * cur, const float * msg, const float * gain, const float * forget, float * out, int32_t B,
                int32_t D, void * stream);

// ---- Short convolutions ----
// out[t][c] = (resid ? resid[t][c] : 0) + scale * (x_t[c] + sum_i w[c][i] seq[t + i][c]
//             + sum_lag taps[t][c / hd * L + lag] x_{t - lag}[c]), seq = [state (L - 1); x_0 .. x_{B-1}]
// ext: the inputs are copied to ext rows (committed later by conv_commit_all); commit: the state becomes the last
// L - 1 of seq (prefill: every row accepted)
struct conv_args {
    const float * in     = nullptr; int32_t ld_in = 0;
    const float * w      = nullptr; // [n_ch][L]
    const float * taps   = nullptr; int32_t ld_taps = 0; int32_t hd = 128;
    float *       state  = nullptr; // the slot's conv state [conv_ch][L - 1]
    int32_t       ch_off = 0;       // the stream's first channel in the state
    int32_t       n_ch   = 0;
    int32_t       L      = 4;
    float *       ext    = nullptr; // the slot's [k_max_b][conv_ch] (decode), or nullptr
    int32_t       conv_ch = 0;
    bool          commit = false;
    const float * resid  = nullptr; int32_t ld_resid = 0;
    float *       out    = nullptr; int32_t ld_out = 0;
    float         scale  = 1.0f;
};
void conv(const conv_args & a, int32_t B, void * stream);
// two independent convolutions (the K and V streams) in one launch
void conv2(const conv_args & a, const conv_args & b, int32_t B, void * stream);
// every slot's state advanced by the first n rows of its ext (n = d_n[0] when d_n != nullptr, else host_n; 0: none)
void conv_commit_all(float * conv_all, const float * conv_ext, int32_t n_slot, int32_t conv_ch, int32_t L,
                     const int32_t * d_n, int32_t host_n, void * stream);

// ---- Attention ----
// Q (per head * q_clip, L2-clipped to qk_clip, * tau on full layers), R (per head * rel_clip, clipped to rel_clip,
// * tau), K (clipped to qk_clip) and V (rms, value_norm) in place; K / V to the FP16 cache at their positions; then
// the relative bias rows bias[b][h][d] = R_h . T[d] (d < extent), 0 at d = extent
struct qkv_post_args {
    float *       q = nullptr; int32_t ldq = 0;
    float *       r = nullptr; int32_t ldr = 0;
    const float * k = nullptr; const float * v = nullptr; int32_t ldkv = 0;
    int32_t       n_q = 0, n_kv = 0, hd = 128, n_rel = 16;
    const float * q_clip = nullptr; const float * rel_clip = nullptr;
    float         qk_clip = 1.0f, rel_clip_t = 1.0f, eps = 1e-6f;
    bool          full = false, value_norm = true;
    float         log_floor = 1.0f, log_alpha = 0.0f;
    uint16_t *    kc = nullptr; uint16_t * vc = nullptr;
    int32_t       cells = 0; bool ring = false;
    const int32_t * d_pos = nullptr; int32_t host_pos = 0;
    const float * rel_table = nullptr; int32_t extent = 0;
    float *       bias = nullptr; int32_t bias_ld = 0;
};
void qkv_post(const qkv_post_args & a, int32_t B, void * stream);

struct attn_args {
    const float *    q = nullptr; int32_t ldq = 0;   // q[b * ldq + h * hd + d]
    const uint16_t * kc = nullptr; const uint16_t * vc = nullptr;
    int32_t          cells = 0; bool ring = false;
    int32_t          n_q = 0, n_kv = 0, hd = 128;
    const float *    bias = nullptr; int32_t bias_ld = 0; int32_t extent = 0;
    const float *    sinks = nullptr; int32_t ld_sink = 0; // the sink logit of row b, head h
    const float *    gate = nullptr; int32_t ldg = 0;      // out *= sigmoid(gate)
    const int32_t *  d_pos = nullptr; int32_t host_pos = 0;
    int32_t          n_swa = 0; // 0: full; else keys with q_pos - k_pos < n_swa
    float            scale = 1.0f;
};
// n_split partials into part (>= attn_part_floats(B, n_q, hd, n_split)), then the combine writes out [B, n_q * hd]
void attention(const attn_args & a, int32_t B, int32_t n_split, float * part, float * out, int32_t ldo, void * stream);
int64_t attn_part_floats(int32_t B, int32_t n_q, int32_t hd, int32_t n_split);

// ---- MoE (expert-parallel: this card's experts [e0, e0 + e_n)) ----
// per token: sigmoid(logits), top_k by sigmoid + bias, weights = probs / (sum + 1e-20) * w_scale (0 / 1: none)
void route(const float * logits, int32_t T, int32_t n_exp, int32_t top_k, const float * bias, float w_scale,
           int32_t * sel_e, float * sel_w, void * stream);
// the tiles of this card's experts: [tile][2 + k_moe_tb] (expert, n, pair[k_moe_tb]) of at most tb pairs each
void build_tiles(const int32_t * sel_e, int32_t n_pairs, int32_t e0, int32_t e_n, int32_t tb, int32_t max_tiles,
                 int32_t * tiles, int32_t * tiles_n, void * stream);
// route + build_tiles in one launch (T <= k_max_b, n_exp <= 1024): the same selections, weights and tiles
void route_tiles(const float * logits, int32_t T, int32_t n_exp, int32_t top_k, const float * bias, float w_scale,
                 int32_t * sel_e, float * sel_w, int32_t e0, int32_t e_n, int32_t tb, int32_t max_tiles,
                 int32_t * tiles, int32_t * tiles_n, void * stream);
struct moe_args {
    exp_mat       gate, up, down;
    bool          fused = false;
    int32_t       n_ff  = 0;
    int32_t       D     = 0;
    int32_t       top_k = 8;
    float         beta = 1.0f, lb = 0.0f;
    const int32_t * tiles = nullptr; const int32_t * tiles_n = nullptr; int32_t max_tiles = 0;
    const float * x = nullptr; int32_t ldx = 0; // the normed FFN inputs [T, D]
    float *       h = nullptr;                  // [pairs, n_ff]
    float *       h2 = nullptr;                 // [pairs, n_ff] scratch when gate and up formats differ
    float *       y = nullptr;                  // [pairs, D]
    const float * sel_w = nullptr;
    int32_t       n_pairs = 0;                  // T * top_k (rows of h / h2 / y)
    // decode only: the card's Q8_1 scratch (x [T, D] then h [pairs, n_ff] as Q8_1; each matrix of a q8_capable
    // format a dp4a product); {}: the exact F32 path
    q8_buf        q8;
};
// nb: tile rows the kernels hold (1, 2, 4 or 8 >= the tiles' pairs)
void moe_experts(const moe_args & a, int32_t nb, const uint8_t * grids, void * stream);
// out[t] = sum over this card's pairs of t of y[pair]
void moe_sum(const float * y, const int32_t * sel_e, int32_t top_k, int32_t e0, int32_t e_n, float * out, int32_t T,
             int32_t D, void * stream);

// ---- Head ----
// soft cap in place (cap > 0) and the local argmax of logits [B, n] over the ids < n_valid: (vocab_off + i, value)
void argmax_softcap(float * logits, int32_t B, int32_t n, int32_t vocab_off, int32_t n_valid, float cap,
                    int32_t * d_id, float * d_val, void * stream);
// both cards' argmaxes combined (greater value, then the lower id) into dst[b]; p2p nullptr: dst = d_id
void argmax_exchange(const p2p_card * p2p, const int32_t * d_id, const float * d_val, int32_t B, int32_t * dst,
                     void * stream);

} // namespace fn::inkling2::kern
