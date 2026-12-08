#pragma once

// Host-callable GPU kernel launchers of fn/glm4moe/ (glm4moe_kernels.cu). HIP (RDNA2 Wave32, gfx1030), CUDA (sm_70+)
// and Pascal (sm_61, FNFL_PASCAL: <= 48 KiB static LDS a block). Every decode launcher reads its positions and tokens
// from device memory, so a captured graph replays them.

#include "fn/glm4moe/glm4moe_types.h"

#include <cstdint>

namespace fn::glm4moe::kern {

// ---- Dense GEMV (decode / verify, B = 1..k_max_b; B 6..8 share one 8-row kernel, rows past B unstored) ----
// y[b * ldy + r] = W[r] . x[b] for r < W.rows. Quantized W reads x_q8 (q8a rows, q8_ld blocks apart); F32 / F16 /
// BF16 W reads x_f32 (rows ldx floats apart). grid: the card's packed IQ tables.
void gemv(const qmat & w, const float * x_f32, int32_t ldx, const uint8_t * x_q8, int32_t q8_ld,
          float * y, int32_t ldy, int32_t B, const uint32_t * grid, void * stream);

// out[b * ldo + r] = silu(G[r] . x[b]) * (U[r] . x[b]) (LLM_FFN_SILU, LLM_FFN_PAR); tmp ([B, rows]) when the formats
// differ
void gemv_swiglu(const qmat & wg, const qmat & wu, const float * x_f32, int32_t ldx, const uint8_t * x_q8,
                 int32_t q8_ld, float * out, int32_t ldo, float * tmp, int32_t B, const uint32_t * grid, void * stream);

// x [B, K] (rows ldx apart) -> q8a rows of K / 32 blocks
void quantize_q8(const float * x, int32_t ldx, uint8_t * q8, int32_t B, int32_t K, void * stream);

// ---- Embedding (the vocab rows this card owns; the all-reduce completes the rest) ----
// out[b * ldo + i] = table[tok[b] - vocab_off][i] when the token is in [vocab_off, vocab_off + table.rows), else 0
void embed_rows(const qmat & table, int32_t vocab_off, const int32_t * d_tok, int32_t B, float * out, int32_t ldo,
                const uint32_t * grid, void * stream);

// ---- Fused all-reduce + residual + RMSNorm epilogue ----
// y = in0[b] (+ the card's routed pairs of row b when moe_y is set), summed over the cards; x = x + y (residual) or
// x = y; then, when out_w is set, o = rms(x) * out_w into out_f32 and/or out_q8. p2p nullptr: one card.
struct reduce_args {
    int32_t         D        = 0;
    const float *   in0      = nullptr; // [B, D] local partial
    const float *   moe_y    = nullptr; // [B * top_k, D] the pairs' weighted outputs (added to in0 when set)
    const int32_t * sel_e    = nullptr;
    int32_t         top_k    = 0, e0 = 0, e_n = 0;
    bool            has_in0  = true;    // false: a MoE layer without a shared expert (in0 is not read)
    float *         x        = nullptr; // residual [B, D]
    bool            residual = true;
    float           eps      = 1e-5f;
    const float *   out_w    = nullptr;
    float *         out_f32  = nullptr;
    uint8_t *       out_q8   = nullptr;
};
void fused_reduce(const p2p_card * p2p, const reduce_args & a, int32_t B, void * stream);

// ---- Attention ----
// Q/K/V prep of B rows at positions pos + b: bias, optional per-head RMSNorm of Q and K, NeoX RoPE over the first n_rot
// dims of each Q / K head (freq_scale: linear position scaling), then Q to q_out and K / V to the FP16 cache cells.
struct prep_args {
    const float * qkv = nullptr; int32_t ld = 0;   // row b: [q heads | k heads | v heads] at 0, k_off, v_off
    int32_t k_off = 0, v_off = 0;
    int32_t n_q = 0, n_kv = 0, hd = 0, n_rot = 0;
    float freq_base = 10000.0f, freq_scale = 1.0f;
    const float * bq = nullptr; const float * bk = nullptr; const float * bv = nullptr;
    const float * q_norm = nullptr; const float * k_norm = nullptr;
    float eps = 1e-5f;
    float * q_out = nullptr;                       // [B, n_q * hd]
    uint16_t * kc = nullptr; uint16_t * vc = nullptr;
    int32_t cells = 0;
    const int32_t * d_pos = nullptr; int32_t host_pos = 0;
};
void qkv_prep(const prep_args & a, int32_t B, void * stream);

struct attn_args {
    const float * q = nullptr; int32_t ldq = 0;    // q[b * ldq + h * hd + d]
    const uint16_t * kc = nullptr; const uint16_t * vc = nullptr;
    int32_t cells = 0;
    int32_t n_q = 0, n_kv = 0, hd = 0;
    const int32_t * d_pos = nullptr; int32_t host_pos = 0;
    float scale = 1.0f;
};
// head sizes the attention kernels are built for (64, 128, 256)
bool attention_hd_ok(int32_t hd);
// decode / verify: n_split partials into part, then the combine writes f32 [B, n_q * hd] and q8a rows
void attention_decode(const attn_args & a, int32_t B, int32_t n_split, float * part, float * out, uint8_t * out_q8,
                      void * stream);
// prefill: one pass, normalized f32 rows (out[b * ldo + h * hd + d])
void attention_prefill(const attn_args & a, int32_t T, float * out, int32_t ldo, void * stream);

// ---- Head ----
// local argmax of logits [B, n] -> (vocab_off + i, value)
void argmax_rows(const float * logits, int32_t B, int32_t n, int32_t vocab_off, int32_t * d_id, float * d_val,
                 void * stream);
// the two cards' argmaxes of B rows combined (greater value, then lower id) into dst[b] on both cards; p2p nullptr:
// dst = d_id
void argmax_exchange(const p2p_card * p2p, const int32_t * d_id, const float * d_val, int32_t B, int32_t * dst,
                     void * stream);

// ---- MoE (expert-parallel: this card's experts [e0, e0 + e_n)) ----
// gating (1 softmax, 2 sigmoid) of n_exp router logits, top_k by prob + bias (bias may be nullptr), weights = the
// unbiased probs of the picks, / their sum when norm (clamped at 6.1e-5 as ggml), x w_scale when it is not 0 or 1;
// then the tiles of this card's experts (tokens grouped by expert, at most tb <= k_moe_tb a tile, token order).
// tiles: [max_tiles][2 + 2 * k_moe_tb] (e_local, n, tok[k_moe_tb], pair slot[k_moe_tb]); *tiles_n their count.
// T * top_k <= k_prefill_chunk * k_top_k_max; n_exp <= k_max_expert
struct route_args {
    int32_t       n_exp = 0, top_k = 0, gating = 2;
    const float * bias = nullptr;
    bool          norm = true;
    float         w_scale = 1.0f;
    int32_t       e0 = 0, e_n = 0;
};
void moe_route(const float * logits, int32_t T, const route_args & r, int32_t tb, int32_t max_tiles, int32_t * sel_e,
               float * sel_w, int32_t * tiles, int32_t * tiles_n, void * stream);
void moe_route_grouped(const float * logits, int32_t T, const route_args & r, int32_t tb, int32_t max_tiles,
                       int32_t blas_min, int32_t * sel_e, float * sel_w, int32_t * tiles, int32_t * tiles_n,
                       int32_t * exp_cnt, int32_t * exp_off, int32_t * grp_tok, int32_t * grp_slot, void * stream);
void moe_prefill_expert_blas(void * blas, const moe_gu & g, const moe_down & dn, int32_t el, int32_t cnt,
                             const float * x, const int32_t * grp_tok, const int32_t * grp_slot, const float * sel_w,
                             float * moe_y, uint16_t * w_f16, uint16_t * a_f16, float * a_scale, float * gu_buf,
                             float * y_tmp, const uint32_t * grid, void * stream);
// h = silu(gate . x) * (up . x) for each tile's tokens, as q8a rows [tile][k_moe_tb][n_ff / 32]; nb: 1, 2, 4 or 8 (>= tb)
void moe_gate_up(const moe_gu & g, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
                 const uint8_t * xq, int32_t q8_ld, uint8_t * hq, const uint32_t * grid, void * stream);
// y[slot * D + r] = sel_w[slot] * (down_e[r] . h) for each tile token's pair slot
void moe_down_run(const moe_down & dn, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
                  const uint8_t * hq, const float * sel_w, float * y, const uint32_t * grid, void * stream);

// ---- Prefill GEMM (dequant to FP16 + BLAS, F32 accumulate; activation rows scaled into the F16 range) ----
// y[t * ldy + r] = W[r] . x[t] for t < T
void gemm_prefill(void * blas, const qmat & w, const float * x, int32_t ldx, float * y, int32_t ldy, int32_t T,
                  uint16_t * w_f16, uint16_t * a_f16, float * a_scale, const uint32_t * grid, void * stream);
// F32 weights in F32 (the router): y[t * w.rows + r]
void gemm_f32(void * blas, const qmat & w, const float * x, int32_t ldx, float * y, int32_t T, void * stream);
// out[t * n + i] = silu(gu[t * 2n + i]) * gu[t * 2n + n + i]
void swiglu_rows(const float * gu, int32_t n, float * out, int32_t T, void * stream);

// whether the GEMV / MoE / dequant kernels are built for the format (every qfmt but unknown)
bool fmt_supported(qfmt f);

} // namespace fn::glm4moe::kern
