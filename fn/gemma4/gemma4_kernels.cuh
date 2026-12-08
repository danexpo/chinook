#pragma once

// Host-callable GPU kernel launchers of fn/gemma4/ (gemma4_kernels.cu). HIP (RDNA2 Wave32, gfx1030) and CUDA (sm_70+).
// Every decode launcher takes its positions and tokens from device memory, so a captured graph replays them.

#include "fn/gemma4/gemma4_types.h"

#include <cstdint>

namespace fn::gemma4::kern {

// ---- Dense GEMV (decode / verify, B = 1..k_max_b; B 6..8 share one 8-row kernel, rows past B unstored) ----
// y[b * ldy + r] = W[r] . x[b] for r < W.rows. Quantized W reads x_q8 (q8a rows, q8_ld blocks apart); F32 / F16 /
// BF16 W reads x_f32 (rows ldx floats apart).
void gemv(const qmat & w, const float * x_f32, int32_t ldx, const uint8_t * x_q8, int32_t q8_ld,
          float * y, int32_t ldy, int32_t B, const uint32_t * grid, void * stream);

// out[b * ldo + r] = gelu_tanh(G[r] . x[b]) * (U[r] . x[b]) (ggml_geglu_split); tmp ([B, rows]) when the formats differ
void gemv_geglu(const qmat & wg, const qmat & wu, const float * x_f32, int32_t ldx, const uint8_t * x_q8,
                int32_t q8_ld, float * out, int32_t ldo, float * tmp, int32_t B, const uint32_t * grid, void * stream);

// x [B, K] (rows ldx apart) -> q8a rows of K / 32 blocks
void quantize_q8(const float * x, int32_t ldx, uint8_t * q8, int32_t B, int32_t K, void * stream);

// ---- Embedding (the vocab rows this card owns; the all-reduce completes the rest) ----
// out[b * ldo + i] = scale * table[tok[b] - vocab_off][i] when the token is in [vocab_off, vocab_off + table.rows),
// else 0
void embed_rows(const qmat & table, int32_t vocab_off, const int32_t * d_tok, int32_t B, float scale,
                float * out, int32_t ldo, const uint32_t * grid, void * stream);

// ---- Fused P2P all-reduce + Gemma norms epilogue ----
struct reduce_args {
    int32_t D = 0;
    int32_t nseg = 1;              // 1, or 2 (MLP partial | MoE partial)
    const float * in0 = nullptr;   // [B, D] local partial of segment 0
    const float * in1 = nullptr;   // [B, D] local partial of segment 1 (or the MoE pairs below)
    const float * moe_y = nullptr; // [B * top_k, D] the pairs' weighted outputs (segment 1 when set)
    const int32_t * sel_e = nullptr;
    int32_t top_k = 0, e0 = 0, e_n = 0;
    const float * seg_w[2] = {nullptr, nullptr}; // each summed segment's RMSNorm weight (nullptr: identity)
    const float * sum_w = nullptr;               // the combined value's RMSNorm weight (nullptr: identity)
    float * x = nullptr;           // residual [B, D] (x = x + y, or x = y)
    bool residual = true;
    const float * out_scale = nullptr; // x *= *out_scale (layer_output_scale)
    float eps = 1e-6f;
    int32_t n_out = 0;             // outputs o_k = rms(x) * w_k * mul_k
    const float * out_w[3] = {nullptr, nullptr, nullptr};
    float out_mul[3] = {1.0f, 1.0f, 1.0f};
    float * out_f32[3] = {nullptr, nullptr, nullptr};
    uint8_t * out_q8[3] = {nullptr, nullptr, nullptr};
};
// p2p nullptr: one card (no exchange). B rows.
void fused_reduce(const p2p_card * p2p, const reduce_args & a, int32_t B, void * stream);

// ---- Attention ----
// Q/K/V prep: per head RMSNorm (Q: q_norm, K: k_norm, V: unweighted) and NeoX RoPE (Q, K) with the layer's base and
// optional proportional freq factors; K and V go to the FP16 cache at their positions (V = K raw when v_off < 0).
// kc == nullptr: Q only (shared-KV layers, the assistant).
struct prep_args {
    const float * qkv = nullptr; int32_t ld = 0;
    int32_t k_off = 0, v_off = -1;
    int32_t n_q = 0, n_kv = 0, hd = 0, n_rot = 0;
    float freq_base = 10000.0f;
    const float * rope_freqs = nullptr;
    const float * q_norm = nullptr; const float * k_norm = nullptr;
    float eps = 1e-6f;
    float * q_out = nullptr;
    uint16_t * kc = nullptr; uint16_t * vc = nullptr;
    int32_t cells = 0; bool ring = false;
    const int32_t * d_pos = nullptr; int32_t host_pos = 0; bool same_pos = false;
};
void qkv_prep(const prep_args & a, int32_t B, void * stream);

struct attn_args {
    const float * q = nullptr; int32_t ldq = 0;    // q[b * ldq + h * hd + d]
    const uint16_t * kc = nullptr; const uint16_t * vc = nullptr;
    int32_t cells = 0; bool ring = false;
    int32_t n_q = 0, n_kv = 0, hd = 0;
    const int32_t * d_pos = nullptr; int32_t host_pos = 0;
    bool same_pos = false;  // every row at the first position (the assistant's drafts)
    int32_t excl = 0;       // keys at q_pos - excl at most (1: the assistant reads the target's committed cells)
    int32_t n_swa = 0;      // 0: global; else keys > q_pos - n_swa
    float scale = 1.0f;
};
// decode / verify: n_split partials into part, then the combine writes f32 [B, n_q * hd] and q8a rows
void attention_decode(const attn_args & a, int32_t B, int32_t n_split, float * part, float * out, uint8_t * out_q8,
                      void * stream);
// prefill: one pass, normalized f32 rows (out[b * ldo + h * hd + d])
void attention_prefill(const attn_args & a, int32_t T, float * out, int32_t ldo, void * stream);

// ---- Head ----
// in-place soft cap (cap > 0: cap * tanh(x / cap)) and local argmax of logits [B, n] -> (vocab_off + i, value)
void argmax_softcap(float * logits, int32_t B, int32_t n, int32_t vocab_off, float cap,
                    int32_t * d_id, float * d_val, void * stream);
// the two cards' argmaxes of B rows combined (greater value, then lower id) into dst[b] on both cards; p2p nullptr:
// dst = d_id
void argmax_exchange(const p2p_card * p2p, const int32_t * d_id, const float * d_val, int32_t B, int32_t * dst,
                     void * stream);

// ---- MoE (expert-parallel: this card's experts [e0, e0 + e_n)) ----
// softmax over n_exp router logits, top_k, renormalized, times down_s[e]; then the tiles of this card's experts
// (tokens grouped by expert, at most tb <= k_moe_tb a tile, token order). tiles: [max_tiles][2 + 2 * k_moe_tb]
// (e_local, n, tok[k_moe_tb], pair slot[k_moe_tb]); *tiles_n their count. T * top_k <= k_prefill_chunk * k_top_k_max
void moe_route(const float * logits, int32_t T, int32_t n_exp, int32_t top_k, const float * down_s,
               int32_t e0, int32_t e_n, int32_t tb, int32_t max_tiles, int32_t * sel_e, float * sel_w,
               int32_t * tiles, int32_t * tiles_n, void * stream);
// grouped prefill routing: experts with cnt >= blas_min populate exp_cnt/exp_off/grp_tok/grp_slot; experts with
// 1 <= cnt < blas_min populate tiles/tiles_n. exp_cnt[e_n] stores *tiles_n (cold tile count).
void moe_route_grouped(const float * logits, int32_t T, int32_t n_exp, int32_t top_k, const float * down_s,
                       int32_t e0, int32_t e_n, int32_t tb, int32_t max_tiles, int32_t blas_min, int32_t * sel_e,
                       float * sel_w, int32_t * tiles, int32_t * tiles_n, int32_t * exp_cnt, int32_t * exp_off,
                       int32_t * grp_tok, int32_t * grp_slot, void * stream);
// grouped BLAS prefill for one hot local expert el with cnt tokens: gather x -> dequant gate+up -> BLAS ->
// GeGLU -> dequant down -> BLAS -> weighted scatter into moe_y
void moe_prefill_expert_blas(void * blas, const moe_gu & g, const moe_down & dn, int32_t el, int32_t cnt,
                             const float * x, const int32_t * grp_tok, const int32_t * grp_slot, const float * sel_w,
                             float * moe_y, uint16_t * w_f16, uint16_t * a_f16, float * a_scale, float * gu_buf,
                             float * y_tmp, const uint32_t * grid, void * stream);
// h = gelu(gate . x) * (up . x) for each tile's tokens, as q8a rows [tile][k_moe_tb][n_ff / 32]; nb: 1, 2, 4 or 8 (>= tb)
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
void gemm_f32(void * blas, const qmat & w, const float * x, float * y, int32_t T, void * stream);
// out[t * n + i] = gelu(gu[t * 2n + i]) * gu[t * 2n + n + i]
void geglu_rows(const float * gu, int32_t n, float * out, int32_t T, void * stream);

// ---- Small helpers ----
// dst[i] = src[row * ld + i] (row = *d_row when d_row != nullptr, else 0), i < n
void copy_row(float * dst, const float * src, const int32_t * d_row, int32_t ld, int32_t n, void * stream);

} // namespace fn::gemma4::kern
