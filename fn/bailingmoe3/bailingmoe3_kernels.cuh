#pragma once

// Host-callable GPU kernel launchers of fn/bailingmoe3/ (bailingmoe3_kernels.cu). AMD ROCm HIP (RDNA2 Wave32,
// gfx1030), NVIDIA CUDA sm_70+ and Pascal sm_61 (FNFL_PASCAL: every kernel stays within 48 KiB of shared memory).
// Every decode launcher takes its positions and tokens from device memory, so a captured graph replays them.

#include "fn/bailingmoe3/bailingmoe3_types.h"

#include <cstdint>

namespace fn::bailingmoe3::kern {

// ---- Dense GEMV (decode / verify, B = 1..k_max_b; B 6..8 share one 8-row kernel, rows past B unstored) ----
// y[b * ldy + r] = W[r] . x[b] for r < W.rows. Quantized W reads x_q8 (q8a rows, q8_ld blocks apart); F32 / F16 /
// BF16 W reads x_f32 (rows ldx floats apart). grid: the device IQ grid buffer (k_grid_words).
void gemv(const qmat & w, const float * x_f32, int32_t ldx, const uint8_t * x_q8, int32_t q8_ld, float * y,
          int32_t ldy, int32_t B, const uint32_t * grid, void * stream);

// the same over n_heads independent matrices (the MLA absorptions): head h reads W at w.data + h * w_hs bytes,
// x_f32 + h * x_hs floats / x_q8 + h * q8_hs blocks, and writes y + h * y_hs floats
void gemv_heads(const qmat & w, size_t w_hs, int32_t n_heads, const float * x_f32, int32_t ldx, int32_t x_hs,
                const uint8_t * x_q8, int32_t q8_ld, int32_t q8_hs, float * y, int32_t ldy, int32_t y_hs, int32_t B,
                const uint32_t * grid, void * stream);

// out[b * ldo + r] = swiglu(G[r] . x[b], U[r] . x[b]) with the layer's clamp (limit > 1e-6: up clamped to
// [-limit, limit], silu(gate) clamped above at limit; ggml's swiglu_clamp_* arrays); tmp ([B, rows]) when the formats
// differ
void gemv_swiglu(const qmat & wg, const qmat & wu, const float * x_f32, int32_t ldx, const uint8_t * x_q8,
                 int32_t q8_ld, float * out, int32_t ldo, float * tmp, int32_t B, float limit, const uint32_t * grid,
                 void * stream);

// x [B, K] (rows ldx apart) -> q8a rows of K / 32 blocks (rows q8_ld blocks apart)
void quantize_q8(const float * x, int32_t ldx, uint8_t * q8, int32_t B, int32_t K, void * stream);
// heads: x[b * ldx + h * x_hs + i] for i < K -> q8 blocks (b * n_heads + h) * K / 32 (one contiguous q8 row a b)
void quantize_q8_heads(const float * x, int32_t ldx, int32_t x_hs, int32_t n_heads, int32_t K, uint8_t * q8,
                       int32_t B, void * stream);

// ---- Embedding (the vocab rows this card owns; the all-reduce completes the rest) ----
void embed_rows(const qmat & table, int32_t vocab_off, const int32_t * d_tok, int32_t B, float * out, int32_t ldo,
                const uint32_t * grid, void * stream);

// ---- Fused P2P all-reduce + RMSNorm epilogue ----
struct reduce_args {
    int32_t D = 0;
    int32_t nseg = 1;              // 1, or 2 (dense / shared partial | routed pairs)
    const float * in0 = nullptr;   // [B, D] local partial of segment 0 (nullptr: zero)
    const float * in1 = nullptr;   // [B, D] local partial of segment 1 (or the MoE pairs below)
    const float * moe_y = nullptr; // [B * top_k, D] the pairs' weighted outputs (segment 1 when set)
    const int32_t * sel_e = nullptr;
    int32_t top_k = 0, e0 = 0, e_n = 0;
    float * x = nullptr;           // residual [B, D] (x = x + y, or x = y)
    bool residual = true;
    float eps = 1e-6f;
    int32_t n_out = 0;             // outputs o_k = rms(x) * w_k
    const float * out_w[2] = {nullptr, nullptr};
    float * out_f32[2] = {nullptr, nullptr};
    uint8_t * out_q8[2] = {nullptr, nullptr};
};
// p2p nullptr: one card (no exchange). B rows.
void fused_reduce(const p2p_card * p2p, const reduce_args & a, int32_t B, void * stream);

// ---- KDA (Kimi Delta Attention) ----
struct kda_args {
    const float * proj = nullptr; int32_t ld = 0; // [B, ld]: q ch | k ch | v ch | f ch | g ch | beta n_h
    int32_t n_h = 0, hd = 128, d_conv = 4;
    const float * conv_w  = nullptr; // [3 ch][d_conv]
    const float * dt_bias = nullptr; // [ch]
    const float * ssm_a   = nullptr; // [n_h]
    const float * ssm_norm = nullptr; // [hd]
    float gate_lb = -5.0f;
    float eps = 1e-6f;
    float * state = nullptr;  // [n_h][hd][hd] the layer's
    float * conv  = nullptr;  // [d_conv - 1][3 ch] the layer's
    // speculative (B >= 2 verify): the state and window stay, the rows' inputs go to the records
    bool speculative = false;
    float * rec_x = nullptr; float * rec_k = nullptr; float * rec_v = nullptr; float * rec_g = nullptr;
    float * rec_b = nullptr;
    // prefill checkpoint: the state and window after row snap (-1: before row 0; < -1: none) into ckpt_*
    int32_t snap = -2;
    float * ckpt_state = nullptr; float * ckpt_conv = nullptr;
    // scratch and output
    float * conv_o = nullptr; // [B, 3 ch]
    float * g = nullptr;      // [B, ch]
    float * beta = nullptr;   // [B, n_h]
    float * out = nullptr;    // [B, ch] gated RMSNorm output
    uint8_t * out_q8 = nullptr; // [B] q8 rows of out (ch / 32 blocks)
    float * prefill_ws = nullptr; // optional chunk-32 WY workspace (prefill only)
};
// the whole KDA mixer of B (decode / verify) or T (prefill) rows: conv1d + SiLU, L2 norms, gates, the recurrence,
// the gated output RMSNorm
void kda_forward(const kda_args & a, int32_t B, void * stream);

// replay *d_n_acc recorded rows of every KDA layer into the states and conv windows
void kda_commit(float * state, float * conv, const float * rec_x, const float * rec_k, const float * rec_v,
                const float * rec_g, const float * rec_b, const int32_t * d_n_acc, int32_t n_kda, int32_t n_h,
                int32_t hd, int32_t d_conv, void * stream);

// ---- MLA ----
// the compressed KV row of each b (RMSNorm(kv_a[0, kv_lora)) * kv_norm, RoPE(kv_a[kv_lora, +n_rot))) into the cache at
// its position, and the RoPE'd q_pe of each head into q_att[b][h][kv_lora ..]
struct mla_prep_args {
    const float * kv_a = nullptr; int32_t ld_kv = 0;  // kv_a[b * ld_kv + i]
    const float * q = nullptr; int32_t ld_q = 0;      // q[b * ld_q + h * qk_head + qk_nope + i] (the q_pe)
    int32_t qk_head = 192, qk_nope = 128;
    int32_t n_h = 0;
    const float * kv_norm = nullptr;
    float eps = 1e-6f;
    float freq_base = 10000.0f, freq_scale = 1.0f;
    uint16_t * cache = nullptr;
    float * q_att = nullptr; int32_t ld_qa = 0; // q_att[b * ld_qa + h * 576 + 512 + i]
    const int32_t * d_pos = nullptr; int32_t host_pos = 0;
};
void mla_prep(const mla_prep_args & a, int32_t B, void * stream);

struct mla_attn_args {
    const float * q = nullptr; int32_t ldq = 0; // q[b * ldq + h * 576 + d]
    const uint16_t * cache = nullptr;
    int32_t n_h = 0;
    const int32_t * d_pos = nullptr; int32_t host_pos = 0;
    float scale = 1.0f;
};
// decode / verify: k_mla_splits partials, then the latent rows out[b][h][512] (f32) and their q8 rows
void mla_attention_decode(const mla_attn_args & a, int32_t B, float * part, float * out, uint8_t * out_q8,
                          void * stream);
// prefill: one pass, normalized latent rows out[b * n_h * 512 + h * 512 + d]
void mla_attention_prefill(const mla_attn_args & a, int32_t T, float * out, void * stream);

// v[b][h][:] *= sigmoid(gate[b * ld_gate + h]) in place (hd values a head), and q8 rows of v
void head_gate(float * v, int32_t hd, int32_t n_h, const float * gate, int32_t ld_gate, uint8_t * q8, int32_t B,
               void * stream);

// ---- Head ----
// local argmax of logits [B, n] -> (vocab_off + i, value)
void argmax_rows(const float * logits, int32_t B, int32_t n, int32_t vocab_off, int32_t * d_id, float * d_val,
                 void * stream);
// the two cards' argmaxes combined (greater value, then lower id) into dst on both cards; p2p nullptr: dst = d_id
void argmax_exchange(const p2p_card * p2p, const int32_t * d_id, const float * d_val, int32_t B, int32_t * dst,
                     void * stream);

// ---- MoE (expert-parallel: this card's experts [e0, e0 + e_n)) ----
struct route_args {
    int32_t n_exp = 0, top_k = 0;
    int32_t gating = 2;              // 1 softmax, 2 sigmoid
    const float * probs_b = nullptr; // selection bias (nullptr: none)
    int32_t n_group = 1, n_group_used = 1;
    bool norm = true;
    float w_scale = 1.0f;
    int32_t e0 = 0, e_n = 0;
};
// gating, grouped top-k, weights; then the tiles of this card's experts (tokens grouped by expert, at most tb <=
// k_moe_tb a tile, token order). tiles: [max_tiles][2 + 2 * k_moe_tb]; *tiles_n their count
void moe_route(const float * logits, int32_t T, const route_args & r, int32_t tb, int32_t max_tiles, int32_t * sel_e,
               float * sel_w, int32_t * tiles, int32_t * tiles_n, void * stream);
void moe_route_grouped(const float * logits, int32_t T, const route_args & r, int32_t tb, int32_t max_tiles,
                       int32_t blas_min, int32_t * sel_e, float * sel_w, int32_t * tiles, int32_t * tiles_n,
                       int32_t * exp_cnt, int32_t * exp_off, int32_t * grp_tok, int32_t * grp_slot, void * stream);
void moe_prefill_expert_blas(void * blas, const moe_gu & g, const moe_down & dn, int32_t el, int32_t cnt,
                             const float * x, const int32_t * grp_tok, const int32_t * grp_slot, const float * sel_w,
                             float limit, float * moe_y, uint16_t * w_f16, uint16_t * a_f16, float * a_scale,
                             float * gu_buf, float * y_tmp, const uint32_t * grid, void * stream);
// h = swiglu_clamp(gate . x, up . x) for each tile's tokens, q8a rows [tile][k_moe_tb][n_ff / 32]; nb 1, 2, 4 or 8
// (>= tb). gf: f32 scratch [max_tiles][k_moe_tb][n_ff] used when the gate and up formats differ
void moe_gate_up(const moe_gu & g, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
                 const uint8_t * xq, int32_t q8_ld, uint8_t * hq, float * gf, float limit, const uint32_t * grid,
                 void * stream);
// y[slot * D + r] = sel_w[slot] * (down_e[r] . h)
void moe_down_run(const moe_down & dn, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
                  const uint8_t * hq, const float * sel_w, float * y, const uint32_t * grid, void * stream);

// ---- Prefill GEMM (dequant to FP16 + BLAS, F32 accumulate; activation rows scaled into the F16 range) ----
// y[t * ldy + r] = W[r] . x[t] for t < T
void gemm_prefill(void * blas, const qmat & w, const float * x, int32_t ldx, float * y, int32_t ldy, int32_t T,
                  uint16_t * w_f16, uint16_t * a_f16, float * a_scale, const uint32_t * grid, void * stream);
// per head (MLA absorptions): y[t * ldy + h * y_hs + r] = W_h[r] . x[t * ldx + h * x_hs ..]
void gemm_prefill_heads(void * blas, const qmat & w, size_t w_hs, int32_t n_heads, const float * x, int32_t ldx,
                        int32_t x_hs, float * y, int32_t ldy, int32_t y_hs, int32_t T, uint16_t * w_f16,
                        uint16_t * a_f16, float * a_scale, const uint32_t * grid, void * stream);
// F32 weights in F32 (the router): y[t * w.rows + r]
void gemm_f32(void * blas, const qmat & w, const float * x, int32_t ldx, float * y, int32_t T, void * stream);
// out[t * n + i] = swiglu_clamp(gu[t * 2n + i], gu[t * 2n + n + i])
void swiglu_rows(const float * gu, int32_t n, float * out, int32_t T, float limit, void * stream);

} // namespace fn::bailingmoe3::kern
