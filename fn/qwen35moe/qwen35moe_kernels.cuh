#pragma once

// Host-callable GPU kernel launchers for fn/qwen35moe/ (qwen35moe_kernels.cu). HIP (RDNA2 Wave32, gfx1030), CUDA
// sm_70+ and Pascal sm_61. Every decode launcher takes its positions and tokens from device memory, so a captured graph
// replays them. Every per-row decode kernel is batch-invariant: row b of a B-row call is bit-identical to a B = 1 call.

#include "fn/qwen35moe/qwen35moe_types.h"

#include <cstdint>

namespace fn::qwen35moe::kern {

// Token embedding lookup: tokens[0..B-1] -> out[B, D_card] (F32), any supported format
void embed_lookup(const qmat & embd, const int32_t * d_tokens, int32_t B, float * out, void * stream);

// All-gather embedding halves [B, D/2] across 2 cards -> [B, D] on both cards
void p2p_allgather_embed(const p2p_card & p2p, int32_t card_idx, const float * local_half,
                         float * full_out, int32_t B, int32_t D_card, void * stream);

// 2-card all-reduce: dst[i] = local[i] + peer[i] (or dst[i] += local[i] + peer[i])
void p2p_allreduce(const p2p_card & p2p, const float * local_in, float * dst,
                   int32_t n_elems, bool add_to_dst, void * stream);

// Single-card residual add: dst[i] += src[i]
void add_residual(float * dst, const float * src, int32_t n_elems, void * stream);

// RMSNorm: out[b, i] = x[b, i] * rsqrt(mean(x^2) + eps) * w[i]
void rms_norm(const float * x, const float * w, float * out, int32_t B, int32_t D, float eps, void * stream);

// RMSNorm + Q8_1 quantization in one pass (any B); also writes out_f32 if non-null
void rms_norm_q8(const float * x, const float * w, float * out_f32, uint8_t * x_q8,
                 int32_t B, int32_t D, float eps, void * stream);

// Standalone Q8_1 quantization of F32 [B, K] -> x_q8 (K a multiple of 32)
void quantize_q8(const float * x, uint8_t * x_q8, int32_t B, int32_t K, void * stream);

// MTP fusion: concat(rms_norm(embd, enorm), rms_norm(h, hnorm)) -> out_f32 [B, 2*D] (and optionally x_q8)
void mtp_norm_concat(const float * embd, const float * h, const float * enorm, const float * hnorm,
                     float * out_f32, uint8_t * out_q8, int32_t B, int32_t D, float eps, void * stream);

// Decode GEMV / small-B GEMM (B = 1..k_max_verify): y[B, M] = x[B, K] @ W^T. Q8_1 dp4a for quantized formats (any
// supported format: tuned kernels for Q4_0/IQ4_NL/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS, the generic sub-block decoder for the
// rest), F32 x for F32/F16/BF16.
void qgemv_decode(const qmat & w, const float * x_f32, const uint8_t * x_q8,
                  float * y, int32_t B, void * stream);

// Fused SwiGLU decode: out_f32 = silu(x @ gate^T) * (x @ up^T), then Q8_1 into out_q8 when non-null (tmp_u: [B, rows]
// scratch when the formats differ or have no fused kernel)
void qgemv_swiglu_decode(const qmat & w_gate, const qmat & w_up,
                         const float * x_f32, const uint8_t * x_q8,
                         float * out_f32, float * tmp_u, uint8_t * out_q8, int32_t B, void * stream);

// Prefill GEMM via dequant-to-FP16 + BLAS gemmEx (F32 accumulate): y[T, M] = x[T, K] @ W^T
void qgemm_prefill(void * blas, const qmat & w, const float * x_f32, float * y_f32,
                   uint16_t * w_f16, uint16_t * a_f16, int32_t T, void * stream);

// Prefill SwiGLU elementwise: out[i] = silu(g[i]) * u[i]
void swiglu_f32(const float * g, const float * u, float * out, int32_t n_elems, void * stream);

// ---- Full GQA attention (head_dim 256, partial NeoX RoPE, sigmoid output gate) ----

void attn_qkv_prep(const float * q_full, const float * k_in, const float * v_in,
                   const float * q_norm, const float * k_norm,
                   float * q_out, float * gate_out,
                   uint16_t * k_cache, uint16_t * v_cache,
                   const int32_t * d_pos, int32_t host_pos, bool use_dev_pos,
                   int32_t B, int32_t n_head, int32_t n_kv, int32_t head_dim,
                   int32_t n_rot, float rope_freq_base, float rms_eps, void * stream);

void attn_decode(const float * q, const float * gate,
                 const uint16_t * k_cache, const uint16_t * v_cache,
                 float * part, float * out,
                 const int32_t * d_pos, int32_t B,
                 int32_t n_head, int32_t n_kv, int32_t head_dim, void * stream);

void attn_prefill(const float * q, const float * gate,
                  const uint16_t * k_cache, const uint16_t * v_cache,
                  float * out, int32_t host_pos, int32_t T,
                  int32_t n_head, int32_t n_kv, int32_t head_dim, void * stream);

// ---- Gated DeltaNet ----

void gdn_decode(const float * qkv_in, const float * z_in, const float * alpha_in, const float * beta_in,
                const float * conv_w, const float * ssm_a, const float * ssm_dt_bias, const float * ssm_norm,
                float * gdn_state, float * gdn_conv,
                float * rec_k, float * rec_v, float * rec_gb, float * rec_conv,
                float * out, int32_t B, bool speculative,
                int32_t n_group, int32_t n_v_head, int32_t head_dim, int32_t d_conv,
                float rms_eps, void * stream);

void gdn_commit_all(float * gdn_state, float * gdn_conv,
                    const float * rec_k, const float * rec_v, const float * rec_gb, const float * rec_conv,
                    const int32_t * d_n_accept,
                    int32_t n_gdn, int32_t n_group, int32_t n_v_head, int32_t head_dim, int32_t d_conv,
                    void * stream);

void gdn_prefill(const float * qkv_in, const float * z_in, const float * alpha_in, const float * beta_in,
                 const float * conv_w, const float * ssm_a, const float * ssm_dt_bias, const float * ssm_norm,
                 float * gdn_state, float * gdn_conv, float * prefill_ws,
                 float * out, int32_t T,
                 int32_t n_group, int32_t n_v_head, int32_t head_dim, int32_t d_conv,
                 float rms_eps, void * stream);

// ---- MoE (one code path for decode B = 1..k_max_verify and prefill T <= k_prefill_chunk) ----

// F32 router (+ the shared expert's gate row): y[t * w.rows + r] = W[r] . x[t] in F32, t < T (batch-invariant)
void router_f32(const qmat & w, const float * x, float * y, int32_t T, void * stream);

// Softmax over n_exp logits (row stride n_exp + has_sh), top_k (ties: lower id), weights renormalized (norm: sum
// clamped >= 6.1035e-5) and scaled (scale != 1); sh_w[t] = sigmoid(logit[n_exp]) when has_sh. Then the tiles: the
// T * top_k pairs grouped by expert, nb (1, 2, 4 or 8) tokens a tile; *tiles_n their count (<= max_tiles).
void moe_route(const float * logits, int32_t T, int32_t n_exp, int32_t top_k, bool norm, float scale, bool has_sh,
               int32_t nb, int32_t max_tiles, int32_t * sel_e, float * sel_w, float * sh_w,
               int32_t * tiles, int32_t * tiles_n, void * stream);

// Grouped prefill routing: experts with cnt >= blas_min populate exp_cnt/exp_off/grp_tok/grp_slot; experts with
// 1 <= cnt < blas_min populate tiles/tiles_n. exp_cnt[n_exp] stores *tiles_n (cold tile count).
void moe_route_grouped(const float * logits, int32_t T, int32_t n_exp, int32_t top_k, bool norm, float scale,
                       bool has_sh, int32_t nb, int32_t max_tiles, int32_t blas_min, int32_t * sel_e, float * sel_w,
                       float * sh_w, int32_t * tiles, int32_t * tiles_n, int32_t * exp_cnt, int32_t * exp_off,
                       int32_t * grp_tok, int32_t * grp_slot, void * stream);

// Grouped BLAS prefill for one hot expert e with cnt tokens: gather x -> dequant gate+up -> BLAS ->
// SwiGLU -> dequant down -> BLAS -> unweighted scatter into moe_y
void moe_prefill_expert_blas(void * blas, const qexp & gate, const qexp & up, const qexp & down, int32_t e,
                             int32_t cnt, const float * x_f32, const int32_t * grp_tok, const int32_t * grp_slot,
                             float * moe_y, uint16_t * w_f16, uint16_t * a_f16, float * gu_buf, float * y_tmp,
                             void * stream);

// h[slot * n_ff + r] = silu(gate_e[r] . x[tok]) * (up_e[r] . x[tok]) for every tile token (x_q8: [T][D] Q8_1 rows)
void moe_gate_up(const qexp & gate, const qexp & up, const int32_t * tiles, const int32_t * tiles_n,
                 int32_t max_tiles, int32_t nb, const uint8_t * x_q8, float * h, void * stream);

// y[slot * D + r] = down_e[r] . h[slot] (h_q8: [slots][n_ff] Q8_1 rows)
void moe_down(const qexp & down, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
              const uint8_t * h_q8, float * y, void * stream);

// partial[t * D + r] = (has_sh ? sh_w[t] * partial[t * D + r] : 0) + sum_j sel_w[t * top_k + j] * y[(t * top_k + j) * D + r]
void moe_combine(const float * y, const float * sel_w, const float * sh_w, float * partial,
                 int32_t T, int32_t top_k, int32_t D, bool has_sh, void * stream);

// ---- Head / helpers ----

// Local argmax over logits[B, vocab_n] -> d_id[B] (global ID via vocab_off or subset_ids), d_val[B]
void logits_argmax(const float * logits, int32_t B, int32_t vocab_n,
                   int32_t vocab_off, const int32_t * subset_ids,
                   int32_t * d_id, float * d_val, void * stream);

void copy_f32(float * dst, const float * src, int32_t n_elems, void * stream);

} // namespace fn::qwen35moe::kern
