#pragma once

// Host-callable GPU kernel launchers for fn/muse_glimmer/ (implemented in muse_glimmer_kernels.cu).
// Supports AMD ROCm HIP (gfx1030+ Wave32) and NVIDIA CUDA (sm_70+ and Pascal sm_61).
// Every decode/verify launcher consumes device-resident token/position buffers so captured CUDA/HIP graphs
// replay cleanly across B = 1..16.

#include "fn/muse_glimmer/muse_glimmer_types.h"

#include <cstdint>

namespace fn::muse_glimmer::kern {

// ---- Dense quantized GEMV / small-B verify GEMM (B = 1..k_max_b = 16) ----
// y[b * ldy + r] = W[r] . x[b] for r < W.rows.
// Quantized formats read x_q8 (q8a_blk rows); F32 / F16 / BF16 read x_f32.
void gemv(const qmat & w, const float * x_f32, int32_t ldx, const uint8_t * x_q8, int32_t q8_ld,
          float * y, int32_t ldy, int32_t B, void * stream);

// Fused SwiGLU decode/verify (B = 1..16):
//   out_f32[b, r] = silu(W_gate[r] . x[b]) * (W_up[r] . x[b]), optionally quantized directly into out_q8.
// tmp_u ([B, rows]) is used when W_gate and W_up have different quant formats.
void gemv_swiglu(const qmat & wg, const qmat & wu, const float * x_f32, int32_t ldx,
                 const uint8_t * x_q8, int32_t q8_ld, float * out_f32, float * tmp_u,
                 uint8_t * out_q8, int32_t B, void * stream);

// Quantize F32 [B, K] (row stride ldx) -> q8a_blk rows of K / 32 blocks.
void quantize_q8(const float * x, int32_t ldx, uint8_t * q8, int32_t B, int32_t K, void * stream);

// ---- Embedding lookup & unweighted embd_norm ----
// Sharded GPU embedding gather: writes table[tok[b] - vocab_off] if owned, else 0.
void embed_rows(const qmat & table, int32_t vocab_off, const int32_t * d_tok, int32_t B,
                float * out, int32_t ldo, void * stream);

// ---- Fused TP all-reduce + dual-epsilon sandwich norm + residual + next pre-norm ----
// Implements:
//   1. TP all-reduce of local_in [B, D] (or pass-through when p2p == nullptr)
//   2. If do_post_norm: y = rms_norm(sum, post_w, post_eps)  (post_w == nullptr -> unweighted RMSNorm, e.g. embd_norm)
//   3. x = residual ? (x + y) : y
//   4. If out_f32 != nullptr || out_q8 != nullptr:
//        o = rms_norm(x, pre_w, pre_eps) -> write out_f32 and/or quantize into out_q8
struct reduce_args {
    int32_t       D            = 0;
    const float * local_in     = nullptr; // [B, D]
    bool          do_post_norm = true;
    const float * post_w       = nullptr; // [D] or nullptr for unweighted RMSNorm (embd_norm)
    float         post_eps     = k_post_norm_eps; // 1e-8f for post_attention_norm / post_ffw_norm
    float *       x            = nullptr; // [B, D] residual stream
    bool          residual     = true;
    const float * pre_w        = nullptr; // [D] next layer pre-norm or output_norm
    float         pre_eps      = 1e-5f;   // model rms_eps
    float *       out_f32      = nullptr; // [B, D] optional
    uint8_t *     out_q8       = nullptr; // [B, q8a_row_bytes(D)] optional
};
void fused_reduce(const p2p_card * p2p, const reduce_args & a, int32_t B, void * stream);

// Standalone RMSNorm + optional Q8 quant (used for prefill / host-embd / layer-0 fallback)
void rms_norm(const float * x, const float * w, float * out_f32, uint8_t * out_q8,
              int32_t B, int32_t D, float eps, void * stream);

// ---- Attention: HD=128 QK-norm + SWA-only NORM RoPE + Hybrid KV write ----
// Input layout per row b (stride ld):
//   Q    at offset 0                    (n_q  * 128)
//   K    at offset k_off                (n_kv * 128)
//   V    at offset v_off                (n_kv * 128)
//   Gate at offset g_off                (n_q  * 128)  (read later by attention combine / prefill FA2)
// Applies:
//   - Q: per-head RMSNorm(q_norm, eps) + NORM RoPE if has_rope + FWHT-128 if fmt == fwht_q4 -> q_out
//   - K: per-head RMSNorm(k_norm, eps) + NORM RoPE if has_rope + FWHT-128 if fmt == fwht_q4 -> k_cache (fmt)
//   - V: NO norm, NO RoPE + FWHT-128 if fmt == fwht_q4 -> v_cache (fmt)
struct prep_args {
    const float * qkvg      = nullptr;
    int32_t       ld        = 0;
    int32_t       k_off     = 0;
    int32_t       v_off     = 0;
    int32_t       n_q       = 0;
    int32_t       n_kv      = 0;
    int32_t       hd        = 128;
    bool          has_rope  = true;
    float         freq_base = 500000.0f;
    const float * q_norm    = nullptr;
    const float * k_norm    = nullptr;
    float         eps       = 1e-5f;
    float *       q_out     = nullptr; // [B, n_q * 128]
    uint8_t *     kc        = nullptr; // [n_kv, cells, row_bytes]
    uint8_t *     vc        = nullptr; // [n_kv, cells, row_bytes]
    kv_fmt        fmt       = kv_fmt::f16;
    int32_t       cells     = 0;
    bool          ring      = false;
    const int32_t * d_pos   = nullptr;
    int32_t       host_pos  = 0;
};
void qkv_prep(const prep_args & a, int32_t B, void * stream);

// ---- Grouped 16:1 GQA Split-KV Decode/Verify Attention + Fused Sigmoid Gate + Q8 Quant ----
struct attn_args {
    const float *   q        = nullptr; // [B, n_q * 128]
    const float *   gate     = nullptr; // [B, ld_gate] (gate slice starts at +g_off in qkvg)
    int32_t         ld_gate  = 0;
    const uint8_t * kc       = nullptr;
    const uint8_t * vc       = nullptr;
    kv_fmt          fmt      = kv_fmt::f16;
    int32_t         cells    = 0;
    bool            ring     = false;
    int32_t         n_q      = 0;
    int32_t         n_kv     = 0;
    int32_t         hd       = 128;
    const int32_t * d_pos    = nullptr;
    int32_t         host_pos = 0;
    int32_t         n_swa    = 0; // 0 = global causal; >0 = sliding window W
    float           scale    = 0.08838834764831844f; // 1 / sqrt(128)
};

// Decode/verify (B = 1..16): grouped split-KV (8 query rows share each 32-key KV tile in LDS/SMEM)
// + combine epilogue with inverse FWHT (when fwht_q4), fused sigmoid(gate) multiply, and Q8 quant.
void attention_decode(const attn_args & a, int32_t B, int32_t n_split,
                      float * part, float * out_f32, uint8_t * out_q8, void * stream);

// Prefill (T rows starting at host_pos): uses fn::fattn::launch_prefill<128, true, true> for FP16 KV,
// and grouped tile-dequant FA2 with fused sigmoid(gate) for Q8_0 / FWHT-Q4 Global KV.
void attention_prefill(const attn_args & a, int32_t T, float * out_f32, void * stream);

// ---- Output Head: logit_scale + tanh softcap + 16-row distributed argmax ----
// Applies logits[b, i] = softcap * tanh((logits[b, i] * logit_scale) / softcap) in-place (when softcap > 0),
// or logits[b, i] *= logit_scale, and finds per-row local argmax (d_id[b] = vocab_off + i, d_val[b]).
void logit_scale_softcap_argmax(float * logits, int32_t B, int32_t n, int32_t vocab_off,
                                float logit_scale, float softcap,
                                int32_t * d_id, float * d_val, void * stream);

// Distributed argmax exchange across TP=2 for B = 1..16 rows (p2p == nullptr copies d_id -> dst).
void argmax_exchange(const p2p_card * p2p, const int32_t * d_id, const float * d_val,
                     int32_t B, int32_t * dst, void * stream);

// ---- Prefill GEMM & SwiGLU ----
// y[t * ldy + r] = W[r] . x[t] via dequant-to-FP16 + fn::blas_prefill::gemm_f16_to_f32.
void gemm_prefill(void * blas, const qmat & w, const float * x, int32_t ldx,
                  float * y, int32_t ldy, int32_t T,
                  uint16_t * w_f16, uint16_t * a_f16, float * a_scale, void * stream);

// out[i] = silu(g[i]) * u[i]
void swiglu_f32(const float * g, const float * u, float * out, int32_t n_elems, void * stream);

// Utility: copy n_elems F32 on device
void copy_f32(float * dst, const float * src, int32_t n_elems, void * stream);

} // namespace fn::muse_glimmer::kern
