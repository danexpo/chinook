#pragma once

// Host-callable GPU kernel launchers for fn/qwen35/ (implemented in qwen35_kernels.cu).

#include "fn/kv/rope_scaling.cuh"
#include "fn/qwen35/qwen35_types.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace fn::qwen35::kern {

// ---- Opt-in KV format and RoPE scaling (default: FP16 KV + standard NeoX RoPE, the original kernels) ----
// CHINOOK_QWEN35_KV_FMT  = fp16 (default) | fwht_q4 | fwht_q3
// CHINOOK_ROPE_SCALE     = none (default) | yarn | ntk | dca
// CHINOOK_ROPE_FACTOR    = <float> (yarn / ntk extension factor, default 1)
// CHINOOK_ROPE_ORIG_CTX  = <int> (pretrained context, default the GGUF context_length)
// CHINOOK_ROPE_BETA_FAST / CHINOOK_ROPE_BETA_SLOW (YaRN, default 32 / 1)
// CHINOOK_ROPE_DCA_CHUNK / CHINOOK_ROPE_DCA_LOCAL (DCA chunk_size, default orig ctx; local_size, default chunk / 8)
enum class kv_fmt : int32_t { f16 = 0, fwht_q4 = 1, fwht_q3 = 2 };

struct attn_cfg {
    kv_fmt           fmt         = kv_fmt::f16;
    fn::kv::rope_cfg rope;
    bool             legacy_fp16 = false; // diagnostic fallback to pre-warp attn_decode_split_kernel
    bool is_default() const { return fmt == kv_fmt::f16 && rope.mode == fn::kv::rope_none; }
};

// Optional CLI overrides passed from llama-server (--fnfl-kv-format, --fnfl-rope-*). Non-empty / positive fields take
// precedence over the CHINOOK_* environment variables; unset fields fall back to env then defaults.
struct attn_cli_overrides {
    std::string kv_format;
    std::string rope_scale;
    float       rope_factor    = 0.0f; // >0 overrides CHINOOK_ROPE_FACTOR
    int32_t     rope_orig_ctx  = 0;    // >0 overrides CHINOOK_ROPE_ORIG_CTX
    int32_t     rope_dca_chunk = 0;    // >0 overrides CHINOOK_ROPE_DCA_CHUNK
    int32_t     rope_dca_local = -1;   // >=0 overrides CHINOOK_ROPE_DCA_LOCAL
};

// Reads CLI overrides (when non-null) and CHINOOK_* env switches for this model. false + err on an invalid value.
// Implemented in qwen35_loader.cpp.
bool attn_cfg_from_env(const hparams & hp, attn_cfg & cfg, std::string & err,
                       const attn_cli_overrides * cli = nullptr);
std::string attn_cfg_describe(const attn_cfg & cfg);

// Bytes of one [n_kv] head row of the KV cache in format fmt (FP16: 2 head_dim)
int32_t kv_row_bytes(kv_fmt fmt, int32_t head_dim);
// uint16_t elements between consecutive KV layers of a cache of n_ctx positions (the caches stay uint16_t *)
size_t kv_layer_u16(kv_fmt fmt, int32_t n_ctx, int32_t n_kv, int32_t head_dim);

// Token embedding lookup: tokens[0..B-1] -> out[B, D_card] (F32). Bit-identical to host::dequant_row()
// (qwen35_host_embd.h), which replaces it when token_embd lives in host RAM.
void embed_lookup(const qmat & embd, const int32_t * d_tokens, int32_t B, float * out, void * stream);

// All-gather embedding halves [B, D/2] across 2 cards -> [B, D] on both cards
void p2p_allgather_embed(const p2p_card & p2p, int32_t card_idx, const float * local_half,
                         float * full_out, int32_t B, int32_t D_card, void * stream);

// 2-card PCIe P2P / NVLink all-reduce: dst[i] = local_src[i] + peer_src[i] (or dst[i] += local_src[i] + peer_src[i])
void p2p_allreduce(const p2p_card & p2p, const float * local_in, float * dst,
                   int32_t n_elems, bool add_to_dst, void * stream);

// Single-card residual add: dst[i] += src[i]
void add_residual(float * dst, const float * src, int32_t n_elems, void * stream);

// RMSNorm: out[b, i] = x[b, i] * rsqrt(mean(x^2) + eps) * w[i]
void rms_norm(const float * x, const float * w, float * out, int32_t B, int32_t D, float eps, void * stream);

// RMSNorm + Q8_1 quantization in one fused pass for decode dp4a GEMV (B <= k_max_verify); also writes out_f32 if non-null
void rms_norm_q8(const float * x, const float * w, float * out_f32, uint8_t * x_q8,
                 int32_t B, int32_t D, float eps, void * stream);

// Standalone Q8_1 quantization of F32 [B, K] -> x_q8
void quantize_q8(const float * x, uint8_t * x_q8, int32_t B, int32_t K, void * stream);

// MTP fusion: concat(rms_norm(embd, enorm), rms_norm(h, hnorm)) -> out_f32 [B, 2*D] (and optionally x_q8)
void mtp_norm_concat(const float * embd, const float * h, const float * enorm, const float * hnorm,
                     float * out_f32, uint8_t * out_q8, int32_t B, int32_t D, float eps, void * stream);

// Quantized decode GEMV/small-B GEMM (B = 1..k_max_verify): y[B, M] = x[B, K] @ W^T
// Uses Q8_1 dp4a for quantized formats, F32 for BF16/F32. Batch-invariant per row.
void qgemv_decode(const qmat & w, const float * x_f32, const uint8_t * x_q8,
                  float * y, int32_t B, void * stream);

// Fused SwiGLU decode: out_q8 = Q8_1(silu(x @ gate^T) * (x @ up^T)) (uses tmp_u if gate/up formats differ)
void qgemv_swiglu_decode(const qmat & w_gate, const qmat & w_up,
                         const float * x_f32, const uint8_t * x_q8,
                         float * out_f32, float * tmp_u, uint8_t * out_q8, int32_t B, void * stream);

// Prefill GEMM via dequant-to-FP16 + hipBLAS/cuBLAS gemmEx (COMPUTE_32F): y[T, M] = x[T, K] @ W^T
void qgemm_prefill(void * blas, const qmat & w, const float * x_f32, float * y_f32,
                   uint16_t * w_f16, uint16_t * a_f16, int32_t T, void * stream);

// Prefill SwiGLU elementwise: out[i] = silu(g[i]) * u[i]
void swiglu_f32(const float * g, const float * u, float * out, int32_t n_elems, void * stream);

// ---- Full GQA Attention (12 Q / 2 KV per card on 27B TP=2, head_dim=256, n_rot=64, output sigmoid gate) ----

// Split interleaved q_full [B, n_head * 2 * head_dim] -> q_buf & gate_buf, apply QK-norm + partial NeoX RoPE,
// and write K, V into FP16 KV cache at positions [pos .. pos + B - 1] (pos read from d_pos when use_dev_pos).
// cfg (opt-in): fwht_q4 / fwht_q3 rotate Q, K (after RoPE) and V by the FWHT and store packed K, V rows; a RoPE mode
// scales the rotation (dca: K at its in-chunk position, Q left un-RoPE'd for attn_decode / attn_prefill to rotate).
void attn_qkv_prep(const float * q_full, const float * k_in, const float * v_in,
                   const float * q_norm, const float * k_norm,
                   float * q_out, float * gate_out,
                   uint16_t * k_cache, uint16_t * v_cache,
                   const int32_t * d_pos, int32_t host_pos, bool use_dev_pos,
                   int32_t B, int32_t n_head, int32_t n_kv, int32_t head_dim,
                   int32_t n_rot, float rope_freq_base, float rms_eps, void * stream,
                   const attn_cfg & cfg = attn_cfg{});

// Decode/Verify Split-KV FlashDecoding GQA with causal mask k <= pos + b and fused sigmoid(gate) multiply.
// cfg (opt-in): packed KV rows via attn_decode_split_fwht_q4_kernel and an inverse FWHT of the reduced output;
// dca: the three-rotation DCA query (n_rot / rope_freq_base are only read then).
void attn_decode(const float * q, const float * gate,
                 const uint16_t * k_cache, const uint16_t * v_cache,
                 float * part, float * out,
                 const int32_t * d_pos, int32_t B,
                 int32_t n_head, int32_t n_kv, int32_t head_dim, void * stream,
                 const attn_cfg & cfg = attn_cfg{}, int32_t n_rot = 0, float rope_freq_base = 0.0f);

// Prefill causal FlashAttention GQA for T prompt tokens starting at host_pos, with fused sigmoid(gate) multiply.
// cfg (opt-in): packed KV tiles dequantized into the shared-memory tile and an inverse FWHT of each output row; dca:
// the split-KV decode kernel over the T rows in batches of 2 k_max_verify (part: attn_part, sized for that).
void attn_prefill(const float * q, const float * gate,
                  const uint16_t * k_cache, const uint16_t * v_cache,
                  float * out, int32_t host_pos, int32_t T,
                  int32_t n_head, int32_t n_kv, int32_t head_dim, void * stream,
                  const attn_cfg & cfg = attn_cfg{}, float * part = nullptr, int32_t n_rot = 0,
                  float rope_freq_base = 0.0f);

// ---- Gated Delta Net (GDN: 4-tap conv1d + SiLU + L2-norm + DeltaNet + gated RMSNorm) ----

// Decode/Verify GDN for B = 1..k_max_verify tokens (rec_* hold k_max_verify rows per layer).
// When speculative == true, does NOT mutate gdn_state / gdn_conv in place; writes records to rec_* for gdn_commit!
// When speculative == false (B == 1 commit), updates gdn_state & gdn_conv directly.
void gdn_decode(const float * qkv_in, const float * z_in, const float * alpha_in, const float * beta_in,
                const float * conv_w, const float * ssm_a, const float * ssm_dt_bias, const float * ssm_norm,
                float * gdn_state, float * gdn_conv,
                float * rec_k, float * rec_v, float * rec_gb, float * rec_conv,
                float * out, int32_t B, bool speculative,
                int32_t n_group, int32_t n_v_head, int32_t head_dim, int32_t d_conv,
                float rms_eps, void * stream);

// Commit n_accept (1..k_max_verify, read from *d_n_accept) speculative GDN steps across ALL n_gdn layers in one launch!
void gdn_commit_all(float * gdn_state, float * gdn_conv,
                    const float * rec_k, const float * rec_v, const float * rec_gb, const float * rec_conv,
                    const int32_t * d_n_accept,
                    int32_t n_gdn, int32_t n_group, int32_t n_v_head, int32_t head_dim, int32_t d_conv,
                    void * stream);

// Prefill GDN for T prompt tokens (in-place update of gdn_state & gdn_conv; uses 2D-tiled conv1d and chunk-32 WY
// recurrence when T >= 32 and prefill_ws != nullptr, falling back to serial recurrence for short T < 32).
void gdn_prefill(const float * qkv_in, const float * z_in, const float * alpha_in, const float * beta_in,
                 const float * conv_w, const float * ssm_a, const float * ssm_dt_bias, const float * ssm_norm,
                 float * gdn_state, float * gdn_conv, float * prefill_ws,
                 float * out, int32_t T,
                 int32_t n_group, int32_t n_v_head, int32_t head_dim, int32_t d_conv,
                 float rms_eps, void * stream);

// Local argmax over logits[B, vocab_n] -> d_id[B] (global ID via vocab_off or subset_ids), d_val[B]
void logits_argmax(const float * logits, int32_t B, int32_t vocab_n,
                   int32_t vocab_off, const int32_t * subset_ids,
                   int32_t * d_id, float * d_val, void * stream);

// Utility: copy one row of [B, D] to [1, D] on device (for chaining h_nextn into MTP)
void copy_f32(float * dst, const float * src, int32_t n_elems, void * stream);

} // namespace fn::qwen35::kern
