// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#pragma once

// Phase 3B: Fused Depth-3 MTP Speculative Decoding & Bit-Exact B=4 Trunk Verification Kernels (sm_70).

#include "fn/nemochonk/nemochonk_types.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace fn::nemochonk {

// 1. MTP input fusion: concat(RMSNorm(tok_embd[tok], enorm), RMSNorm(h_in, hnorm)) -> eh_out [2*D]
void launch_mtp_enorm_hnorm_concat_dev(
    const BlockQ8_0 * tok_embd,
    const int32_t * d_mtp_args,       // [0]=token_id, [1]=pos
    const float * h_in,               // [D]
    const float * enorm_w,            // [D]
    const float * hnorm_w,            // [D]
    float * eh_out,                   // [2*D]
    int D, float rms_eps, cudaStream_t stream);

// Batched MTP input fusion for prompt prefill:
// For token b=0..B-1: e = (embd_f32 ? embd_f32[b*D..] : tok_embd[d_tokens[b]]), h = (b==0 ? pending_h : h_trunk[(b-1)*D])
void launch_mtp_enorm_hnorm_concat_batch(
    const BlockQ8_0 * tok_embd,
    const int32_t * d_tokens,         // [B]
    const float * pending_h,          // [D]
    const float * h_trunk_batch,      // [B, D]
    const float * enorm_w,            // [D]
    const float * hnorm_w,            // [D]
    float * eh_out_batch,             // [B, 2*D]
    int B, int D, float rms_eps, cudaStream_t stream,
    const float * embd_f32 = nullptr);

// Standard single-vector / batched RMSNorm & residual add
void launch_rmsnorm_f32(
    const float * x, const float * w, float * out, int D, float rms_eps, cudaStream_t stream);

void launch_rmsnorm_batch_f32(
    const float * x, const float * w, float * out, int B, int D, float rms_eps, cudaStream_t stream);

void launch_vec_add2_f32(
    const float * a, const float * b, float * out, int64_t n, cudaStream_t stream);

// 2. Bit-exact B=4 Repacked Q8_0 GEMM (reads weights ONCE, identical Q8_1/__dp4a math to B=1 GEMV!)
void launch_q8_0_repacked_gemm4_f32(
    const uint4 * qs2, const uint16_t * d_f16,
    const float * x_batch,            // [4, K]
    float * y_batch,                  // [4, N]
    int N, int K, float relu_clamp, bool accumulate, cudaStream_t stream);

// Bit-exact B=4 FP16 Router GEMM + Top-K (reads W_gate_f16 ONCE for all 4 tokens!)
void launch_moe_route4_f16(
    const half * W_gate_f16,          // [n_expert, D]
    const float * x_batch,            // [4, D]
    const float * bias,               // [n_expert]
    float * logits_batch,             // [4, n_expert]
    int32_t * topk_ids_batch,         // [4, top_k]
    float * topk_w_batch,             // [4, top_k]
    int D, int n_expert, int top_k, float weights_scale, bool router_bias_on_logits,
    cudaStream_t stream);

// Bit-exact B=4 LM Head Vocab Argmax (reads output_local ONCE for all 4 tokens!)
void launch_q8_0_repacked_vocab_argmax4(
    const uint4 * qs2, const uint16_t * d_f16,
    const float * x_batch,            // [4, K]
    float * block_vals,               // [4, 512]
    int32_t * block_ids,              // [4, 512]
    float * out_vals,                 // [4]
    int32_t * out_ids,                // [4]
    int V_local, int K, int vocab_offset, cudaStream_t stream);

// 3. Bit-exact B=4 GDP Verify + Per-Step State Snapshots (for O(1) lossless commit on acceptance a in 0..3!)
void launch_gdp_verify4_f32(
    const float * proj_batch,         // [4, 9264]
    float * conv_state,               // [8448, 3] (updated to post-step 3)
    float * conv_snaps,               // [3, 8448, 3] (post-step 0, 1, 2; step 3 is live conv_state)
    const float * conv_w,             // [8448, 4]
    float * mixed_batch,              // [4, 8448]
    const float * dt_bias,            // [12]
    const float * ssm_a,              // [12]
    const float * ssm_norm,           // [768]
    float * ssm_state,                // [12, 64, 128] (updated to post-step 3)
    float * ssm_snaps,                // [3, 12, 64, 128] (post-step 0, 1, 2; step 3 is live ssm_state)
    float * out_batch,                // [4, 768]
    int n_heads, float rms_eps, cudaStream_t stream);

// Commit exact snapshot accept_idx (0..3) back into conv_state & ssm_state (no-op if accept_idx == 3!)
void launch_gdp_commit_snapshot(
    const float * conv_snaps, float * conv_state,
    const float * ssm_snaps,  float * ssm_state,
    int accept_idx, int conv_floats, int ssm_floats, cudaStream_t stream);

// 4. Graph-capturable B=4 Embed, KV Append, Dense & Sparse DSA Verify (reads pos0 = d_verify_args[4])
void launch_q8_0_embed_lookup4_dev(
    const BlockQ8_0 * tok_embd,
    const int32_t * d_verify_args,    // [0..3]=tok0..3, [4]=pos0
    float * out_batch,                // [4, D]
    int D, cudaStream_t stream);

void launch_kv_cache_append4_f16_dev(
    const float * dsa_proj_batch,     // [4, n_head_local * 256 + 640]
    const float * idx_k_batch,        // [4, 128]
    half * k_cache, half * v_cache, half * idx_k_cache,
    const int32_t * d_verify_args,    // [4]=pos0
    int d_head, int d_idx, cudaStream_t stream, int n_head_local = 8);

// Two-stage verify4 MQA uses per-device static scratch (B=4, max_attend <= 2048);
// callers must serialize launches on one stream per device.
void launch_nope_mqa_verify4_dense_dev(
    const float * dsa_proj_batch,     // [4, 2688]
    const half * k_cache, const half * v_cache,
    const int32_t * d_verify_args,    // [4]=pos0
    float * out_batch,                // [4, H_loc * 256]
    int n_head_local, int d_head, cudaStream_t stream);

void launch_idx_scores_topk4_dev(
    const float * idx_q_batch, const float * idx_w_batch,
    const half * idx_k_cache, float * scores_batch, int32_t * topk_batch,
    uint32_t * d_topk_scratch, const int32_t * d_verify_args,
    int n_idx_heads, int d_idx, int top_k, int max_ctx, cudaStream_t stream);

// Two-stage verify4 sparse MQA uses per-device static scratch (B=4, top_k <= 2048);
// callers must serialize launches on one stream per device.
void launch_nope_mqa_verify4_sparse_dev(
    const float * dsa_proj_batch, const half * k_cache, const half * v_cache,
    const int32_t * topk_batch, const int32_t * d_verify_args,
    float * out_batch, int n_head_local, int d_head, int top_k, cudaStream_t stream);

void launch_dsa_verify4_sparse_dev(
    const float * dsa_proj_batch,     // [4, 2688]
    const float * idx_q_batch,        // [4, 512]
    const float * idx_w_batch,        // [4, 4]
    const half * k_cache, const half * v_cache, const half * idx_k_cache,
    float * scores_batch,             // [4, max_ctx]
    int32_t * topk_batch,             // [4, 2048]
    uint32_t * d_topk_scratch,
    const int32_t * d_verify_args,    // [4]=pos0
    float * out_batch,                // [4, H_loc * 256]
    int n_head_local, int d_head, int n_idx_heads, int d_idx, int top_k, int max_ctx,
    cudaStream_t stream);

// 5. Graph-capturable 4-token P2P greedy sync (4 (val, id) pairs in one 1-block kernel!)
void launch_p2p_greedy_sync4(
    float * local_vals, int32_t * local_ids,
    uint32_t * peer_recv_slot, uint32_t * own_recv_slot,
    cudaStream_t stream);


void launch_quant_q8_1_batch4(
    const float * x,       // [4, K]
    BlockQ8_1 * qx,        // [4, K/32]
    int K,
    cudaStream_t stream);

void launch_q8_0_repacked_gemm4_preq_f32(
    const uint4 * W_qs2,
    const uint16_t * W_d,
    const BlockQ8_1 * qx,  // [4, K/32] pre-quantized!
    float * y,             // [4, N]
    int N, int K,
    float relu_clamp,
    bool accum,
    cudaStream_t stream);

void launch_q8_0_repacked_vocab_argmax4_preq(
    const uint4 * W_qs2,
    const uint16_t * W_d,
    const BlockQ8_1 * qx,  // [4, K/32]
    float * block_vals,
    int32_t * block_ids,
    float * out_vals,
    int32_t * out_ids,
    int V_local, int K, int vocab_offset,
    cudaStream_t stream);

void launch_mxfp4_grouped_moe_verify4(
    const uint4 * up_qs, const uint8_t * up_e,
    const uint4 * dn_qs, const uint8_t * dn_e,
    const float * lat_in,
    const int32_t * exp_off, const int32_t * sort_tok,
    const int32_t * sort_slot, const float * sort_w,
    BlockQ8_1 * qx, BlockQ8_1 * qh,
    float * partials, float * out,
    int top_k, int n_expert, int D_lat, int F_loc,
    float relu_clamp, cudaStream_t stream,
    const uint8_t * const * exp_ptrs = nullptr);

} // namespace fn::nemochonk
