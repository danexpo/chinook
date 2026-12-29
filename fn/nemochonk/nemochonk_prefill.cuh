// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#pragma once

#include "fn/nemochonk/nemochonk_types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace fn::nemochonk {

// 1. Batched embed + HC init + HC read/rmsnorm + HC write + RMSNorm + LayerNorm + SoftReLU^2
void launch_q8_0_embed_lookup_batch(
    const BlockQ8_0 * tok_embd, const int32_t * d_tokens, float * out, int B, int D, cudaStream_t stream);

void launch_hc_init_streams_batch(
    const float * x, float * streams, int B, int D, cudaStream_t stream);

void launch_hc_read_rmsnorm_batch(
    const float * streams, const float * hc_read, const float * norm_w,
    float * out, int B, int D, float eps, cudaStream_t stream);

void launch_hc_write_batch(
    float * streams, const float * hc_mix, const float * hc_write,
    const float * y, int B, int D, cudaStream_t stream);

void launch_rmsnorm_batch(
    const float * x, const float * w, float * out, int B, int D, float eps, cudaStream_t stream);

void launch_layernorm_batch(
    const float * x, const float * w, const float * b, float * out, int B, int D, float eps, cudaStream_t stream);

void launch_layernorm_strided_batch(
    const float * x, int x_stride, int x_offset, const float * w, const float * b, float * out, int B, int D, float eps, cudaStream_t stream);

void launch_soft_relu_sqr_inplace(
    float * x, int64_t n, float clamp, cudaStream_t stream);

void launch_f32_to_f16_batch(
    const float * src, half * dst, int64_t n, cudaStream_t stream);

// 2. Streaming Repacked Q8_0 -> FP16 dequantizer for Volta Tensor Core cublasGemmEx
//    Converts W [N, K] (nb = K/32 blocks/row) from RepackedQ8_0 (uint4 qs2 + uint16_t d) to row-major half [N, K].
void launch_dequant_q8_0_repacked_to_f16(
    const uint4 * qs2, const uint16_t * d_f16, half * dst_f16, int N, int K, cudaStream_t stream);

// 3. Batched router top-k over B tokens (logits [B, n_expert] -> topk_ids [B, top_k], topk_w [B, top_k])
void launch_router_topk_batch(
    const float * logits, const float * bias,
    int32_t * topk_ids, float * topk_w,
    int B, int n_expert, int top_k, float weights_scale, bool router_bias_on_logits, cudaStream_t stream);

// 4. Expert-grouped MXFP4 LatentMoE prefill (each active expert weight read ONCE across all assigned tokens in chunk!)
//    Groups [B * top_k] assignments by expert_id [0..n_expert), then runs multi-token MXFP4 up+act+Q8_1 and down+accum.
void launch_moe_group_by_expert(
    const int32_t * topk_ids, const float * topk_w,
    int32_t * exp_offsets, int32_t * sorted_tok, int32_t * sorted_slot,
    float * sorted_w, int32_t * active_exps, int32_t * d_n_active,
    int B, int top_k, int n_expert, cudaStream_t stream);

bool prealloc_prefill_scratch(int max_b, int top_k, int n_expert, int D_lat, int n_gdp_heads);

// Accumulate per-expert token counts from a single prefill chunk's prefix-sum offsets into accum_counts[n_expert].
void launch_accum_pf_exp_counts(const int32_t * exp_offsets, int32_t * accum_counts, int n_expert, cudaStream_t stream);

void launch_mxfp4_grouped_moe_prefill(
    const uint4 * up_qs, const uint8_t * up_e,
    const uint4 * dn_qs, const uint8_t * dn_e,
    const float * latent_batch,       // [B, D_lat=768]
    const int32_t * exp_offsets,      // [n_expert + 1]
    const int32_t * sorted_tok,       // [B * top_k]
    const int32_t * sorted_slot,      // [B * top_k] (k in 0..top_k-1)
    const float * sorted_w,           // [B * top_k]
    const int32_t * active_exps,      // [n_expert]
    BlockQ8_1 * qx_batch,             // [B, D_lat/32]
    BlockQ8_1 * qh_sorted,            // [B * top_k, F_exp/32]
    float * partials_batch,           // [B * top_k, D_lat] (deterministic reduce)
    float * out_batch,                // [B, D_lat]
    int B, int top_k, int n_expert, int D_lat, int F_exp, float relu_clamp, cudaStream_t stream,
    const uint8_t * const * exp_ptrs = nullptr);

// 5. Batched 3-step Householder GDP prefill:
//    In-register 64x128 state across all B tokens (loads S once at t=0, stores once at t=B-1!)
void launch_mxfp4_grouped_moe_prefill_wmma(
        const uint4 * up_qs, const uint8_t * up_e,
        const uint4 * dn_qs, const uint8_t * dn_e,
        const float * latent_batch,
        const int32_t * exp_offsets, const int32_t * sorted_tok, const int32_t * sorted_slot,
        const float * sorted_w,
        half * h_sorted_f16, float * partials_batch, float * out_batch,
        int B, int top_k, int n_expert, int D_lat, int F_exp, float relu_clamp, cudaStream_t stream,
        const uint8_t * const * exp_ptrs = nullptr);

void launch_mxfp4_grouped_moe_prefill_mma(
        const uint4 * up_qs, const uint8_t * up_e,
        const uint4 * dn_qs, const uint8_t * dn_e,
        const float * latent_batch,
        const int32_t * exp_offsets, const int32_t * sorted_tok, const int32_t * sorted_slot,
        const float * sorted_w,
        half * h_sorted_f16, float * partials_batch, float * out_batch,
        int B, int top_k, int n_expert, int D_lat, int F_exp, float relu_clamp, cudaStream_t stream,
        const uint8_t * const * exp_ptrs = nullptr);

void launch_gdp_prefill_f32(
    const float * proj_batch,         // [B, 9264]: QKV(8448)+G(768)+alpha(12)+beta(36)
    float * conv_state,               // [8448, 3] (in-place updated to end of chunk)
    const float * conv_w,             // [8448, 4]
    float * mixed_batch,              // [B, 8448] scratch
    const float * dt_bias,            // [12]
    const float * ssm_a,              // [12]
    const float * ssm_norm,           // [768]
    float * ssm_state,                // [12, 64, 128] (in-place updated to end of chunk)
    float * out_batch,                // [B, 768]
    int B, int n_heads, float rms_eps, cudaStream_t stream);

// 6. Batched causal NoPE MQA + Lightning Indexer DSA prefill
void launch_kv_cache_append_f16_batch(
    const float * dsa_proj_batch,     // [B, n_head_local * 256 + 640]: Q + K(256) + V(256) + idx_k_raw(128)
    const float * idx_k_batch,        // [B, 128] (post-layernorm)
    half * k_cache, half * v_cache, half * idx_k_cache,
    int pos0, int B, int d_head, int d_idx, cudaStream_t stream, int n_head_local = 8);

void launch_nope_mqa_prefill_dense(
    const float * dsa_proj_batch,     // [B, 2688] (reads Q at offset 0 of each row)
    const half * k_cache, const half * v_cache,
    float * out_batch,                // [B, H_loc * 256]
    int pos0, int B, int n_head_local, int d_head, cudaStream_t stream);

constexpr int PF_IDX_CHUNK = 128;

void launch_idx_scores_topk_prefill(
        const float * idx_q_batch, const float * idx_w_batch,
        const half * idx_k_cache, float * scores_batch, int32_t * topk_batch,
        int pos0, int B, int n_idx_heads, int d_idx, int top_k, int max_kv, cudaStream_t stream);

void launch_nope_mqa_prefill_sparse(
        const float * dsa_proj_batch, const half * k_cache, const half * v_cache,
        const int32_t * topk_batch, float * out_batch,
        int pos0, int B, int n_head_local, int d_head, int q_stride, int top_k, cudaStream_t stream);

void launch_dsa_prefill_sparse(
    const float * dsa_proj_batch,     // [B, q_stride] (Q at offset 0)
    const float * idx_q_batch,        // [B, 4 * 128]
    const float * idx_w_batch,        // [B, 4]
    const half * k_cache, const half * v_cache, const half * idx_k_cache,
    float * scores_batch,             // [B, max_kv]
    int32_t * topk_batch,             // [B, top_k]
    float * out_batch,                // [B, H_loc * 256]
    int pos0, int B, int n_head_local, int d_head, int q_stride,
    int n_idx_heads, int d_idx, int top_k, int max_kv, cudaStream_t stream);

// 7. Batched P2P allreduce (chunked over our existing 4-slot or dedicated P2P staging buffer)
void launch_p2p_allreduce_batch_f32(
    float * local_buf, float * peer_staging, float * own_staging,
    uint32_t * peer_flag, uint32_t * own_flag, uint32_t epoch,
    int64_t n_floats, cudaStream_t stream, int peer_dev = -1, int own_dev = -1);

void launch_p2p_allreduce_batch_f32_db(
    float * local_buf, float * peer_staging, float * own_staging,
    uint32_t * peer_flag, uint32_t * own_flag, uint32_t epoch,
    int64_t n_floats, cudaStream_t stream, int peer_dev = -1, int own_dev = -1);

void launch_p2p_allreduce_batch_f16_db(
    float * local_buf, half * own_send_f16, half * peer_staging_f16, half * own_staging_f16,
    uint32_t * peer_flag, uint32_t * own_flag, uint32_t epoch,
    int64_t n_floats, cudaStream_t stream, int peer_dev = -1, int own_dev = -1);

// GPU 0 boost keep-alive (see nemochonk_engine.cpp): busy kernel on its own low-priority stream and private buffer.
void launch_gpu0_boost_keepalive(float * buf, int n, long long iters, cudaStream_t stream);

} // namespace fn::nemochonk
