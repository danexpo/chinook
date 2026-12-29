// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#pragma once

// Volta (sm_70) CUDA kernels for Mistral 5 Nano (nemochonk).
// Internal CUDA header (included only by fn/nemochonk/*.cu and nemochonk_engine.cpp).

#include "fn/nemochonk/nemochonk_types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace fn::nemochonk {

// -----------------------------------------------------------------------------
// 1. MXFP4 Kernels: Reference FP32 (zero-repack) + Fast Volta __dp4a (repacked)
// -----------------------------------------------------------------------------
void launch_mxfp4_gemv_f32(
    const BlockMxfp4 * W,
    const float * x,
    float * y,
    int N,
    int K,
    cudaStream_t stream);

void launch_moe_route_f32(
    const float * W_gate,
    const float * routed,
    const float * bias,
    float * logits_scratch,
    int32_t * topk_ids,
    float * topk_weights,
    int n_embd,
    int n_expert,
    int top_k,
    float weights_scale,
    bool router_bias_on_logits,
    cudaStream_t stream);

// Reference zero-repack FP32 LatentMoE
void launch_mxfp4_moe_up_act(
    const BlockMxfp4 * W_up_exps,
    const float * latent,
    const int32_t * topk_ids,
    float * hidden,
    int top_k,
    int D_lat,
    int F_exp,
    float relu_clamp,
    cudaStream_t stream);

void launch_mxfp4_moe_down_accum(
    const BlockMxfp4 * W_down_exps,
    const float * hidden,
    const int32_t * topk_ids,
    const float * topk_weights,
    float * out,
    int top_k,
    int D_lat,
    int F_exp,
    cudaStream_t stream);

// Fast Volta __dp4a LatentMoE on zero-VRAM-overhead 16B-aligned repacked MXFP4:
//   repack_mxfp4_host: splits raw BlockMxfp4[n_blocks] into uint4 qs[n_blocks] + uint8_t e[n_blocks]
void repack_mxfp4_host(const BlockMxfp4 * src, uint4 * dst_qs, uint8_t * dst_e, size_t n_blocks);

// Fused: in-block latent[768] Q8_1 quant + 8-lane 100%-util MXFP4 Up + soft-capped ReLU^2 + Q8_1 hidden emit
// Also zeroes out_to_zero[768] in block (0,0) so Down needs zero cudaMemsetAsync!
void launch_mxfp4_repacked_moe_up_q8(
    const uint4 * qs_up_exps,
    const uint8_t * e_up_exps,
    const float * latent,
    const int32_t * topk_ids,
    BlockQ8_1 * qh_out,
    float * out_to_zero,
    int top_k,
    int F_exp,
    float relu_clamp,
    cudaStream_t stream,
    const uint8_t * const * exp_ptrs = nullptr);

void launch_mxfp4_repacked_moe_down_accum(
    const uint4 * qs_dn_exps,
    const uint8_t * e_dn_exps,
    const BlockQ8_1 * qh_in,
    const int32_t * topk_ids,
    const float * topk_weights,
    float * partials, float * out,
    int top_k,
    int D_lat,
    int F_exp,
    cudaStream_t stream,
    const uint8_t * const * exp_ptrs = nullptr);

// -----------------------------------------------------------------------------
// 2. Q8_0 Volta Decode GEMV, Embed Lookup, and Vocab-Split Greedy Argmax
// -----------------------------------------------------------------------------
// y[N] = W_q8_0[N, K] * x[K] (with optional soft-capped ReLU^2 or += accumulate)
void launch_q8_0_gemv_f32(
    const BlockQ8_0 * W,
    const float * x,
    float * y,
    int N,
    int K,
    float relu_clamp,   // 0.0f = linear; >0.0f = soft-capped ReLU^2(clamp)
    bool accumulate,    // false: y[r] = val; true: y[r] += val
    cudaStream_t stream);

void launch_q8_0_embed_lookup(
    const BlockQ8_0 * tok_embd,
    int32_t token_id,
    float * out,
    int n_embd,
    cudaStream_t stream);

// Computes logits[N_local] = W_output[N_local, n_embd] * h and reduces to single {max_val, local_argmax + vocab_offset}
void launch_q8_0_vocab_argmax(
    const BlockQ8_0 * W_output_local,
    const float * h,
    float * block_vals,    // scratch [grid]
    int32_t * block_ids,   // scratch [grid]
    float * out_val,       // [1]
    int32_t * out_id,      // [1]
    int N_local,
    int n_embd,
    int vocab_offset,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 3. Static 3-Stream Hyper-Connections, Norms, and Vector Ops
// -----------------------------------------------------------------------------
void launch_hc_init_streams(const float * x, float * streams, int D, cudaStream_t stream);

void launch_hc_read_rmsnorm(
    const float * streams,   // [3, D]
    const float * hc_read,   // [3]
    const float * norm_w,    // [D]
    float * out,             // [D]
    int D,
    float rms_eps,
    cudaStream_t stream);

void launch_hc_write(
    float * streams,         // [3, D] updated in-place
    const float * hc_mix,    // [3, 3] row-major (ggml ne0=3, ne1=3)
    const float * hc_write,  // [3]
    const float * update,    // [D]
    int D,
    cudaStream_t stream);

// Opt-in directional ablation of the 3-stream Hyper-Connection residual [B, 3, D].
// mode == 0 (per-stream): dir is unit-norm [D]; s_k <- s_k - scale * dot(s_k, dir) * dir for k=0..2.
// mode == 1 (joint wide residual): dir is unit-norm [3*D]; S <- S - scale * dot(S, dir) * dir.
// Uses a fixed 256-thread block per token so B=1, B=4, and prefill produce bitwise identical outputs.
void launch_hc_ablate_streams_batch(
    float * streams,
    const float * dir,
    int B,
    int D,
    float scale,
    int mode,
    cudaStream_t stream);

void launch_rmsnorm_f32(
    const float * x, const float * w, float * out, int D, float eps, cudaStream_t stream);

void launch_layernorm_f32(
    const float * x, const float * w, const float * b, float * out, int D, float eps, cudaStream_t stream);

void launch_vec_add_f32(const float * a, const float * b, float * out, int N, cudaStream_t stream);

// -----------------------------------------------------------------------------
// 4. 3-Step Householder GDP Single-Token Decode
// -----------------------------------------------------------------------------
void launch_gdp_decode_f32(
    const float * qkv_in,
    float * conv_state,
    const float * conv_w,
    float * mixed_scratch,
    const float * alpha_raw,
    const float * dt_bias,
    const float * ssm_a,
    const float * beta_raw,
    const float * gate_raw,
    const float * ssm_norm,
    float * state,
    float * out,
    int n_heads,
    float rms_eps,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 5. DeepSeek Lightning Indexer DSA + NoPE MQA Attention (16 Q / 1 KV, d=256)
// -----------------------------------------------------------------------------
void launch_kv_cache_append_f16(
    const float * k_cur,     // [d_head=256]
    const float * v_cur,     // [d_head=256]
    const float * idx_k_cur, // [d_idx=128] (already LayerNorm'd)
    half * k_cache,          // [max_ctx, 256]
    half * v_cache,          // [max_ctx, 256]
    half * idx_k_cache,      // [max_ctx, 128]
    int pos,
    int d_head,
    int d_idx,
    cudaStream_t stream);

// Computes indexer scores[0..n_kv-1] = sum_{h=0..3} max(0, dot(q_idx[h], idx_k_cache[t])) * w_idx[h]
// (w_idx is pre-scaled by 1/sqrt(512) inside the kernel)
void launch_lightning_indexer_scores(
    const float * q_idx,       // [4, 128]
    const half * idx_k_cache,  // [max_ctx, 128]
    const float * proj_raw,    // [4] (indexer.proj * x, scaled by 1/sqrt(512) in kernel)
    float * scores_out,        // [n_kv]
    int n_kv,
    int idx_heads,
    int d_idx,
    cudaStream_t stream);

// Selects top_k (2048) position indices from scores[0..n_kv-1] into top_pos[0..top_k-1]
void launch_indexer_topk(
    const float * scores,
    int32_t * top_pos,
    int n_kv,
    int top_k,
    cudaStream_t stream);

// NoPE MQA Attention (16 Q or 8 Q TP=2, 1 KV head, d_head=256, scale=1/16):
//   If top_pos == nullptr: dense causal over 0..n_kv-1
//   If top_pos != nullptr: sparse DSA over top_pos[0..n_attend-1]
// Fast two-stage path uses per-device static scratch; callers must serialize launches on one stream per device.
void launch_nope_mqa_decode(
    const float * Q,           // [n_head_local, 256]
    const half * k_cache,      // [max_ctx, 256]
    const half * v_cache,      // [max_ctx, 256]
    const int32_t * top_pos,   // nullptr for dense, or [n_attend] for sparse DSA
    float * out,               // [n_head_local, 256]
    int n_head_local,
    int d_head,
    int n_attend,
    cudaStream_t stream);

// -----------------------------------------------------------------------------
// 6. 2-GPU TP=2 A3 Sentinel P2P Allreduce + T-GREEDY Sync
// -----------------------------------------------------------------------------
static constexpr uint32_t P2P_SENTINEL_U32 = 0x7FC0BEEFu; // quiet NaN sentinel never produced by valid F32

void launch_p2p_sentinel_init(uint32_t * ring, int n_words, cudaStream_t stream);

// Rank writes local[0..N-1] into peer_recv_slot, polls own_recv_slot until no sentinel remains,
// adds own_recv_slot into local[0..N-1], and resets own_recv_slot to P2P_SENTINEL_U32.
void launch_p2p_allreduce_sum_f32(
    float * local_buf,
    uint32_t * peer_recv_slot,
    uint32_t * own_recv_slot,
    int N,
    cudaStream_t stream);

// 8-byte T-GREEDY sync: exchanges {val, id} with peer and writes global argmax into {out_val, out_id}
void launch_p2p_greedy_sync(
    float * local_val,
    int32_t * local_id,
    uint32_t * peer_recv_slot,
    uint32_t * own_recv_slot,
    cudaStream_t stream);


// Phase 2C: FP16 vectorized router (2x less HBM2 traffic) + device-arg CUDA-Graph launchers
void launch_moe_route_f16(
    const half * W_gate_f16, const float * routed, const float * exp_bias,
    float * logits_scratch, int32_t * topk_ids, float * topk_weights,
    int n_embd, int n_expert, int top_k, float scale, bool bias_on_logits, cudaStream_t stream);

void launch_q8_0_embed_lookup_dev(
    const BlockQ8_0 * tok_embd, const int32_t * d_step_args, float * out, int n_embd, cudaStream_t stream);

void launch_kv_cache_append_f16_dev(
    const float * k_in, const float * v_in, const float * idx_k_in,
    half * k_cache, half * v_cache, half * idx_k_cache,
    const int32_t * d_step_args, int d_head, int d_idx, cudaStream_t stream);

void launch_lightning_indexer_scores_dev(
    const float * idx_q, const half * idx_k_cache, const float * idx_weights,
    float * scores_out, const int32_t * d_step_args, int max_ctx,
    int n_idx_heads, int d_idx, cudaStream_t stream);

void launch_indexer_topk_dev(
    const float * scores, int32_t * top_pos,
    const int32_t * d_step_args, int top_k, cudaStream_t stream);
constexpr size_t INDEXER_TOPK_MBLK_SCRATCH_U32 = 4u * 32u * 2048u + 4u * 4u + 4u * 4u * 32u;
void launch_indexer_topk_mblk_dev(
        const float * scores, int32_t * top_pos, const int32_t * d_args,
        uint32_t * d_scratch, int B, int max_ctx, int top_k, int nkv_arg_idx, int nkv_add, cudaStream_t stream);


// Dense device-args path assumes n_attend <= 2048 (enforced by indexer_top_k <= 2048) and single-stream per device.
void launch_nope_mqa_decode_dev(
    const float * Q, const half * k_cache, const half * v_cache,
    const int32_t * d_step_args, float * out, int n_head_local, int d_head, cudaStream_t stream);


// Phase 2C Turbo: zero-extra-VRAM 16B-aligned Q8_0 repacking (2x uint4 LDG.128 + uint16_t d_f16)
void repack_q8_0_host(const BlockQ8_0 * src, uint4 * dst_qs2, uint16_t * dst_d, size_t n_blocks);

void launch_q8_0_repacked_gemv_f32(
    const uint4 * qs2, const uint16_t * d_f16, const float * x, float * y,
    int N, int K, float relu_clamp, bool accumulate, cudaStream_t stream);

void launch_q8_0_repacked_vocab_argmax(
    const uint4 * qs2, const uint16_t * d_f16, const float * x,
    float * block_vals, int32_t * block_ids, float * out_val, int32_t * out_id,
    int V_local, int K, int vocab_offset, cudaStream_t stream);


void nemochonk_set_splitkv(bool on);
void nemochonk_set_mqa_two_stage(bool on);
bool nemochonk_get_mqa_two_stage();
void launch_nope_mqa_decode_splitkv(
        const float * Q, const half * k_cache, const half * v_cache,
        const int32_t * top_pos, float * out, float * partial, int n_head_local, int n_attend, cudaStream_t stream);

} // namespace fn::nemochonk
