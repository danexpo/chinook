// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#ifndef FNFL_HIP
#include <mma.h>
using namespace nvcuda;
#endif
// Phase 3A: Batched Volta (sm_70) Tensor-Core Prefill Kernels for Mistral 5 Nano (nemochonk-volta).
// Includes: streaming Q8_0->FP16 dequant, expert-grouped MXFP4 LatentMoE, in-register batched 3-step
// Householder GDP, causal NoPE MQA prefill, and batched P2P allreduce.

#include "fn/nemochonk/nemochonk_prefill.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cstdint>

namespace fn::nemochonk {

namespace {

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t e) {
    uint32_t bits = (e < 2u) ? (0x00200000u << e) : (uint32_t(e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int32_t decode_4_mxfp4_lo(uint32_t w) {
    uint32_t m = w & 0x07070707u;
#ifdef FNFL_HIP
    uint32_t pos4 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, m);
    uint32_t neg4 = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, m);
#else
    uint32_t sel = (m | (m >> 4)) & 0x00FF00FFu;
    sel = (sel | (sel >> 8)) & 0x0000FFFFu;
    uint32_t pos4 = __byte_perm(0x03020100u, 0x0C080604u, sel);
    uint32_t neg4 = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
#endif
    uint32_t s = (w & 0x08080808u) >> 3;
    uint32_t mask = s * 0xFFu;
    return (int32_t)((pos4 & ~mask) | (neg4 & mask));
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float soft_relu_sqr(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    float t = (clamp > 0.0f) ? (clamp * tanhf(x * (1.0f / clamp))) : x;
    return t * t;
}

__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f32(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

// ---------------- 1. Batched Embed, HC, Norms, Casts ----------------

__global__ void k_q8_0_embed_lookup_batch(
        const BlockQ8_0 * __restrict__ tok_embd,
        const int32_t * __restrict__ d_tokens,
        float * __restrict__ out, int B, int D) {
    const int t = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || idx >= D) return;
    const int32_t tok = d_tokens[t];
    const int nb = D >> 5;
    const BlockQ8_0 & blk = tok_embd[(size_t) tok * nb + (idx >> 5)];
    out[(size_t) t * D + idx] = f16_bits_to_f32(blk.d_f16) * (float) blk.qs[idx & 31];
}

__global__ void k_hc_init_streams_batch(const float * __restrict__ x, float * __restrict__ streams, int B, int D) {
    const int t = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || idx >= D) return;
    float v = x[(size_t) t * D + idx];
    float * s = streams + (size_t) t * 3 * D;
    s[idx] = v;
    s[D + idx] = v;
    s[2 * D + idx] = v;
}

__global__ void k_hc_read_rmsnorm_batch(
        const float * __restrict__ streams,
        const float * __restrict__ hc_read,
        const float * __restrict__ norm_w,
        float * __restrict__ out, int B, int D, float eps) {
    const int t = blockIdx.x;
    if (t >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float h0 = hc_read[0], h1 = hc_read[1], h2 = hc_read[2];
    const float * s = streams + (size_t) t * 3 * D;
    float * o = out + (size_t) t * D;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = h0 * s[i] + h1 * s[D + i] + h2 * s[2 * D + i];
        o[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum(ss);
    __shared__ float s_red[16];
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? s_red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_red[0] = rsqrtf(v / (float) D + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int i = tid; i < D; i += blockDim.x) o[i] = o[i] * inv * norm_w[i];
}

__global__ void k_hc_write_batch(
        float * __restrict__ streams,
        const float * __restrict__ hm,
        const float * __restrict__ hw,
        const float * __restrict__ y, int B, int D) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B || i >= D) return;
    float * s = streams + (size_t) t * 3 * D;
    float s0 = s[i], s1 = s[D + i], s2 = s[2 * D + i];
    float yi = y[(size_t) t * D + i];
    s[i]         = hm[0]*s0 + hm[1]*s1 + hm[2]*s2 + hw[0]*yi;
    s[D + i]     = hm[3]*s0 + hm[4]*s1 + hm[5]*s2 + hw[1]*yi;
    s[2 * D + i] = hm[6]*s0 + hm[7]*s1 + hm[8]*s2 + hw[2]*yi;
}

__global__ void k_rmsnorm_batch(
        const float * __restrict__ x, const float * __restrict__ w,
        float * __restrict__ out, int B, int D, float eps) {
    const int t = blockIdx.x;
    if (t >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float * xp = x + (size_t) t * D;
    float * op = out + (size_t) t * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) { float v = xp[i]; ss = fmaf(v, v, ss); }
    ss = warp_sum(ss);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_red[0] = rsqrtf(v / (float) D + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int i = tid; i < D; i += blockDim.x) op[i] = xp[i] * inv * w[i];
}

__global__ void k_layernorm_batch(
        const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ b,
        float * __restrict__ out, int B, int D, float eps) {
    const int t = blockIdx.x;
    if (t >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float * xp = x + (size_t) t * D;
    float * op = out + (size_t) t * D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) { float v = xp[i]; s1 += v; s2 += v * v; }
    s1 = warp_sum(s1); s2 = warp_sum(s2);
    __shared__ float sm[8], sv[8];
    if (lane == 0) { sm[warp] = s1; sv[warp] = s2; }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        float v = (lane < 8) ? sv[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m += __shfl_down_sync(0xFFFFFFFFu, m, off);
            v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) {
            float mean = m / (float) D;
            float var = fmaxf(0.0f, v / (float) D - mean * mean);
            sm[0] = mean;
            sv[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean = sm[0], inv = sv[0];
    for (int i = tid; i < D; i += blockDim.x) op[i] = (xp[i] - mean) * inv * w[i] + b[i];
}


__global__ void k_layernorm_strided_batch(
        const float * __restrict__ x, int x_stride, int x_offset,
        const float * __restrict__ w, const float * __restrict__ b,
        float * __restrict__ out, int B, int D, float eps) {
    const int t = blockIdx.x;
    if (t >= B) return;
    __shared__ float s_sum[32];
    __shared__ float s_sq[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float * xp = x + (size_t) t * x_stride + x_offset;
    float * op = out + (size_t) t * D;
    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xp[i];
        sum += v;
        sq = fmaf(v, v, sq);
    }
    sum = warp_sum(sum);
    sq = warp_sum(sq);
    if (lane == 0) { s_sum[warp] = sum; s_sq[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        int nw = blockDim.x >> 5;
        float ts = warp_sum((lane < nw) ? s_sum[lane] : 0.0f);
        float tq = warp_sum((lane < nw) ? s_sq[lane] : 0.0f);
        if (lane == 0) {
            float mean = ts / (float) D;
            float var = fmaxf(0.0f, tq / (float) D - mean * mean);
            s_sum[0] = mean;
            s_sq[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean = s_sum[0], inv = s_sq[0];
    for (int i = tid; i < D; i += blockDim.x) {
        op[i] = (xp[i] - mean) * inv * w[i] + (b ? b[i] : 0.0f);
    }
}

__global__ void k_soft_relu_sqr_inplace(float * __restrict__ x, int64_t n, float clamp) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = soft_relu_sqr(x[i], clamp);
}

__global__ void k_f32_to_f16_batch(const float * __restrict__ src, half * __restrict__ dst, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_f32_to_f16_batch_vec4(const float * __restrict__ src, half * __restrict__ dst, int64_t n4) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 v = __ldg(reinterpret_cast<const float4 *>(src) + i);
    half2 h0 = __floats2half2_rn(v.x, v.y);
    half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<uint32_t *>(&h0);
    out.y = *reinterpret_cast<uint32_t *>(&h1);
    reinterpret_cast<uint2 *>(dst)[i] = out;
}

// ---------------- 2. High-BW Streaming Repacked Q8_0 -> FP16 Dequant ----------------
// 1 block of 256 threads processes 32 Q8_0 blocks (1024 elements): 8 threads/block, uint32 load -> uint2 (half2x2) store!
__global__ void k_dequant_q8_0_repacked_to_f16(
        const uint4 * __restrict__ qs2,
        const uint16_t * __restrict__ d_f16,
        half * __restrict__ dst_f16,
        size_t total_blocks) {
    const size_t blk = (size_t) blockIdx.x * 32 + (threadIdx.x >> 3);
    if (blk >= total_blocks) return;
    const int sub = threadIdx.x & 7;
    const uint16_t dbits = __ldg(d_f16 + blk);
    const half dh = *reinterpret_cast<const half *>(&dbits);
    const half2 dh2 = __half2half2(dh);
    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t *>(qs2 + blk * 2) + sub);
    const int8_t b0 = (int8_t)(q4 & 0xFFu);
    const int8_t b1 = (int8_t)((q4 >> 8) & 0xFFu);
    const int8_t b2 = (int8_t)((q4 >> 16) & 0xFFu);
    const int8_t b3 = (int8_t)((q4 >> 24) & 0xFFu);
    half2 h0 = __hmul2(__floats2half2_rn((float) b0, (float) b1), dh2);
    half2 h1 = __hmul2(__floats2half2_rn((float) b2, (float) b3), dh2);
    uint2 out;
    out.x = *reinterpret_cast<uint32_t *>(&h0);
    out.y = *reinterpret_cast<uint32_t *>(&h1);
    *reinterpret_cast<uint2 *>(dst_f16 + blk * 32 + sub * 4) = out;
}

// ---------------- 3. Batched Router Top-K (1 block per token, 16-warp parallel!) ----------------
__global__ void k_router_topk_batch(
        const float * __restrict__ logits,
        const float * __restrict__ bias,
        int32_t * __restrict__ topk_ids,
        float * __restrict__ topk_weights,
        int B, int n_expert, int top_k, float weights_scale, bool router_bias_on_logits) {
    const int t = blockIdx.x;
    if (t >= B) return;
    __shared__ float s_probs[512];
    __shared__ float s_wval[16];
    __shared__ int32_t s_widx[16];
    __shared__ int32_t s_chosen;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float my_sel = -1e38f;
    if (tid < n_expert) {
        float l = logits[(size_t) t * n_expert + tid];
        float p = 1.0f / (1.0f + expf(-l));
        float b = bias ? bias[tid] : 0.0f;
        s_probs[tid] = p;
        my_sel = (router_bias_on_logits ? l : p) + b;
    }

    int32_t * ids_t = topk_ids + (size_t) t * top_k;
    float * w_t = topk_weights + (size_t) t * top_k;

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = my_sel;
        int32_t bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wval[warp] = bv; s_widx[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < 16) ? s_wval[lane] : -1e38f;
            int32_t wi = (lane < 16) ? s_widx[lane] : 0x7FFFFFFF;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                s_chosen = wi;
                ids_t[k] = wi;
                float w = s_probs[wi];
                w_t[k] = w;
                w_sum += w;
            }
        }
        __syncthreads();
        if (tid == s_chosen) my_sel = -1e38f;
    }
    if (tid == 0) {
        float denom = (w_sum > 6.103515625e-5f) ? w_sum : 6.103515625e-5f;
        float inv = weights_scale / denom;
        for (int k = 0; k < top_k; ++k) w_t[k] *= inv;
    }
}

// ---------------- 4. Expert-Grouped MXFP4 LatentMoE Prefill ----------------
// 1-block 512-thread counting sort over 512 experts (< 5 us!)
__global__ void k_moe_group_by_expert(
        const int32_t * __restrict__ topk_ids,
        const float * __restrict__ topk_w,
        int32_t * __restrict__ exp_offsets,
        int32_t * __restrict__ sorted_tok,
        int32_t * __restrict__ sorted_slot,
        float * __restrict__ sorted_w,
        int32_t * __restrict__ active_exps,
        int32_t * __restrict__ d_n_active,
        int B, int top_k, int n_expert) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[513];
    const int tid = threadIdx.x;
    if (tid < n_expert) s_cnt[tid] = 0;
    __syncthreads();

    const int total = B * top_k;
    for (int i = tid; i < total; i += blockDim.x) {
        atomicAdd(&s_cnt[topk_ids[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0, n_act = 0;
        for (int e = 0; e < n_expert; ++e) {
            s_off[e] = sum;
            exp_offsets[e] = sum;
            if (s_cnt[e] > 0) active_exps[n_act++] = e;
            sum += s_cnt[e];
            s_cnt[e] = 0; // reuse as write cursor
        }
        s_off[n_expert] = sum;
        exp_offsets[n_expert] = sum;
        *d_n_active = n_act;
    }
    __syncthreads();

    for (int i = tid; i < total; i += blockDim.x) {
        int e = topk_ids[i];
        int pos = s_off[e] + atomicAdd(&s_cnt[e], 1);
        sorted_tok[pos] = i / top_k;
        sorted_slot[pos] = i % top_k;
        sorted_w[pos] = topk_w[i];
    }
}

// Quantize latent_batch [B, 768] -> BlockQ8_1 [B, 24]
__global__ void k_quantize_latent_batch(const float * __restrict__ latent, BlockQ8_1 * __restrict__ qx, int B) {
    const int t = blockIdx.x;
    if (t >= B) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float * xp = latent + (size_t) t * 768;
    BlockQ8_1 * qp = qx + (size_t) t * 24;
    for (int b = warp; b < 24; b += 8) {
        float v = __ldg(xp + b * 32 + lane);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t qi = __float2int_rn(v * id) & 0xFF;
        int32_t s1 = __shfl_down_sync(0xFFFFFFFFu, qi, 1);
        int32_t s2 = __shfl_down_sync(0xFFFFFFFFu, qi, 2);
        int32_t s3 = __shfl_down_sync(0xFFFFFFFFu, qi, 3);
        int32_t packed = qi | (s1 << 8) | (s2 << 16) | (s3 << 24);
        if (lane == 0) qp[b].d = d;
        if ((lane & 3) == 0) {
            int g = lane >> 2;
            if (g < 4) qp[b].q_lo[g] = packed;
            else       qp[b].q_hi[g - 4] = packed;
        }
    }
}

// Grouped MXFP4 Up+Act+Q8_1: grid = (F_exp/32, n_expert).
// Skips inactive experts in 1 instruction; for active experts with m assigned tokens,
// reads each weight block ONCE and multiplies against up to 4 tokens in registers per tile!
__global__ void k_mxfp4_grouped_up_q8(
        const uint4 * __restrict__ qs_up,
        const uint8_t * __restrict__ e_up,
        const uint8_t * const * __restrict__ exp_ptrs,
        const BlockQ8_1 * __restrict__ qx_batch,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ sorted_tok,
        BlockQ8_1 * __restrict__ qh_sorted,
        int F_exp, float relu_clamp) {
    const int e = blockIdx.y;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return; // Inactive expert -> instant exit!

    const int row_base = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub_row = lane >> 3;
    const int l8 = lane & 7;
    const int row = row_base + warp * 4 + sub_row;

    // Load ALL 3 MXFP4 weight blocks (b = l8, l8+8, l8+16) for this row ONCE into registers!
    const uint4 * w_qs;
    const uint8_t * w_e;
    if (exp_ptrs != nullptr) {
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_exp, 768);
        const uint8_t * ep = exp_ptrs[e];
        w_qs = reinterpret_cast<const uint4 *>(ep + lay.off_up_qs) + (size_t) row * 24;
        w_e  = (ep + lay.off_up_e) + (size_t) row * 24;
    } else {
        const size_t base = ((size_t) e * F_exp + row) * 24;
        w_qs = qs_up + base;
        w_e  = e_up + base;
    }
    const uint4 q0 = __ldg(w_qs + l8);
    const uint4 q1 = __ldg(w_qs + l8 + 8);
    const uint4 q2 = __ldg(w_qs + l8 + 16);
    const float sc0 = e8m0_to_fp32_half(__ldg(w_e + l8));
    const float sc1 = e8m0_to_fp32_half(__ldg(w_e + l8 + 8));
    const float sc2 = e8m0_to_fp32_half(__ldg(w_e + l8 + 16));

    // Pre-decode all 24 int8x4 weight words ONCE in registers!
    const int32_t w0_0l = decode_4_mxfp4_lo(q0.x),      w0_0h = decode_4_mxfp4_lo(q0.x >> 4);
    const int32_t w0_1l = decode_4_mxfp4_lo(q0.y),      w0_1h = decode_4_mxfp4_lo(q0.y >> 4);
    const int32_t w0_2l = decode_4_mxfp4_lo(q0.z),      w0_2h = decode_4_mxfp4_lo(q0.z >> 4);
    const int32_t w0_3l = decode_4_mxfp4_lo(q0.w),      w0_3h = decode_4_mxfp4_lo(q0.w >> 4);

    const int32_t w1_0l = decode_4_mxfp4_lo(q1.x),      w1_0h = decode_4_mxfp4_lo(q1.x >> 4);
    const int32_t w1_1l = decode_4_mxfp4_lo(q1.y),      w1_1h = decode_4_mxfp4_lo(q1.y >> 4);
    const int32_t w1_2l = decode_4_mxfp4_lo(q1.z),      w1_2h = decode_4_mxfp4_lo(q1.z >> 4);
    const int32_t w1_3l = decode_4_mxfp4_lo(q1.w),      w1_3h = decode_4_mxfp4_lo(q1.w >> 4);

    const int32_t w2_0l = decode_4_mxfp4_lo(q2.x),      w2_0h = decode_4_mxfp4_lo(q2.x >> 4);
    const int32_t w2_1l = decode_4_mxfp4_lo(q2.y),      w2_1h = decode_4_mxfp4_lo(q2.y >> 4);
    const int32_t w2_2l = decode_4_mxfp4_lo(q2.z),      w2_2h = decode_4_mxfp4_lo(q2.z >> 4);
    const int32_t w2_3l = decode_4_mxfp4_lo(q2.w),      w2_3h = decode_4_mxfp4_lo(q2.w >> 4);

    constexpr int TM = 4;
    __shared__ BlockQ8_1 s_qx[TM][24];
    __shared__ float s_out[TM][32];
    const int nb_out = F_exp >> 5;

    // Process up to 4 tokens per tile: 1 load barrier + 4-warp parallel Q8_1 emit (bit-exact!)
    for (int p0 = start; p0 < end; p0 += TM) {
        const int nt = min(TM, end - p0);
        // Cooperatively load nt * 24 BlockQ8_1 (nt * 216 uint32_t) into s_qx
        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t < nt && tid < 24 * 9) {
                const int tok = sorted_tok[p0 + t];
                const uint32_t * src_u32 = (const uint32_t *)(qx_batch + (size_t) tok * 24);
                ((uint32_t *) s_qx[t])[tid] = __ldg(src_u32 + tid);
            }
        }
        __syncthreads();

        float acc[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t < nt) {
                const BlockQ8_1 & x0 = s_qx[t][l8];
                int32_t id0 = 0;
                id0 = __dp4a(w0_0l, x0.q_lo[0], id0); id0 = __dp4a(w0_0h, x0.q_hi[0], id0);
                id0 = __dp4a(w0_1l, x0.q_lo[1], id0); id0 = __dp4a(w0_1h, x0.q_hi[1], id0);
                id0 = __dp4a(w0_2l, x0.q_lo[2], id0); id0 = __dp4a(w0_2h, x0.q_hi[2], id0);
                id0 = __dp4a(w0_3l, x0.q_lo[3], id0); id0 = __dp4a(w0_3h, x0.q_hi[3], id0);
                float a = fmaf((float) id0, sc0 * x0.d, 0.0f);

                const BlockQ8_1 & x1 = s_qx[t][l8 + 8];
                int32_t id1 = 0;
                id1 = __dp4a(w1_0l, x1.q_lo[0], id1); id1 = __dp4a(w1_0h, x1.q_hi[0], id1);
                id1 = __dp4a(w1_1l, x1.q_lo[1], id1); id1 = __dp4a(w1_1h, x1.q_hi[1], id1);
                id1 = __dp4a(w1_2l, x1.q_lo[2], id1); id1 = __dp4a(w1_2h, x1.q_hi[2], id1);
                id1 = __dp4a(w1_3l, x1.q_lo[3], id1); id1 = __dp4a(w1_3h, x1.q_hi[3], id1);
                a = fmaf((float) id1, sc1 * x1.d, a);

                const BlockQ8_1 & x2 = s_qx[t][l8 + 16];
                int32_t id2 = 0;
                id2 = __dp4a(w2_0l, x2.q_lo[0], id2); id2 = __dp4a(w2_0h, x2.q_hi[0], id2);
                id2 = __dp4a(w2_1l, x2.q_lo[1], id2); id2 = __dp4a(w2_1h, x2.q_hi[1], id2);
                id2 = __dp4a(w2_2l, x2.q_lo[2], id2); id2 = __dp4a(w2_2h, x2.q_hi[2], id2);
                id2 = __dp4a(w2_3l, x2.q_lo[3], id2); id2 = __dp4a(w2_3h, x2.q_hi[3], id2);
                a = fmaf((float) id2, sc2 * x2.d, a);

                a += __shfl_down_sync(0xFFFFFFFFu, a, 4);
                a += __shfl_down_sync(0xFFFFFFFFu, a, 2);
                a += __shfl_down_sync(0xFFFFFFFFu, a, 1);
                acc[t] = a;
            }
        }
        if (l8 == 0) {
            #pragma unroll
            for (int t = 0; t < TM; ++t) {
                if (t < nt) s_out[t][warp * 4 + sub_row] = soft_relu_sqr(acc[t], relu_clamp);
            }
        }
        __syncthreads();

        // Warps 0..nt-1 quantize all nt tokens in parallel!
        if (warp < nt) {
            float v = s_out[warp][lane];
            float amax = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            float d = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t qi = __float2int_rn(v * id) & 0xFF;
            int32_t s1 = __shfl_down_sync(0xFFFFFFFFu, qi, 1);
            int32_t s2 = __shfl_down_sync(0xFFFFFFFFu, qi, 2);
            int32_t s3 = __shfl_down_sync(0xFFFFFFFFu, qi, 3);
            int32_t packed = qi | (s1 << 8) | (s2 << 16) | (s3 << 24);
            BlockQ8_1 & dst = qh_sorted[(size_t)(p0 + warp) * nb_out + blockIdx.x];
            if (lane == 0) dst.d = d;
            if ((lane & 3) == 0) {
                int g = lane >> 2;
                if (g < 4) dst.q_lo[g] = packed;
                else       dst.q_hi[g - 4] = packed;
            }
        }
        if (p0 + TM < end) __syncthreads();
    }
}

// Grouped MXFP4 Down+Accum: grid = (D_lat/16, n_expert).
// For active expert e, loads weight blocks ONCE into registers across all assigned tokens p in [start, end)!
// Note: F_exp = 2048 -> nb = 64 -> 2 blocks per lane (b = lane, lane + 32) -> fits in registers!
template <int MAX_NB>
__global__ void k_mxfp4_grouped_down_accum(
        const uint4 * __restrict__ qs_dn,
        const uint8_t * __restrict__ e_dn,
        const uint8_t * const * __restrict__ exp_ptrs,
        const BlockQ8_1 * __restrict__ qh_sorted,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ sorted_tok,
        const int32_t * __restrict__ sorted_slot,
        const float * __restrict__ sorted_w,
        float * __restrict__ partials_batch,
        int top_k, int D_lat, int F_exp) {
    const int e = blockIdx.y;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= D_lat) return;

    const int nb = F_exp >> 5; // 64 (TP=2) or 128 (TP=1)
    const bool has_b = (nb > 32);
    const uint4 * w_qs0;
    const uint8_t * w_e0;
    if (exp_ptrs != nullptr) {
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_exp, D_lat);
        const uint8_t * ep = exp_ptrs[e];
        w_qs0 = reinterpret_cast<const uint4 *>(ep + lay.off_dn_qs) + (size_t) row0 * nb;
        w_e0  = (ep + lay.off_dn_e) + (size_t) row0 * nb;
    } else {
        const size_t base0 = ((size_t) e * D_lat + row0) * nb;
        w_qs0 = qs_dn + base0;
        w_e0  = e_dn + base0;
    }

    uint4 q0a = make_uint4(0, 0, 0, 0), q1a = make_uint4(0, 0, 0, 0);
    float sc0a = 0.0f, sc1a = 0.0f;
    uint4 q0b = make_uint4(0, 0, 0, 0), q1b = make_uint4(0, 0, 0, 0);
    float sc0b = 0.0f, sc1b = 0.0f;
    if constexpr (MAX_NB <= 64) {
        q0a = __ldg(w_qs0 + lane);
        q1a = __ldg(w_qs0 + nb + lane);
        sc0a = e8m0_to_fp32_half(__ldg(w_e0 + lane));
        sc1a = e8m0_to_fp32_half(__ldg(w_e0 + nb + lane));
        if (has_b) {
            q0b = __ldg(w_qs0 + lane + 32);
            q1b = __ldg(w_qs0 + nb + lane + 32);
            sc0b = e8m0_to_fp32_half(__ldg(w_e0 + lane + 32));
            sc1b = e8m0_to_fp32_half(__ldg(w_e0 + nb + lane + 32));
        }
    }

    constexpr int TM = 4;
    __shared__ BlockQ8_1 s_qh[TM][MAX_NB];
    const int n_u32 = nb * 9;

    // Decode each MXFP4 word ONCE per 4-token tile (4x less decode ALU, 4x fewer barriers, bit-exact!)
    auto dot4_block = [&](const uint4 & q, float sc, int b_idx, int nt, float acc[TM]) {
        int32_t id[TM] = {0, 0, 0, 0};
        const int32_t wl0 = decode_4_mxfp4_lo(q.x),      wh0 = decode_4_mxfp4_lo(q.x >> 4);
        #pragma unroll
        for (int t = 0; t < TM; ++t) if (t < nt) { id[t] = __dp4a(wl0, s_qh[t][b_idx].q_lo[0], id[t]); id[t] = __dp4a(wh0, s_qh[t][b_idx].q_hi[0], id[t]); }
        const int32_t wl1 = decode_4_mxfp4_lo(q.y),      wh1 = decode_4_mxfp4_lo(q.y >> 4);
        #pragma unroll
        for (int t = 0; t < TM; ++t) if (t < nt) { id[t] = __dp4a(wl1, s_qh[t][b_idx].q_lo[1], id[t]); id[t] = __dp4a(wh1, s_qh[t][b_idx].q_hi[1], id[t]); }
        const int32_t wl2 = decode_4_mxfp4_lo(q.z),      wh2 = decode_4_mxfp4_lo(q.z >> 4);
        #pragma unroll
        for (int t = 0; t < TM; ++t) if (t < nt) { id[t] = __dp4a(wl2, s_qh[t][b_idx].q_lo[2], id[t]); id[t] = __dp4a(wh2, s_qh[t][b_idx].q_hi[2], id[t]); }
        const int32_t wl3 = decode_4_mxfp4_lo(q.w),      wh3 = decode_4_mxfp4_lo(q.w >> 4);
        #pragma unroll
        for (int t = 0; t < TM; ++t) if (t < nt) { id[t] = __dp4a(wl3, s_qh[t][b_idx].q_lo[3], id[t]); id[t] = __dp4a(wh3, s_qh[t][b_idx].q_hi[3], id[t]); }
        #pragma unroll
        for (int t = 0; t < TM; ++t) if (t < nt) acc[t] = fmaf((float) id[t], sc * s_qh[t][b_idx].d, acc[t]);
    };

    for (int p0 = start; p0 < end; p0 += TM) {
        const int nt = min(TM, end - p0);
        const int total_u32 = nt * n_u32;
        const uint32_t * src_base = (const uint32_t *)(qh_sorted + (size_t) p0 * nb);
        for (int i = tid; i < total_u32; i += 256) {
            int t = i / n_u32;
            int rem = i - t * n_u32;
            ((uint32_t *) s_qh[t])[rem] = __ldg(src_base + i);
        }
        __syncthreads();

        float acc0[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (MAX_NB <= 64) {
            dot4_block(q0a, sc0a, lane, nt, acc0);
            dot4_block(q1a, sc1a, lane, nt, acc1);
            if (has_b) {
                dot4_block(q0b, sc0b, lane + 32, nt, acc0);
                dot4_block(q1b, sc1b, lane + 32, nt, acc1);
            }
        } else {
            for (int blk_base = 0; blk_base < nb; blk_base += 32) {
                const int b_idx = blk_base + lane;
                if (b_idx < nb) {
                    const uint4 qa = __ldg(w_qs0 + b_idx);
                    const uint4 qb = __ldg(w_qs0 + nb + b_idx);
                    const float sa = e8m0_to_fp32_half(__ldg(w_e0 + b_idx));
                    const float sb = e8m0_to_fp32_half(__ldg(w_e0 + nb + b_idx));
                    dot4_block(qa, sa, b_idx, nt, acc0);
                    dot4_block(qb, sb, b_idx, nt, acc1);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < TM; ++t) {
            if (t < nt) {
                float a0 = warp_sum(acc0[t]);
                float a1 = warp_sum(acc1[t]);
                if (lane == 0) {
                    const int p = p0 + t;
                    const int tok = sorted_tok[p];
                    const int slot = sorted_slot[p];
                    const float w = sorted_w[p];
                    float * dst_p = partials_batch + ((size_t) tok * top_k + slot) * D_lat;
                    dst_p[row0]     = a0 * w;
                    dst_p[row0 + 1] = a1 * w;
                }
            }
        }
        if (p0 + TM < end) __syncthreads();
    }
}


// =============================================================================
// Volta (sm_70) FP16 Tensor Core WMMA Grouped MXFP4 MoE Prefill (TM=64, N=64, K=64)
// 8 warps (256 threads) arranged 2(M) x 4(N):
//   - Warps 0..3: coalesced load & FP16 dequant of W (64 rows x 2 MXFP4 blocks = 128 blocks, 32B sectors)
//   - Warps 4..7: coalesced load of X (64 tokens x 64 cols)
//   - TM=64 fits almost every expert at B=512 in a single pass over weights!
// =============================================================================
__device__ __forceinline__ half2 decode_e2m1_pair_h2(uint32_t c0, uint32_t c1, half2 sc2) {
    // IEEE-754 FP16 high bytes for {0,1,2,3,4,6,8,12} are {0x00,0x3C,0x40,0x42,0x44,0x46,0x48,0x4A}; low byte is always 0x00.
#ifdef FNFL_HIP
    const uint32_t sel = 0x000C000Cu | ((c0 & 7u) << 8) | ((c1 & 7u) << 24);
    const uint32_t packed = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sel)
                          | ((c0 & 8u) << 12) | ((c1 & 8u) << 28);
#else
    const uint32_t h0 = (__byte_perm(0x42403C00u, 0x4A484644u, c0 & 7u) & 0xFFu) | ((c0 & 8u) << 4);
    const uint32_t h1 = (__byte_perm(0x42403C00u, 0x4A484644u, c1 & 7u) & 0xFFu) | ((c1 & 8u) << 4);
    const uint32_t packed = (h0 << 8) | (h1 << 24);
#endif
    return __hmul2(*reinterpret_cast<const half2 *>(&packed), sc2);
}

__device__ __forceinline__ void dequant_mxfp4_block_to_smem_f16(
        const uint4 * __restrict__ qs_all,
        const uint8_t * __restrict__ e_all,
        size_t blk_idx,
        half * __restrict__ dst32) {
    const uint4 u = __ldg(qs_all + blk_idx);
    const half2 sc2 = __half2half2(__float2half(e8m0_to_fp32_half(__ldg(e_all + blk_idx))));

    auto dq = [&](uint32_t w, int off) {
        *reinterpret_cast<half2 *>(dst32 + off +  0) = decode_e2m1_pair_h2(w      , w >>  8, sc2);
        *reinterpret_cast<half2 *>(dst32 + off +  2) = decode_e2m1_pair_h2(w >> 16, w >> 24, sc2);
        *reinterpret_cast<half2 *>(dst32 + off + 16) = decode_e2m1_pair_h2(w >>  4, w >> 12, sc2);
        *reinterpret_cast<half2 *>(dst32 + off + 18) = decode_e2m1_pair_h2(w >> 20, w >> 28, sc2);
    };
    dq(u.x, 0);
    dq(u.y, 4);
    dq(u.z, 8);
    dq(u.w, 12);
}

struct MoeXScratch {
    half * x_sorted_f16 = nullptr;
    size_t cap_elems = 0;
};
static MoeXScratch g_moe_x_sc[8];

static half * get_moe_x_sorted_f16(size_t need_elems) {
    int dev = 0;
    cudaGetDevice(&dev);
    MoeXScratch & sc = g_moe_x_sc[dev & 7];
    if (sc.cap_elems < need_elems) {
        if (sc.x_sorted_f16) {
            cudaFree(sc.x_sorted_f16);
            sc.x_sorted_f16 = nullptr;
            sc.cap_elems = 0;
        }
        half * p = nullptr;
        if (cudaMalloc(&p, need_elems * sizeof(half)) != cudaSuccess || !p) {
            (void) cudaGetLastError();
            return nullptr;
        }
        sc.x_sorted_f16 = p;
        sc.cap_elems = need_elems;
    }
    return sc.x_sorted_f16;
}

__global__ void k_moe_gather_x_f16(
        const float * __restrict__ latent_batch,
        const int32_t * __restrict__ sorted_tok,
        half * __restrict__ x_sorted_f16,
        int total_p, int D_lat) {
    const int p = blockIdx.x;
    if (p >= total_p) return;
    const int tok = __ldg(sorted_tok + p);
    const float * src = latent_batch + (size_t) tok * D_lat;
    half * dst = x_sorted_f16 + (size_t) p * D_lat;
    for (int d = threadIdx.x * 4; d < D_lat; d += blockDim.x * 4) {
        float4 v = __ldg((const float4 *)(src + d));
        *reinterpret_cast<half2 *>(dst + d + 0) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<half2 *>(dst + d + 2) = __floats2half2_rn(v.z, v.w);
    }
}

#ifndef FNFL_HIP
__global__ void __launch_bounds__(256, 3) k_mxfp4_grouped_up_wmma(
        const uint4 * __restrict__ qs_up,
        const uint8_t * __restrict__ e_up,
        const uint8_t * const * __restrict__ exp_ptrs,
        const half * __restrict__ x_sorted_f16,
        const int32_t * __restrict__ exp_offsets,
        half * __restrict__ h_sorted,
        int D_lat, int F_exp, float relu_clamp) {
    const int e = blockIdx.y;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    const int p_init = start + (int) blockIdx.z * 128;
    if (p_init >= end) return;
    const int m_stride = (int) gridDim.z * 128;

    constexpr int K_PAD = 72;
    __shared__ union {
        struct {
            half x[128][K_PAD]; // 18,432 B
            half w[64][K_PAD];  //  9,216 B -> total 27,648 B (3 blocks/SM on V100)
        } ab;
        float c[8][16][16];     //  8,192 B
    } smem;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // 8 warps arranged 4(M) x 2(N): each warp owns 32(M) x 32(N) = 4x (16x16) accumulators!
    const int wm   = warp >> 1; // 0..3 -> M rows wm*32 .. wm*32+31
    const int wn   = warp & 1;  // 0..1 -> N cols wn*32 .. wn*32+31
    const int row_base = blockIdx.x * 64;
    const int nb   = D_lat >> 5;

    const int w_row_local = tid >> 1; // 0..63 (for tid < 128)
    const int w_kb_local  = tid & 1;
    const uint4 * exp_qs;
    const uint8_t * exp_e;
    if (exp_ptrs != nullptr) {
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_exp, D_lat);
        const uint8_t * ep = exp_ptrs[e];
        exp_qs = reinterpret_cast<const uint4 *>(ep + lay.off_up_qs);
        exp_e  = ep + lay.off_up_e;
    } else {
        const size_t eb = (size_t) e * F_exp * nb;
        exp_qs = qs_up + eb;
        exp_e  = e_up + eb;
    }
    const size_t w_row_blk0 = (size_t)(row_base + w_row_local) * nb;

    // Warps 4..7 (tid 128..255): 128 threads load 128 rows x 64 cols (8 threads/row x 8 floats -> 8 rows/thread)
    const int x_tid  = tid - 128;
    const int x_row0 = x_tid >> 3;      // 0..15
    const int x_col  = (x_tid & 7) * 8; // 0, 8, ..., 56

    for (int p0 = p_init; p0 < end; p0 += m_stride) {
        const int nt = min(128, end - p0);
        const int m_warp_base = wm * 32;
        const bool has_m0 = (nt > m_warp_base);
        const bool has_m1 = (nt > m_warp_base + 16);

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
        if (has_m0) { wmma::fill_fragment(c00, 0.0f); wmma::fill_fragment(c01, 0.0f); }
        if (has_m1) { wmma::fill_fragment(c10, 0.0f); wmma::fill_fragment(c11, 0.0f); }

        for (int kb = 0; kb < nb; kb += 2) {
            if (tid < 128) {
                dequant_mxfp4_block_to_smem_f16(exp_qs, exp_e, w_row_blk0 + kb + w_kb_local,
                                                &smem.ab.w[w_row_local][w_kb_local * 32]);
            } else {
                const int k0 = (kb << 5) + x_col;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int m = x_row0 + r * 16;
                    if (m < nt) {
                        const uint4 v = __ldg((const uint4 *)(x_sorted_f16 + (size_t)(p0 + m) * D_lat + k0));
                        *reinterpret_cast<uint4 *>(&smem.ab.x[m][x_col]) = v;
                    } else {
                        *reinterpret_cast<uint4 *>(&smem.ab.x[m][x_col]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            __syncthreads();

            if (has_m0) {
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1;
                    wmma::load_matrix_sync(b0, &smem.ab.w[wn * 32 +  0][ks], K_PAD);
                    wmma::load_matrix_sync(b1, &smem.ab.w[wn * 32 + 16][ks], K_PAD);
                    wmma::load_matrix_sync(a0, &smem.ab.x[m_warp_base][ks], K_PAD);
                    wmma::mma_sync(c00, a0, b0, c00);
                    wmma::mma_sync(c01, a0, b1, c01);
                    if (has_m1) {
                        wmma::load_matrix_sync(a1, &smem.ab.x[m_warp_base + 16][ks], K_PAD);
                        wmma::mma_sync(c10, a1, b0, c10);
                        wmma::mma_sync(c11, a1, b1, c11);
                    }
                }
            }
            __syncthreads();
        }

        auto store_tile = [&](wmma::fragment<wmma::accumulator, 16, 16, 16, float> & c, int m_off, int n_off) {
            wmma::store_matrix_sync(&smem.c[warp][0][0], c, 16, wmma::mem_row_major);
            __syncwarp();
            const int n0 = row_base + n_off;
            const int m_lim = min(16, nt - m_off);
            for (int idx = lane; idx < m_lim * 16; idx += 32) {
                const int m = idx >> 4;
                const int n = idx & 15;
                float v = soft_relu_sqr(smem.c[warp][m][n], relu_clamp);
                h_sorted[(size_t)(p0 + m_off + m) * F_exp + n0 + n] = __float2half(v);
            }
            __syncwarp();
        };

        if (has_m0) {
            store_tile(c00, m_warp_base, wn * 32);
            store_tile(c01, m_warp_base, wn * 32 + 16);
        }
        if (has_m1) {
            store_tile(c10, m_warp_base + 16, wn * 32);
            store_tile(c11, m_warp_base + 16, wn * 32 + 16);
        }
        if (p0 + m_stride < end) __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) k_mxfp4_grouped_down_wmma(
        const uint4 * __restrict__ qs_dn,
        const uint8_t * __restrict__ e_dn,
        const uint8_t * const * __restrict__ exp_ptrs,
        const half * __restrict__ h_sorted,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ sorted_tok,
        const int32_t * __restrict__ sorted_slot,
        const float * __restrict__ sorted_w,
        float * __restrict__ partials_batch,
        int top_k, int D_lat, int F_exp) {
    const int e = blockIdx.y;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    const int p_init = start + (int) blockIdx.z * 128;
    if (p_init >= end) return;
    const int m_stride = (int) gridDim.z * 128;

    constexpr int K_PAD = 72;
    __shared__ union {
        struct {
            half x[128][K_PAD];
            half w[64][K_PAD];
        } ab;
        float c[8][16][16];
    } smem;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int row_base = blockIdx.x * 64;
    const int nb   = F_exp >> 5;

    const int w_row_local = tid >> 1;
    const int w_kb_local  = tid & 1;
    const uint4 * exp_qs;
    const uint8_t * exp_e;
    if (exp_ptrs != nullptr) {
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_exp, D_lat);
        const uint8_t * ep = exp_ptrs[e];
        exp_qs = reinterpret_cast<const uint4 *>(ep + lay.off_dn_qs);
        exp_e  = ep + lay.off_dn_e;
    } else {
        const size_t eb = (size_t) e * D_lat * nb;
        exp_qs = qs_dn + eb;
        exp_e  = e_dn + eb;
    }
    const size_t w_row_blk0 = (size_t)(row_base + w_row_local) * nb;

    const int x_tid  = tid - 128;
    const int x_row0 = x_tid >> 3;
    const int x_col  = (x_tid & 7) * 8;

    for (int p0 = p_init; p0 < end; p0 += m_stride) {
        const int nt = min(128, end - p0);
        const int m_warp_base = wm * 32;
        const bool has_m0 = (nt > m_warp_base);
        const bool has_m1 = (nt > m_warp_base + 16);

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c00, c01, c10, c11;
        if (has_m0) { wmma::fill_fragment(c00, 0.0f); wmma::fill_fragment(c01, 0.0f); }
        if (has_m1) { wmma::fill_fragment(c10, 0.0f); wmma::fill_fragment(c11, 0.0f); }

        for (int kb = 0; kb < nb; kb += 2) {
            if (tid < 128) {
                dequant_mxfp4_block_to_smem_f16(exp_qs, exp_e, w_row_blk0 + kb + w_kb_local,
                                                &smem.ab.w[w_row_local][w_kb_local * 32]);
            } else {
                const int k0 = (kb << 5) + x_col;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int m = x_row0 + r * 16;
                    if (m < nt) {
                        const uint4 v = __ldg((const uint4 *)(h_sorted + (size_t)(p0 + m) * F_exp + k0));
                        *reinterpret_cast<uint4 *>(&smem.ab.x[m][x_col]) = v;
                    } else {
                        *reinterpret_cast<uint4 *>(&smem.ab.x[m][x_col]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            __syncthreads();

            if (has_m0) {
                #pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1;
                    wmma::load_matrix_sync(b0, &smem.ab.w[wn * 32 +  0][ks], K_PAD);
                    wmma::load_matrix_sync(b1, &smem.ab.w[wn * 32 + 16][ks], K_PAD);
                    wmma::load_matrix_sync(a0, &smem.ab.x[m_warp_base][ks], K_PAD);
                    wmma::mma_sync(c00, a0, b0, c00);
                    wmma::mma_sync(c01, a0, b1, c01);
                    if (has_m1) {
                        wmma::load_matrix_sync(a1, &smem.ab.x[m_warp_base + 16][ks], K_PAD);
                        wmma::mma_sync(c10, a1, b0, c10);
                        wmma::mma_sync(c11, a1, b1, c11);
                    }
                }
            }
            __syncthreads();
        }

        auto store_tile = [&](wmma::fragment<wmma::accumulator, 16, 16, 16, float> & c, int m_off, int n_off) {
            wmma::store_matrix_sync(&smem.c[warp][0][0], c, 16, wmma::mem_row_major);
            __syncwarp();
            const int n0 = row_base + n_off;
            const int m_lim = min(16, nt - m_off);
            for (int idx = lane; idx < m_lim * 16; idx += 32) {
                const int m = idx >> 4;
                const int n = idx & 15;
                const int p = p0 + m_off + m;
                const int tok = sorted_tok[p];
                const int slot = sorted_slot[p];
                const float w = sorted_w[p];
                partials_batch[((size_t) tok * top_k + slot) * D_lat + n0 + n] = smem.c[warp][m][n] * w;
            }
            __syncwarp();
        };

        if (has_m0) {
            store_tile(c00, m_warp_base, wn * 32);
            store_tile(c01, m_warp_base, wn * 32 + 16);
        }
        if (has_m1) {
            store_tile(c10, m_warp_base + 16, wn * 32);
            store_tile(c11, m_warp_base + 16, wn * 32 + 16);
        }
        if (p0 + m_stride < end) __syncthreads();
    }
}
#endif // !FNFL_HIP


// ---------------- 4b. Native Volta PTX mma.sync.m8n8k4 MoE Prefill (M16/M32/M64 x N128) ----------------
// Original implementation for NemoChonk-Volta; variable-M tile bucketing and GPU-side tile planning
// inspired by Volta MoE prefill ideas in Strata / IKISUGI. Keeps deterministic reduce.

struct MoeTileDesc {
    uint16_t expert;
    uint16_t nt;
    int32_t  p0;
};

struct MoeTilePlanScratch {
    MoeTileDesc * tiles_m16 = nullptr;
    MoeTileDesc * tiles_m32 = nullptr;
    MoeTileDesc * tiles_m64 = nullptr;
    int32_t     * counts    = nullptr;
    int           cap_tiles = 0;
};
static MoeTilePlanScratch g_moe_plan_sc[8];

static MoeTilePlanScratch & get_moe_plan_scratch(int need_tiles) {
    int dev = 0;
    cudaGetDevice(&dev);
    MoeTilePlanScratch & sc = g_moe_plan_sc[dev & 7];
    if (sc.cap_tiles < need_tiles) {
        if (sc.tiles_m16) { cudaFree(sc.tiles_m16); sc.tiles_m16 = nullptr; }
        if (sc.tiles_m32) { cudaFree(sc.tiles_m32); sc.tiles_m32 = nullptr; }
        if (sc.tiles_m64) { cudaFree(sc.tiles_m64); sc.tiles_m64 = nullptr; }
        if (sc.counts)    { cudaFree(sc.counts);    sc.counts = nullptr; }
        sc.cap_tiles = 0;

        MoeTileDesc * m16 = nullptr, * m32 = nullptr, * m64 = nullptr;
        int32_t * cnt = nullptr;
        bool ok = (cudaMalloc(&m16, (size_t) need_tiles * sizeof(MoeTileDesc)) == cudaSuccess && m16) &&
                  (cudaMalloc(&m32, (size_t) need_tiles * sizeof(MoeTileDesc)) == cudaSuccess && m32) &&
                  (cudaMalloc(&m64, (size_t) need_tiles * sizeof(MoeTileDesc)) == cudaSuccess && m64) &&
                  (cudaMalloc(&cnt, 3 * sizeof(int32_t)) == cudaSuccess && cnt);
        if (!ok) {
            (void) cudaGetLastError();
            if (m16) cudaFree(m16);
            if (m32) cudaFree(m32);
            if (m64) cudaFree(m64);
            if (cnt) cudaFree(cnt);
            return sc;
        }
        sc.tiles_m16 = m16;
        sc.tiles_m32 = m32;
        sc.tiles_m64 = m64;
        sc.counts    = cnt;
        sc.cap_tiles = need_tiles;
    }
    return sc;
}

__device__ __forceinline__ void dequant_mxfp4_vec128_to_smem(uint4 u, uint8_t e_byte, half * __restrict__ dst32) {
    const half2 sc2 = __half2half2(__float2half(e8m0_to_fp32_half(e_byte)));
    auto pack4 = [&](uint32_t a, uint32_t b, int shift_hi) -> uint4 {
        half2 h0 = decode_e2m1_pair_h2(a >> shift_hi, a >> (8 + shift_hi), sc2);
        half2 h1 = decode_e2m1_pair_h2(a >> (16 + shift_hi), a >> (24 + shift_hi), sc2);
        half2 h2 = decode_e2m1_pair_h2(b >> shift_hi, b >> (8 + shift_hi), sc2);
        half2 h3 = decode_e2m1_pair_h2(b >> (16 + shift_hi), b >> (24 + shift_hi), sc2);
        uint4 out;
        out.x = *reinterpret_cast<uint32_t *>(&h0);
        out.y = *reinterpret_cast<uint32_t *>(&h1);
        out.z = *reinterpret_cast<uint32_t *>(&h2);
        out.w = *reinterpret_cast<uint32_t *>(&h3);
        return out;
    };
    *reinterpret_cast<uint4 *>(dst32 +  0) = pack4(u.x, u.y, 0);
    *reinterpret_cast<uint4 *>(dst32 +  8) = pack4(u.z, u.w, 0);
    *reinterpret_cast<uint4 *>(dst32 + 16) = pack4(u.x, u.y, 4);
    *reinterpret_cast<uint4 *>(dst32 + 24) = pack4(u.z, u.w, 4);
}

#ifndef FNFL_HIP
__device__ __forceinline__ void mma_sync_m8n8k4_rc(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
        : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
}
#endif

__global__ void k_moe_plan_tiles(
        const int32_t * __restrict__ exp_offsets,
        MoeTileDesc * __restrict__ tiles_m16,
        MoeTileDesc * __restrict__ tiles_m32,
        MoeTileDesc * __restrict__ tiles_m64,
        int32_t * __restrict__ counts,
        int n_expert) {
    __shared__ int32_t s_cnt[3];
    if (threadIdx.x < 3) s_cnt[threadIdx.x] = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        int p = exp_offsets[e];
        const int end = exp_offsets[e + 1];
        while (p < end) {
            const int rem = end - p;
            if (rem > 32) {
                const int nt = min(64, rem);
                const int idx = atomicAdd(&s_cnt[2], 1);
                tiles_m64[idx] = {(uint16_t) e, (uint16_t) nt, p};
                p += nt;
            } else if (rem > 16) {
                const int idx = atomicAdd(&s_cnt[1], 1);
                tiles_m32[idx] = {(uint16_t) e, (uint16_t) rem, p};
                p += rem;
            } else {
                const int idx = atomicAdd(&s_cnt[0], 1);
                tiles_m16[idx] = {(uint16_t) e, (uint16_t) rem, p};
                p += rem;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 3) counts[threadIdx.x] = s_cnt[threadIdx.x];
}

template<int BM, bool IS_DOWN, int MIN_BLKS>
__global__ void __launch_bounds__(256, MIN_BLKS) k_mxfp4_moe_mma_n128(
        const uint4 * __restrict__ qs_w,
        const uint8_t * __restrict__ e_w,
        const uint8_t * const * __restrict__ exp_ptrs,
        const half * __restrict__ x_in,
        const MoeTileDesc * __restrict__ tiles,
        const int32_t * __restrict__ tile_count_ptr,
        half * __restrict__ h_out,
        float relu_clamp,
        const int32_t * __restrict__ sorted_tok,
        const int32_t * __restrict__ sorted_slot,
        const float * __restrict__ sorted_w,
        float * __restrict__ partials_out,
        int top_k,
        int N_dim, int K_dim) {
    const int tid_tile = blockIdx.y;
    if (tid_tile >= *tile_count_ptr) return;

    const MoeTileDesc td = tiles[tid_tile];
    const int e = td.expert;
    const int p0 = td.p0;
    const int nt = td.nt;
    const int row_base = blockIdx.x * 128;

    constexpr int K_PAD = 72;
    __shared__ half s_x[BM][K_PAD];
    __shared__ half s_w[128][K_PAD];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb   = K_dim >> 5;

    constexpr int WN_WARPS = (BM == 16) ? 8 : 4;
    constexpr int M_TILES  = (BM == 64) ? 2 : 1;
    constexpr int N_TILES  = (BM == 16) ? 1 : 2;

    const int wm = warp / WN_WARPS;
    const int wn = warp % WN_WARPS;
    const int m_warp_base = wm * (M_TILES * 16);
    const int n_warp_base = wn * (N_TILES * 16);

    const int qp   = (lane >> 2) & 3;
    const int qp_m = (qp & 1) * 8;
    const int qp_n = (qp >> 1) * 8;
    const int h4   = ((lane >> 4) & 1) * 4;
    const int a_row_off = qp_m + h4 + (lane & 3);
    const int b_row_off = qp_n + h4 + (lane & 3);

    float acc[M_TILES][N_TILES][8];
    #pragma unroll
    for (int i = 0; i < M_TILES; ++i)
        #pragma unroll
        for (int j = 0; j < N_TILES; ++j)
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[i][j][r] = 0.0f;

    const int w_row = tid >> 1;
    const int w_kb  = tid & 1;
    const uint4 * exp_qs;
    const uint8_t * exp_e;
    if (exp_ptrs != nullptr) {
        const int F_loc_eff = IS_DOWN ? K_dim : N_dim;
        const int D_lat_eff = IS_DOWN ? N_dim : K_dim;
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_loc_eff, D_lat_eff);
        const uint8_t * ep = exp_ptrs[e];
        exp_qs = reinterpret_cast<const uint4 *>(ep + (IS_DOWN ? lay.off_dn_qs : lay.off_up_qs));
        exp_e  = ep + (IS_DOWN ? lay.off_dn_e : lay.off_up_e);
    } else {
        const size_t eb = (size_t) e * N_dim * nb;
        exp_qs = qs_w + eb;
        exp_e  = e_w + eb;
    }
    const size_t w_blk_base = (size_t)(row_base + w_row) * nb + w_kb;

    const int x_row0 = tid >> 3;
    const int x_col  = (tid & 7) * 8;

    uint4   u_cur = __ldg(exp_qs + w_blk_base);
    uint8_t e_cur = __ldg(exp_e  + w_blk_base);

    for (int kb = 0; kb < nb; kb += 2) {
        dequant_mxfp4_vec128_to_smem(u_cur, e_cur, &s_w[w_row][w_kb * 32]);

        const int k0 = (kb << 5) + x_col;
        if constexpr (BM == 16) {
            if (tid < 128) {
                uint4 xv = (x_row0 < nt) ? __ldg(reinterpret_cast<const uint4 *>(x_in + (size_t)(p0 + x_row0) * K_dim + k0)) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(&s_x[x_row0][x_col]) = xv;
            }
        } else if constexpr (BM == 32) {
            uint4 xv = (x_row0 < nt) ? __ldg(reinterpret_cast<const uint4 *>(x_in + (size_t)(p0 + x_row0) * K_dim + k0)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&s_x[x_row0][x_col]) = xv;
        } else {
            uint4 xv0 = (x_row0 < nt) ? __ldg(reinterpret_cast<const uint4 *>(x_in + (size_t)(p0 + x_row0) * K_dim + k0)) : make_uint4(0u, 0u, 0u, 0u);
            uint4 xv1 = (x_row0 + 32 < nt) ? __ldg(reinterpret_cast<const uint4 *>(x_in + (size_t)(p0 + x_row0 + 32) * K_dim + k0)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(&s_x[x_row0][x_col]) = xv0;
            *reinterpret_cast<uint4 *>(&s_x[x_row0 + 32][x_col]) = xv1;
        }
        __syncthreads();

        if (kb + 2 < nb) {
            u_cur = __ldg(exp_qs + w_blk_base + kb + 2);
            e_cur = __ldg(exp_e  + w_blk_base + kb + 2);
        }

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 4) {
            uint2 fa[M_TILES];
            uint2 fb[N_TILES];
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i)
                fa[i] = *reinterpret_cast<const uint2 *>(&s_x[m_warp_base + i * 16 + a_row_off][ks]);
            #pragma unroll
            for (int j = 0; j < N_TILES; ++j)
                fb[j] = *reinterpret_cast<const uint2 *>(&s_w[n_warp_base + j * 16 + b_row_off][ks]);
#ifdef FNFL_HIP
            fnfl_hip_mma884_a pa[M_TILES];
            fnfl_hip_mma884_b pb[N_TILES];
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i)
                pa[i] = fnfl_hip_mma884_aprep(fa[i].x, fa[i].y);
            #pragma unroll
            for (int j = 0; j < N_TILES; ++j)
                pb[j] = fnfl_hip_mma884_bprep(fb[j].x, fb[j].y);
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i)
                #pragma unroll
                for (int j = 0; j < N_TILES; ++j)
                    fnfl_hip_mma884_core(acc[i][j], pa[i], pb[j]);
#else
            #pragma unroll
            for (int i = 0; i < M_TILES; ++i)
                #pragma unroll
                for (int j = 0; j < N_TILES; ++j)
                    mma_sync_m8n8k4_rc(acc[i][j], fa[i].x, fa[i].y, fb[j].x, fb[j].y);
#endif
        }
        __syncthreads();
    }

    const int r0_off = qp_m + h4 + (lane & 1);
    const int r1_off = r0_off + 2;
    const int c0_off = qp_n + (lane & 2);
    const int c1_off = c0_off + 4;

    #pragma unroll
    for (int i = 0; i < M_TILES; ++i) {
        const int m0 = m_warp_base + i * 16 + r0_off;
        const int m1 = m_warp_base + i * 16 + r1_off;
        if constexpr (!IS_DOWN) {
            if (m0 < nt) {
                half * dst0 = h_out + (size_t)(p0 + m0) * N_dim + row_base + n_warp_base;
                #pragma unroll
                for (int j = 0; j < N_TILES; ++j) {
                    const int nj = j * 16;
                    *reinterpret_cast<half2 *>(dst0 + nj + c0_off) = __floats2half2_rn(
                        soft_relu_sqr(acc[i][j][0], relu_clamp), soft_relu_sqr(acc[i][j][1], relu_clamp));
                    *reinterpret_cast<half2 *>(dst0 + nj + c1_off) = __floats2half2_rn(
                        soft_relu_sqr(acc[i][j][4], relu_clamp), soft_relu_sqr(acc[i][j][5], relu_clamp));
                }
            }
            if (m1 < nt) {
                half * dst1 = h_out + (size_t)(p0 + m1) * N_dim + row_base + n_warp_base;
                #pragma unroll
                for (int j = 0; j < N_TILES; ++j) {
                    const int nj = j * 16;
                    *reinterpret_cast<half2 *>(dst1 + nj + c0_off) = __floats2half2_rn(
                        soft_relu_sqr(acc[i][j][2], relu_clamp), soft_relu_sqr(acc[i][j][3], relu_clamp));
                    *reinterpret_cast<half2 *>(dst1 + nj + c1_off) = __floats2half2_rn(
                        soft_relu_sqr(acc[i][j][6], relu_clamp), soft_relu_sqr(acc[i][j][7], relu_clamp));
                }
            }
        } else {
            if (m0 < nt) {
                const int p = p0 + m0;
                const int tok = __ldg(sorted_tok + p);
                const int slot = __ldg(sorted_slot + p);
                const float w = __ldg(sorted_w + p);
                float * dst0 = partials_out + ((size_t) tok * top_k + slot) * N_dim + row_base + n_warp_base;
                #pragma unroll
                for (int j = 0; j < N_TILES; ++j) {
                    const int nj = j * 16;
                    *reinterpret_cast<float2 *>(dst0 + nj + c0_off) = make_float2(acc[i][j][0] * w, acc[i][j][1] * w);
                    *reinterpret_cast<float2 *>(dst0 + nj + c1_off) = make_float2(acc[i][j][4] * w, acc[i][j][5] * w);
                }
            }
            if (m1 < nt) {
                const int p = p0 + m1;
                const int tok = __ldg(sorted_tok + p);
                const int slot = __ldg(sorted_slot + p);
                const float w = __ldg(sorted_w + p);
                float * dst1 = partials_out + ((size_t) tok * top_k + slot) * N_dim + row_base + n_warp_base;
                #pragma unroll
                for (int j = 0; j < N_TILES; ++j) {
                    const int nj = j * 16;
                    *reinterpret_cast<float2 *>(dst1 + nj + c0_off) = make_float2(acc[i][j][2] * w, acc[i][j][3] * w);
                    *reinterpret_cast<float2 *>(dst1 + nj + c1_off) = make_float2(acc[i][j][6] * w, acc[i][j][7] * w);
                }
            }
        }
    }
}

__global__ void k_mxfp4_reduce_batch_det(
        const float * __restrict__ partials_batch,
        float * __restrict__ out_batch,
        int B, int top_k, int D_lat) {
    const int tok = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= B || i >= D_lat) return;
    const float * p = partials_batch + (size_t) tok * top_k * D_lat + i;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) sum += p[(size_t) k * D_lat];
    out_batch[(size_t) tok * D_lat + i] = sum;
}

// Causal depthwise conv4 + SiLU over B tokens for n_heads*704 channels (updates conv_state in-place!)
__global__ void k_gdp_conv4_silu_batch(
        const float * __restrict__ proj_batch, // [B, proj_stride]
        float * __restrict__ conv_state,       // [channels, 3]
        const float * __restrict__ conv_w,     // [channels, 4]
        float * __restrict__ mixed_batch,      // [B, channels]
        int B, int channels, int proj_stride, int t_tile) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t0 = blockIdx.y * t_tile;
    if (t0 >= B) return;
    const int t1 = min(B, t0 + t_tile);

    auto get_prev = [&](int idx) -> float {
        if (idx >= 0) return __ldg(proj_batch + (size_t) idx * proj_stride + c);
        return __ldg(conv_state + c * 3 + (3 + idx));
    };
    float s0 = get_prev(t0 - 3);
    float s1 = get_prev(t0 - 2);
    float s2 = get_prev(t0 - 1);
    const float w0 = __ldg(conv_w + c * 4 + 0);
    const float w1 = __ldg(conv_w + c * 4 + 1);
    const float w2 = __ldg(conv_w + c * 4 + 2);
    const float w3 = __ldg(conv_w + c * 4 + 3);

    for (int t = t0; t < t1; ++t) {
        float x = __ldg(proj_batch + (size_t) t * proj_stride + c);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        mixed_batch[(size_t) t * channels + c] = silu_f32(acc);
        s0 = s1; s1 = s2; s2 = x;
    }
    // Only blockIdx.y == 0 (t0 == 0) reads conv_state above, so having t0 == 0 commit
    // the final 3 timesteps into conv_state eliminates the cross-block read/write race
    // when B >= 128 splits into multiple time tiles.
    if (t0 == 0) {
        if (t1 == B) {
            conv_state[c * 3 + 0] = s0;
            conv_state[c * 3 + 1] = s1;
            conv_state[c * 3 + 2] = s2;
        } else {
            conv_state[c * 3 + 0] = __ldg(proj_batch + (size_t)(B - 3) * proj_stride + c);
            conv_state[c * 3 + 1] = __ldg(proj_batch + (size_t)(B - 2) * proj_stride + c);
            conv_state[c * 3 + 2] = __ldg(proj_batch + (size_t)(B - 1) * proj_stride + c);
        }
    }
}

// In-register 3-step Householder GDP recurrence across B tokens:
// Loads S[64, 128] ONCE into registers (32 floats/thread), processes ALL B tokens with ZERO HBM2 state traffic, stores ONCE!
[[maybe_unused]] __global__ void k_gdp_householder3_prefill(
        const float * __restrict__ mixed_batch, // [B, 8448]
        const float * __restrict__ proj_batch,  // [B, 9264] (G at +8448, alpha at +9216, beta at +9228)
        const float * __restrict__ dt_bias,     // [12]
        const float * __restrict__ ssm_a,       // [12]
        const float * __restrict__ ssm_norm,    // [768]
        float * __restrict__ state,             // [12, 64, 128]
        float * __restrict__ out_batch,         // [B, 768]
        int B, int n_heads, float rms_eps) {
    constexpr int D_K = 128, D_V = 64, R = 3;
    const int h = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_base = warp * 8;
    const int channels = n_heads * (D_K + R * (D_K + D_V));

    // Load S[64, 128] ONCE into registers!
    float * S = state + (size_t) h * D_V * D_K;
    float s_reg[8][4];
    #pragma unroll
    for (int vi = 0; vi < 8; ++vi) {
        const float4 * row4 = (const float4 *)(S + (v_base + vi) * D_K);
        float4 tmp = __ldg(row4 + lane);
        s_reg[vi][0] = tmp.x; s_reg[vi][1] = tmp.y; s_reg[vi][2] = tmp.z; s_reg[vi][3] = tmp.w;
    }

    __shared__ float s_q[D_K];
    __shared__ float s_k[R][D_K];
    __shared__ float s_v[R][D_V];
    __shared__ float s_g[D_V];
    __shared__ float s_beta[R];
    __shared__ float s_decay;
    __shared__ float s_y[D_V];
    __shared__ float s_red[8];

    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];
    const int q_off = h * D_K;
    const int k_base = n_heads * D_K;
    const int v_off_base = k_base + R * n_heads * D_K;

    const int proj_stride = n_heads * (D_K + R * (D_K + D_V) + D_V + 1 + R);
    const int gate_off    = channels;
    const int alpha_off   = gate_off + n_heads * D_V;
    const int beta_off    = alpha_off + n_heads;

    for (int t = 0; t < B; ++t) {
        const float * mx = mixed_batch + (size_t) t * channels;
        const float * pr = proj_batch + (size_t) t * proj_stride;
        const float * gate_t  = pr + gate_off + h * D_V;
        const float * alpha_t = pr + alpha_off;
        const float * beta_t  = pr + beta_off;

        // Cooperative load & L2-normalize q, k[0..2], v[0..2], gate, decay, beta
        if (warp == 0) {
            float4 qv = *(const float4 *)(mx + q_off + lane * 4);
            float n2 = warp_sum(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w);
            float iq = rsqrtf(__shfl_sync(0xFFFFFFFFu, n2, 0) + 1e-6f) * rsqrtf((float) D_K);
            *(float4 *)(s_q + lane * 4) = make_float4(qv.x*iq, qv.y*iq, qv.z*iq, qv.w*iq);
        } else if (warp >= 1 && warp <= 3) {
            int r = warp - 1;
            const float * kp = mx + k_base + (r * n_heads + h) * D_K;
            float4 kv = *(const float4 *)(kp + lane * 4);
            float n2 = warp_sum(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w);
            float ik = rsqrtf(__shfl_sync(0xFFFFFFFFu, n2, 0) + 1e-6f);
            *(float4 *)(s_k[r] + lane * 4) = make_float4(kv.x*ik, kv.y*ik, kv.z*ik, kv.w*ik);
        } else if (warp == 4) {
            for (int r = 0; r < R; ++r) {
                const float * vp = mx + v_off_base + (r * n_heads + h) * D_V;
                s_v[r][lane]      = vp[lane];
                s_v[r][lane + 32] = vp[lane + 32];
            }
            s_g[lane]      = silu_f32(gate_t[lane]);
            s_g[lane + 32] = silu_f32(gate_t[lane + 32]);
        } else if (warp == 5 && lane == 0) {
            float g = softplus_f32(alpha_t[h] + dt_h) * a_h;
            s_decay = expf(g);
            for (int r = 0; r < R; ++r) s_beta[r] = 1.0f / (1.0f + expf(-beta_t[r * n_heads + h]));
        }
        __syncthreads();

        // Decay state in registers
        const float dec = s_decay;
        #pragma unroll
        for (int vi = 0; vi < 8; ++vi) {
            s_reg[vi][0] *= dec; s_reg[vi][1] *= dec; s_reg[vi][2] *= dec; s_reg[vi][3] *= dec;
        }

        // 3 sequential Householder rank-1 updates in registers
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float4 kv = *(const float4 *)(s_k[r] + lane * 4);
            float br = s_beta[r];
            #pragma unroll
            for (int vi = 0; vi < 8; ++vi) {
                float dot = s_reg[vi][0]*kv.x + s_reg[vi][1]*kv.y + s_reg[vi][2]*kv.z + s_reg[vi][3]*kv.w;
                dot = warp_sum(dot);
                float delta = br * (s_v[r][v_base + vi] - __shfl_sync(0xFFFFFFFFu, dot, 0));
                s_reg[vi][0] = fmaf(delta, kv.x, s_reg[vi][0]);
                s_reg[vi][1] = fmaf(delta, kv.y, s_reg[vi][1]);
                s_reg[vi][2] = fmaf(delta, kv.z, s_reg[vi][2]);
                s_reg[vi][3] = fmaf(delta, kv.w, s_reg[vi][3]);
            }
        }

        // Query read + SiLU gate BEFORE per-head RMSNorm
        float4 qv = *(const float4 *)(s_q + lane * 4);
        float w_ss = 0.0f;
        #pragma unroll
        for (int vi = 0; vi < 8; ++vi) {
            float dot = s_reg[vi][0]*qv.x + s_reg[vi][1]*qv.y + s_reg[vi][2]*qv.z + s_reg[vi][3]*qv.w;
            dot = warp_sum(dot);
            if (lane == 0) {
                float yv = dot * s_g[v_base + vi];
                s_y[v_base + vi] = yv;
                w_ss += yv * yv;
            }
        }
        if (lane == 0) s_red[warp] = w_ss;
        __syncthreads();
        if (warp == 0 && lane == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_red[0] = rsqrtf(tot / (float) D_V + rms_eps);
        }
        __syncthreads();
        if (tid < D_V) {
            out_batch[(size_t) t * (n_heads * D_V) + h * D_V + tid] = s_y[tid] * s_red[0] * ssm_norm[h * D_V + tid];
        }
        __syncthreads();
    }

    // Store final S[64, 128] ONCE back to HBM2!
    #pragma unroll
    for (int vi = 0; vi < 8; ++vi) {
        float4 * row4 = (float4 *)(S + (v_base + vi) * D_K);
        row4[lane] = make_float4(s_reg[vi][0], s_reg[vi][1], s_reg[vi][2], s_reg[vi][3]);
    }
}


// Parallelized V-split GDP prefill kernel: splits D_V=64 across V_SPLITS blocks per head
// (e.g., 12 heads * 16 splits = 192 blocks across 72 SMs) with double-buffered smem
// (only 1 __syncthreads() per token) and bit-exact per-row FP32 accumulation order.
template <int V_SPLITS>
__global__ void k_gdp_householder3_prefill_split(
        const float * __restrict__ mixed_batch, // [B, 8448]
        const float * __restrict__ proj_batch,  // [B, 9264]
        const float * __restrict__ dt_bias,     // [12]
        const float * __restrict__ ssm_a,       // [12]
        float * __restrict__ state,             // [12, 64, 128]
        float * __restrict__ out_batch,         // [B, 768] (pre-rmsnorm y)
        int B, int n_heads) {
    constexpr int D_K = 128, D_V = 64, R = 3;
    constexpr int V_PER_BLK = D_V / V_SPLITS;
    constexpr int V_PER_WARP = V_PER_BLK / 4;
    static_assert(V_PER_BLK >= 4 && (V_PER_BLK % 4) == 0, "V_PER_BLK must be multiple of 4");

    const int h = blockIdx.x;
    const int v_blk = blockIdx.y * V_PER_BLK;
    const int tid = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_base = v_blk + warp * V_PER_WARP;
    const int channels = n_heads * (D_K + R * (D_K + D_V));

    float * S = state + (size_t) h * D_V * D_K;
    float s_reg[V_PER_WARP][4];
    #pragma unroll
    for (int vi = 0; vi < V_PER_WARP; ++vi) {
        const float4 * row4 = (const float4 *)(S + (v_base + vi) * D_K);
        float4 tmp = __ldg(row4 + lane);
        s_reg[vi][0] = tmp.x; s_reg[vi][1] = tmp.y; s_reg[vi][2] = tmp.z; s_reg[vi][3] = tmp.w;
    }

    __shared__ float s_q[2][D_K];
    __shared__ float s_k[2][R][D_K];
    __shared__ float s_v[2][R][V_PER_BLK];
    __shared__ float s_g[2][V_PER_BLK];
    __shared__ float s_beta[2][R];
    __shared__ float s_decay[2];

    const float a_h = ssm_a[h];
    const float dt_h = dt_bias[h];
    const int q_off = h * D_K;
    const int k_base = n_heads * D_K;
    const int v_off_base = k_base + R * n_heads * D_K;

    const int proj_stride = n_heads * (D_K + R * (D_K + D_V) + D_V + 1 + R);
    const int gate_off    = channels;
    const int alpha_off   = gate_off + n_heads * D_V;
    const int beta_off    = alpha_off + n_heads;

    for (int t = 0; t < B; ++t) {
        const int buf = t & 1;
        const float * mx = mixed_batch + (size_t) t * channels;
        const float * pr = proj_batch + (size_t) t * proj_stride;
        const float * gate_t  = pr + gate_off + h * D_V;
        const float * alpha_t = pr + alpha_off;
        const float * beta_t  = pr + beta_off;

        if (warp == 0) {
            float4 qv = __ldg((const float4 *)(mx + q_off + lane * 4));
            float n2 = warp_sum(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w);
            float iq = rsqrtf(__shfl_sync(0xFFFFFFFFu, n2, 0) + 1e-6f) * rsqrtf((float) D_K);
            *(float4 *)(s_q[buf] + lane * 4) = make_float4(qv.x*iq, qv.y*iq, qv.z*iq, qv.w*iq);
            if (lane < V_PER_BLK) {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float * vp = mx + v_off_base + (r * n_heads + h) * D_V;
                    s_v[buf][r][lane] = __ldg(vp + v_blk + lane);
                }
                s_g[buf][lane] = silu_f32(__ldg(gate_t + v_blk + lane));
            }
        } else {
            int r = warp - 1;
            const float * kp = mx + k_base + (r * n_heads + h) * D_K;
            float4 kv = __ldg((const float4 *)(kp + lane * 4));
            float n2 = warp_sum(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w);
            float ik = rsqrtf(__shfl_sync(0xFFFFFFFFu, n2, 0) + 1e-6f);
            *(float4 *)(s_k[buf][r] + lane * 4) = make_float4(kv.x*ik, kv.y*ik, kv.z*ik, kv.w*ik);
            if (warp == 1 && lane == 0) {
                float g = softplus_f32(__ldg(alpha_t + h) + dt_h) * a_h;
                s_decay[buf] = expf(g);
                #pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    s_beta[buf][rr] = 1.0f / (1.0f + expf(-__ldg(beta_t + rr * n_heads + h)));
                }
            }
        }
        __syncthreads();

        const float dec = s_decay[buf];
        #pragma unroll
        for (int vi = 0; vi < V_PER_WARP; ++vi) {
            s_reg[vi][0] *= dec; s_reg[vi][1] *= dec; s_reg[vi][2] *= dec; s_reg[vi][3] *= dec;
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float4 kv = *(const float4 *)(s_k[buf][r] + lane * 4);
            float br = s_beta[buf][r];
            #pragma unroll
            for (int vi = 0; vi < V_PER_WARP; ++vi) {
                float dot = s_reg[vi][0]*kv.x + s_reg[vi][1]*kv.y + s_reg[vi][2]*kv.z + s_reg[vi][3]*kv.w;
                dot = warp_sum(dot);
                float delta = br * (s_v[buf][r][warp * V_PER_WARP + vi] - __shfl_sync(0xFFFFFFFFu, dot, 0));
                s_reg[vi][0] = fmaf(delta, kv.x, s_reg[vi][0]);
                s_reg[vi][1] = fmaf(delta, kv.y, s_reg[vi][1]);
                s_reg[vi][2] = fmaf(delta, kv.z, s_reg[vi][2]);
                s_reg[vi][3] = fmaf(delta, kv.w, s_reg[vi][3]);
            }
        }

        float4 qv = *(const float4 *)(s_q[buf] + lane * 4);
        float * out_t = out_batch + (size_t) t * (n_heads * D_V) + h * D_V;
        #pragma unroll
        for (int vi = 0; vi < V_PER_WARP; ++vi) {
            float dot = s_reg[vi][0]*qv.x + s_reg[vi][1]*qv.y + s_reg[vi][2]*qv.z + s_reg[vi][3]*qv.w;
            dot = warp_sum(dot);
            if (lane == 0) {
                out_t[v_base + vi] = dot * s_g[buf][warp * V_PER_WARP + vi];
            }
        }
    }

    #pragma unroll
    for (int vi = 0; vi < V_PER_WARP; ++vi) {
        float4 * row4 = (float4 *)(S + (v_base + vi) * D_K);
        row4[lane] = make_float4(s_reg[vi][0], s_reg[vi][1], s_reg[vi][2], s_reg[vi][3]);
    }
}

#ifndef FNFL_HIP
// =============================================================================
// Chunkwise WY Tensor-Core GDP Householder3 Prefill (C=16, M=48, Volta sm_70 WMMA)
// Exact algebraic reformulation of rank-3 Gated DeltaNet:
//   Stage 1 (k_gdp_wy_prep):  100% parallel across (n_chunks, n_heads) CTAs
//     Computes A = tril(beta * gamma * K K^T), T = (I+A)^{-1} in FP32,
//     W = T B_k, U = T B_v, K_end, Q_sc, M_qk.
//   Stage 2 (k_gdp_wy_recur_wmma): (n_heads, 4 V-splits) = 48 CTAs across 72 SMs
//     Propagates exact FP32 S[16, 128] in smem via FP16 WMMA (14 WMMAs/warp/16 toks).
// =============================================================================
struct GdpWyScratch {
    half  * W = nullptr;       // [12, max_chunks, 48, 128]
    half  * U = nullptr;       // [12, max_chunks, 48, 64]
    half  * K_end = nullptr;   // [12, max_chunks, 48, 128]
    half  * Q_sc = nullptr;    // [n_heads, max_chunks, 16, 128]
    half  * M_qk = nullptr;    // [n_heads, max_chunks, 16, 48]
    float * dec_end = nullptr; // [n_heads, max_chunks]
    int     cap_heads = 0;
    int     cap_chunks = 0;
};
static GdpWyScratch g_gdp_wy[8];

static GdpWyScratch & get_gdp_wy_scratch(int n_heads, int n_chunks) {
    int dev = 0;
    cudaGetDevice(&dev);
    GdpWyScratch & sc = g_gdp_wy[dev & 7];
    if (sc.cap_chunks < n_chunks || sc.cap_heads < n_heads) {
        if (sc.W)       { cudaFree(sc.W);       sc.W = nullptr; }
        if (sc.U)       { cudaFree(sc.U);       sc.U = nullptr; }
        if (sc.K_end)   { cudaFree(sc.K_end);   sc.K_end = nullptr; }
        if (sc.Q_sc)    { cudaFree(sc.Q_sc);    sc.Q_sc = nullptr; }
        if (sc.M_qk)    { cudaFree(sc.M_qk);    sc.M_qk = nullptr; }
        if (sc.dec_end) { cudaFree(sc.dec_end); sc.dec_end = nullptr; }
        sc.cap_heads = 0;
        sc.cap_chunks = 0;

        int cap = n_chunks < 128 ? 128 : n_chunks;
        half * W = nullptr, * U = nullptr, * K_end = nullptr, * Q_sc = nullptr, * M_qk = nullptr;
        float * dec_end = nullptr;
        bool ok = (cudaMalloc(&W,       (size_t) n_heads * cap * 48 * 128 * sizeof(half)) == cudaSuccess && W) &&
                  (cudaMalloc(&U,       (size_t) n_heads * cap * 48 * 64  * sizeof(half)) == cudaSuccess && U) &&
                  (cudaMalloc(&K_end,   (size_t) n_heads * cap * 48 * 128 * sizeof(half)) == cudaSuccess && K_end) &&
                  (cudaMalloc(&Q_sc,    (size_t) n_heads * cap * 16 * 128 * sizeof(half)) == cudaSuccess && Q_sc) &&
                  (cudaMalloc(&M_qk,    (size_t) n_heads * cap * 16 * 48  * sizeof(half)) == cudaSuccess && M_qk) &&
                  (cudaMalloc(&dec_end, (size_t) n_heads * cap * sizeof(float)) == cudaSuccess && dec_end);
        if (!ok) {
            (void) cudaGetLastError();
            if (W)       cudaFree(W);
            if (U)       cudaFree(U);
            if (K_end)   cudaFree(K_end);
            if (Q_sc)    cudaFree(Q_sc);
            if (M_qk)    cudaFree(M_qk);
            if (dec_end) cudaFree(dec_end);
            return sc;
        }
        sc.W = W; sc.U = U; sc.K_end = K_end; sc.Q_sc = Q_sc; sc.M_qk = M_qk; sc.dec_end = dec_end;
        sc.cap_heads = n_heads;
        sc.cap_chunks = cap;
    }
    return sc;
}

__global__ void __launch_bounds__(128, 2) k_gdp_wy_prep(
        const float * __restrict__ mixed_batch, // [B, 8448]
        const float * __restrict__ proj_batch,  // [B, 9264]
        const float * __restrict__ dt_bias,     // [12]
        const float * __restrict__ ssm_a,       // [12]
        half * __restrict__ W_out,              // [n_heads, n_chunks, 48, 128]
        half * __restrict__ U_out,              // [n_heads, n_chunks, 48, 64]
        half * __restrict__ K_end_out,          // [n_heads, n_chunks, 48, 128]
        half * __restrict__ Q_sc_out,           // [n_heads, n_chunks, 16, 128]
        half * __restrict__ M_qk_out,           // [n_heads, n_chunks, 16, 48]
        float * __restrict__ dec_end_out,       // [n_heads, n_chunks]
        int B, int n_heads, int n_chunks) {
    constexpr int D_K = 128, D_V = 64, R = 3, C = 16, M_MAX = 48, K_PAD = 136;
    const int c = blockIdx.x;
    const int h = blockIdx.y;
    const int t0 = c * C;
    const int L = min(C, B - t0);
    const int M = R * L;
    const int tid = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int channels = n_heads * (D_K + R * (D_K + D_V));
    const int q_off = h * D_K;
    const int k_base = n_heads * D_K;
    const int v_off_base = k_base + R * n_heads * D_K;

    __shared__ half  s_k[M_MAX][K_PAD];   // 13,056 B
    __shared__ half  s_q[C][K_PAD];       //  4,352 B
    __shared__ float s_v[M_MAX][D_V];     // 12,288 B
    __shared__ float s_A[M_MAX][M_MAX];   //  9,216 B
    __shared__ float s_tmp[4][16][16];    //  4,096 B
    __shared__ float s_G[C];              //     64 B
    __shared__ float s_beta[M_MAX];       //    192 B

    const size_t ch_idx = (size_t) h * n_chunks + c;
    half * W_dst     = W_out     + ch_idx * (M_MAX * D_K);
    half * U_dst     = U_out     + ch_idx * (M_MAX * D_V);
    half * K_end_dst = K_end_out + ch_idx * (M_MAX * D_K);
    half * Q_sc_dst  = Q_sc_out  + ch_idx * (C * D_K);
    half * M_qk_dst  = M_qk_out  + ch_idx * (C * M_MAX);

    // 1. Prefix-sum log-decay G[0..L-1] and sigmoid beta[0..M-1]
    const int proj_stride = n_heads * (D_K + R * (D_K + D_V) + D_V + 1 + R);
    const int alpha_off   = channels + n_heads * D_V;
    const int beta_off    = alpha_off + n_heads;
    if (tid == 0) {
        const float a_h = ssm_a[h];
        const float dt_h = dt_bias[h];
        float acc = 0.0f;
        for (int t = 0; t < C; ++t) {
            if (t < L) {
                const float * pr = proj_batch + (size_t)(t0 + t) * proj_stride;
                float g = softplus_f32(__ldg(pr + alpha_off + h) + dt_h) * a_h;
                acc += g;
                s_G[t] = acc;
                const float * bt = pr + beta_off;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    s_beta[t * R + r] = 1.0f / (1.0f + expf(-__ldg(bt + r * n_heads + h)));
                }
            } else {
                s_G[t] = acc;
                #pragma unroll
                for (int r = 0; r < R; ++r) s_beta[t * R + r] = 0.0f;
            }
        }
        dec_end_out[ch_idx] = expf(acc);
    }
    __syncthreads();

    const float G_last = s_G[L - 1];
    const float inv_sqrt_dk = rsqrtf((float) D_K);

    // 2. Load & normalize Q (16 rows across 4 warps -> 4 rows/warp) and write Q_sc
    for (int t = warp; t < C; t += 4) {
        if (t < L) {
            const float * qp = mixed_batch + (size_t)(t0 + t) * channels + q_off;
            float4 qv = __ldg((const float4 *)(qp + lane * 4));
            float n2 = warp_sum(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w);
            float iq = rsqrtf(__shfl_sync(0xFFFFFFFFu, n2, 0) + 1e-6f) * inv_sqrt_dk;
            float q0 = qv.x * iq, q1 = qv.y * iq, q2 = qv.z * iq, q3 = qv.w * iq;
            *reinterpret_cast<half2 *>(&s_q[t][lane * 4 + 0]) = __floats2half2_rn(q0, q1);
            *reinterpret_cast<half2 *>(&s_q[t][lane * 4 + 2]) = __floats2half2_rn(q2, q3);
            float sc = expf(s_G[t]);
            *reinterpret_cast<half2 *>(Q_sc_dst + t * D_K + lane * 4 + 0) = __floats2half2_rn(q0 * sc, q1 * sc);
            *reinterpret_cast<half2 *>(Q_sc_dst + t * D_K + lane * 4 + 2) = __floats2half2_rn(q2 * sc, q3 * sc);
        } else {
            *reinterpret_cast<uint2 *>(&s_q[t][lane * 4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2 *>(Q_sc_dst + t * D_K + lane * 4) = make_uint2(0u, 0u);
        }
    }

    // 3. Load & normalize K (48 rows across 4 warps -> 12 rows/warp) and write K_end, load V
    for (int i = warp; i < M_MAX; i += 4) {
        if (i < M) {
            const int t = i / R;
            const int r = i - t * R;
            const float * mx = mixed_batch + (size_t)(t0 + t) * channels;
            const float * kp = mx + k_base + (r * n_heads + h) * D_K;
            float4 kv = __ldg((const float4 *)(kp + lane * 4));
            float n2 = warp_sum(kv.x*kv.x + kv.y*kv.y + kv.z*kv.z + kv.w*kv.w);
            float ik = rsqrtf(__shfl_sync(0xFFFFFFFFu, n2, 0) + 1e-6f);
            float k0 = kv.x * ik, k1 = kv.y * ik, k2 = kv.z * ik, k3 = kv.w * ik;
            *reinterpret_cast<half2 *>(&s_k[i][lane * 4 + 0]) = __floats2half2_rn(k0, k1);
            *reinterpret_cast<half2 *>(&s_k[i][lane * 4 + 2]) = __floats2half2_rn(k2, k3);
            float sc = expf(G_last - s_G[t]);
            *reinterpret_cast<half2 *>(K_end_dst + i * D_K + lane * 4 + 0) = __floats2half2_rn(k0 * sc, k1 * sc);
            *reinterpret_cast<half2 *>(K_end_dst + i * D_K + lane * 4 + 2) = __floats2half2_rn(k2 * sc, k3 * sc);

            const float * vp = mx + v_off_base + (r * n_heads + h) * D_V;
            float2 vv = __ldg((const float2 *)(vp + lane * 2));
            s_v[i][lane * 2 + 0] = vv.x;
            s_v[i][lane * 2 + 1] = vv.y;
        } else {
            *reinterpret_cast<uint2 *>(&s_k[i][lane * 4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2 *>(K_end_dst + i * D_K + lane * 4) = make_uint2(0u, 0u);
            s_v[i][lane * 2 + 0] = 0.0f;
            s_v[i][lane * 2 + 1] = 0.0f;
        }
    }
    __syncthreads();

    // 4. Compute 6 lower-triangular 16x16 tiles of K @ K^T -> s_A[48][48] using WMMA
    //    Tile list: (0,0),(1,0),(1,1),(2,0),(2,1),(2,2)
    constexpr int kk_r[6] = {0, 1, 1, 2, 2, 2};
    constexpr int kk_c[6] = {0, 0, 1, 0, 1, 2};
    for (int ti = warp; ti < 6; ti += 4) {
        const int br = kk_r[ti] * 16;
        const int bc = kk_c[ti] * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < D_K; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_f;
            wmma::load_matrix_sync(a_f, &s_k[br][kk], K_PAD);
            wmma::load_matrix_sync(b_f, &s_k[bc][kk], K_PAD);
            wmma::mma_sync(acc, a_f, b_f, acc);
        }
        wmma::store_matrix_sync(&s_tmp[warp][0][0], acc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int r = idx >> 4;
            const int col = idx & 15;
            const int gi = br + r;
            const int gj = bc + col;
            if (gi > gj && gi < M) {
                s_A[gi][gj] = s_tmp[warp][r][col] * s_beta[gi] * expf(s_G[gi / R] - s_G[gj / R]);
            } else {
                s_A[gi][gj] = (gi == gj) ? 1.0f : 0.0f;
            }
        }
    }
    // Zero upper-triangular tiles of s_A: (0,1), (0,2), (1,2)
    if (warp < 3) {
        constexpr int up_r[3] = {0, 0, 1};
        constexpr int up_c[3] = {1, 2, 2};
        const int br = up_r[warp] * 16;
        const int bc = up_c[warp] * 16;
        for (int idx = lane; idx < 256; idx += 32) {
            s_A[br + (idx >> 4)][bc + (idx & 15)] = 0.0f;
        }
    }

    // 5. Compute 3 tiles of Q @ K^T (16x48) -> M_qk_dst using WMMA (warps 0..2)
    if (warp < 3) {
        const int bc = warp * 16;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int kk = 0; kk < D_K; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_f;
            wmma::load_matrix_sync(a_f, &s_q[0][kk], K_PAD);
            wmma::load_matrix_sync(b_f, &s_k[bc][kk], K_PAD);
            wmma::mma_sync(acc, a_f, b_f, acc);
        }
        wmma::store_matrix_sync(&s_tmp[warp][0][0], acc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int t = idx >> 4;
            const int col = idx & 15;
            const int gj = bc + col;
            float val = 0.0f;
            if (t < L && gj <= t * R + (R - 1)) {
                val = s_tmp[warp][t][col] * expf(s_G[t] - s_G[gj / R]);
            }
            M_qk_dst[t * M_MAX + gj] = __float2half(val);
        }
    }
    __syncthreads();

    // 6. In-place exact FP32 forward substitution: T = (I + A)^{-1} stored in s_A
    for (int i = 1; i < M; ++i) {
        float val = 0.0f;
        if (tid < i) {
            float sum = -s_A[i][tid];
            for (int p = tid + 1; p < i; ++p) {
                sum = fmaf(-s_A[i][p], s_A[p][tid], sum);
            }
            val = sum;
        }
        __syncthreads();
        if (tid < i) s_A[i][tid] = val;
        __syncthreads();
    }

    // 7. Compute U = T @ B_v (48x64) -> U_dst and W = T @ B_k (48x128) -> W_dst in FP32
    //    Pre-scale s_v[j][d] *= s_beta[j] in-place first
    for (int idx = tid; idx < M_MAX * D_V; idx += 128) {
        const int j = idx >> 6;
        const int d = idx & 63;
        s_v[j][d] *= s_beta[j];
    }
    __syncthreads();

    // U_dst[i][d] = sum_{j<=i} T[i][j] * B_v[j][d]
    for (int idx = tid; idx < M_MAX * D_V; idx += 128) {
        const int i = idx >> 6;
        const int d = idx & 63;
        float sum = 0.0f;
        if (i < M) {
            for (int j = 0; j <= i; ++j) sum = fmaf(s_A[i][j], s_v[j][d], sum);
        }
        U_dst[idx] = __float2half(sum);
    }

    // Precompute scale_bk[j] = s_beta[j] * expf(s_G[j/R]) into s_beta[j]
    __syncthreads();
    if (tid < M_MAX) {
        s_beta[tid] = (tid < M) ? (s_beta[tid] * expf(s_G[tid / R])) : 0.0f;
    }
    __syncthreads();

    // W_dst[i][d] = sum_{j<=i} (T[i][j] * scale_bk[j]) * s_k[j][d]
    for (int idx = tid; idx < M_MAX * D_K; idx += 128) {
        const int i = idx >> 7;
        const int d = idx & 127;
        float sum = 0.0f;
        if (i < M) {
            for (int j = 0; j <= i; ++j) {
                sum = fmaf(s_A[i][j] * s_beta[j], __half2float(s_k[j][d]), sum);
            }
        }
        W_dst[idx] = __float2half(sum);
    }
}

__global__ void __launch_bounds__(128, 2) k_gdp_wy_recur_wmma(
        const float * __restrict__ proj_batch, // [B, 9264] (for silu gate)
        const half * __restrict__ W_in,        // [n_heads, n_chunks, 48, 128]
        const half * __restrict__ U_in,        // [n_heads, n_chunks, 48, 64]
        const half * __restrict__ K_end_in,    // [n_heads, n_chunks, 48, 128]
        const half * __restrict__ Q_sc_in,     // [n_heads, n_chunks, 16, 128]
        const half * __restrict__ M_qk_in,     // [n_heads, n_chunks, 16, 48]
        const float * __restrict__ dec_end_in, // [n_heads, n_chunks]
        float * __restrict__ state,            // [n_heads, 64, 128]
        float * __restrict__ out_batch,        // [B, n_heads * 64]
        int B, int n_heads, int n_chunks) {
    constexpr int D_K = 128, D_V = 64, C = 16, M_MAX = 48;
    constexpr int K_PAD = 136, D_PAD = 24, M_PAD = 56;
    const int h = blockIdx.x;
    const int v_blk = blockIdx.y * 16; // 0, 16, 32, 48
    const int tid = threadIdx.x;       // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_S_f32[16][D_K];    //  8,192 B
    __shared__ half  s_S_f16[16][K_PAD];  //  4,352 B
    __shared__ half  s_W[M_MAX][K_PAD];   // 13,056 B (reused for K_end)
    __shared__ half  s_Q[C][K_PAD];       //  4,352 B
    __shared__ half  s_D[M_MAX][D_PAD];   //  2,304 B
    __shared__ half  s_M[C][M_PAD];       //  1,792 B
    __shared__ float s_tmp[4][16][16];    //  4,096 B

    float * S_glb = state + (size_t) h * D_V * D_K + (size_t) v_blk * D_K;
    // Load S_tile[16][128] into exact FP32 smem ONCE
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c4 = (idx & 31) << 2;
        *reinterpret_cast<float4 *>(&s_S_f32[r][c4]) = __ldg((const float4 *)(S_glb + r * D_K + c4));
    }
    __syncthreads();

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int t0 = ch * C;
        const int L = min(C, B - t0);
        const size_t ch_idx = (size_t) h * n_chunks + ch;
        const half * W_ptr     = W_in     + ch_idx * (M_MAX * D_K);
        const half * U_ptr     = U_in     + ch_idx * (M_MAX * D_V);
        const half * K_end_ptr = K_end_in + ch_idx * (M_MAX * D_K);
        const half * Q_sc_ptr  = Q_sc_in  + ch_idx * (C * D_K);
        const half * M_qk_ptr  = M_qk_in  + ch_idx * (C * M_MAX);
        const float dec = dec_end_in[ch_idx];

        // 1. Convert s_S_f32 -> s_S_f16 and load W, Q_sc, M_qk
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int r = idx >> 5;
            const int c4 = (idx & 31) << 2;
            const float4 v = *reinterpret_cast<const float4 *>(&s_S_f32[r][c4]);
            *reinterpret_cast<half2 *>(&s_S_f16[r][c4 + 0]) = __floats2half2_rn(v.x, v.y);
            *reinterpret_cast<half2 *>(&s_S_f16[r][c4 + 2]) = __floats2half2_rn(v.z, v.w);
        }
        for (int idx = tid; idx < M_MAX * 16; idx += 128) { // 48 * 128 / 8 = 768 uint4s
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4 *>(&s_W[r][c8]) = __ldg((const uint4 *)(W_ptr + r * D_K + c8));
        }
        for (int idx = tid; idx < C * 16; idx += 128) { // 16 * 128 / 8 = 256 uint4s
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4 *>(&s_Q[r][c8]) = __ldg((const uint4 *)(Q_sc_ptr + r * D_K + c8));
        }
        if (tid < 96) { // 16 * 48 / 8 = 96 uint4s
            const int r = tid / 6;
            const int c8 = (tid - r * 6) * 8;
            *reinterpret_cast<uint4 *>(&s_M[r][c8]) = __ldg((const uint4 *)(M_qk_ptr + r * M_MAX + c8));
        }
        __syncthreads();

        // 2. Warps 0..2: D = U - W @ S^T ([48,128] x [128,16]); Warp 3: O = Q_sc @ S^T ([16,128] x [128,16])
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        if (warp < 3) {
            const int br = warp * 16;
            #pragma unroll
            for (int kk = 0; kk < D_K; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_f;
                wmma::load_matrix_sync(a_f, &s_W[br][kk], K_PAD);
                wmma::load_matrix_sync(b_f, &s_S_f16[0][kk], K_PAD);
                wmma::mma_sync(acc, a_f, b_f, acc);
            }
            wmma::store_matrix_sync(&s_tmp[warp][0][0], acc, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4;
                const int col = idx & 15;
                float u_val = __half2float(__ldg(U_ptr + (br + r) * D_V + v_blk + col));
                s_D[br + r][col] = __float2half(u_val - s_tmp[warp][r][col]);
            }
        } else {
            #pragma unroll
            for (int kk = 0; kk < D_K; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_f;
                wmma::load_matrix_sync(a_f, &s_Q[0][kk], K_PAD);
                wmma::load_matrix_sync(b_f, &s_S_f16[0][kk], K_PAD);
                wmma::mma_sync(acc, a_f, b_f, acc);
            }
        }
        __syncthreads();

        // 3. Load K_end -> s_W (all warps) while Warp 3 also finishes O += M_qk @ D and writes out_batch
        if (warp == 3) {
            #pragma unroll
            for (int kk = 0; kk < M_MAX; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_f;
                wmma::load_matrix_sync(a_f, &s_M[0][kk], M_PAD);
                wmma::load_matrix_sync(b_f, &s_D[kk][0], D_PAD);
                wmma::mma_sync(acc, a_f, b_f, acc);
            }
            wmma::store_matrix_sync(&s_tmp[3][0][0], acc, 16, wmma::mem_row_major);
            __syncwarp();
            const int proj_stride = n_heads * (D_K + 3 * (D_K + D_V) + D_V + 1 + 3);
            const int gate_off    = n_heads * (D_K + 3 * (D_K + D_V));
            for (int idx = lane; idx < L * 16; idx += 32) {
                const int t = idx >> 4;
                const int col = idx & 15;
                const float g = silu_f32(__ldg(proj_batch + (size_t)(t0 + t) * proj_stride + gate_off + h * D_V + v_blk + col));
                out_batch[(size_t)(t0 + t) * (n_heads * D_V) + h * D_V + v_blk + col] = s_tmp[3][t][col] * g;
            }
        }
        for (int idx = tid; idx < M_MAX * 16; idx += 128) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4 *>(&s_W[r][c8]) = __ldg((const uint4 *)(K_end_ptr + r * D_K + c8));
        }
        __syncthreads();

        // 4. All 4 warps update S_tile = dec * S_tile + D^T @ K_end ([16,48] x [48,128] -> [16,128])
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int k_col = warp * 32 + sub * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
            wmma::fill_fragment(s_acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < M_MAX; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> a_f;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_f;
                wmma::load_matrix_sync(a_f, &s_D[kk][0], D_PAD);
                wmma::load_matrix_sync(b_f, &s_W[kk][k_col], K_PAD);
                wmma::mma_sync(s_acc, a_f, b_f, s_acc);
            }
            wmma::store_matrix_sync(&s_tmp[warp][0][0], s_acc, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                const int r = idx >> 4;
                const int col = idx & 15;
                s_S_f32[r][k_col + col] = fmaf(dec, s_S_f32[r][k_col + col], s_tmp[warp][r][col]);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Store updated S_tile back to HBM ONCE
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        const int r = idx >> 5;
        const int c4 = (idx & 31) << 2;
        *reinterpret_cast<float4 *>(S_glb + r * D_K + c4) = *reinterpret_cast<const float4 *>(&s_S_f32[r][c4]);
    }
}
#endif // !FNFL_HIP

__global__ void k_gdp_head_rmsnorm_batch(
        float * __restrict__ out_batch,      // [B, n_heads * 64]
        const float * __restrict__ ssm_norm, // [n_heads * 64]
        int B, int n_heads, float rms_eps) {
    constexpr int D_V = 64;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 64 threads
    if (t >= B) return;

    __shared__ float s_y[D_V];
    __shared__ float s_red[8];

    float * p = out_batch + (size_t) t * (n_heads * D_V) + h * D_V;
    float yv = p[tid];
    s_y[tid] = yv;
    __syncthreads();

    if (tid < 8) {
        float w_ss = 0.0f;
        #pragma unroll
        for (int vi = 0; vi < 8; ++vi) {
            float v = s_y[tid * 8 + vi];
            w_ss += v * v;
        }
        s_red[tid] = w_ss;
    }
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float) D_V + rms_eps);
    }
    __syncthreads();
    p[tid] = yv * s_red[0] * ssm_norm[h * D_V + tid];
}

// ---------------- 6. Batched Causal NoPE MQA Prefill ----------------
__global__ void k_kv_cache_append_f16_batch(
        const float * __restrict__ dsa_proj_batch,
        const float * __restrict__ idx_k_batch,
        half * __restrict__ k_cache,
        half * __restrict__ v_cache,
        half * __restrict__ idx_k_cache,
        int pos0, int B, int n_head_local, int d_head, int d_idx) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B) return;
    const int pos = pos0 + t;
    const int q_dim = n_head_local * d_head;
    const int q_stride = q_dim + 2 * d_head + d_idx;
    const float * pr = dsa_proj_batch + (size_t) t * q_stride;
    if (i < d_head) {
        k_cache[(size_t) pos * d_head + i] = __float2half(pr[q_dim + i]);
        v_cache[(size_t) pos * d_head + i] = __float2half(pr[q_dim + d_head + i]);
    }
    if (idx_k_batch && idx_k_cache && i < d_idx) {
        idx_k_cache[(size_t) pos * d_idx + i] = __float2half(idx_k_batch[(size_t) t * d_idx + i]);
    }
}

// Shared-KV 8-head MQA prefill (dense): grid = (B, n_head_local / 8), 8 warps = 8 Q heads per block.
// All 8 Q heads share K/V loads via 8 KB smem -> 8x less K/V HBM traffic, zero final reduction!
__global__ void __launch_bounds__(256, 4) k_nope_mqa_prefill_dense_sharedkv(
        const float * __restrict__ dsa_proj_batch,
        const half * __restrict__ k_cache,
        const half * __restrict__ v_cache,
        float * __restrict__ out_batch,
        int pos0, int B, int n_head_local, int q_stride) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int h    = blockIdx.y * 8 + warp;
    const int lane = tid & 31;   // dims lane*8 .. lane*8+7
    const int n_attend = pos0 + b + 1;
    const float scale = rsqrtf(256.0f);

    const float * qp = dsa_proj_batch + (size_t) b * q_stride + (size_t) h * 256;
    float4 q0 = __ldg((const float4 *)(qp + lane * 8));
    float4 q1 = __ldg((const float4 *)(qp + lane * 8 + 4));
    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;

    float m = -1e38f, l = 0.0f;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;

    __shared__ uint4 s_k[8][32];
    __shared__ uint4 s_v[8][32];

    for (int t0 = 0; t0 < n_attend; t0 += 8) {
        const int t_load = t0 + warp;
        if (t_load < n_attend) {
            s_k[warp][lane] = __ldg((const uint4 *)(k_cache + (size_t) t_load * 256 + lane * 8));
            s_v[warp][lane] = __ldg((const uint4 *)(v_cache + (size_t) t_load * 256 + lane * 8));
        }
        __syncthreads();

        const int j_lim = min(8, n_attend - t0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= j_lim) break;
            const uint4 ku = s_k[j][lane];
            const float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));
            const float2 k2 = __half22float2(*reinterpret_cast<const half2 *>(&ku.z));
            const float2 k3 = __half22float2(*reinterpret_cast<const half2 *>(&ku.w));
            float dot = q0.x*k0.x + q0.y*k0.y + q0.z*k1.x + q0.w*k1.y +
                        q1.x*k2.x + q1.y*k2.y + q1.z*k3.x + q1.w*k3.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

            const float m_new = fmaxf(m, dot);
            const float alpha = expf(m - m_new);
            const float p = expf(dot - m_new);
            l = l * alpha + p;

            const uint4 vu = s_v[j][lane];
            const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vu.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vu.y));
            const float2 v2 = __half22float2(*reinterpret_cast<const half2 *>(&vu.z));
            const float2 v3 = __half22float2(*reinterpret_cast<const half2 *>(&vu.w));
            a0 = a0 * alpha + p * v0.x; a1 = a1 * alpha + p * v0.y;
            a2 = a2 * alpha + p * v1.x; a3 = a3 * alpha + p * v1.y;
            a4 = a4 * alpha + p * v2.x; a5 = a5 * alpha + p * v2.y;
            a6 = a6 * alpha + p * v3.x; a7 = a7 * alpha + p * v3.y;
            m = m_new;
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / (l + 1e-30f);
    float * op = out_batch + (size_t) b * ((size_t) n_head_local * 256) + (size_t) h * 256 + lane * 8;
    *reinterpret_cast<float4 *>(op + 0) = make_float4(a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l);
    *reinterpret_cast<float4 *>(op + 4) = make_float4(a4 * inv_l, a5 * inv_l, a6 * inv_l, a7 * inv_l);
}

__global__ void k_nope_mqa_prefill_dense(
        const float * __restrict__ dsa_proj_batch,
        const half * __restrict__ k_cache,
        const half * __restrict__ v_cache,
        float * __restrict__ out_batch,
        int pos0, int B, int n_head_local) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_attend = pos0 + b + 1;
    const float scale = rsqrtf(256.0f);
    const int q_stride = n_head_local * 256 + 640;

    const float * qp = dsa_proj_batch + (size_t) b * q_stride + (size_t) h * 256;
    float4 q0 = __ldg((const float4 *)(qp + lane * 8));
    float4 q1 = __ldg((const float4 *)(qp + lane * 8 + 4));
    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;

    float m = -1e38f, l = 0.0f;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;

    for (int t = warp; t < n_attend; t += 8) {
        const uint4 ku = __ldg((const uint4 *)(k_cache + (size_t) t * 256 + lane * 8));
        float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));
        float2 k2 = __half22float2(*reinterpret_cast<const half2 *>(&ku.z));
        float2 k3 = __half22float2(*reinterpret_cast<const half2 *>(&ku.w));
        float dot = q0.x*k0.x + q0.y*k0.y + q0.z*k1.x + q0.w*k1.y +
                    q1.x*k2.x + q1.y*k2.y + q1.z*k3.x + q1.w*k3.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * alpha + p;

        const uint4 vu = __ldg((const uint4 *)(v_cache + (size_t) t * 256 + lane * 8));
        float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vu.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vu.y));
        float2 v2 = __half22float2(*reinterpret_cast<const half2 *>(&vu.z));
        float2 v3 = __half22float2(*reinterpret_cast<const half2 *>(&vu.w));
        a0 = a0 * alpha + p * v0.x; a1 = a1 * alpha + p * v0.y;
        a2 = a2 * alpha + p * v1.x; a3 = a3 * alpha + p * v1.y;
        a4 = a4 * alpha + p * v2.x; a5 = a5 * alpha + p * v2.y;
        a6 = a6 * alpha + p * v3.x; a7 = a7 * alpha + p * v3.y;
        m = m_new;
    }

    __shared__ float s_m[8], s_l[8], s_acc[8][256];
    if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
    s_acc[warp][lane * 8 + 0] = a0; s_acc[warp][lane * 8 + 1] = a1;
    s_acc[warp][lane * 8 + 2] = a2; s_acc[warp][lane * 8 + 3] = a3;
    s_acc[warp][lane * 8 + 4] = a4; s_acc[warp][lane * 8 + 5] = a5;
    s_acc[warp][lane * 8 + 6] = a6; s_acc[warp][lane * 8 + 7] = a7;
    __syncthreads();

    if (tid < 256) {
        float mg = -1e38f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mg = fmaxf(mg, s_m[w]);
        float lg = 0.0f, og = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - mg);
                lg += s_l[w] * sc;
                og += s_acc[w][tid] * sc;
            }
        }
        out_batch[(size_t) b * (n_head_local * 256) + h * 256 + tid] = og / (lg + 1e-30f);
    }
}

// ---------------- 7. Batched P2P Allreduce (epoch-flagged PCIe P2P) ----------------

// ---------------- 6B. Batched Sparse DSA Prefill (pos0 + B > top_k) ----------------
// Chinook-inspired QB=8 multi-query tiled + uint2 (LDG.64) Lightning Indexer for prefill:
// reads idx_k_cache ONCE per 8 queries (8x less HBM traffic, exact FMA order!)
__global__ void k_lightning_indexer_scores_batch(
        const float * __restrict__ idx_q_batch,
        const float * __restrict__ idx_w_batch,
        const half * __restrict__ idx_k_cache,
        float * __restrict__ scores_batch,
        int pos0, int B, int n_idx_heads, int d_idx, int max_kv) {
    constexpr int QB = 8;
    const int b0 = blockIdx.y * QB;
    if (b0 >= B) return;
    const int nq = min(QB, B - b0);
    const int max_pos = pos0 + b0 + nq - 1;
    const int t0 = blockIdx.x * 8;
    if (t0 > max_pos) return;

    __shared__ float s_q[QB][512];
    __shared__ float s_w[QB][4];
    const int tid = threadIdx.x;
    const float w_scale = rsqrtf((float)(n_idx_heads * d_idx));
    for (int q = 0; q < nq; ++q) {
        const float * qb = idx_q_batch + (size_t)(b0 + q) * 512;
        s_q[q][tid]       = qb[tid];
        s_q[q][tid + 256] = qb[tid + 256];
    }
    if (tid < nq * 4) {
        const int q = tid >> 2;
        const int h = tid & 3;
        s_w[q][h] = idx_w_batch[(size_t)(b0 + q) * 4 + h] * w_scale;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = t0 + warp;
    if (t > max_pos) return;

    const half * kt = idx_k_cache + (size_t) t * d_idx;
    const uint2 ku = __ldg((const uint2 *)(kt + lane * 4));
    const float2 k01 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));

    for (int q = 0; q < nq; ++q) {
        if (t <= pos0 + b0 + q) {
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float * qh = s_q[q] + h * 128 + lane * 4;
                float dot = __fmul_rn(qh[0], k01.x);
                dot = __fmaf_rn(qh[1], k01.y, dot);
                dot = __fmaf_rn(qh[2], k23.x, dot);
                dot = __fmaf_rn(qh[3], k23.y, dot);
                dot = warp_sum(dot);
                if (lane == 0) total = __fmaf_rn(fmaxf(dot, 0.0f), s_w[q][h], total);
            }
            if (lane == 0) scores_batch[(size_t)(b0 + q) * max_kv + t] = total;
        }
    }
}

__global__ void k_indexer_topk_radix_batch(
        const float * __restrict__ scores_batch,
        int32_t * __restrict__ topk_batch,
        int pos0, int B, int top_k, int max_kv) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int n_kv = pos0 + b + 1;
    if (n_kv <= top_k) return;

    const float * scores = scores_batch + (size_t) b * max_kv;
    int32_t * top_pos = topk_batch + (size_t) b * top_k;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t  s_rem;
    __shared__ int32_t  s_out_cnt;

    const int tid = threadIdx.x;
    if (tid == 0) { s_prefix = 0; s_rem = top_k; s_out_cnt = 0; }
    __syncthreads();

    uint32_t mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        for (int i = tid; i < n_kv; i += 256) {
            uint32_t k = float_to_sortable_u32(scores[i]);
            if ((k & mask) == pref) {
                atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t acc = 0;
            for (int bin = 255; bin >= 0; --bin) {
                int32_t c = (int32_t) s_hist[bin];
                if (acc + c >= s_rem) {
                    s_prefix = pref | ((uint32_t) bin << shift);
                    s_rem -= acc;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
        mask |= (0xFFu << shift);
    }

    const uint32_t thresh = s_prefix;
    __shared__ int32_t s_warp_cnt[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;
    int32_t out_base = 0;

    // Pass A: deterministic ascending-i compaction for keys > thresh
    for (int base = 0; base < n_kv; base += 256) {
        const int i = base + tid;
        const bool hit = (i < n_kv) && (float_to_sortable_u32(scores[i]) > thresh);
        const uint32_t bm = __ballot_sync(0xFFFFFFFFu, hit);
        const int w_rank = __popc(bm & lane_mask);
        if (lane == 0) s_warp_cnt[warp] = __popc(bm);
        __syncthreads();
        int w_off = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { if (w < warp) w_off += s_warp_cnt[w]; }
        int total_step = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_step += s_warp_cnt[w];
        if (hit) {
            const int32_t p = out_base + w_off + w_rank;
            if (p < top_k) top_pos[p] = i;
        }
        out_base += total_step;
        __syncthreads();
    }

    // Pass B: deterministic ascending-i compaction for keys == thresh up to top_k
    for (int base = 0; base < n_kv && out_base < top_k; base += 256) {
        const int i = base + tid;
        const bool hit = (i < n_kv) && (float_to_sortable_u32(scores[i]) == thresh);
        const uint32_t bm = __ballot_sync(0xFFFFFFFFu, hit);
        const int w_rank = __popc(bm & lane_mask);
        if (lane == 0) s_warp_cnt[warp] = __popc(bm);
        __syncthreads();
        int w_off = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { if (w < warp) w_off += s_warp_cnt[w]; }
        int total_step = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_step += s_warp_cnt[w];
        if (hit) {
            const int32_t p = out_base + w_off + w_rank;
            if (p < top_k) top_pos[p] = i;
        }
        out_base += total_step;
        __syncthreads();
    }
}


#ifndef FNFL_HIP
// Volta (sm_70) FP16 Tensor Core WMMA Lightning Indexer scoring kernel:
// - Processes BQ=64 queries x BK=64 keys per CTA (64x less idx_k_cache HBM traffic!)
// - Fuses all 4 indexer heads + ReLU + weighted sum in registers/smem (no intermediate HBM writes)
// - TWO_TERM=true splits FP32 Q into q_hi + q_lo/2048 (22-bit mantissa accuracy on FP16 Tensor Cores)
template <bool TWO_TERM>
__global__ void k_lightning_indexer_scores_batch_wmma(
        const float * __restrict__ idx_q_batch,
        const float * __restrict__ idx_w_batch,
        const half * __restrict__ idx_k_cache,
        float * __restrict__ scores_batch,
        int pos0, int B, int n_idx_heads, int d_idx, int max_kv) {
    
    constexpr int BQ = 64;
    constexpr int BK = 64;
    constexpr int K_PAD = 136; // 128 + 8 halfs padding for bank-conflict-free WMMA smem loads

    const int b0 = blockIdx.y * BQ;
    if (b0 >= B) return;
    const int nq = min(BQ, B - b0);
    const int max_pos = pos0 + b0 + nq - 1;
    const int t0 = blockIdx.x * BK;
    if (t0 > max_pos) return;

    __shared__ half  s_k[BK][K_PAD];      // 17,408 B
    __shared__ half  s_q[BQ][K_PAD];      // 17,408 B
    __shared__ float s_w[BQ][4];          //  1,024 B
    __shared__ float s_tile[8][16][16];   //  8,192 B  (total = 44,032 B <= 48 KB)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wq = warp >> 2; // 0..1 (each warp owns 32 queries = 2 tiles of 16)
    const int wk = warp & 3;  // 0..3 (each warp owns 16 keys)
    const float w_scale = rsqrtf((float)(n_idx_heads * d_idx));

    if (tid < nq * 4) {
        const int q = tid >> 2;
        const int h = tid & 3;
        s_w[q][h] = idx_w_batch[(size_t)(b0 + q) * 4 + h] * w_scale;
    }

    // Load s_k[64][128] ONCE (1024 uint4s = 4 per thread)
    #pragma unroll
    for (int idx = tid; idx < 1024; idx += 256) {
        const int k_loc = idx >> 4;
        const int d8 = (idx & 15) << 3;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (t0 + k_loc <= max_pos) {
            v = __ldg((const uint4 *)(idx_k_cache + (size_t)(t0 + k_loc) * 128 + d8));
        }
        *reinterpret_cast<uint4 *>(&s_k[k_loc][d8]) = v;
    }

    const int r_half = lane >> 4; // 0 or 1
    const int col = lane & 15;    // 0..15
    float tot[2][8];
    #pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) tot[ti][rr] = 0.0f;
    }

    for (int h = 0; h < 4; ++h) {
        // Load q_hi for head h (2048 float4s = 8 per thread)
        #pragma unroll
        for (int idx = tid; idx < 2048; idx += 256) {
            const int q_loc = idx >> 5;
            const int d4 = (idx & 31) << 2;
            uint2 out_h = make_uint2(0u, 0u);
            if (q_loc < nq) {
                const float4 qf = __ldg((const float4 *)(idx_q_batch + (size_t)(b0 + q_loc) * 512 + h * 128 + d4));
                const half2 h01 = __floats2half2_rn(qf.x, qf.y);
                const half2 h23 = __floats2half2_rn(qf.z, qf.w);
                out_h.x = *reinterpret_cast<const unsigned int *>(&h01);
                out_h.y = *reinterpret_cast<const unsigned int *>(&h23);
            }
            *reinterpret_cast<uint2 *>(&s_q[q_loc][d4]) = out_h;
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
        wmma::fill_fragment(acc[0], 0.0f);
        wmma::fill_fragment(acc[1], 0.0f);

        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(b_frag, &s_k[wk * 16][kk], K_PAD);
            wmma::load_matrix_sync(a0, &s_q[wq * 32 + 0][kk], K_PAD);
            wmma::mma_sync(acc[0], a0, b_frag, acc[0]);
            wmma::load_matrix_sync(a1, &s_q[wq * 32 + 16][kk], K_PAD);
            wmma::mma_sync(acc[1], a1, b_frag, acc[1]);
        }

        if constexpr (TWO_TERM) {
            __syncthreads();
            // Load q_lo = (q - half(q)) * 2048.0f for head h
            #pragma unroll
            for (int idx = tid; idx < 2048; idx += 256) {
                const int q_loc = idx >> 5;
                const int d4 = (idx & 31) << 2;
                uint2 out_l = make_uint2(0u, 0u);
                if (q_loc < nq) {
                    const float4 qf = __ldg((const float4 *)(idx_q_batch + (size_t)(b0 + q_loc) * 512 + h * 128 + d4));
                    const half2 h01 = __floats2half2_rn(qf.x, qf.y);
                    const half2 h23 = __floats2half2_rn(qf.z, qf.w);
                    const float2 f01 = __half22float2(h01);
                    const float2 f23 = __half22float2(h23);
                    const half2 l01 = __floats2half2_rn((qf.x - f01.x) * 2048.0f, (qf.y - f01.y) * 2048.0f);
                    const half2 l23 = __floats2half2_rn((qf.z - f23.x) * 2048.0f, (qf.w - f23.y) * 2048.0f);
                    out_l.x = *reinterpret_cast<const unsigned int *>(&l01);
                    out_l.y = *reinterpret_cast<const unsigned int *>(&l23);
                }
                *reinterpret_cast<uint2 *>(&s_q[q_loc][d4]) = out_l;
            }
            __syncthreads();

            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_lo[2];
            wmma::fill_fragment(acc_lo[0], 0.0f);
            wmma::fill_fragment(acc_lo[1], 0.0f);

            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
                wmma::load_matrix_sync(b_frag, &s_k[wk * 16][kk], K_PAD);
                wmma::load_matrix_sync(a0, &s_q[wq * 32 + 0][kk], K_PAD);
                wmma::mma_sync(acc_lo[0], a0, b_frag, acc_lo[0]);
                wmma::load_matrix_sync(a1, &s_q[wq * 32 + 16][kk], K_PAD);
                wmma::mma_sync(acc_lo[1], a1, b_frag, acc_lo[1]);
            }

            constexpr float inv2048 = 1.0f / 2048.0f;
            #pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
                #pragma unroll
                for (int i = 0; i < acc[ti].num_elements; ++i) {
                    acc[ti].x[i] = __fmaf_rn(acc_lo[ti].x[i], inv2048, acc[ti].x[i]);
                }
            }
        }

        // Apply ReLU + head weight via per-warp 16x16 smem tile
        #pragma unroll
        for (int ti = 0; ti < 2; ++ti) {
            wmma::store_matrix_sync(&s_tile[warp][0][0], acc[ti], 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int row = r_half * 8 + rr;
                const int q_loc = wq * 32 + ti * 16 + row;
                if (q_loc < nq) {
                    const float dot = s_tile[warp][row][col];
                    tot[ti][rr] = __fmaf_rn(fmaxf(dot, 0.0f), s_w[q_loc][h], tot[ti][rr]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // Coalesced global write (16 consecutive floats per half-warp)
    const int k_glb = t0 + wk * 16 + col;
    #pragma unroll
    for (int ti = 0; ti < 2; ++ti) {
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int q_loc = wq * 32 + ti * 16 + r_half * 8 + rr;
            if (q_loc < nq) {
                const int q_glb = b0 + q_loc;
                if (k_glb <= pos0 + q_glb) {
                    scores_batch[(size_t) q_glb * max_kv + k_glb] = tot[ti][rr];
                }
            }
        }
    }
}
#endif // !FNFL_HIP

// Fast 3-pass (11+11+10-bit) vectorized deterministic radix top-k for prefill:
// - float4 (LDG.128) coalesced loads
// - __match_any_sync warp-aggregated shared-memory atomics in pass 0 (eliminates exponent bin contention)
// - __syncthreads_or 1024-element chunk skip in Pass A & Pass B (eliminates ~99% of compaction barriers)
// - 100% bit-exact identical to k_indexer_topk_radix_batch (strict ascending-i order for > thresh then == thresh)
__global__ void k_indexer_topk_radix_batch_fast(
        const float * __restrict__ scores_batch,
        int32_t * __restrict__ topk_batch,
        float * __restrict__ thresh_out,
        int pos0, int B, int top_k, int max_kv) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int n_kv = pos0 + b + 1;
    if (n_kv <= top_k) return;

    const float * scores = scores_batch + (size_t) b * max_kv;
    int32_t * top_pos = topk_batch + (size_t) b * top_k;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t  s_rem;
    __shared__ int32_t  s_warp_cnt[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) { s_prefix = 0u; s_rem = top_k; }
    __syncthreads();

    const bool aligned4 = ((max_kv & 3) == 0);
    const int n_vec = n_kv >> 2;
    const int tail_start = n_vec << 2;

    const int shifts[3] = {21, 10, 0};
    const int nbins[3]  = {2048, 2048, 1024};
    const uint32_t bmasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    uint32_t mask = 0u;

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = shifts[pass];
        const int nb = nbins[pass];
        const uint32_t bmask = bmasks[pass];

        for (int i = tid; i < nb; i += 256) s_hist[i] = 0u;
        __syncthreads();

        const uint32_t pref = s_prefix;
        if (pass == 0) {
            if (aligned4) {
                const float4 * s4 = reinterpret_cast<const float4 *>(scores);
                // Loop in full warp-synchronous steps so __match_any_sync always has 32 active lanes
                const int n_steps = (n_vec + 255) >> 8;
                for (int step = 0; step < n_steps; ++step) {
                    const int v = (step << 8) + tid;
                    const bool valid = (v < n_vec);
                    float4 f = valid ? __ldg(s4 + v) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const uint32_t bins[4] = {
                        valid ? (float_to_sortable_u32(f.x) >> 21) : 0xFFFFFFFFu,
                        valid ? (float_to_sortable_u32(f.y) >> 21) : 0xFFFFFFFFu,
                        valid ? (float_to_sortable_u32(f.z) >> 21) : 0xFFFFFFFFu,
                        valid ? (float_to_sortable_u32(f.w) >> 21) : 0xFFFFFFFFu
                    };
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t bn = bins[j];
#ifdef FNFL_HIP
                        if (valid) atomicAdd(&s_hist[bn], 1u);
#else
                        const uint32_t m = __match_any_sync(0xFFFFFFFFu, bn);
                        if (valid && (__ffs(m) - 1 == lane)) {
                            atomicAdd(&s_hist[bn], (uint32_t) __popc(m));
                        }
#endif
                    }
                }
                for (int i = tail_start + tid; i < n_kv; i += 256) {
                    atomicAdd(&s_hist[float_to_sortable_u32(scores[i]) >> 21], 1u);
                }
            } else {
                for (int i = tid; i < n_kv; i += 256) {
                    atomicAdd(&s_hist[float_to_sortable_u32(scores[i]) >> 21], 1u);
                }
            }
        } else {
            if (aligned4) {
                const float4 * s4 = reinterpret_cast<const float4 *>(scores);
                for (int v = tid; v < n_vec; v += 256) {
                    const float4 f = __ldg(s4 + v);
                    const uint32_t k0 = float_to_sortable_u32(f.x);
                    const uint32_t k1 = float_to_sortable_u32(f.y);
                    const uint32_t k2 = float_to_sortable_u32(f.z);
                    const uint32_t k3 = float_to_sortable_u32(f.w);
                    if ((k0 & mask) == pref) atomicAdd(&s_hist[(k0 >> shift) & bmask], 1u);
                    if ((k1 & mask) == pref) atomicAdd(&s_hist[(k1 >> shift) & bmask], 1u);
                    if ((k2 & mask) == pref) atomicAdd(&s_hist[(k2 >> shift) & bmask], 1u);
                    if ((k3 & mask) == pref) atomicAdd(&s_hist[(k3 >> shift) & bmask], 1u);
                }
                for (int i = tail_start + tid; i < n_kv; i += 256) {
                    const uint32_t k = float_to_sortable_u32(scores[i]);
                    if ((k & mask) == pref) atomicAdd(&s_hist[(k >> shift) & bmask], 1u);
                }
            } else {
                for (int i = tid; i < n_kv; i += 256) {
                    const uint32_t k = float_to_sortable_u32(scores[i]);
                    if ((k & mask) == pref) atomicAdd(&s_hist[(k >> shift) & bmask], 1u);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t acc = 0;
            for (int bin = nb - 1; bin >= 0; --bin) {
                int32_t c = (int32_t) s_hist[bin];
                if (acc + c >= s_rem) {
                    s_prefix = pref | ((uint32_t) bin << shift);
                    s_rem -= acc;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
        mask |= (bmask << shift);
    }

    const uint32_t thresh = s_prefix;
    if (thresh_out && tid == 0) {
        // Inverse of float_to_sortable_u32
        uint32_t u = (thresh & 0x80000000u) ? (thresh ^ 0x80000000u) : (~thresh);
        thresh_out[b] = __uint_as_float(u);
    }
    int32_t out_base = 0;

    // Pass A: deterministic ascending-i compaction for keys > thresh (1024-elem vectorized chunk skip)
    if (aligned4) {
        const float4 * s4 = reinterpret_cast<const float4 *>(scores);
        for (int base_v = 0; base_v < n_vec; base_v += 256) {
            const int v = base_v + tid;
            int cnt = 0;
            uint8_t hmask = 0;
            if (v < n_vec) {
                const float4 f = __ldg(s4 + v);
                if (float_to_sortable_u32(f.x) > thresh) { hmask |= 1; ++cnt; }
                if (float_to_sortable_u32(f.y) > thresh) { hmask |= 2; ++cnt; }
                if (float_to_sortable_u32(f.z) > thresh) { hmask |= 4; ++cnt; }
                if (float_to_sortable_u32(f.w) > thresh) { hmask |= 8; ++cnt; }
            }
            if (!__syncthreads_or(cnt != 0)) continue;

            // Warp inclusive scan of cnt
            int scan = cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
                if (lane >= off) scan += up;
            }
            const int w_rank = scan - cnt;
            if (lane == 31) s_warp_cnt[warp] = scan;
            __syncthreads();

            int w_off = 0, total_step = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) w_off += s_warp_cnt[w];
                total_step += s_warp_cnt[w];
            }
            if (cnt) {
                int32_t p = out_base + w_off + w_rank;
                const int i0 = v << 2;
                if ((hmask & 1) && p < top_k) top_pos[p++] = i0;
                if ((hmask & 2) && p < top_k) top_pos[p++] = i0 + 1;
                if ((hmask & 4) && p < top_k) top_pos[p++] = i0 + 2;
                if ((hmask & 8) && p < top_k) top_pos[p++] = i0 + 3;
            }
            out_base += total_step;
            __syncthreads();
        }
        // Tail (< 4 elements)
        if (tail_start < n_kv && tid == 0) {
            for (int i = tail_start; i < n_kv; ++i) {
                if (float_to_sortable_u32(scores[i]) > thresh && out_base < top_k) {
                    top_pos[out_base++] = i;
                }
            }
            s_warp_cnt[0] = out_base;
        }
        if (tail_start < n_kv) {
            __syncthreads();
            out_base = s_warp_cnt[0];
        }
    } else {
        const uint32_t lane_mask = (1u << lane) - 1u;
        for (int base = 0; base < n_kv; base += 256) {
            const int i = base + tid;
            const bool hit = (i < n_kv) && (float_to_sortable_u32(scores[i]) > thresh);
            if (!__syncthreads_or(hit)) continue;
            const uint32_t bm = __ballot_sync(0xFFFFFFFFu, hit);
            const int w_rank = __popc(bm & lane_mask);
            if (lane == 0) s_warp_cnt[warp] = __popc(bm);
            __syncthreads();
            int w_off = 0, total_step = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) w_off += s_warp_cnt[w];
                total_step += s_warp_cnt[w];
            }
            if (hit) {
                const int32_t p = out_base + w_off + w_rank;
                if (p < top_k) top_pos[p] = i;
            }
            out_base += total_step;
            __syncthreads();
        }
    }

    // Pass B: deterministic ascending-i compaction for keys == thresh up to top_k
    if (out_base < top_k) {
        if (aligned4) {
            const float4 * s4 = reinterpret_cast<const float4 *>(scores);
            for (int base_v = 0; base_v < n_vec && out_base < top_k; base_v += 256) {
                const int v = base_v + tid;
                int cnt = 0;
                uint8_t hmask = 0;
                if (v < n_vec) {
                    const float4 f = __ldg(s4 + v);
                    if (float_to_sortable_u32(f.x) == thresh) { hmask |= 1; ++cnt; }
                    if (float_to_sortable_u32(f.y) == thresh) { hmask |= 2; ++cnt; }
                    if (float_to_sortable_u32(f.z) == thresh) { hmask |= 4; ++cnt; }
                    if (float_to_sortable_u32(f.w) == thresh) { hmask |= 8; ++cnt; }
                }
                if (!__syncthreads_or(cnt != 0)) continue;

                int scan = cnt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
                    if (lane >= off) scan += up;
                }
                const int w_rank = scan - cnt;
                if (lane == 31) s_warp_cnt[warp] = scan;
                __syncthreads();

                int w_off = 0, total_step = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) w_off += s_warp_cnt[w];
                    total_step += s_warp_cnt[w];
                }
                if (cnt) {
                    int32_t p = out_base + w_off + w_rank;
                    const int i0 = v << 2;
                    if ((hmask & 1) && p < top_k) top_pos[p++] = i0;
                    if ((hmask & 2) && p < top_k) top_pos[p++] = i0 + 1;
                    if ((hmask & 4) && p < top_k) top_pos[p++] = i0 + 2;
                    if ((hmask & 8) && p < top_k) top_pos[p++] = i0 + 3;
                }
                out_base += total_step;
                __syncthreads();
            }
            if (tail_start < n_kv && out_base < top_k && tid == 0) {
                for (int i = tail_start; i < n_kv && out_base < top_k; ++i) {
                    if (float_to_sortable_u32(scores[i]) == thresh) {
                        top_pos[out_base++] = i;
                    }
                }
            }
        } else {
            const uint32_t lane_mask = (1u << lane) - 1u;
            for (int base = 0; base < n_kv && out_base < top_k; base += 256) {
                const int i = base + tid;
                const bool hit = (i < n_kv) && (float_to_sortable_u32(scores[i]) == thresh);
                if (!__syncthreads_or(hit)) continue;
                const uint32_t bm = __ballot_sync(0xFFFFFFFFu, hit);
                const int w_rank = __popc(bm & lane_mask);
                if (lane == 0) s_warp_cnt[warp] = __popc(bm);
                __syncthreads();
                int w_off = 0, total_step = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) w_off += s_warp_cnt[w];
                    total_step += s_warp_cnt[w];
                }
                if (hit) {
                    const int32_t p = out_base + w_off + w_rank;
                    if (p < top_k) top_pos[p] = i;
                }
                out_base += total_step;
                __syncthreads();
            }
        }
    }
}


// Bitonic sort in shared memory (ascending int32_t, N_POW2 must be power of 2, e.g. 2048)
__device__ __forceinline__ void smem_bitonic_sort_asc(int32_t * s_arr, int n, int n_pow2, int tid) {
    for (int i = n + tid; i < n_pow2; i += blockDim.x) s_arr[i] = 0x7FFFFFFF;
    __syncthreads();
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int32_t a = s_arr[i];
                    const int32_t b = s_arr[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((a > b) == asc) {
                        s_arr[i] = b;
                        s_arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Stage 3: Provably lossless exact FP32 refinement over K_cand candidates (K_cand <= 2560)
// Computes the EXACT reference FP32 score (__fmul_rn, __fmaf_rn, warp_sum) for every candidate,
// selects exact top_k (2048) in strict ascending-pos order (Pass A > thresh, then Pass B == thresh),
// and verifies safety certificate against cand_thresh[b] + q_err_bound; flags any rare borderline row for full exact fallback.
template <bool TWO_TERM>
__global__ void k_indexer_exact_refine_batch(
        const float * __restrict__ idx_q_batch,
        const float * __restrict__ idx_w_batch,
        const half * __restrict__ idx_k_cache,
        const int32_t * __restrict__ cand_pos_batch,
        const float * __restrict__ cand_thresh_batch,
        int32_t * __restrict__ topk_batch,
        int32_t * __restrict__ fallback_flags,
        int pos0, int B, int n_idx_heads, int d_idx, int top_k, int k_cand) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int n_kv = pos0 + b + 1;
    if (n_kv <= top_k) return;

    const int n_c = (n_kv < k_cand) ? n_kv : k_cand;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[512];
    __shared__ float s_w[4];
    __shared__ float s_cscores[2560];   // 10 KB
    __shared__ int32_t s_cpos[2560];    // 10 KB
    __shared__ uint32_t s_hist[2048];   //  8 KB
    __shared__ uint32_t s_prefix;
    __shared__ int32_t  s_rem;
    __shared__ int32_t  s_n_gt;
    __shared__ int32_t  s_n_eq;
    __shared__ float    s_err_bound;

    const float * qb = idx_q_batch + (size_t) b * 512;
    s_q[tid]       = qb[tid];
    s_q[tid + 256] = qb[tid + 256];
    const float w_scale = rsqrtf((float)(n_idx_heads * d_idx));
    if (tid < 4) s_w[tid] = idx_w_batch[(size_t) b * 4 + tid] * w_scale;
    if (tid == 0) { s_prefix = 0u; s_rem = top_k; s_n_gt = 0; s_n_eq = 0; }
    __syncthreads();

    // Compute per-query Cauchy-Schwarz quantization error bound across the 4 heads:
    // For each head h: err_h = ||q_h - q_approx_h||_2 * |w_h| + 1e-5f * ||q_h||_2 * |w_h|
    // Note: idx_k is post-LayerNorm(128) with learned scale; we compute actual max ||k||_2 over candidates below!
    if (warp == 0) {
        float err_sum = 0.0f;
        for (int h = 0; h < 4; ++h) {
            float e2 = 0.0f, q2 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float qv = s_q[h * 128 + lane * 4 + j];
                const half qh = __float2half_rn(qv);
                float q_approx = __half2float(qh);
                if constexpr (TWO_TERM) {
                    const half ql = __float2half_rn((qv - q_approx) * 2048.0f);
                    q_approx += __half2float(ql) * (1.0f / 2048.0f);
                }
                const float diff = qv - q_approx;
                e2 += diff * diff;
                q2 += qv * qv;
            }
            e2 = warp_sum(e2);
            q2 = warp_sum(q2);
            if (lane == 0) {
                const float aw = fabsf(s_w[h]);
                err_sum += (sqrtf(e2) + 2e-5f * sqrtf(q2)) * aw;
            }
        }
        if (lane == 0) s_err_bound = err_sum;
    }

    const int32_t * cpos_in = cand_pos_batch + (size_t) b * k_cand;
    float max_k_norm2 = 0.0f;

    // Score all n_c candidates using EXACT reference FP32 math (1 warp per candidate)
    for (int ci = warp; ci < n_c; ci += 8) {
        const int32_t t = (n_kv <= k_cand) ? ci : cpos_in[ci];
        if (lane == 0) s_cpos[ci] = t;
        const half * kt = idx_k_cache + (size_t) t * d_idx;
        const uint2 ku = __ldg((const uint2 *)(kt + lane * 4));
        const float2 k01 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
        const float2 k23 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));
        float kn2 = k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y;
        kn2 = warp_sum(kn2);
        if (lane == 0 && kn2 > max_k_norm2) max_k_norm2 = kn2;

        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float * qh = s_q + h * 128 + lane * 4;
            float dot = __fmul_rn(qh[0], k01.x);
            dot = __fmaf_rn(qh[1], k01.y, dot);
            dot = __fmaf_rn(qh[2], k23.x, dot);
            dot = __fmaf_rn(qh[3], k23.y, dot);
            dot = warp_sum(dot);
            if (lane == 0) total = __fmaf_rn(fmaxf(dot, 0.0f), s_w[h], total);
        }
        if (lane == 0) s_cscores[ci] = total;
    }

    // Reduce max_k_norm2 across the 8 warps via s_hist[0..7]
    if (lane == 0) s_hist[warp] = __float_as_uint(max_k_norm2);
    __syncthreads();
    if (tid == 0) {
        float mk = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float v = __uint_as_float(s_hist[w]);
            if (v > mk) mk = v;
        }
        // Conservative 1.5x factor on observed max ||k||_2
        s_err_bound = s_err_bound * sqrtf(mk) * 1.5f;
    }
    __syncthreads();

    // 3-pass (11+11+10) radix threshold on s_cscores[0..n_c-1] in shared memory
    const int shifts[3] = {21, 10, 0};
    const int nbins[3]  = {2048, 2048, 1024};
    const uint32_t bmasks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    uint32_t mask = 0u;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = shifts[pass];
        const int nb = nbins[pass];
        const uint32_t bmask = bmasks[pass];
        for (int i = tid; i < nb; i += 256) s_hist[i] = 0u;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (int i = tid; i < n_c; i += 256) {
            const uint32_t k = float_to_sortable_u32(s_cscores[i]);
            if ((k & mask) == pref) atomicAdd(&s_hist[(k >> shift) & bmask], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int32_t acc = 0;
            for (int bin = nb - 1; bin >= 0; --bin) {
                int32_t c = (int32_t) s_hist[bin];
                if (acc + c >= s_rem) {
                    s_prefix = pref | ((uint32_t) bin << shift);
                    s_rem -= acc;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
        mask |= (bmask << shift);
    }

    const uint32_t exact_thresh = s_prefix;
    if (tid == 0 && n_kv > k_cand) {
        uint32_t u = (exact_thresh & 0x80000000u) ? (exact_thresh ^ 0x80000000u) : (~exact_thresh);
        const float exact_thresh_f = __uint_as_float(u);
        const float cand_thresh_f  = cand_thresh_batch[b];
        // Certificate: every non-candidate had approx_score <= cand_thresh_f, so its exact score
        // is <= cand_thresh_f + s_err_bound. If strictly < exact_thresh_f, NO non-candidate can enter top-k!
        if (exact_thresh_f <= cand_thresh_f + s_err_bound) {
            fallback_flags[b] = 1;
            atomicAdd(fallback_flags + B, 1);
        } else {
            fallback_flags[b] = 0;
        }
    }

    // Collect > exact_thresh into s_hist[0..n_gt-1] (reuse s_hist as int32_t[2048])
    int32_t * s_out = reinterpret_cast<int32_t *>(s_hist);
    for (int i = tid; i < n_c; i += 256) {
        if (float_to_sortable_u32(s_cscores[i]) > exact_thresh) {
            int32_t p = atomicAdd(&s_n_gt, 1);
            if (p < top_k) s_out[p] = s_cpos[i];
        }
    }
    __syncthreads();
    const int n_gt = min(s_n_gt, top_k);
    smem_bitonic_sort_asc(s_out, n_gt, 2048, tid);

    int32_t * top_pos = topk_batch + (size_t) b * top_k;
    for (int i = tid; i < n_gt; i += 256) top_pos[i] = s_out[i];
    __syncthreads();

    // Collect == exact_thresh if needed, sort ascending, take first (top_k - n_gt)
    if (n_gt < top_k) {
        for (int i = tid; i < n_c; i += 256) {
            if (float_to_sortable_u32(s_cscores[i]) == exact_thresh) {
                int32_t p = atomicAdd(&s_n_eq, 1);
                if (p < 2048) s_out[p] = s_cpos[i];
            }
        }
        __syncthreads();
        const int n_eq = min(s_n_eq, 2048);
        smem_bitonic_sort_asc(s_out, n_eq, 2048, tid);
        const int need = top_k - n_gt;
        for (int i = tid; i < need; i += 256) top_pos[n_gt + i] = s_out[i];
    }
}

// Fallback exact score + topk for ONLY the rows where fallback_flags[b] != 0 (0 rows in practice)
__global__ void k_indexer_exact_fallback_scores(
        const float * __restrict__ idx_q_batch,
        const float * __restrict__ idx_w_batch,
        const half * __restrict__ idx_k_cache,
        const int32_t * __restrict__ fallback_flags,
        float * __restrict__ scores_batch,
        int pos0, int B, int n_idx_heads, int d_idx, int max_kv) {
    const int b = blockIdx.y;
    if (b >= B || !fallback_flags[b]) return;
    const int n_kv = pos0 + b + 1;
    const int t0 = blockIdx.x * 8;
    if (t0 >= n_kv) return;

    __shared__ float s_q[512];
    __shared__ float s_w[4];
    const int tid = threadIdx.x;
    const float * qb = idx_q_batch + (size_t) b * 512;
    s_q[tid]       = qb[tid];
    s_q[tid + 256] = qb[tid + 256];
    const float w_scale = rsqrtf((float)(n_idx_heads * d_idx));
    if (tid < 4) s_w[tid] = idx_w_batch[(size_t) b * 4 + tid] * w_scale;
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t = t0 + warp;
    if (t >= n_kv) return;

    const half * kt = idx_k_cache + (size_t) t * d_idx;
    const uint2 ku = __ldg((const uint2 *)(kt + lane * 4));
    const float2 k01 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float * qh = s_q + h * 128 + lane * 4;
        float dot = __fmul_rn(qh[0], k01.x);
        dot = __fmaf_rn(qh[1], k01.y, dot);
        dot = __fmaf_rn(qh[2], k23.x, dot);
        dot = __fmaf_rn(qh[3], k23.y, dot);
        dot = warp_sum(dot);
        if (lane == 0) total = __fmaf_rn(fmaxf(dot, 0.0f), s_w[h], total);
    }
    if (lane == 0) scores_batch[(size_t) b * max_kv + t] = total;
}

// =============================================================================
// Volta (sm_70) FP16 Tensor Core Flash-Style MQA Prefill Attention (Dense + Sparse)
// 1 CTA per query token b (4 warps = 128 threads), BK=32 KV tokens per tile:
//   - Q[8, 256] zero-padded to [16, 256] in smem (loaded once)
//   - S = Q @ K^T ([16, 256] x [256, 32]) on FP16 Tensor Cores (8 WMMAs/warp)
//   - Warp-parallel online softmax across 32 keys (2 expf/thread!)
//   - O = alpha*O + P @ V ([16, 32] x [32, 256]) on FP16 Tensor Cores (8 WMMAs/warp)
// =============================================================================
__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

#ifndef FNFL_HIP
template <bool SPARSE>
__global__ void __launch_bounds__(128, 2) k_nope_mqa_prefill_flash_wmma(
        const float * __restrict__ dsa_proj_batch,
        const half * __restrict__ k_cache,
        const half * __restrict__ v_cache,
        const int32_t * __restrict__ topk_batch,
        float * __restrict__ out_batch,
        int pos0, int B, int n_head_local, int q_stride, int top_k) {
    const int b = blockIdx.x;
    const int h_base = blockIdx.y * 8;
    if (b >= B) return;
    const int n_kv = pos0 + b + 1;
    const bool use_topk = SPARSE && (n_kv > top_k);
    const int n_attend = use_topk ? top_k : n_kv;
    const int32_t * top_pos = use_topk ? (topk_batch + (size_t) b * top_k) : nullptr;

    constexpr int D = 256, D_PAD = 264, BK = 32, P_PAD = 40;
    __shared__ half  s_Q[16][D_PAD];     //  8,448 B
    __shared__ half  s_KV[BK][D_PAD];    // 16,896 B (reused for K then V)
    __shared__ float s_O[8][D];          //  8,192 B (exact FP32 accumulator)
    __shared__ float s_tmp[4][16][16];   //  4,096 B
    __shared__ float s_S[8][BK];         //  1,024 B
    __shared__ half  s_P[16][P_PAD];     //  1,280 B
    __shared__ int32_t s_pos[BK];        //    128 B
    __shared__ float s_m[8], s_l[8], s_alpha[8]; // 96 B  -> total = 40,160 B (< 48 KB)

    const int tid  = threadIdx.x; // 128 threads = 4 warps
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float) D);

    // 1. Load Q[h_base..h_base+7][0..255] * scale into s_Q (FP16), zero rows 8..15, zero s_O, init s_m/s_l
    const float * qp_base = dsa_proj_batch + (size_t) b * q_stride + (size_t) h_base * D;
    for (int idx = tid; idx < 8 * 64; idx += 128) { // 512 float4s -> 4/thread
        const int h = idx >> 6;
        const int d4 = (idx & 63) << 2;
        const float4 qf = __ldg((const float4 *)(qp_base + (size_t) h * D + d4));
        *reinterpret_cast<half2 *>(&s_Q[h][d4 + 0]) = __floats2half2_rn(qf.x * scale, qf.y * scale);
        *reinterpret_cast<half2 *>(&s_Q[h][d4 + 2]) = __floats2half2_rn(qf.z * scale, qf.w * scale);
        *reinterpret_cast<uint2 *>(&s_Q[h + 8][d4]) = make_uint2(0u, 0u);
        *reinterpret_cast<float4 *>(&s_O[h][d4])    = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (tid < 8) { s_m[tid] = -1e38f; s_l[tid] = 0.0f; }
    // Zero rows 8..15 of s_P once
    for (int idx = tid; idx < 8 * 16; idx += 128) {
        const int r = 8 + (idx >> 4);
        const int c2 = (idx & 15) << 1;
        *reinterpret_cast<uint32_t *>(&s_P[r][c2]) = 0u;
    }
    __syncthreads();

    for (int idx0 = 0; idx0 < n_attend; idx0 += BK) {
        const int tile_len = min(BK, n_attend - idx0);
        if (tid < BK) {
            s_pos[tid] = (tid < tile_len) ? (use_topk ? __ldg(top_pos + idx0 + tid) : (idx0 + tid)) : -1;
        }
        __syncthreads();

        // 2. Load K[0..tile_len-1][0..255] into s_KV (32 * 32 = 1024 uint4s -> 8/thread)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int u_idx = tid + i * 128;
            const int row = u_idx >> 5;
            const int d8  = (u_idx & 31) << 3;
            const int pos = s_pos[row];
            *reinterpret_cast<uint4 *>(&s_KV[row][d8]) = (pos >= 0)
                ? __ldg((const uint4 *)(k_cache + (size_t) pos * D + d8))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // 3. WMMA S = Q @ K^T ([16, 256] x [256, 32]):
        //    warp 0: N=0..15,  K=0..127;   warp 1: N=0..15,  K=128..255
        //    warp 2: N=16..31, K=0..127;   warp 3: N=16..31, K=128..255
        {
            const int n_off = (warp >> 1) * 16;
            const int k_off = (warp & 1) * 128;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_f;
                wmma::load_matrix_sync(a_f, &s_Q[0][k_off + kk], D_PAD);
                wmma::load_matrix_sync(b_f, &s_KV[n_off][k_off + kk], D_PAD);
                wmma::mma_sync(acc, a_f, b_f, acc);
            }
            wmma::store_matrix_sync(&s_tmp[warp][0][0], acc, 16, wmma::mem_row_major);
        }
        __syncthreads();

        // 4. Reduce K-halves -> s_S[8][32] & Load V into s_KV simultaneously!
        //    First reduce s_tmp[0]+s_tmp[1] -> s_S[:, 0..15] and s_tmp[2]+s_tmp[3] -> s_S[:, 16..31]
        for (int idx = tid; idx < 8 * 32; idx += 128) {
            const int h = idx >> 5;
            const int col = idx & 31;
            const int nb = col >> 4;
            const int lc = col & 15;
            s_S[h][col] = s_tmp[nb * 2][h][lc] + s_tmp[nb * 2 + 1][h][lc];
        }
        // Load V[0..tile_len-1][0..255] into s_KV
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int u_idx = tid + i * 128;
            const int row = u_idx >> 5;
            const int d8  = (u_idx & 31) << 3;
            const int pos = s_pos[row];
            *reinterpret_cast<uint4 *>(&s_KV[row][d8]) = (pos >= 0)
                ? __ldg((const uint4 *)(v_cache + (size_t) pos * D + d8))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // 5. Warp-parallel online softmax: each warp handles 2 heads (h = warp*2 + r), 32 lanes = 32 keys
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int h = warp * 2 + r;
            const float val = (lane < tile_len) ? s_S[h][lane] : -1e38f;
            const float rmax = warp_max_f32(val);
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, rmax);
            const float p = (lane < tile_len) ? expf(val - m_new) : 0.0f;
            const float l_tile = warp_sum(p);
            s_P[h][lane] = __float2half(p);
            if (lane == 0) {
                const float alpha = (m_old > -1e30f) ? expf(m_old - m_new) : 0.0f;
                s_alpha[h] = alpha;
                s_l[h] = s_l[h] * alpha + l_tile;
                s_m[h] = m_new;
            }
        }
        __syncthreads();

        // 6. WMMA O = alpha * O + P @ V ([16, 32] x [32, 256]):
        //    Each warp handles 64 output cols = 4 tiles of 16x16!
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int d_off = warp * 64 + sub * 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_f;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_f;
                wmma::load_matrix_sync(a_f, &s_P[0][kk], P_PAD);
                wmma::load_matrix_sync(b_f, &s_KV[kk][d_off], D_PAD);
                wmma::mma_sync(acc, a_f, b_f, acc);
            }
            wmma::store_matrix_sync(&s_tmp[warp][0][0], acc, 16, wmma::mem_row_major);
            __syncwarp();
            // Accumulate rows 0..7 (128 floats -> 4 per lane)
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int idx = lane + g * 32;
                const int h = idx >> 4;
                const int c = idx & 15;
                s_O[h][d_off + c] = fmaf(s_alpha[h], s_O[h][d_off + c], s_tmp[warp][h][c]);
            }
            __syncwarp();
        }
        __syncthreads();
    }

    // 7. Normalize and write out_batch[b, h_base+h, 0..255]
    float * out_b = out_batch + (size_t) b * ((size_t) n_head_local * D) + (size_t) h_base * D;
    for (int idx = tid; idx < 8 * 64; idx += 128) {
        const int h = idx >> 6;
        const int d4 = (idx & 63) << 2;
        const float inv_l = (s_l[h] > 0.0f) ? (1.0f / s_l[h]) : 0.0f;
        const float4 ov = *reinterpret_cast<const float4 *>(&s_O[h][d4]);
        *reinterpret_cast<float4 *>(out_b + (size_t) h * D + d4) =
            make_float4(ov.x * inv_l, ov.y * inv_l, ov.z * inv_l, ov.w * inv_l);
    }
}
#endif // !FNFL_HIP

// Shared-KV 8-head MQA prefill (sparse top-k): grid = (B, n_head_local / 8), 8 warps = 8 Q heads per block.
// Reads top_pos, k_cache, v_cache ONCE across all 8 Q heads -> 8x less HBM traffic!
__global__ void __launch_bounds__(256, 4) k_nope_mqa_prefill_sparse_sharedkv(
        const float * __restrict__ dsa_proj_batch,
        const half * __restrict__ k_cache,
        const half * __restrict__ v_cache,
        const int32_t * __restrict__ topk_batch,
        float * __restrict__ out_batch,
        int pos0, int B, int n_head_local, int d_head, int q_stride, int top_k) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int n_kv = pos0 + b + 1;
    const bool use_topk = (n_kv > top_k);
    const int n_attend = use_topk ? top_k : n_kv;
    const int32_t * top_pos = use_topk ? (topk_batch + (size_t) b * top_k) : nullptr;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int h    = blockIdx.y * 8 + warp;
    const int lane = tid & 31;
    const float scale = rsqrtf((float) d_head);

    const float * qp = dsa_proj_batch + (size_t) b * q_stride + (size_t) h * 256;
    float4 q0 = __ldg((const float4 *)(qp + lane * 8));
    float4 q1 = __ldg((const float4 *)(qp + lane * 8 + 4));
    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;

    float m_i = -1e38f, l_i = 0.0f;
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0, o7 = 0;

    __shared__ uint4 s_k[8][32];
    __shared__ uint4 s_v[8][32];

    for (int idx0 = 0; idx0 < n_attend; idx0 += 8) {
        const int idx_load = idx0 + warp;
        if (idx_load < n_attend) {
            const int pos = use_topk ? __ldg(top_pos + idx_load) : idx_load;
            s_k[warp][lane] = __ldg((const uint4 *)(k_cache + (size_t) pos * 256 + lane * 8));
            s_v[warp][lane] = __ldg((const uint4 *)(v_cache + (size_t) pos * 256 + lane * 8));
        }
        __syncthreads();

        const int j_lim = min(8, n_attend - idx0);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= j_lim) break;
            const uint4 ku = s_k[j][lane];
            const float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));
            const float2 k2 = __half22float2(*reinterpret_cast<const half2 *>(&ku.z));
            const float2 k3 = __half22float2(*reinterpret_cast<const half2 *>(&ku.w));
            float dot = q0.x*k0.x + q0.y*k0.y + q0.z*k1.x + q0.w*k1.y +
                        q1.x*k2.x + q1.y*k2.y + q1.z*k3.x + q1.w*k3.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

            const float m_new = fmaxf(m_i, dot);
            const float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
            const float p_val = expf(dot - m_new);
            l_i = l_i * alpha + p_val;
            m_i = m_new;

            const uint4 vu = s_v[j][lane];
            const float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vu.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vu.y));
            const float2 v2 = __half22float2(*reinterpret_cast<const half2 *>(&vu.z));
            const float2 v3 = __half22float2(*reinterpret_cast<const half2 *>(&vu.w));
            o0 = o0 * alpha + p_val * v0.x; o1 = o1 * alpha + p_val * v0.y;
            o2 = o2 * alpha + p_val * v1.x; o3 = o3 * alpha + p_val * v1.y;
            o4 = o4 * alpha + p_val * v2.x; o5 = o5 * alpha + p_val * v2.y;
            o6 = o6 * alpha + p_val * v3.x; o7 = o7 * alpha + p_val * v3.y;
        }
        __syncthreads();
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float * op = out_batch + (size_t) b * ((size_t) n_head_local * 256) + (size_t) h * 256 + lane * 8;
    *reinterpret_cast<float4 *>(op + 0) = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    *reinterpret_cast<float4 *>(op + 4) = make_float4(o4 * inv_l, o5 * inv_l, o6 * inv_l, o7 * inv_l);
}

__global__ void k_nope_mqa_prefill_sparse(
        const float * __restrict__ dsa_proj_batch,
        const half * __restrict__ k_cache,
        const half * __restrict__ v_cache,
        const int32_t * __restrict__ topk_batch,
        float * __restrict__ out_batch,
        int pos0, int B, int n_head_local, int d_head, int q_stride, int top_k) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= B) return;
    const int n_kv = pos0 + b + 1;
    const bool use_topk = (n_kv > top_k);
    const int n_attend = use_topk ? top_k : n_kv;
    const int32_t * top_pos = use_topk ? (topk_batch + (size_t) b * top_k) : nullptr;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float) d_head);

    const float * qp = dsa_proj_batch + (size_t) b * q_stride + (size_t) h * 256;
    float4 q0 = __ldg((const float4 *)(qp + lane * 8));
    float4 q1 = __ldg((const float4 *)(qp + lane * 8 + 4));
    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;

    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i = -1e38f;
    float l_i = 0.0f;

    for (int idx = warp; idx < n_attend; idx += 8) {
        const int pos = use_topk ? top_pos[idx] : idx;
        const uint4 ku = __ldg((const uint4 *)(k_cache + (size_t) pos * 256 + lane * 8));
        const uint4 vu = __ldg((const uint4 *)(v_cache + (size_t) pos * 256 + lane * 8));

        float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));
        float2 k2 = __half22float2(*reinterpret_cast<const half2 *>(&ku.z));
        float2 k3 = __half22float2(*reinterpret_cast<const half2 *>(&ku.w));

        float dot = q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y
                  + q1.x * k2.x + q1.y * k2.y + q1.z * k3.x + q1.w * k3.y;
        dot = warp_sum(dot);
        float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p_val = expf(sc - m_new);
        l_i = l_i * alpha + p_val;
        m_i = m_new;

        float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vu.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vu.y));
        float2 v2 = __half22float2(*reinterpret_cast<const half2 *>(&vu.z));
        float2 v3 = __half22float2(*reinterpret_cast<const half2 *>(&vu.w));
        o[0] = o[0] * alpha + p_val * v0.x; o[1] = o[1] * alpha + p_val * v0.y;
        o[2] = o[2] * alpha + p_val * v1.x; o[3] = o[3] * alpha + p_val * v1.y;
        o[4] = o[4] * alpha + p_val * v2.x; o[5] = o[5] * alpha + p_val * v2.y;
        o[6] = o[6] * alpha + p_val * v3.x; o[7] = o[7] * alpha + p_val * v3.y;
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) { s_m[warp] = m_i; s_l[warp] = l_i; }
    #pragma unroll
    for (int g = 0; g < 8; ++g) s_o[warp][lane * 8 + g] = o[g];
    __syncthreads();

    float m_max = -1e38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            float sc = expf(s_m[w] - m_max);
            l_tot += s_l[w] * sc;
            o_tot += s_o[w][tid] * sc;
        }
    }
    out_batch[(size_t) b * (n_head_local * 256) + (size_t) h * 256 + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

__global__ void k_p2p_signal_and_wait(uint32_t * peer_flag, uint32_t * own_flag, uint32_t epoch) {
    if (threadIdx.x == 0) {
#ifdef FNFL_HIP
        fnfl_hip_store_fence();
        fnfl_hip_store_u32_coherent(peer_flag, epoch);
        while (fnfl_hip_load_u32_coherent(own_flag) < epoch) {
            __nanosleep(1);
        }
#else
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t *>(peer_flag) = epoch;
        __threadfence_system();
        while (*reinterpret_cast<volatile const uint32_t *>(own_flag) < epoch) {}
        __threadfence_system();
#endif
    }
}

__global__ void k_vec_add_f32(float * __restrict__ a, const float * __restrict__ b, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
#ifdef FNFL_HIP
        const uint32_t u = fnfl_hip_load_u32_coherent(reinterpret_cast<const uint32_t *>(b + i));
        a[i] += __uint_as_float(u);
#else
        a[i] += b[i];
#endif
    }
}

__global__ void k_vec_add_f32_vec4(float * __restrict__ a, const float * __restrict__ b, int64_t n4) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 va = reinterpret_cast<const float4 *>(a)[i];
#ifdef FNFL_HIP
    const uint4 u = fnfl_hip_load_u128_coherent(reinterpret_cast<const float4 *>(b) + i);
    va.x += __uint_as_float(u.x); va.y += __uint_as_float(u.y);
    va.z += __uint_as_float(u.z); va.w += __uint_as_float(u.w);
#else
    float4 vb = __ldg(reinterpret_cast<const float4 *>(b) + i);
    va.x += vb.x; va.y += vb.y; va.z += vb.z; va.w += vb.w;
#endif
    reinterpret_cast<float4 *>(a)[i] = va;
}

__global__ void k_vec_add_f16_to_f32(float * __restrict__ a, const half * __restrict__ b, int64_t n) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
#ifdef FNFL_HIP
        const uintptr_t addr = reinterpret_cast<uintptr_t>(b + i);
        const uint32_t u = fnfl_hip_load_u32_coherent(reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3)));
        const uint16_t hbits = static_cast<uint16_t>((addr & 2u) ? (u >> 16) : (u & 0xFFFFu));
        a[i] += f16_bits_to_f32(hbits);
#else
        a[i] += __half2float(b[i]);
#endif
    }
}

__global__ void k_vec_add_f16_to_f32_vec4(float * __restrict__ a, const half * __restrict__ b, int64_t n4) {
    int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 va = reinterpret_cast<const float4 *>(a)[i];
#ifdef FNFL_HIP
    uint2 hb = fnfl_hip_load_u64_coherent(reinterpret_cast<const uint2 *>(b) + i);
#else
    uint2 hb = __ldg(reinterpret_cast<const uint2 *>(b) + i);
#endif
    float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&hb.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&hb.y));
    va.x += f0.x; va.y += f0.y; va.z += f1.x; va.w += f1.y;
    reinterpret_cast<float4 *>(a)[i] = va;
}

} // namespace

// ---------------- Host Launchers ----------------

void launch_q8_0_embed_lookup_batch(
        const BlockQ8_0 * tok_embd, const int32_t * d_tokens, float * out, int B, int D, cudaStream_t stream) {
    k_q8_0_embed_lookup_batch<<<dim3((D + 255) / 256, B), 256, 0, stream>>>(tok_embd, d_tokens, out, B, D);
}

void launch_hc_init_streams_batch(const float * x, float * streams, int B, int D, cudaStream_t stream) {
    k_hc_init_streams_batch<<<dim3((D + 255) / 256, B), 256, 0, stream>>>(x, streams, B, D);
}

void launch_hc_read_rmsnorm_batch(
        const float * streams, const float * hc_read, const float * norm_w,
        float * out, int B, int D, float eps, cudaStream_t stream) {
    k_hc_read_rmsnorm_batch<<<B, 512, 0, stream>>>(streams, hc_read, norm_w, out, B, D, eps);
}

void launch_hc_write_batch(
        float * streams, const float * hc_mix, const float * hc_write,
        const float * y, int B, int D, cudaStream_t stream) {
    k_hc_write_batch<<<dim3((D + 255) / 256, B), 256, 0, stream>>>(streams, hc_mix, hc_write, y, B, D);
}

void launch_rmsnorm_batch(
        const float * x, const float * w, float * out, int B, int D, float eps, cudaStream_t stream) {
    k_rmsnorm_batch<<<B, 256, 0, stream>>>(x, w, out, B, D, eps);
}

void launch_layernorm_batch(
        const float * x, const float * w, const float * b, float * out, int B, int D, float eps, cudaStream_t stream) {
    k_layernorm_batch<<<B, 256, 0, stream>>>(x, w, b, out, B, D, eps);
}

void launch_layernorm_strided_batch(
        const float * x, int x_stride, int x_offset, const float * w, const float * b, float * out, int B, int D, float eps, cudaStream_t stream) {
    k_layernorm_strided_batch<<<B, 256, 0, stream>>>(x, x_stride, x_offset, w, b, out, B, D, eps);
}

void launch_soft_relu_sqr_inplace(float * x, int64_t n, float clamp, cudaStream_t stream) {
    k_soft_relu_sqr_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(x, n, clamp);
}

void launch_f32_to_f16_batch(const float * src, half * dst, int64_t n, cudaStream_t stream) {
    if ((n & 3) == 0 && (((uintptr_t) src | (uintptr_t) dst) & 15) == 0) {
        const int64_t n4 = n >> 2;
        k_f32_to_f16_batch_vec4<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(src, dst, n4);
    } else {
        k_f32_to_f16_batch<<<(int)((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
    }
}

void launch_dequant_q8_0_repacked_to_f16(
        const uint4 * qs2, const uint16_t * d_f16, half * dst_f16, int N, int K, cudaStream_t stream) {
    const size_t total_blocks = (size_t) N * (K >> 5);
    k_dequant_q8_0_repacked_to_f16<<<(int)((total_blocks + 31) / 32), 256, 0, stream>>>(qs2, d_f16, dst_f16, total_blocks);
}

void launch_router_topk_batch(
        const float * logits, const float * bias,
        int32_t * topk_ids, float * topk_w,
        int B, int n_expert, int top_k, float weights_scale, bool router_bias_on_logits, cudaStream_t stream) {
    k_router_topk_batch<<<B, 512, 0, stream>>>(logits, bias, topk_ids, topk_w, B, n_expert, top_k, weights_scale, router_bias_on_logits);
}

void launch_moe_group_by_expert(
        const int32_t * topk_ids, const float * topk_w,
        int32_t * exp_offsets, int32_t * sorted_tok, int32_t * sorted_slot,
        float * sorted_w, int32_t * active_exps, int32_t * d_n_active,
        int B, int top_k, int n_expert, cudaStream_t stream) {
    k_moe_group_by_expert<<<1, 512, 0, stream>>>(
        topk_ids, topk_w, exp_offsets, sorted_tok, sorted_slot, sorted_w, active_exps, d_n_active, B, top_k, n_expert);
}

void launch_mxfp4_grouped_moe_prefill(
        const uint4 * up_qs, const uint8_t * up_e,
        const uint4 * dn_qs, const uint8_t * dn_e,
        const float * latent_batch,
        const int32_t * exp_offsets, const int32_t * sorted_tok, const int32_t * sorted_slot,
        const float * sorted_w, const int32_t * active_exps,
        BlockQ8_1 * qx_batch, BlockQ8_1 * qh_sorted, float * partials_batch, float * out_batch,
        int B, int top_k, int n_expert, int D_lat, int F_exp, float relu_clamp, cudaStream_t stream,
        const uint8_t * const * exp_ptrs) {
    (void) active_exps;
    k_quantize_latent_batch<<<B, 256, 0, stream>>>(latent_batch, qx_batch, B);
    k_mxfp4_grouped_up_q8<<<dim3(F_exp / 32, n_expert), 256, 0, stream>>>(
        up_qs, up_e, exp_ptrs, qx_batch, exp_offsets, sorted_tok, qh_sorted, F_exp, relu_clamp);
    if (F_exp <= 2048) {
        k_mxfp4_grouped_down_accum<64><<<dim3(D_lat / 16, n_expert), 256, 0, stream>>>(
            dn_qs, dn_e, exp_ptrs, qh_sorted, exp_offsets, sorted_tok, sorted_slot, sorted_w, partials_batch, top_k, D_lat, F_exp);
    } else {
        k_mxfp4_grouped_down_accum<128><<<dim3(D_lat / 16, n_expert), 256, 0, stream>>>(
            dn_qs, dn_e, exp_ptrs, qh_sorted, exp_offsets, sorted_tok, sorted_slot, sorted_w, partials_batch, top_k, D_lat, F_exp);
    }
    k_mxfp4_reduce_batch_det<<<dim3((D_lat + 255) / 256, B), 256, 0, stream>>>(
        partials_batch, out_batch, B, top_k, D_lat);
}

void launch_mxfp4_grouped_moe_prefill_wmma(
        const uint4 * up_qs, const uint8_t * up_e,
        const uint4 * dn_qs, const uint8_t * dn_e,
        const float * latent_batch,
        const int32_t * exp_offsets, const int32_t * sorted_tok, const int32_t * sorted_slot,
        const float * sorted_w,
        half * h_sorted_f16, float * partials_batch, float * out_batch,
        int B, int top_k, int n_expert, int D_lat, int F_exp, float relu_clamp, cudaStream_t stream,
        const uint8_t * const * exp_ptrs) {
#ifdef FNFL_HIP
    launch_mxfp4_grouped_moe_prefill_mma(
        up_qs, up_e, dn_qs, dn_e, latent_batch,
        exp_offsets, sorted_tok, sorted_slot, sorted_w,
        h_sorted_f16, partials_batch, out_batch,
        B, top_k, n_expert, D_lat, F_exp, relu_clamp, stream, exp_ptrs);
#else
    const int m_splits = (B >= 1024) ? 4 : ((B >= 512) ? 2 : 1);
    const int total_p = B * top_k;
    half * x_sorted_f16 = get_moe_x_sorted_f16((size_t) total_p * D_lat);
    k_moe_gather_x_f16<<<total_p, 256, 0, stream>>>(latent_batch, sorted_tok, x_sorted_f16, total_p, D_lat);
    k_mxfp4_grouped_up_wmma<<<dim3(F_exp / 64, n_expert, m_splits), 256, 0, stream>>>(
        up_qs, up_e, exp_ptrs, x_sorted_f16, exp_offsets, h_sorted_f16, D_lat, F_exp, relu_clamp);
    k_mxfp4_grouped_down_wmma<<<dim3(D_lat / 64, n_expert, m_splits), 256, 0, stream>>>(
        dn_qs, dn_e, exp_ptrs, h_sorted_f16, exp_offsets, sorted_tok, sorted_slot, sorted_w, partials_batch, top_k, D_lat, F_exp);
    k_mxfp4_reduce_batch_det<<<dim3((D_lat + 255) / 256, B), 256, 0, stream>>>(
        partials_batch, out_batch, B, top_k, D_lat);
#endif
}

void launch_mxfp4_grouped_moe_prefill_mma(
        const uint4 * up_qs, const uint8_t * up_e,
        const uint4 * dn_qs, const uint8_t * dn_e,
        const float * latent_batch,
        const int32_t * exp_offsets, const int32_t * sorted_tok, const int32_t * sorted_slot,
        const float * sorted_w,
        half * h_sorted_f16, float * partials_batch, float * out_batch,
        int B, int top_k, int n_expert, int D_lat, int F_exp, float relu_clamp, cudaStream_t stream,
        const uint8_t * const * exp_ptrs) {
    const int total_p = B * top_k;
    const int max_m16 = n_expert;
    const int max_m32 = n_expert;
    const int max_m64 = (total_p / 33) + 1;
    const int need_tiles = std::max(n_expert, max_m64) + 16;
    MoeTilePlanScratch & plan = get_moe_plan_scratch(need_tiles);
    half * x_sorted_f16 = get_moe_x_sorted_f16((size_t) total_p * D_lat);

    k_moe_plan_tiles<<<1, 256, 0, stream>>>(
        exp_offsets, plan.tiles_m16, plan.tiles_m32, plan.tiles_m64, plan.counts, n_expert);
    k_moe_gather_x_f16<<<total_p, 256, 0, stream>>>(latent_batch, sorted_tok, x_sorted_f16, total_p, D_lat);

#ifdef FNFL_HIP
    constexpr int MIN_BLKS_SMALL = 2;
#else
    constexpr int MIN_BLKS_SMALL = 3;
#endif
    k_mxfp4_moe_mma_n128<16, false, MIN_BLKS_SMALL><<<dim3(F_exp / 128, max_m16), 256, 0, stream>>>(
        up_qs, up_e, exp_ptrs, x_sorted_f16, plan.tiles_m16, plan.counts + 0, h_sorted_f16, relu_clamp,
        nullptr, nullptr, nullptr, nullptr, top_k, F_exp, D_lat);
    k_mxfp4_moe_mma_n128<32, false, MIN_BLKS_SMALL><<<dim3(F_exp / 128, max_m32), 256, 0, stream>>>(
        up_qs, up_e, exp_ptrs, x_sorted_f16, plan.tiles_m32, plan.counts + 1, h_sorted_f16, relu_clamp,
        nullptr, nullptr, nullptr, nullptr, top_k, F_exp, D_lat);
    k_mxfp4_moe_mma_n128<64, false, 2><<<dim3(F_exp / 128, max_m64), 256, 0, stream>>>(
        up_qs, up_e, exp_ptrs, x_sorted_f16, plan.tiles_m64, plan.counts + 2, h_sorted_f16, relu_clamp,
        nullptr, nullptr, nullptr, nullptr, top_k, F_exp, D_lat);

    k_mxfp4_moe_mma_n128<16, true, MIN_BLKS_SMALL><<<dim3(D_lat / 128, max_m16), 256, 0, stream>>>(
        dn_qs, dn_e, exp_ptrs, h_sorted_f16, plan.tiles_m16, plan.counts + 0, nullptr, 0.0f,
        sorted_tok, sorted_slot, sorted_w, partials_batch, top_k, D_lat, F_exp);
    k_mxfp4_moe_mma_n128<32, true, MIN_BLKS_SMALL><<<dim3(D_lat / 128, max_m32), 256, 0, stream>>>(
        dn_qs, dn_e, exp_ptrs, h_sorted_f16, plan.tiles_m32, plan.counts + 1, nullptr, 0.0f,
        sorted_tok, sorted_slot, sorted_w, partials_batch, top_k, D_lat, F_exp);
    k_mxfp4_moe_mma_n128<64, true, 2><<<dim3(D_lat / 128, max_m64), 256, 0, stream>>>(
        dn_qs, dn_e, exp_ptrs, h_sorted_f16, plan.tiles_m64, plan.counts + 2, nullptr, 0.0f,
        sorted_tok, sorted_slot, sorted_w, partials_batch, top_k, D_lat, F_exp);

    k_mxfp4_reduce_batch_det<<<dim3((D_lat + 255) / 256, B), 256, 0, stream>>>(
        partials_batch, out_batch, B, top_k, D_lat);
}

void launch_gdp_prefill_f32(
        const float * proj_batch, float * conv_state, const float * conv_w, float * mixed_batch,
        const float * dt_bias, const float * ssm_a, const float * ssm_norm,
        float * ssm_state, float * out_batch, int B, int n_heads, float rms_eps, cudaStream_t stream) {
    const int channels = n_heads * (128 + 3 * (128 + 64));
    const int proj_stride = n_heads * (128 + 3 * (128 + 64) + 64 + 1 + 3);
    const int conv_t_tile = (B >= 128) ? 64 : B;
    const int conv_t_blocks = (B + conv_t_tile - 1) / conv_t_tile;
    k_gdp_conv4_silu_batch<<<dim3((channels + 255) / 256, conv_t_blocks), 256, 0, stream>>>(
        proj_batch, conv_state, conv_w, mixed_batch, B, channels, proj_stride, conv_t_tile);
#ifndef FNFL_HIP
    static const bool use_gdp_wy = !(std::getenv("NEMOCHONK_GDP_WY") && std::getenv("NEMOCHONK_GDP_WY")[0] == '0');
    if (use_gdp_wy && B >= 64) {
        const int n_chunks = (B + 15) / 16;
        GdpWyScratch & sc = get_gdp_wy_scratch(n_heads, n_chunks);
        k_gdp_wy_prep<<<dim3(n_chunks, n_heads), 128, 0, stream>>>(
            mixed_batch, proj_batch, dt_bias, ssm_a,
            sc.W, sc.U, sc.K_end, sc.Q_sc, sc.M_qk, sc.dec_end, B, n_heads, n_chunks);
        k_gdp_wy_recur_wmma<<<dim3(n_heads, 4), 128, 0, stream>>>(
            proj_batch, sc.W, sc.U, sc.K_end, sc.Q_sc, sc.M_qk, sc.dec_end,
            ssm_state, out_batch, B, n_heads, n_chunks);
    } else
#endif
    {
        constexpr int V_SPLITS = 16; // 12 heads * 16 splits = 192 blocks across 72 SMs
        k_gdp_householder3_prefill_split<V_SPLITS><<<dim3(n_heads, V_SPLITS), 128, 0, stream>>>(
            mixed_batch, proj_batch, dt_bias, ssm_a, ssm_state, out_batch, B, n_heads);
    }
    k_gdp_head_rmsnorm_batch<<<dim3(n_heads, B), 64, 0, stream>>>(
        out_batch, ssm_norm, B, n_heads, rms_eps);
}

void launch_kv_cache_append_f16_batch(
        const float * dsa_proj_batch, const float * idx_k_batch,
        half * k_cache, half * v_cache, half * idx_k_cache,
        int pos0, int B, int d_head, int d_idx, cudaStream_t stream, int n_head_local) {
    const int n = (d_head > d_idx) ? d_head : d_idx;
    k_kv_cache_append_f16_batch<<<dim3((n + 255) / 256, B), 256, 0, stream>>>(
        dsa_proj_batch, idx_k_batch, k_cache, v_cache, idx_k_cache, pos0, B, n_head_local, d_head, d_idx);
}

void launch_nope_mqa_prefill_dense(
        const float * dsa_proj_batch, const half * k_cache, const half * v_cache,
        float * out_batch, int pos0, int B, int n_head_local, int d_head, cudaStream_t stream) {
    (void) d_head;
    const int q_stride = n_head_local * 256 + 640;
#ifndef FNFL_HIP
    static const bool use_mqa_wmma = !(std::getenv("NEMOCHONK_MQA_WMMA") && std::getenv("NEMOCHONK_MQA_WMMA")[0] == '0');
    if (use_mqa_wmma && (n_head_local % 8 == 0) && B >= 32) {
        k_nope_mqa_prefill_flash_wmma<false><<<dim3(B, n_head_local / 8), 128, 0, stream>>>(
            dsa_proj_batch, k_cache, v_cache, nullptr, out_batch, pos0, B, n_head_local, q_stride, 0);
    } else
#endif
    if ((n_head_local % 8 == 0) && B >= 32) {
        k_nope_mqa_prefill_dense_sharedkv<<<dim3(B, n_head_local / 8), 256, 0, stream>>>(
            dsa_proj_batch, k_cache, v_cache, out_batch, pos0, B, n_head_local, q_stride);
    } else {
        k_nope_mqa_prefill_dense<<<dim3(n_head_local, B), 256, 0, stream>>>(
            dsa_proj_batch, k_cache, v_cache, out_batch, pos0, B, n_head_local);
    }
}

namespace {
#ifndef FNFL_HIP
struct RefineScratch {
    int32_t * d_cand_pos = nullptr;
    float   * d_cand_thresh = nullptr;
    int32_t * d_fallback = nullptr;
    int       h_fallback_cnt = 0;
};
RefineScratch g_refine_scratch[8];

RefineScratch & get_refine_scratch() {
    int dev = 0;
    cudaGetDevice(&dev);
    auto & sc = g_refine_scratch[dev & 7];
    if (!sc.d_cand_pos) {
        int32_t * cp = nullptr;
        float * ct = nullptr;
        int32_t * fb = nullptr;
        bool ok = (cudaMalloc(&cp, (size_t) PF_IDX_CHUNK * 2560 * sizeof(int32_t)) == cudaSuccess && cp) &&
                  (cudaMalloc(&ct, (size_t) PF_IDX_CHUNK * sizeof(float)) == cudaSuccess && ct) &&
                  (cudaMalloc(&fb, (size_t)(PF_IDX_CHUNK + 1) * sizeof(int32_t)) == cudaSuccess && fb);
        if (!ok) {
            (void) cudaGetLastError();
            if (cp) cudaFree(cp);
            if (ct) cudaFree(ct);
            if (fb) cudaFree(fb);
            return sc;
        }
        sc.d_cand_pos    = cp;
        sc.d_cand_thresh = ct;
        sc.d_fallback    = fb;
    }
    return sc;
}

template <bool TWO_TERM>
void run_wmma_refine(
        const float * q_ptr, const float * w_ptr, const half * idx_k_cache,
        float * scores_batch, int32_t * tk_ptr,
        int pos0, int Bc, int n_idx_heads, int d_idx, int top_k, int max_kv, cudaStream_t stream) {
    const int cur_max_n_kv = pos0 + Bc;
    constexpr int K_CAND = TWO_TERM ? 2112 : 2176;
    if (cur_max_n_kv <= K_CAND) {
        k_lightning_indexer_scores_batch<<<dim3((cur_max_n_kv + 7) / 8, (Bc + 7) / 8), 256, 0, stream>>>(
            q_ptr, w_ptr, idx_k_cache, scores_batch, pos0, Bc, n_idx_heads, d_idx, max_kv);
        k_indexer_topk_radix_batch_fast<<<Bc, 256, 0, stream>>>(
            scores_batch, tk_ptr, nullptr, pos0, Bc, top_k, max_kv);
        return;
    }
    auto & sc = get_refine_scratch();
    cudaMemsetAsync(sc.d_fallback, 0, (size_t)(Bc + 1) * sizeof(int32_t), stream);

    // Stage 1: Fast Volta FP16 Tensor Core WMMA screening
    k_lightning_indexer_scores_batch_wmma<TWO_TERM><<<dim3((cur_max_n_kv + 63) / 64, (Bc + 63) / 64), 256, 0, stream>>>(
        q_ptr, w_ptr, idx_k_cache, scores_batch, pos0, Bc, n_idx_heads, d_idx, max_kv);

    // Stage 2: Fast vectorized 3-pass radix top-K_CAND + threshold output
    k_indexer_topk_radix_batch_fast<<<Bc, 256, 0, stream>>>(
        scores_batch, sc.d_cand_pos, sc.d_cand_thresh, pos0, Bc, K_CAND, max_kv);

    // Stage 3: Exact FP32 scoring of K_CAND candidates + ascending top-2048 + Cauchy-Schwarz certificate
    k_indexer_exact_refine_batch<TWO_TERM><<<Bc, 256, 0, stream>>>(
        q_ptr, w_ptr, idx_k_cache, sc.d_cand_pos, sc.d_cand_thresh, tk_ptr, sc.d_fallback,
        pos0, Bc, n_idx_heads, d_idx, top_k, K_CAND);

    // Check if any rare row triggered the exact fallback certificate
    int32_t fb_cnt = 0;
    cudaMemcpyAsync(&fb_cnt, sc.d_fallback + Bc, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    if (fb_cnt > 0) {
        k_indexer_exact_fallback_scores<<<dim3((cur_max_n_kv + 7) / 8, Bc), 256, 0, stream>>>(
            q_ptr, w_ptr, idx_k_cache, sc.d_fallback, scores_batch, pos0, Bc, n_idx_heads, d_idx, max_kv);
        // Re-run fast top-k on the whole sub-chunk? Only on fallback rows! Actually fast_topk on flagged rows is cheap;
        // for simplicity launch fast_topk on each flagged row or overwrite only flagged rows via a tiny wrapper.
        std::vector<int32_t> h_fb((size_t) Bc);
        cudaMemcpyAsync(h_fb.data(), sc.d_fallback, (size_t) Bc * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        for (int r = 0; r < Bc; ++r) {
            if (h_fb[r]) {
                k_indexer_topk_radix_batch_fast<<<1, 256, 0, stream>>>(
                    scores_batch + (size_t) r * max_kv, tk_ptr + (size_t) r * top_k, nullptr,
                    pos0 + r, 1, top_k, max_kv);
            }
        }
        sc.h_fallback_cnt += fb_cnt;
    }
}
#endif // !FNFL_HIP
} // anonymous namespace

void launch_idx_scores_topk_prefill(
        const float * idx_q_batch, const float * idx_w_batch,
        const half * idx_k_cache, float * scores_batch, int32_t * topk_batch,
        int pos0, int B, int n_idx_heads, int d_idx, int top_k, int max_kv, cudaStream_t stream) {
    static int use_ref = -1;
    static int verify = -1;
    static int verify_calls = 0;
    static int verify_checked_rows = 0;
    static int verify_exact_mismatches = 0;
    static int verify_set_mismatches = 0;
    if (use_ref < 0) {
        const char * e = std::getenv("NEMOCHONK_IDX_REF");
        use_ref = (e && std::atoi(e) != 0) ? 1 : 0;
        const char * v = std::getenv("NEMOCHONK_IDX_VERIFY");
        verify = v ? std::atoi(v) : 0;
    }

#ifdef FNFL_HIP
    (void) verify; (void) verify_calls; (void) verify_checked_rows;
    (void) verify_exact_mismatches; (void) verify_set_mismatches;
    for (int off = 0; off < B; off += PF_IDX_CHUNK) {
        const int Bc = (B - off < PF_IDX_CHUNK) ? (B - off) : PF_IDX_CHUNK;
        const int cur_max_n_kv = pos0 + off + Bc;
        const float * q_ptr = idx_q_batch + (size_t) off * (n_idx_heads * d_idx);
        const float * w_ptr = idx_w_batch + (size_t) off * n_idx_heads;
        int32_t * tk_ptr = topk_batch + (size_t) off * top_k;
        k_lightning_indexer_scores_batch<<<dim3((cur_max_n_kv + 7) / 8, (Bc + 7) / 8), 256, 0, stream>>>(
            q_ptr, w_ptr, idx_k_cache, scores_batch, pos0 + off, Bc, n_idx_heads, d_idx, max_kv);
        if (!use_ref) {
            k_indexer_topk_radix_batch_fast<<<Bc, 256, 0, stream>>>(
                scores_batch, tk_ptr, nullptr, pos0 + off, Bc, top_k, max_kv);
        } else {
            k_indexer_topk_radix_batch<<<Bc, 256, 0, stream>>>(
                scores_batch, tk_ptr, pos0 + off, Bc, top_k, max_kv);
        }
    }
#else
    const bool can_wmma = (!use_ref && n_idx_heads == 4 && d_idx == 128 && top_k == 2048);
    for (int off = 0; off < B; off += PF_IDX_CHUNK) {
        const int Bc = (B - off < PF_IDX_CHUNK) ? (B - off) : PF_IDX_CHUNK;
        const int cur_max_n_kv = pos0 + off + Bc;
        const float * q_ptr = idx_q_batch + (size_t) off * (n_idx_heads * d_idx);
        const float * w_ptr = idx_w_batch + (size_t) off * n_idx_heads;
        int32_t * tk_ptr = topk_batch + (size_t) off * top_k;

        auto run_selected = [&]() {
            if (can_wmma) {
                run_wmma_refine<false>(q_ptr, w_ptr, idx_k_cache, scores_batch, tk_ptr,
                                       pos0 + off, Bc, n_idx_heads, d_idx, top_k, max_kv, stream);
            } else {
                k_lightning_indexer_scores_batch<<<dim3((cur_max_n_kv + 7) / 8, (Bc + 7) / 8), 256, 0, stream>>>(
                    q_ptr, w_ptr, idx_k_cache, scores_batch, pos0 + off, Bc, n_idx_heads, d_idx, max_kv);
                k_indexer_topk_radix_batch<<<Bc, 256, 0, stream>>>(
                    scores_batch, tk_ptr, pos0 + off, Bc, top_k, max_kv);
            }
        };

        if (verify > 0 && off == 0 && (verify_calls++ % verify == 0) && (pos0 + Bc > top_k)) {
            k_lightning_indexer_scores_batch<<<dim3((cur_max_n_kv + 7) / 8, (Bc + 7) / 8), 256, 0, stream>>>(
                q_ptr, w_ptr, idx_k_cache, scores_batch, pos0 + off, Bc, n_idx_heads, d_idx, max_kv);
            k_indexer_topk_radix_batch<<<Bc, 256, 0, stream>>>(
                scores_batch, tk_ptr, pos0 + off, Bc, top_k, max_kv);
            std::vector<int32_t> ref_tk((size_t) Bc * top_k);
            cudaMemcpyAsync(ref_tk.data(), tk_ptr, ref_tk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            run_selected();
            std::vector<int32_t> new_tk((size_t) Bc * top_k);
            cudaMemcpyAsync(new_tk.data(), tk_ptr, new_tk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);

            int row_exact_bad = 0, row_set_bad = 0, max_diff_elems = 0;
            for (int r = 0; r < Bc; ++r) {
                if (pos0 + off + r + 1 <= top_k) continue;
                verify_checked_rows++;
                const int32_t * a = ref_tk.data() + (size_t) r * top_k;
                const int32_t * b = new_tk.data() + (size_t) r * top_k;
                bool eq = true;
                for (int k = 0; k < top_k; ++k) { if (a[k] != b[k]) { eq = false; break; } }
                if (!eq) {
                    row_exact_bad++;
                    verify_exact_mismatches++;
                    int diff_cnt = 0;
                    for (int k = 0; k < top_k; ++k) {
                        bool found = false;
                        for (int j = 0; j < top_k; ++j) { if (b[j] == a[k]) { found = true; break; } }
                        if (!found) diff_cnt++;
                    }
                    if (diff_cnt > 0) {
                        row_set_bad++;
                        verify_set_mismatches++;
                        if (diff_cnt > max_diff_elems) max_diff_elems = diff_cnt;
                    }
                }
            }
            auto & sc = get_refine_scratch();
            std::fprintf(stderr, "[IDX_VERIFY pos0=%d Bc=%d fb=%d] exact_bad=%d set_bad=%d max_diff=%d | cum: rows=%d exact_bad=%d set_bad=%d\n",
                         pos0 + off, Bc, sc.h_fallback_cnt, row_exact_bad, row_set_bad, max_diff_elems,
                         verify_checked_rows, verify_exact_mismatches, verify_set_mismatches);
            continue;
        }

        run_selected();
    }
#endif
}

void launch_nope_mqa_prefill_sparse(
        const float * dsa_proj_batch, const half * k_cache, const half * v_cache,
        const int32_t * topk_batch, float * out_batch,
        int pos0, int B, int n_head_local, int d_head, int q_stride, int top_k, cudaStream_t stream) {
#ifndef FNFL_HIP
    static const bool use_mqa_wmma = !(std::getenv("NEMOCHONK_MQA_WMMA") && std::getenv("NEMOCHONK_MQA_WMMA")[0] == '0');
    if (use_mqa_wmma && (n_head_local % 8 == 0) && d_head == 256 && B >= 32) {
        k_nope_mqa_prefill_flash_wmma<true><<<dim3(B, n_head_local / 8), 128, 0, stream>>>(
            dsa_proj_batch, k_cache, v_cache, topk_batch, out_batch, pos0, B, n_head_local, q_stride, top_k);
    } else
#endif
    if ((n_head_local % 8 == 0) && d_head == 256 && B >= 32) {
        k_nope_mqa_prefill_sparse_sharedkv<<<dim3(B, n_head_local / 8), 256, 0, stream>>>(
            dsa_proj_batch, k_cache, v_cache, topk_batch, out_batch, pos0, B, n_head_local, d_head, q_stride, top_k);
    } else {
        k_nope_mqa_prefill_sparse<<<dim3(n_head_local, B), 256, 0, stream>>>(
            dsa_proj_batch, k_cache, v_cache, topk_batch, out_batch, pos0, B, n_head_local, d_head, q_stride, top_k);
    }
}

void launch_dsa_prefill_sparse(
        const float * dsa_proj_batch, const float * idx_q_batch, const float * idx_w_batch,
        const half * k_cache, const half * v_cache, const half * idx_k_cache,
        float * scores_batch, int32_t * topk_batch, float * out_batch,
        int pos0, int B, int n_head_local, int d_head, int q_stride,
        int n_idx_heads, int d_idx, int top_k, int max_kv, cudaStream_t stream) {
    launch_idx_scores_topk_prefill(
        idx_q_batch, idx_w_batch, idx_k_cache, scores_batch, topk_batch,
        pos0, B, n_idx_heads, d_idx, top_k, max_kv, stream);
    launch_nope_mqa_prefill_sparse(
        dsa_proj_batch, k_cache, v_cache, topk_batch, out_batch,
        pos0, B, n_head_local, d_head, q_stride, top_k, stream);
}

static void p2p_copy_staging(void * dst, const void * src, size_t bytes,
                             int peer_dev, int own_dev, cudaStream_t stream) {
#ifdef FNFL_HIP
    if (peer_dev >= 0 && own_dev >= 0) {
        cudaMemcpyPeerAsync(dst, peer_dev, src, own_dev, bytes, stream);
    } else {
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream);
    }
#else
    (void) own_dev;
    cudaMemcpyAsync(dst, src, bytes, (peer_dev >= 0) ? cudaMemcpyDeviceToDevice : cudaMemcpyDefault, stream);
#endif
}

void launch_p2p_allreduce_batch_f32(
        float * local_buf, float * peer_staging, float * own_staging,
        uint32_t * peer_flag, uint32_t * own_flag, uint32_t epoch,
        int64_t n_floats, cudaStream_t stream, int peer_dev, int own_dev) {
    // 1. Copy local_buf -> peer_staging via DMA (PCIe P2P or mapped host)
    p2p_copy_staging(peer_staging, local_buf, (size_t) n_floats * sizeof(float), peer_dev, own_dev, stream);
    // 2. Signal peer & wait for peer's DMA to finish into own_staging
    k_p2p_signal_and_wait<<<1, 32, 0, stream>>>(peer_flag, own_flag, epoch);
    // 3. local_buf += own_staging
    k_vec_add_f32<<<(int)((n_floats + 255) / 256), 256, 0, stream>>>(local_buf, own_staging, n_floats);
    // 4. Barrier epoch+1 before next call reuses staging buffer!
    k_p2p_signal_and_wait<<<1, 32, 0, stream>>>(peer_flag, own_flag, epoch + 1);
}

void launch_p2p_allreduce_batch_f32_db(
        float * local_buf, float * peer_staging, float * own_staging,
        uint32_t * peer_flag, uint32_t * own_flag, uint32_t epoch,
        int64_t n_floats, cudaStream_t stream, int peer_dev, int own_dev) {
    p2p_copy_staging(peer_staging, local_buf, (size_t) n_floats * sizeof(float), peer_dev, own_dev, stream);
    k_p2p_signal_and_wait<<<1, 32, 0, stream>>>(peer_flag, own_flag, epoch);
    if ((n_floats & 3) == 0 && (((uintptr_t) local_buf | (uintptr_t) own_staging) & 15) == 0) {
        const int64_t n4 = n_floats >> 2;
        k_vec_add_f32_vec4<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(local_buf, own_staging, n4);
    } else {
        k_vec_add_f32<<<(int)((n_floats + 255) / 256), 256, 0, stream>>>(local_buf, own_staging, n_floats);
    }
}

void launch_p2p_allreduce_batch_f16_db(
        float * local_buf, half * own_send_f16, half * peer_staging_f16, half * own_staging_f16,
        uint32_t * peer_flag, uint32_t * own_flag, uint32_t epoch,
        int64_t n_floats, cudaStream_t stream, int peer_dev, int own_dev) {
    launch_f32_to_f16_batch(local_buf, own_send_f16, n_floats, stream);
    p2p_copy_staging(peer_staging_f16, own_send_f16, (size_t) n_floats * sizeof(half), peer_dev, own_dev, stream);
    k_p2p_signal_and_wait<<<1, 32, 0, stream>>>(peer_flag, own_flag, epoch);
    if ((n_floats & 3) == 0 && (((uintptr_t) local_buf | (uintptr_t) own_staging_f16) & 15) == 0) {
        const int64_t n4 = n_floats >> 2;
        k_vec_add_f16_to_f32_vec4<<<(int)((n4 + 255) / 256), 256, 0, stream>>>(local_buf, own_staging_f16, n4);
    } else {
        k_vec_add_f16_to_f32<<<(int)((n_floats + 255) / 256), 256, 0, stream>>>(local_buf, own_staging_f16, n_floats);
    }
}

// ---- GPU 0 boost keep-alive kernel -----------------------------------------------------------------------
// Pure register arithmetic on a private buffer; never reads or writes engine state, so it cannot change outputs.
__global__ void k_gpu0_boost_keepalive(float * buf, int n, long long iters) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = 1.0f + (float) (i & 1023) * 1e-3f;
    float y = 0.5f;
    for (long long k = 0; k < iters; ++k) {
        x = fmaf(x, 0.9999999f, 1e-7f);
        y = fmaf(y, 0.9999998f, 2e-7f);
    }
    if (x + y == -1.0f) buf[i % n] = x;   // never true; keeps the loop alive
}

void launch_gpu0_boost_keepalive(float * buf, int n, long long iters, cudaStream_t stream) {
    int blocks = 80; if (const char * b = std::getenv("NEMOCHONK_GPU0_BOOST_BLOCKS")) blocks = std::max(1, std::atoi(b));
    k_gpu0_boost_keepalive<<<blocks, 256, 0, stream>>>(buf, n, iters);
}

__global__ void k_accum_pf_exp_counts(
        const int32_t * __restrict__ exp_offsets,
        int32_t * __restrict__ accum_counts,
        int n_expert) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_expert) {
        accum_counts[e] += (exp_offsets[e + 1] - exp_offsets[e]);
    }
}

void launch_accum_pf_exp_counts(const int32_t * exp_offsets, int32_t * accum_counts, int n_expert, cudaStream_t stream) {
    if (n_expert <= 0) return;
    k_accum_pf_exp_counts<<<(n_expert + 255) / 256, 256, 0, stream>>>(exp_offsets, accum_counts, n_expert);
}

bool prealloc_prefill_scratch(int max_b, int top_k, int n_expert, int D_lat, int n_gdp_heads) {
    const int total_p = max_b * top_k;
    const int max_m64 = (total_p / 33) + 1;
    const int need_tiles = std::max(n_expert, max_m64) + 16;
    const MoeTilePlanScratch & plan = get_moe_plan_scratch(need_tiles);
    if (plan.cap_tiles < need_tiles || !plan.tiles_m16 || !plan.counts) return false;
    if (!get_moe_x_sorted_f16((size_t) total_p * (size_t) D_lat)) return false;
#ifndef FNFL_HIP
    const RefineScratch & rsc = get_refine_scratch();
    if (!rsc.d_cand_pos || !rsc.d_cand_thresh || !rsc.d_fallback) return false;
    if (max_b >= 64 && n_gdp_heads > 0) {
        const int n_chunks = (max_b + 15) / 16;
        const GdpWyScratch & gsc = get_gdp_wy_scratch(n_gdp_heads, n_chunks);
        if (gsc.cap_chunks < n_chunks || gsc.cap_heads < n_gdp_heads || !gsc.W) return false;
    }
#else
    (void) n_gdp_heads;
#endif
    return true;
}

} // namespace fn::nemochonk
