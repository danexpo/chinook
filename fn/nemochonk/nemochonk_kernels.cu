// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#include "fn/nemochonk/nemochonk_kernels.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace fn::nemochonk {

namespace {

// =============================================================================
// Common Volta (sm_70) device helpers
// =============================================================================
__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t e) {
    uint32_t bits = (e < 2u) ? (0x00200000u << e) : (uint32_t(e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float decode_e2m1_doubled(uint32_t code) {
#ifdef FNFL_HIP
    uint32_t mag = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, code & 7u) & 0xFFu;
#else
    uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, code & 7u) & 0xFFu;
#endif
    float f = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(f) | ((code & 8u) << 28);
    return __uint_as_float(bits);
}

// Decode 4 low nibbles of uint32_t w (bits 0..3, 8..11, 16..19, 24..27) into packed int8x4 for __dp4a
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

__device__ __forceinline__ uint32_t ldg_u32_unaligned(const uint8_t * ptr) {
    uintptr_t addr = (uintptr_t) ptr;
    uint32_t shift = (uint32_t)(addr & 3u);
    const uint32_t * aligned = (const uint32_t *)(addr & ~uintptr_t(3));
    uint32_t lo = __ldg(aligned);
    if (shift == 0u) return lo;
    uint32_t hi = __ldg(aligned + 1);
    return __funnelshift_r(lo, hi, shift * 8u);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(h));
    return __half2float(hh);
}

__device__ __forceinline__ float soft_relu_sqr(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    float t = (clamp > 0.0f) ? (clamp * tanhf(x * (1.0f / clamp))) : x;
    return t * t;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}


__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// =============================================================================
// 1. MXFP4 Reference FP32 (zero-repack) + Fast Volta __dp4a (repacked)
// =============================================================================
__device__ __forceinline__ float mxfp4_row_dot_warp(
        const uint8_t * __restrict__ row_bytes,
        const float4 * __restrict__ x_smem4,
        int K,
        int lane) {
    const int n_blocks = K >> 5;
    const int blk_in_warp = lane >> 2;
    const int sub = lane & 3;
    float acc = 0.0f;

    for (int b = blk_in_warp; b < n_blocks; b += 8) {
        const uint8_t * blk = row_bytes + b * 17;
        const float d = e8m0_to_fp32_half(__ldg(blk));
        const uint32_t q4 = ldg_u32_unaligned(blk + 1 + sub * 4);

        const float4 x0 = x_smem4[b * 8 + sub];
        const float4 x1 = x_smem4[b * 8 + 4 + sub];

        float b_acc = 0.0f;
        b_acc = fmaf(decode_e2m1_doubled( q4        & 0x0Fu), x0.x, b_acc);
        b_acc = fmaf(decode_e2m1_doubled((q4 >>  4) & 0x0Fu), x1.x, b_acc);
        b_acc = fmaf(decode_e2m1_doubled((q4 >>  8) & 0x0Fu), x0.y, b_acc);
        b_acc = fmaf(decode_e2m1_doubled((q4 >> 12) & 0x0Fu), x1.y, b_acc);
        b_acc = fmaf(decode_e2m1_doubled((q4 >> 16) & 0x0Fu), x0.z, b_acc);
        b_acc = fmaf(decode_e2m1_doubled((q4 >> 20) & 0x0Fu), x1.z, b_acc);
        b_acc = fmaf(decode_e2m1_doubled((q4 >> 24) & 0x0Fu), x0.w, b_acc);
        b_acc = fmaf(decode_e2m1_doubled( q4 >> 28         ), x1.w, b_acc);

        acc = fmaf(b_acc, d, acc);
    }
    return warp_sum(acc);
}

constexpr int GEMV_WARPS = 8;

__global__ void k_mxfp4_gemv_f32(
        const BlockMxfp4 * __restrict__ W,
        const float * __restrict__ x,
        float * __restrict__ y,
        int N, int K) {
    extern __shared__ float4 x_smem4[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 * x4 = (const float4 *) x;
    const int K4 = K >> 2;
    for (int i = tid; i < K4; i += blockDim.x) x_smem4[i] = __ldg(x4 + i);
    __syncthreads();

    const int row = blockIdx.x * GEMV_WARPS + warp;
    if (row >= N) return;
    const size_t row_stride = (size_t)(K >> 5) * sizeof(BlockMxfp4);
    const uint8_t * row_bytes = (const uint8_t *) W + (size_t) row * row_stride;

    float sum = mxfp4_row_dot_warp(row_bytes, x_smem4, K, lane);
    if (lane == 0) y[row] = sum;
}

__global__ void k_router_gemv_f32(
        const float * __restrict__ W_gate,
        const float * __restrict__ routed,
        float * __restrict__ logits,
        int n_embd, int n_expert) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 4 + warp;
    if (e >= n_expert) return;

    const float4 * w4 = (const float4 *)(W_gate + (size_t) e * n_embd);
    const float4 * r4 = (const float4 *) routed;
    const int n4 = n_embd >> 2;
    float acc = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        float4 a = __ldg(w4 + i);
        float4 b = __ldg(r4 + i);
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[e] = acc;
}

__global__ void k_router_topk_f32(
        const float * __restrict__ logits,
        const float * __restrict__ bias,
        int32_t * __restrict__ topk_ids,
        float * __restrict__ topk_weights,
        int n_expert, int top_k, float weights_scale, bool router_bias_on_logits) {
    __shared__ float s_probs[512];
    __shared__ float s_wval[16];
    __shared__ int32_t s_widx[16];
    __shared__ int32_t s_chosen;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float my_sel = -1e38f;
    if (tid < n_expert) {
        float l = logits[tid];
        float p = 1.0f / (1.0f + expf(-l));
        float b = bias ? bias[tid] : 0.0f;
        s_probs[tid] = p;
        my_sel = (router_bias_on_logits ? l : p) + b;
    }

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
                topk_ids[k] = wi;
                float w = s_probs[wi];
                topk_weights[k] = w;
                w_sum += w;
            }
        }
        __syncthreads();
        if (tid == s_chosen) my_sel = -1e38f;
    }
    if (tid == 0) {
        float denom = (w_sum > 6.103515625e-5f) ? w_sum : 6.103515625e-5f;
        float inv = weights_scale / denom;
        for (int k = 0; k < top_k; ++k) topk_weights[k] *= inv;
    }
}

__global__ void k_mxfp4_moe_up_act(
        const BlockMxfp4 * __restrict__ W_up_exps,
        const float * __restrict__ latent,
        const int32_t * __restrict__ topk_ids,
        float * __restrict__ hidden,
        int D_lat, int F_exp, float relu_clamp) {
    extern __shared__ float4 x_smem4[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 * x4 = (const float4 *) latent;
    const int K4 = D_lat >> 2;
    for (int i = tid; i < K4; i += blockDim.x) x_smem4[i] = __ldg(x4 + i);
    __syncthreads();

    const int row = blockIdx.x * GEMV_WARPS + warp;
    if (row >= F_exp) return;
    const int k = blockIdx.y;
    const int exp_id = topk_ids[k];

    const size_t row_stride = (size_t)(D_lat >> 5) * sizeof(BlockMxfp4);
    const size_t exp_stride = (size_t) F_exp * row_stride;
    const uint8_t * row_bytes = (const uint8_t *) W_up_exps + (size_t) exp_id * exp_stride + (size_t) row * row_stride;

    float dot = mxfp4_row_dot_warp(row_bytes, x_smem4, D_lat, lane);
    if (lane == 0) hidden[(size_t) k * F_exp + row] = soft_relu_sqr(dot, relu_clamp);
}

__global__ void k_mxfp4_moe_down_accum(
        const BlockMxfp4 * __restrict__ W_down_exps,
        const float * __restrict__ hidden,
        const int32_t * __restrict__ topk_ids,
        const float * __restrict__ topk_weights,
        float * __restrict__ out,
        int D_lat, int F_exp) {
    extern __shared__ float4 x_smem4[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k = blockIdx.y;

    const float4 * h4 = (const float4 *)(hidden + (size_t) k * F_exp);
    const int K4 = F_exp >> 2;
    for (int i = tid; i < K4; i += blockDim.x) x_smem4[i] = __ldg(h4 + i);
    __syncthreads();

    const int row = blockIdx.x * GEMV_WARPS + warp;
    if (row >= D_lat) return;
    const int exp_id = topk_ids[k];

    const size_t row_stride = (size_t)(F_exp >> 5) * sizeof(BlockMxfp4);
    const size_t exp_stride = (size_t) D_lat * row_stride;
    const uint8_t * row_bytes = (const uint8_t *) W_down_exps + (size_t) exp_id * exp_stride + (size_t) row * row_stride;

    float dot = mxfp4_row_dot_warp(row_bytes, x_smem4, F_exp, lane);
    if (lane == 0) atomicAdd(out + row, dot * topk_weights[k]);
}

// Fast Volta __dp4a repacked MXFP4 Up + Soft-Capped ReLU^2 + Q8_1 emit (100% lane util for D_lat=768)
__global__ void k_mxfp4_repacked_up_q8(
        const uint4 * __restrict__ qs_all,
        const uint8_t * __restrict__ e_all,
        const uint8_t * const * __restrict__ exp_ptrs,
        const float * __restrict__ latent,
        const int32_t * __restrict__ topk_ids,
        BlockQ8_1 * __restrict__ qh_all,
        float * __restrict__ out_to_zero,
        int F_exp, float relu_clamp) {
    __shared__ BlockQ8_1 s_qx[24];
    __shared__ float s_out[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (blockIdx.x == 0 && blockIdx.y == 0 && out_to_zero != nullptr) {
        for (int i = tid; i < 768; i += 256) out_to_zero[i] = 0.0f;
    }

    #pragma unroll
    for (int step = 0; step < 3; ++step) {
        int b = warp + step * 8;
        float v = __ldg(latent + b * 32 + lane);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t qi = __float2int_rn(v * id) & 0xFF;
        int32_t q1 = __shfl_down_sync(0xFFFFFFFFu, qi, 1);
        int32_t q2 = __shfl_down_sync(0xFFFFFFFFu, qi, 2);
        int32_t q3 = __shfl_down_sync(0xFFFFFFFFu, qi, 3);
        int32_t packed = qi | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (lane == 0) s_qx[b].d = d;
        if ((lane & 3) == 0) {
            int g = lane >> 2;
            if (g < 4) s_qx[b].q_lo[g] = packed;
            else       s_qx[b].q_hi[g - 4] = packed;
        }
    }
    __syncthreads();

    const int k = blockIdx.y;
    const int exp_id = topk_ids[k];
    const int sub_row = lane >> 3;
    const int l8 = lane & 7;
    const int row = blockIdx.x * 32 + warp * 4 + sub_row;
    const uint4 * w_qs;
    const uint8_t * w_e;
    if (exp_ptrs != nullptr) {
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_exp, 768);
        const uint8_t * ep = exp_ptrs[exp_id];
        w_qs = reinterpret_cast<const uint4 *>(ep + lay.off_up_qs) + (size_t) row * 24;
        w_e  = (ep + lay.off_up_e) + (size_t) row * 24;
    } else {
        const size_t row_base = ((size_t) exp_id * F_exp + row) * 24;
        w_qs = qs_all + row_base;
        w_e  = e_all + row_base;
    }

    uint4 q0 = __ldg(w_qs + l8);
    uint8_t e0 = __ldg(w_e + l8);
    uint4 q1 = __ldg(w_qs + l8 + 8);
    uint8_t e1 = __ldg(w_e + l8 + 8);
    uint4 q2 = __ldg(w_qs + l8 + 16);
    uint8_t e2 = __ldg(w_e + l8 + 16);

    float acc = 0.0f;
    {
        const int b = l8;
        int32_t id = 0;
        id = __dp4a(decode_4_mxfp4_lo(q0.x),      s_qx[b].q_lo[0], id);
        id = __dp4a(decode_4_mxfp4_lo(q0.x >> 4), s_qx[b].q_hi[0], id);
        id = __dp4a(decode_4_mxfp4_lo(q0.y),      s_qx[b].q_lo[1], id);
        id = __dp4a(decode_4_mxfp4_lo(q0.y >> 4), s_qx[b].q_hi[1], id);
        id = __dp4a(decode_4_mxfp4_lo(q0.z),      s_qx[b].q_lo[2], id);
        id = __dp4a(decode_4_mxfp4_lo(q0.z >> 4), s_qx[b].q_hi[2], id);
        id = __dp4a(decode_4_mxfp4_lo(q0.w),      s_qx[b].q_lo[3], id);
        id = __dp4a(decode_4_mxfp4_lo(q0.w >> 4), s_qx[b].q_hi[3], id);
        acc = fmaf((float) id, e8m0_to_fp32_half(e0) * s_qx[b].d, acc);
    }
    {
        const int b = l8 + 8;
        int32_t id = 0;
        id = __dp4a(decode_4_mxfp4_lo(q1.x),      s_qx[b].q_lo[0], id);
        id = __dp4a(decode_4_mxfp4_lo(q1.x >> 4), s_qx[b].q_hi[0], id);
        id = __dp4a(decode_4_mxfp4_lo(q1.y),      s_qx[b].q_lo[1], id);
        id = __dp4a(decode_4_mxfp4_lo(q1.y >> 4), s_qx[b].q_hi[1], id);
        id = __dp4a(decode_4_mxfp4_lo(q1.z),      s_qx[b].q_lo[2], id);
        id = __dp4a(decode_4_mxfp4_lo(q1.z >> 4), s_qx[b].q_hi[2], id);
        id = __dp4a(decode_4_mxfp4_lo(q1.w),      s_qx[b].q_lo[3], id);
        id = __dp4a(decode_4_mxfp4_lo(q1.w >> 4), s_qx[b].q_hi[3], id);
        acc = fmaf((float) id, e8m0_to_fp32_half(e1) * s_qx[b].d, acc);
    }
    {
        const int b = l8 + 16;
        int32_t id = 0;
        id = __dp4a(decode_4_mxfp4_lo(q2.x),      s_qx[b].q_lo[0], id);
        id = __dp4a(decode_4_mxfp4_lo(q2.x >> 4), s_qx[b].q_hi[0], id);
        id = __dp4a(decode_4_mxfp4_lo(q2.y),      s_qx[b].q_lo[1], id);
        id = __dp4a(decode_4_mxfp4_lo(q2.y >> 4), s_qx[b].q_hi[1], id);
        id = __dp4a(decode_4_mxfp4_lo(q2.z),      s_qx[b].q_lo[2], id);
        id = __dp4a(decode_4_mxfp4_lo(q2.z >> 4), s_qx[b].q_hi[2], id);
        id = __dp4a(decode_4_mxfp4_lo(q2.w),      s_qx[b].q_lo[3], id);
        id = __dp4a(decode_4_mxfp4_lo(q2.w >> 4), s_qx[b].q_hi[3], id);
        acc = fmaf((float) id, e8m0_to_fp32_half(e2) * s_qx[b].d, acc);
    }

    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);

    if (l8 == 0) {
        s_out[warp * 4 + sub_row] = soft_relu_sqr(acc, relu_clamp);
    }
    __syncthreads();

    if (warp == 0) {
        float v = s_out[lane];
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
        BlockQ8_1 * dst = qh_all + (size_t) k * (F_exp >> 5) + blockIdx.x;
        if (lane == 0) dst->d = d;
        if ((lane & 3) == 0) {
            int g = lane >> 2;
            if (g < 4) dst->q_lo[g] = packed;
            else       dst->q_hi[g - 4] = packed;
        }
    }
}

__global__ void k_mxfp4_repacked_down_accum(
        const uint4 * __restrict__ qs_all,
        const uint8_t * __restrict__ e_all,
        const uint8_t * const * __restrict__ exp_ptrs,
        const BlockQ8_1 * __restrict__ qh_all,
        const int32_t * __restrict__ topk_ids,
        const float * __restrict__ topk_w,
        float * __restrict__ out,
        int D_lat, int F_exp) {
    extern __shared__ BlockQ8_1 s_qx[];
    const int nb = F_exp >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k = blockIdx.y;

    const BlockQ8_1 * qh = qh_all + (size_t) k * nb;
    const uint32_t * src_u32 = (const uint32_t *) qh;
    uint32_t * dst_u32 = (uint32_t *) s_qx;
    const int n_u32 = (nb * (int) sizeof(BlockQ8_1)) >> 2;
    for (int i = tid; i < n_u32; i += 256) dst_u32[i] = __ldg(src_u32 + i);
    __syncthreads();

    const int row0 = blockIdx.x * 16 + warp * 2;
    if (row0 >= D_lat) return;
    const int exp_id = topk_ids[k];
    const uint4 * w_qs0;
    const uint8_t * w_e0;
    if (exp_ptrs != nullptr) {
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_exp, D_lat);
        const uint8_t * ep = exp_ptrs[exp_id];
        w_qs0 = reinterpret_cast<const uint4 *>(ep + lay.off_dn_qs) + (size_t) row0 * nb;
        w_e0  = (ep + lay.off_dn_e) + (size_t) row0 * nb;
    } else {
        const size_t base0 = ((size_t) exp_id * D_lat + row0) * nb;
        w_qs0 = qs_all + base0;
        w_e0  = e_all + base0;
    }

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        uint4 q0 = __ldg(w_qs0 + b);
        uint8_t e0 = __ldg(w_e0 + b);
        uint4 q1 = __ldg(w_qs0 + nb + b);
        uint8_t e1 = __ldg(w_e0 + nb + b);

        float xd = s_qx[b].d;
        int32_t xlo0 = s_qx[b].q_lo[0], xhi0 = s_qx[b].q_hi[0];
        int32_t xlo1 = s_qx[b].q_lo[1], xhi1 = s_qx[b].q_hi[1];
        int32_t xlo2 = s_qx[b].q_lo[2], xhi2 = s_qx[b].q_hi[2];
        int32_t xlo3 = s_qx[b].q_lo[3], xhi3 = s_qx[b].q_hi[3];

        int32_t id0 = 0;
        id0 = __dp4a(decode_4_mxfp4_lo(q0.x),      xlo0, id0);
        id0 = __dp4a(decode_4_mxfp4_lo(q0.x >> 4), xhi0, id0);
        id0 = __dp4a(decode_4_mxfp4_lo(q0.y),      xlo1, id0);
        id0 = __dp4a(decode_4_mxfp4_lo(q0.y >> 4), xhi1, id0);
        id0 = __dp4a(decode_4_mxfp4_lo(q0.z),      xlo2, id0);
        id0 = __dp4a(decode_4_mxfp4_lo(q0.z >> 4), xhi2, id0);
        id0 = __dp4a(decode_4_mxfp4_lo(q0.w),      xlo3, id0);
        id0 = __dp4a(decode_4_mxfp4_lo(q0.w >> 4), xhi3, id0);
        acc0 = fmaf((float) id0, e8m0_to_fp32_half(e0) * xd, acc0);

        int32_t id1 = 0;
        id1 = __dp4a(decode_4_mxfp4_lo(q1.x),      xlo0, id1);
        id1 = __dp4a(decode_4_mxfp4_lo(q1.x >> 4), xhi0, id1);
        id1 = __dp4a(decode_4_mxfp4_lo(q1.y),      xlo1, id1);
        id1 = __dp4a(decode_4_mxfp4_lo(q1.y >> 4), xhi1, id1);
        id1 = __dp4a(decode_4_mxfp4_lo(q1.z),      xlo2, id1);
        id1 = __dp4a(decode_4_mxfp4_lo(q1.z >> 4), xhi2, id1);
        id1 = __dp4a(decode_4_mxfp4_lo(q1.w),      xlo3, id1);
        id1 = __dp4a(decode_4_mxfp4_lo(q1.w >> 4), xhi3, id1);
        acc1 = fmaf((float) id1, e8m0_to_fp32_half(e1) * xd, acc1);
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0) {
        float w = topk_w[k];
        out[(size_t) k * D_lat + row0]     = acc0 * w;
        out[(size_t) k * D_lat + row0 + 1] = acc1 * w;
    }
}

__global__ void k_mxfp4_reduce_partials_det(
        const float * __restrict__ partials,
        float * __restrict__ out,
        int top_k, int D_lat) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= D_lat) return;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        s += partials[(size_t) k * D_lat + row];
    }
    out[row] = s;
}

// =============================================================================
// 2. Q8_0 Volta Decode GEMV (in-block Q8_1 + __dp4a), Embed, and Vocab Argmax
// =============================================================================
__device__ __forceinline__ float q8_0_block_dot_aligned(
        const uint8_t * __restrict__ blk,
        const BlockQ8_1 & qx) {
    int32_t id = 0;
    float d;
    if ((((uintptr_t) blk) & 3u) == 0u) {
        const uint32_t * p = (const uint32_t *) blk;
        uint32_t w0 = __ldg(p + 0);
        uint32_t w1 = __ldg(p + 1);
        uint32_t w2 = __ldg(p + 2);
        uint32_t w3 = __ldg(p + 3);
        uint32_t w4 = __ldg(p + 4);
        uint32_t w5 = __ldg(p + 5);
        uint32_t w6 = __ldg(p + 6);
        uint32_t w7 = __ldg(p + 7);
        uint32_t w8 = __ldg(p + 8);
        d = f16_bits_to_f32((uint16_t)(w0 & 0xFFFFu)) * qx.d;
        id = __dp4a((int32_t) __funnelshift_r(w0, w1, 16), qx.q_lo[0], id);
        id = __dp4a((int32_t) __funnelshift_r(w1, w2, 16), qx.q_lo[1], id);
        id = __dp4a((int32_t) __funnelshift_r(w2, w3, 16), qx.q_lo[2], id);
        id = __dp4a((int32_t) __funnelshift_r(w3, w4, 16), qx.q_lo[3], id);
        id = __dp4a((int32_t) __funnelshift_r(w4, w5, 16), qx.q_hi[0], id);
        id = __dp4a((int32_t) __funnelshift_r(w5, w6, 16), qx.q_hi[1], id);
        id = __dp4a((int32_t) __funnelshift_r(w6, w7, 16), qx.q_hi[2], id);
        id = __dp4a((int32_t) __funnelshift_r(w7, w8, 16), qx.q_hi[3], id);
    } else {
        uint16_t d_bits = __ldg((const uint16_t *) blk);
        const uint32_t * q = (const uint32_t *)(blk + 2);
        d = f16_bits_to_f32(d_bits) * qx.d;
        id = __dp4a((int32_t) __ldg(q + 0), qx.q_lo[0], id);
        id = __dp4a((int32_t) __ldg(q + 1), qx.q_lo[1], id);
        id = __dp4a((int32_t) __ldg(q + 2), qx.q_lo[2], id);
        id = __dp4a((int32_t) __ldg(q + 3), qx.q_lo[3], id);
        id = __dp4a((int32_t) __ldg(q + 4), qx.q_hi[0], id);
        id = __dp4a((int32_t) __ldg(q + 5), qx.q_hi[1], id);
        id = __dp4a((int32_t) __ldg(q + 6), qx.q_hi[2], id);
        id = __dp4a((int32_t) __ldg(q + 7), qx.q_hi[3], id);
    }
    return (float) id * d;
}

__device__ __forceinline__ float q8_0_row_dot_dp4a(
        const uint8_t * __restrict__ row_bytes,
        const BlockQ8_1 * __restrict__ s_qx,
        int nb, int lane) {
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        acc += q8_0_block_dot_aligned(row_bytes + (size_t) b * 34, s_qx[b]);
    }
    return warp_sum(acc);
}

__device__ __forceinline__ void quantize_x_to_smem_q8_1(
        const float * __restrict__ x,
        BlockQ8_1 * __restrict__ s_qx,
        int nb, int warp, int lane, int nwarps) {
    for (int b = warp; b < nb; b += nwarps) {
        float v = __ldg(x + b * 32 + lane);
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
        if (lane == 0) s_qx[b].d = d;
        if ((lane & 3) == 0) {
            int g = lane >> 2;
            if (g < 4) s_qx[b].q_lo[g] = packed;
            else       s_qx[b].q_hi[g - 4] = packed;
        }
    }
}

__global__ void k_q8_0_gemv_f32(
        const BlockQ8_0 * __restrict__ W,
        const float * __restrict__ x,
        float * __restrict__ y,
        int N, int K, float relu_clamp, bool accumulate) {
    extern __shared__ BlockQ8_1 s_qx[];
    const int nb = K >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    quantize_x_to_smem_q8_1(x, s_qx, nb, warp, lane, 8);
    __syncthreads();

    const int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);
    const size_t stride = (size_t) nb * 34;
    const uint8_t * rb0 = (const uint8_t *) W + (size_t) row0 * stride;
    const uint8_t * rb1 = rb0 + stride;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        BlockQ8_1 qx = s_qx[b];
        acc0 += q8_0_block_dot_aligned(rb0 + (size_t) b * 34, qx);
        if (has1) acc1 += q8_0_block_dot_aligned(rb1 + (size_t) b * 34, qx);
    }
    acc0 = warp_sum(acc0);
    if (has1) acc1 = warp_sum(acc1);

    if (lane == 0) {
        if (relu_clamp > 0.0f) acc0 = soft_relu_sqr(acc0, relu_clamp);
        if (accumulate) y[row0] += acc0; else y[row0] = acc0;
        if (has1) {
            if (relu_clamp > 0.0f) acc1 = soft_relu_sqr(acc1, relu_clamp);
            if (accumulate) y[row0 + 1] += acc1; else y[row0 + 1] = acc1;
        }
    }
}

__global__ void k_q8_0_embed_lookup(
        const BlockQ8_0 * __restrict__ tok_embd,
        int32_t token_id,
        float * __restrict__ out,
        int n_embd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_embd) return;
    const int nb = n_embd >> 5;
    const int b = idx >> 5;
    const int j = idx & 31;
    const uint8_t * blk = (const uint8_t *) tok_embd + ((size_t) token_id * nb + b) * 34;
    uint16_t d_bits = (uint16_t) __ldg(blk) | ((uint16_t) __ldg(blk + 1) << 8);
    int8_t q = (int8_t) __ldg(blk + 2 + j);
    out[idx] = f16_bits_to_f32(d_bits) * (float) q;
}

__global__ void k_q8_0_vocab_argmax_stage1(
        const BlockQ8_0 * __restrict__ W,
        const float * __restrict__ h,
        float * __restrict__ block_vals,
        int32_t * __restrict__ block_ids,
        int N_local, int n_embd, int vocab_offset) {
    extern __shared__ BlockQ8_1 s_qx[];
    __shared__ float s_v[GEMV_WARPS];
    __shared__ int32_t s_id[GEMV_WARPS];

    const int nb = n_embd >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    quantize_x_to_smem_q8_1(h, s_qx, nb, warp, lane, GEMV_WARPS);
    __syncthreads();

    // Each warp scans multiple rows (stride = gridDim.x * GEMV_WARPS)
    float best_v = -1e38f;
    int32_t best_id = vocab_offset;
    const int stride = gridDim.x * GEMV_WARPS;
    for (int row = blockIdx.x * GEMV_WARPS + warp; row < N_local; row += stride) {
        const uint8_t * row_bytes = (const uint8_t *) W + (size_t) row * nb * 34;
        float val = q8_0_row_dot_dp4a(row_bytes, s_qx, nb, lane);
        if (lane == 0 && val > best_v) {
            best_v = val;
            best_id = vocab_offset + row;
        }
    }
    if (lane == 0) {
        s_v[warp] = best_v;
        s_id[warp] = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = -1e38f;
        int32_t bi = vocab_offset;
        for (int w = 0; w < GEMV_WARPS; ++w) {
            if (s_v[w] > bv) { bv = s_v[w]; bi = s_id[w]; }
        }
        block_vals[blockIdx.x] = bv;
        block_ids[blockIdx.x] = bi;
    }
}

__global__ void k_argmax_stage2(
        const float * __restrict__ vals,
        const int32_t * __restrict__ ids,
        float * __restrict__ out_val,
        int32_t * __restrict__ out_id,
        int n) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    const int tid = threadIdx.x;
    float bv = -1e38f;
    int32_t bi = 0;
    for (int i = tid; i < n; i += 256) {
        float v = vals[i];
        if (v > bv) { bv = v; bi = ids[i]; }
    }
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) {
            sv[tid] = sv[tid + s];
            si[tid] = si[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) { *out_val = sv[0]; *out_id = si[0]; }
}

// =============================================================================
// 3. Static 3-Stream Hyper-Connections, RMSNorm, LayerNorm, VecAdd
// =============================================================================
__global__ void k_hc_init_streams(const float * __restrict__ x, float * __restrict__ streams, int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float v = x[i];
    streams[i]         = v;
    streams[D + i]     = v;
    streams[2 * D + i] = v;
}

__global__ void k_hc_read_rmsnorm(
        const float * __restrict__ streams,
        const float * __restrict__ hc_read,
        const float * __restrict__ norm_w,
        float * __restrict__ out,
        int D, float rms_eps) {
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float w0 = hc_read[0], w1 = hc_read[1], w2 = hc_read[2];

    float sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float m = w0 * streams[i] + w1 * streams[D + i] + w2 * streams[2 * D + i];
        out[i] = m;
        sq = fmaf(m, m, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_red[0] = rsqrtf(v / (float) D + rms_eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int i = tid; i < D; i += blockDim.x) {
        out[i] = out[i] * inv * norm_w[i];
    }
}

__global__ void k_hc_write(
        float * __restrict__ streams,
        const float * __restrict__ hc_mix,
        const float * __restrict__ hc_write,
        const float * __restrict__ update,
        int D) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float s0 = streams[i];
    float s1 = streams[D + i];
    float s2 = streams[2 * D + i];
    float u = update[i];
    streams[i]         = hc_mix[0]*s0 + hc_mix[1]*s1 + hc_mix[2]*s2 + hc_write[0]*u;
    streams[D + i]     = hc_mix[3]*s0 + hc_mix[4]*s1 + hc_mix[5]*s2 + hc_write[1]*u;
    streams[2 * D + i] = hc_mix[6]*s0 + hc_mix[7]*s1 + hc_mix[8]*s2 + hc_write[2]*u;
}

__global__ void k_hc_ablate_streams_batch(
        float * __restrict__ streams,
        const float * __restrict__ dir,
        int B, int D, float scale, int mode) {
    const int t = blockIdx.x;
    if (t >= B) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float * s = streams + (size_t) t * 3 * (size_t) D;

    __shared__ float s_red[3][8];

    if (mode == 0) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (int i = tid; i < D; i += 256) {
            const float ri = dir[i];
            d0 = __fmaf_rn(s[i],         ri, d0);
            d1 = __fmaf_rn(s[D + i],     ri, d1);
            d2 = __fmaf_rn(s[2 * D + i], ri, d2);
        }
        d0 = warp_sum(d0);
        d1 = warp_sum(d1);
        d2 = warp_sum(d2);
        if (lane == 0) {
            s_red[0][warp] = d0;
            s_red[1][warp] = d1;
            s_red[2][warp] = d2;
        }
        __syncthreads();
        if (warp == 0) {
            float v0 = (lane < 8) ? s_red[0][lane] : 0.0f;
            float v1 = (lane < 8) ? s_red[1][lane] : 0.0f;
            float v2 = (lane < 8) ? s_red[2][lane] : 0.0f;
            v0 = warp_sum(v0);
            v1 = warp_sum(v1);
            v2 = warp_sum(v2);
            if (lane == 0) {
                s_red[0][0] = __fmul_rn(scale, v0);
                s_red[1][0] = __fmul_rn(scale, v1);
                s_red[2][0] = __fmul_rn(scale, v2);
            }
        }
        __syncthreads();
        const float c0 = s_red[0][0];
        const float c1 = s_red[1][0];
        const float c2 = s_red[2][0];
        for (int i = tid; i < D; i += 256) {
            const float ri = dir[i];
            s[i]         = __fmaf_rn(-c0, ri, s[i]);
            s[D + i]     = __fmaf_rn(-c1, ri, s[D + i]);
            s[2 * D + i] = __fmaf_rn(-c2, ri, s[2 * D + i]);
        }
    } else {
        const int N3 = 3 * D;
        float d = 0.0f;
        for (int j = tid; j < N3; j += 256) {
            d = __fmaf_rn(s[j], dir[j], d);
        }
        d = warp_sum(d);
        if (lane == 0) s_red[0][warp] = d;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 8) ? s_red[0][lane] : 0.0f;
            v = warp_sum(v);
            if (lane == 0) s_red[0][0] = __fmul_rn(scale, v);
        }
        __syncthreads();
        const float c = s_red[0][0];
        for (int j = tid; j < N3; j += 256) {
            s[j] = __fmaf_rn(-c, dir[j], s[j]);
        }
    }
}

__global__ void k_rmsnorm_f32(
        const float * __restrict__ x, const float * __restrict__ w,
        float * __restrict__ out, int D, float eps) {
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_red[0] = rsqrtf(v / (float) D + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int i = tid; i < D; i += blockDim.x) out[i] = x[i] * inv * w[i];
}

__global__ void k_layernorm_f32(
        const float * __restrict__ x, const float * __restrict__ w,
        const float * __restrict__ b, float * __restrict__ out, int D, float eps) {
    __shared__ float s_sum[32];
    __shared__ float s_sq[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x[i];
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
        out[i] = (x[i] - mean) * inv * w[i] + (b ? b[i] : 0.0f);
    }
}

__global__ void k_vec_add_f32(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

// =============================================================================
// 4. 3-Step Householder GDP Single-Token Decode
// =============================================================================
__global__ void k_gdp_conv1d_silu_decode(
        const float * __restrict__ qkv_in,
        float * __restrict__ conv_state,
        const float * __restrict__ conv_w,
        float * __restrict__ mixed_out,
        int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    float * st = conv_state + (size_t) c * 3;
    const float * w = conv_w + (size_t) c * 4;
    const float s0 = st[0], s1 = st[1], s2 = st[2], s3 = qkv_in[c];
    st[0] = s1; st[1] = s2; st[2] = s3;
    float sum = fmaf(w[0], s0, fmaf(w[1], s1, fmaf(w[2], s2, w[3] * s3)));
    mixed_out[c] = silu_f32(sum);
}

__global__ void k_gdp_householder3_decode(
        const float * __restrict__ mixed,
        const float * __restrict__ alpha_raw,
        const float * __restrict__ dt_bias,
        const float * __restrict__ ssm_a,
        const float * __restrict__ beta_raw,
        const float * __restrict__ gate_raw,
        const float * __restrict__ ssm_norm,
        float * __restrict__ state,
        float * __restrict__ out,
        int n_heads, float rms_eps) {
    constexpr int D = 128, V = 64, R = 3;
    constexpr float Q_SCALE = 0.08838834764831844f;

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_q[D];
    __shared__ float s_k[R][D];
    __shared__ float s_v[R][V];
    __shared__ float s_y[V];
    __shared__ float s_beta[R];
    __shared__ float s_decay;
    __shared__ float s_rms_inv;

    const int q_off = h * D;
    const int k_base = n_heads * D;
    const int v_base = n_heads * D * (1 + R);

    if (warp < 4) {
        const float * src = (warp == 0)
            ? (mixed + q_off)
            : (mixed + k_base + ((warp - 1) * n_heads + h) * D);
        float4 v4 = ((const float4 *) src)[lane];
        float sq = v4.x * v4.x + v4.y * v4.y + v4.z * v4.z + v4.w * v4.w;
        sq = warp_sum(sq);
        float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) + 1e-6f);
        v4.x *= inv; v4.y *= inv; v4.z *= inv; v4.w *= inv;
        float4 * dst4 = (warp == 0) ? (float4 *) s_q : (float4 *) s_k[warp - 1];
        dst4[lane] = v4;
    } else if (warp == 4) {
        for (int r = 0; r < R; ++r) {
            const float * vsrc = mixed + v_base + (r * n_heads + h) * V;
            s_v[r][lane]      = vsrc[lane];
            s_v[r][lane + 32] = vsrc[lane + 32];
        }
    } else if (warp == 5 && lane == 0) {
        float g = softplus_f32(alpha_raw[h] + dt_bias[h]) * ssm_a[h];
        s_decay = expf(g);
        for (int r = 0; r < R; ++r) {
            float b = beta_raw[r * n_heads + h];
            s_beta[r] = 1.0f / (1.0f + expf(-b));
        }
    }
    __syncthreads();

    float4 * state_h = (float4 *)(state + (size_t) h * V * D);
    float4 s_reg[8];
    const int j0 = warp * 8;
    const float decay = s_decay;

    #pragma unroll
    for (int jr = 0; jr < 8; ++jr) {
        float4 val = state_h[(j0 + jr) * 32 + lane];
        val.x *= decay; val.y *= decay; val.z *= decay; val.w *= decay;
        s_reg[jr] = val;
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float4 k4 = ((const float4 *) s_k[r])[lane];
        const float beta_r = s_beta[r];
        #pragma unroll
        for (int jr = 0; jr < 8; ++jr) {
            float4 sr = s_reg[jr];
            float dot = fmaf(sr.x, k4.x, fmaf(sr.y, k4.y, fmaf(sr.z, k4.z, sr.w * k4.w)));
            dot = warp_sum(dot);
            float delta = (s_v[r][j0 + jr] - __shfl_sync(0xFFFFFFFFu, dot, 0)) * beta_r;
            sr.x = fmaf(delta, k4.x, sr.x);
            sr.y = fmaf(delta, k4.y, sr.y);
            sr.z = fmaf(delta, k4.z, sr.z);
            sr.w = fmaf(delta, k4.w, sr.w);
            s_reg[jr] = sr;
        }
    }

    const float4 q4 = ((const float4 *) s_q)[lane];
    #pragma unroll
    for (int jr = 0; jr < 8; ++jr) {
        float4 sr = s_reg[jr];
        state_h[(j0 + jr) * 32 + lane] = sr;
        float dot = fmaf(sr.x, q4.x, fmaf(sr.y, q4.y, fmaf(sr.z, q4.z, sr.w * q4.w)));
        dot = warp_sum(dot);
        if (lane == 0) {
            int j = j0 + jr;
            s_y[j] = (dot * Q_SCALE) * silu_f32(gate_raw[h * V + j]);
        }
    }
    __syncthreads();

    if (warp == 0) {
        float y0 = s_y[lane], y1 = s_y[lane + 32];
        float sq = warp_sum(y0 * y0 + y1 * y1);
        if (lane == 0) s_rms_inv = rsqrtf(sq * (1.0f / (float) V) + rms_eps);
        __syncwarp();
        float inv = s_rms_inv;
        out[h * V + lane]      = y0 * inv * ssm_norm[h * V + lane];
        out[h * V + lane + 32] = y1 * inv * ssm_norm[h * V + lane + 32];
    }
}

// =============================================================================
// 5. DeepSeek Lightning Indexer DSA + NoPE MQA Attention
// =============================================================================
__global__ void k_kv_cache_append_f16(
        const float * __restrict__ k_cur,
        const float * __restrict__ v_cur,
        const float * __restrict__ idx_k_cur,
        half * __restrict__ k_cache,
        half * __restrict__ v_cache,
        half * __restrict__ idx_k_cache,
        int pos, int d_head, int d_idx) {
    int i = threadIdx.x;
    if (i < d_head) {
        k_cache[(size_t) pos * d_head + i] = __float2half(k_cur[i]);
        v_cache[(size_t) pos * d_head + i] = __float2half(v_cur[i]);
    }
    if (i < d_idx) {
        idx_k_cache[(size_t) pos * d_idx + i] = __float2half(idx_k_cur[i]);
    }
}

// 1 warp per KV position t: computes sum_{h=0..3} max(0, dot(q_idx[h], k_idx[t])) * (proj_raw[h] / sqrt(512))
__global__ void k_lightning_indexer_scores(
        const float * __restrict__ q_idx,
        const half * __restrict__ idx_k_cache,
        const float * __restrict__ proj_raw,
        float * __restrict__ scores_out,
        int n_kv, int idx_heads, int d_idx) {
    __shared__ float s_q[4 * 128];
    __shared__ float s_w[4];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < idx_heads * d_idx; i += blockDim.x) s_q[i] = q_idx[i];
    if (tid < idx_heads) {
        s_w[tid] = proj_raw[tid] * rsqrtf((float)(idx_heads * d_idx));
    }
    __syncthreads();

    const int t = blockIdx.x * 8 + warp;
    if (t >= n_kv) return;

    const half * kt = idx_k_cache + (size_t) t * d_idx;
    // Chinook-inspired vectorized LDG.64 (uint2) load: 4 contiguous FP16 elements per lane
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
    if (lane == 0) scores_out[t] = total;
}

// Exact 4-pass 8-bit MSB radix select for top_k=2048 over any n_kv > top_k (single block, 256 threads)
__global__ void k_indexer_topk_radix(
        const float * __restrict__ scores,
        int32_t * __restrict__ top_pos,
        int n_kv, int top_k) {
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
            for (int b = 255; b >= 0; --b) {
                int32_t c = (int32_t) s_hist[b];
                if (acc + c >= s_rem) {
                    s_prefix = pref | ((uint32_t) b << shift);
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

// NoPE MQA Decode Attention: 1 block per Q head (16 full or 8 TP=2), 256 threads (8 warps).
// Online softmax per warp across strided positions, then exact log-sum-exp merge across the 8 warps!
__global__ void k_nope_mqa_decode(
        const float * __restrict__ Q,
        const half * __restrict__ k_cache,
        const half * __restrict__ v_cache,
        const int32_t * __restrict__ top_pos,
        const int32_t * __restrict__ d_step_args,
        float * __restrict__ out,
        int d_head, int n_attend_arg) {
    const int n_attend = d_step_args ? (d_step_args[1] + 1) : n_attend_arg;
    constexpr int WARPS = 8;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float) d_head);

    __shared__ float s_q[256];
    __shared__ float s_warp_m[WARPS];
    __shared__ float s_warp_l[WARPS];
    __shared__ float s_warp_o[WARPS][256];

    s_q[tid] = Q[(size_t) h * d_head + tid];
    __syncthreads();

    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    float m_i = -1e38f;
    float l_i = 0.0f;

    // Reload q_reg in contiguous 8-element lane*8 layout for uint4 LDG.128 on k_cache/v_cache!
    float4 q0v = *reinterpret_cast<const float4 *>(s_q + lane * 8);
    float4 q1v = *reinterpret_cast<const float4 *>(s_q + lane * 8 + 4);
    q0v.x *= scale; q0v.y *= scale; q0v.z *= scale; q0v.w *= scale;
    q1v.x *= scale; q1v.y *= scale; q1v.z *= scale; q1v.w *= scale;

    for (int idx = warp; idx < n_attend; idx += WARPS) {
        const int pos = top_pos ? top_pos[idx] : idx;
        const uint4 ku = __ldg((const uint4 *)(k_cache + (size_t) pos * 256 + lane * 8));
        const uint4 vu = __ldg((const uint4 *)(v_cache + (size_t) pos * 256 + lane * 8));

        float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));
        float2 k2 = __half22float2(*reinterpret_cast<const half2 *>(&ku.z));
        float2 k3 = __half22float2(*reinterpret_cast<const half2 *>(&ku.w));

        float dot = __fmul_rn(q0v.x, k0.x);
        dot = __fmaf_rn(q0v.y, k0.y, dot); dot = __fmaf_rn(q0v.z, k1.x, dot); dot = __fmaf_rn(q0v.w, k1.y, dot);
        dot = __fmaf_rn(q1v.x, k2.x, dot); dot = __fmaf_rn(q1v.y, k2.y, dot); dot = __fmaf_rn(q1v.z, k3.x, dot);
        dot = __fmaf_rn(q1v.w, k3.y, dot);
        dot = warp_sum(dot);
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vu.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vu.y));
        float2 v2 = __half22float2(*reinterpret_cast<const half2 *>(&vu.z));
        float2 v3 = __half22float2(*reinterpret_cast<const half2 *>(&vu.w));
        o_reg[0] = __fmaf_rn(o_reg[0], alpha, __fmul_rn(p, v0.x)); o_reg[1] = __fmaf_rn(o_reg[1], alpha, __fmul_rn(p, v0.y));
        o_reg[2] = __fmaf_rn(o_reg[2], alpha, __fmul_rn(p, v1.x)); o_reg[3] = __fmaf_rn(o_reg[3], alpha, __fmul_rn(p, v1.y));
        o_reg[4] = __fmaf_rn(o_reg[4], alpha, __fmul_rn(p, v2.x)); o_reg[5] = __fmaf_rn(o_reg[5], alpha, __fmul_rn(p, v2.y));
        o_reg[6] = __fmaf_rn(o_reg[6], alpha, __fmul_rn(p, v3.x)); o_reg[7] = __fmaf_rn(o_reg[7], alpha, __fmul_rn(p, v3.y));
    }

    if (lane == 0) { s_warp_m[warp] = m_i; s_warp_l[warp] = l_i; }
    #pragma unroll
    for (int g = 0; g < 8; ++g) s_warp_o[warp][lane * 8 + g] = o_reg[g];
    __syncthreads();

    // Merge 8 warps across d_head=256 (1 thread per output dim)
    float m_global = -1e38f;
    for (int w = 0; w < WARPS; ++w) m_global = fmaxf(m_global, s_warp_m[w]);
    float l_global = 0.0f;
    float o_global = 0.0f;
    for (int w = 0; w < WARPS; ++w) {
        if (s_warp_l[w] > 0.0f) {
            float fac = expf(s_warp_m[w] - m_global);
            l_global = __fmaf_rn(s_warp_l[w], fac, l_global);
            o_global = __fmaf_rn(s_warp_o[w][tid], fac, o_global);
        }
    }
    out[(size_t) h * d_head + tid] = (l_global > 0.0f) ? (o_global / l_global) : 0.0f;
}

// =============================================================================
// 6. 2-GPU TP=2 A3 Sentinel P2P Allreduce + T-GREEDY Sync
// =============================================================================
__global__ void k_p2p_sentinel_init(uint32_t * ring, int n_words) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_words) {
#ifdef FNFL_HIP
        fnfl_hip_store_u32_coherent(&ring[i], P2P_SENTINEL_U32);
#else
        ring[i] = P2P_SENTINEL_U32;
#endif
    }
}

__global__ void k_p2p_allreduce_sum_f32(
        float * __restrict__ local_buf,
        uint32_t * __restrict__ peer_recv_slot,
        volatile uint32_t * __restrict__ own_recv_slot,
        int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float mine = local_buf[i];
    uint32_t bits = __float_as_uint(mine);
    if (bits == P2P_SENTINEL_U32) bits = 0x7FC00000u; // canonical NaN if ever hit

#ifdef FNFL_HIP
    fnfl_hip_store_u32_coherent(&peer_recv_slot[i], bits);
    uint32_t peer_bits;
    const uint32_t * own_ptr = const_cast<const uint32_t *>(own_recv_slot + i);
    for (;;) {
        peer_bits = fnfl_hip_load_u32_coherent(own_ptr);
        if (peer_bits != P2P_SENTINEL_U32) break;
        __nanosleep(1);
    }
    fnfl_hip_store_u32_coherent(const_cast<uint32_t *>(own_recv_slot + i), P2P_SENTINEL_U32);
#else
    // 1. Write local word into peer's receive slot (weak global store over PCIe/NVLink)
    peer_recv_slot[i] = bits;

    // 2. Poll own receive slot with system-scope volatile load until peer's word arrives
    uint32_t peer_bits;
    do {
        peer_bits = own_recv_slot[i];
    } while (peer_bits == P2P_SENTINEL_U32);

    // 3. Reset own slot to sentinel for next rotation & add peer value
    own_recv_slot[i] = P2P_SENTINEL_U32;
#endif
    local_buf[i] = mine + __uint_as_float(peer_bits);
}

__global__ void k_p2p_greedy_sync(
        float * __restrict__ local_val,
        int32_t * __restrict__ local_id,
        uint32_t * __restrict__ peer_recv_slot,
        volatile uint32_t * __restrict__ own_recv_slot) {
    if (threadIdx.x != 0) return;
    float mv = *local_val;
    int32_t mi = *local_id;
    uint32_t vb = __float_as_uint(mv);
    if (vb == P2P_SENTINEL_U32) vb = 0x7FC00000u;
    uint32_t ib = (uint32_t) mi;
    if (ib == P2P_SENTINEL_U32) ib = 0u;

#ifdef FNFL_HIP
    fnfl_hip_store_u32_coherent(&peer_recv_slot[0], vb);
    fnfl_hip_store_u32_coherent(&peer_recv_slot[1], ib);
    uint32_t pvb, pib;
    const uint32_t * own0 = const_cast<const uint32_t *>(own_recv_slot + 0);
    const uint32_t * own1 = const_cast<const uint32_t *>(own_recv_slot + 1);
    for (;;) {
        pvb = fnfl_hip_load_u32_coherent(own0);
        if (pvb != P2P_SENTINEL_U32) break;
        __nanosleep(1);
    }
    for (;;) {
        pib = fnfl_hip_load_u32_coherent(own1);
        if (pib != P2P_SENTINEL_U32) break;
        __nanosleep(1);
    }
    fnfl_hip_store_u32_coherent(const_cast<uint32_t *>(own_recv_slot + 0), P2P_SENTINEL_U32);
    fnfl_hip_store_u32_coherent(const_cast<uint32_t *>(own_recv_slot + 1), P2P_SENTINEL_U32);
#else
    peer_recv_slot[0] = vb;
    peer_recv_slot[1] = ib;

    uint32_t pvb, pib;
    do { pvb = own_recv_slot[0]; } while (pvb == P2P_SENTINEL_U32);
    do { pib = own_recv_slot[1]; } while (pib == P2P_SENTINEL_U32);
    own_recv_slot[0] = P2P_SENTINEL_U32;
    own_recv_slot[1] = P2P_SENTINEL_U32;
#endif

    float pv = __uint_as_float(pvb);
    int32_t pi = (int32_t) pib;
    if (pv > mv || (pv == mv && pi < mi)) {
        *local_val = pv;
        *local_id = pi;
    }
}


// =============================================================================
// 7. Phase 2C: FP16 Vectorized Router + Device-Arg CUDA Graph Kernels
// =============================================================================
__global__ void k_router_gemv_f16(
        const half * __restrict__ W_gate_f16,
        const float * __restrict__ routed,
        float * __restrict__ logits,
        int n_embd, int n_expert) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e0 = (blockIdx.x * 8 + warp) * 2;
    if (e0 >= n_expert) return;
    const bool has1 = (e0 + 1 < n_expert);

    const uint4 * w0 = (const uint4 *)(W_gate_f16 + (size_t) e0 * n_embd);
    const uint4 * w1 = (const uint4 *)(W_gate_f16 + (size_t)(e0 + 1) * n_embd);
    const float4 * r4 = (const float4 *) routed;
    const int n8 = n_embd >> 3; // 8 halfs per uint4 = 2 float4s

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        float4 x0 = __ldg(r4 + i * 2);
        float4 x1 = __ldg(r4 + i * 2 + 1);
        uint4 u0 = __ldg(w0 + i);
        half2 h00 = *reinterpret_cast<const half2 *>(&u0.x);
        half2 h01 = *reinterpret_cast<const half2 *>(&u0.y);
        half2 h02 = *reinterpret_cast<const half2 *>(&u0.z);
        half2 h03 = *reinterpret_cast<const half2 *>(&u0.w);
        float2 f00 = __half22float2(h00), f01 = __half22float2(h01);
        float2 f02 = __half22float2(h02), f03 = __half22float2(h03);
        acc0 = fmaf(f00.x, x0.x, fmaf(f00.y, x0.y, acc0));
        acc0 = fmaf(f01.x, x0.z, fmaf(f01.y, x0.w, acc0));
        acc0 = fmaf(f02.x, x1.x, fmaf(f02.y, x1.y, acc0));
        acc0 = fmaf(f03.x, x1.z, fmaf(f03.y, x1.w, acc0));

        if (has1) {
            uint4 u1 = __ldg(w1 + i);
            half2 h10 = *reinterpret_cast<const half2 *>(&u1.x);
            half2 h11 = *reinterpret_cast<const half2 *>(&u1.y);
            half2 h12 = *reinterpret_cast<const half2 *>(&u1.z);
            half2 h13 = *reinterpret_cast<const half2 *>(&u1.w);
            float2 f10 = __half22float2(h10), f11 = __half22float2(h11);
            float2 f12 = __half22float2(h12), f13 = __half22float2(h13);
            acc1 = fmaf(f10.x, x0.x, fmaf(f10.y, x0.y, acc1));
            acc1 = fmaf(f11.x, x0.z, fmaf(f11.y, x0.w, acc1));
            acc1 = fmaf(f12.x, x1.x, fmaf(f12.y, x1.y, acc1));
            acc1 = fmaf(f13.x, x1.z, fmaf(f13.y, x1.w, acc1));
        }
    }
    acc0 = warp_sum(acc0);
    if (lane == 0) logits[e0] = acc0;
    if (has1) {
        acc1 = warp_sum(acc1);
        if (lane == 0) logits[e0 + 1] = acc1;
    }
}

__global__ void k_q8_0_embed_lookup_dev(
        const BlockQ8_0 * __restrict__ tok_embd,
        const int32_t * __restrict__ d_step_args,
        float * __restrict__ out,
        int n_embd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_embd) return;
    const int32_t token_id = d_step_args[0];
    const int nb = n_embd >> 5;
    const int b = idx >> 5;
    const int j = idx & 31;
    const BlockQ8_0 & blk = tok_embd[(size_t) token_id * nb + b];
    out[idx] = f16_bits_to_f32(blk.d_f16) * (float) blk.qs[j];
}

__global__ void k_kv_cache_append_f16_dev(
        const float * __restrict__ k_in,
        const float * __restrict__ v_in,
        const float * __restrict__ idx_k_in,
        half * __restrict__ k_cache,
        half * __restrict__ v_cache,
        half * __restrict__ idx_k_cache,
        const int32_t * __restrict__ d_step_args,
        int d_head, int d_idx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos = d_step_args[1];
    if (i < d_head) {
        k_cache[(size_t) pos * d_head + i] = __float2half(k_in[i]);
        v_cache[(size_t) pos * d_head + i] = __float2half(v_in[i]);
    }
    if (idx_k_in && idx_k_cache && i < d_idx) {
        idx_k_cache[(size_t) pos * d_idx + i] = __float2half(idx_k_in[i]);
    }
}

__global__ void k_nope_mqa_decode_dev(
        const float * __restrict__ Q,
        const half * __restrict__ k_cache,
        const half * __restrict__ v_cache,
        const int32_t * __restrict__ d_step_args,
        float * __restrict__ out,
        int d_head) {
    // d_head == 256: 8 warps, each warp owns a disjoint stripe of KV positions t = warp, warp+8, ...
    // Each lane holds 8 elements of Q (d_head/32 = 8) in registers -> ZERO __syncthreads() in loop!
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_attend = d_step_args[1] + 1;
    const float scale = rsqrtf((float) d_head);

    const float * qp = Q + (size_t) h * 256;
    float4 q0 = __ldg((const float4 *)(qp + lane * 8));
    float4 q1 = __ldg((const float4 *)(qp + lane * 8 + 4));
    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;

    float m = -1e38f;
    float l = 0.0f;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;

    for (int t = warp; t < n_attend; t += 8) {
        const uint4 ku = __ldg((const uint4 *)(k_cache + (size_t) t * 256 + lane * 8));
        float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));
        float2 k2 = __half22float2(*reinterpret_cast<const half2 *>(&ku.z));
        float2 k3 = __half22float2(*reinterpret_cast<const half2 *>(&ku.w));
        float dot = q0.x*k0.x + q0.y*k0.y + q0.z*k1.x + q0.w*k1.y +
                    q1.x*k2.x + q1.y*k2.y + q1.z*k3.x + q1.w*k3.y;
        dot = warp_sum(dot);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0);

        float m_new = fmaxf(m, dot);
        float alpha = (m > -1e30f) ? expf(m - m_new) : 0.0f;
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

    // Merge 8 warps via shared memory (1 single __syncthreads()!)
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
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
        out[(size_t) h * 256 + tid] = (lg > 0.0f) ? (og / lg) : 0.0f;
    }
}


__global__ void k_q8_0_repacked_gemv_f32(
        const uint4 * __restrict__ qs2,
        const uint16_t * __restrict__ d_f16,
        const float * __restrict__ x,
        float * __restrict__ y,
        int N, int K, float relu_clamp, bool accumulate) {
    extern __shared__ BlockQ8_1 s_qx[];
    const int nb = K >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    quantize_x_to_smem_q8_1(x, s_qx, nb, warp, lane, 8);
    __syncthreads();

    const int row0 = (blockIdx.x * 8 + warp) * 2;
    if (row0 >= N) return;
    const bool has1 = (row0 + 1 < N);
    const size_t base0 = (size_t) row0 * nb;
    const size_t base1 = base0 + nb;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        BlockQ8_1 qx = s_qx[b];
        const size_t idx0 = base0 + b;
        uint4 u0a = __ldg(qs2 + idx0 * 2);
        uint4 u0b = __ldg(qs2 + idx0 * 2 + 1);
        float d0 = f16_bits_to_f32(__ldg(d_f16 + idx0)) * qx.d;
        int32_t id0 = 0;
        id0 = __dp4a((int32_t) u0a.x, qx.q_lo[0], id0);
        id0 = __dp4a((int32_t) u0a.y, qx.q_lo[1], id0);
        id0 = __dp4a((int32_t) u0a.z, qx.q_lo[2], id0);
        id0 = __dp4a((int32_t) u0a.w, qx.q_lo[3], id0);
        id0 = __dp4a((int32_t) u0b.x, qx.q_hi[0], id0);
        id0 = __dp4a((int32_t) u0b.y, qx.q_hi[1], id0);
        id0 = __dp4a((int32_t) u0b.z, qx.q_hi[2], id0);
        id0 = __dp4a((int32_t) u0b.w, qx.q_hi[3], id0);
        acc0 = fmaf((float) id0, d0, acc0);

        if (has1) {
            const size_t idx1 = base1 + b;
            uint4 u1a = __ldg(qs2 + idx1 * 2);
            uint4 u1b = __ldg(qs2 + idx1 * 2 + 1);
            float d1 = f16_bits_to_f32(__ldg(d_f16 + idx1)) * qx.d;
            int32_t id1 = 0;
            id1 = __dp4a((int32_t) u1a.x, qx.q_lo[0], id1);
            id1 = __dp4a((int32_t) u1a.y, qx.q_lo[1], id1);
            id1 = __dp4a((int32_t) u1a.z, qx.q_lo[2], id1);
            id1 = __dp4a((int32_t) u1a.w, qx.q_lo[3], id1);
            id1 = __dp4a((int32_t) u1b.x, qx.q_hi[0], id1);
            id1 = __dp4a((int32_t) u1b.y, qx.q_hi[1], id1);
            id1 = __dp4a((int32_t) u1b.z, qx.q_hi[2], id1);
            id1 = __dp4a((int32_t) u1b.w, qx.q_hi[3], id1);
            acc1 = fmaf((float) id1, d1, acc1);
        }
    }
    acc0 = warp_sum(acc0);
    if (has1) acc1 = warp_sum(acc1);

    if (lane == 0) {
        if (relu_clamp > 0.0f) acc0 = soft_relu_sqr(acc0, relu_clamp);
        if (accumulate) y[row0] += acc0; else y[row0] = acc0;
        if (has1) {
            if (relu_clamp > 0.0f) acc1 = soft_relu_sqr(acc1, relu_clamp);
            if (accumulate) y[row0 + 1] += acc1; else y[row0 + 1] = acc1;
        }
    }
}

__global__ void k_q8_0_repacked_vocab_argmax_stage1(
        const uint4 * __restrict__ qs2,
        const uint16_t * __restrict__ d_f16,
        const float * __restrict__ x,
        float * __restrict__ block_vals,
        int32_t * __restrict__ block_ids,
        int V_local, int K, int vocab_offset) {
    extern __shared__ BlockQ8_1 s_qx[];
    const int nb = K >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    quantize_x_to_smem_q8_1(x, s_qx, nb, warp, lane, 8);
    __syncthreads();

    float best_v = -1e38f;
    int32_t best_id = 0;

    for (int row = blockIdx.x * 8 + warp; row < V_local; row += gridDim.x * 8) {
        const size_t base = (size_t) row * nb;
        float acc = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            BlockQ8_1 qx = s_qx[b];
            const size_t idx = base + b;
            uint4 ua = __ldg(qs2 + idx * 2);
            uint4 ub = __ldg(qs2 + idx * 2 + 1);
            float d = f16_bits_to_f32(__ldg(d_f16 + idx)) * qx.d;
            int32_t id = 0;
            id = __dp4a((int32_t) ua.x, qx.q_lo[0], id);
            id = __dp4a((int32_t) ua.y, qx.q_lo[1], id);
            id = __dp4a((int32_t) ua.z, qx.q_lo[2], id);
            id = __dp4a((int32_t) ua.w, qx.q_lo[3], id);
            id = __dp4a((int32_t) ub.x, qx.q_hi[0], id);
            id = __dp4a((int32_t) ub.y, qx.q_hi[1], id);
            id = __dp4a((int32_t) ub.z, qx.q_hi[2], id);
            id = __dp4a((int32_t) ub.w, qx.q_hi[3], id);
            acc = fmaf((float) id, d, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0 && acc > best_v) {
            best_v = acc;
            best_id = vocab_offset + row;
        }
    }

    __shared__ float s_bv[8];
    __shared__ int32_t s_bi[8];
    if (lane == 0) { s_bv[warp] = best_v; s_bi[warp] = best_id; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_bv[lane] : -1e38f;
        int32_t id = (lane < 8) ? s_bi[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, off);
            int32_t oid = __shfl_down_sync(0xFFFFFFFFu, id, off);
            if (ov > v || (ov == v && oid < id)) { v = ov; id = oid; }
        }
        if (lane == 0) { block_vals[blockIdx.x] = v; block_ids[blockIdx.x] = id; }
    }
}

} // namespace

// =============================================================================
// Public host launch wrappers
// =============================================================================
void repack_mxfp4_host(const BlockMxfp4 * src, uint4 * dst_qs, uint8_t * dst_e, size_t n_blocks) {
    for (size_t i = 0; i < n_blocks; ++i) {
        dst_e[i] = src[i].e;
        std::memcpy(dst_qs + i, src[i].qs, 16);
    }
}

void launch_mxfp4_gemv_f32(const BlockMxfp4 * W, const float * x, float * y, int N, int K, cudaStream_t stream) {
    const int blocks = (N + GEMV_WARPS - 1) / GEMV_WARPS;
    k_mxfp4_gemv_f32<<<blocks, GEMV_WARPS * 32, (size_t) K * sizeof(float), stream>>>(W, x, y, N, K);
}

void launch_moe_route_f32(
        const float * W_gate, const float * routed, const float * bias, float * logits_scratch,
        int32_t * topk_ids, float * topk_weights, int n_embd, int n_expert, int top_k,
        float weights_scale, bool router_bias_on_logits, cudaStream_t stream) {
    k_router_gemv_f32<<<(n_expert + 3) / 4, 128, 0, stream>>>(W_gate, routed, logits_scratch, n_embd, n_expert);
    k_router_topk_f32<<<1, 512, 0, stream>>>(
        logits_scratch, bias, topk_ids, topk_weights, n_expert, top_k, weights_scale, router_bias_on_logits);
}

void launch_mxfp4_moe_up_act(
        const BlockMxfp4 * W_up_exps, const float * latent, const int32_t * topk_ids,
        float * hidden, int top_k, int D_lat, int F_exp, float relu_clamp, cudaStream_t stream) {
    dim3 grid((F_exp + GEMV_WARPS - 1) / GEMV_WARPS, top_k);
    k_mxfp4_moe_up_act<<<grid, GEMV_WARPS * 32, (size_t) D_lat * sizeof(float), stream>>>(
        W_up_exps, latent, topk_ids, hidden, D_lat, F_exp, relu_clamp);
}

void launch_mxfp4_moe_down_accum(
        const BlockMxfp4 * W_down_exps, const float * hidden, const int32_t * topk_ids,
        const float * topk_weights, float * out, int top_k, int D_lat, int F_exp, cudaStream_t stream) {
    cudaMemsetAsync(out, 0, (size_t) D_lat * sizeof(float), stream);
    dim3 grid((D_lat + GEMV_WARPS - 1) / GEMV_WARPS, top_k);
    k_mxfp4_moe_down_accum<<<grid, GEMV_WARPS * 32, (size_t) F_exp * sizeof(float), stream>>>(
        W_down_exps, hidden, topk_ids, topk_weights, out, D_lat, F_exp);
}

void launch_mxfp4_repacked_moe_up_q8(
        const uint4 * qs_up_exps, const uint8_t * e_up_exps, const float * latent,
        const int32_t * topk_ids, BlockQ8_1 * qh_out, float * out_to_zero,
        int top_k, int F_exp, float relu_clamp, cudaStream_t stream,
        const uint8_t * const * exp_ptrs) {
    dim3 grid(F_exp / 32, top_k);
    k_mxfp4_repacked_up_q8<<<grid, 256, 0, stream>>>(
        qs_up_exps, e_up_exps, exp_ptrs, latent, topk_ids, qh_out, out_to_zero, F_exp, relu_clamp);
}

void launch_mxfp4_repacked_moe_down_accum(
        const uint4 * qs_dn_exps, const uint8_t * e_dn_exps, const BlockQ8_1 * qh_in,
        const int32_t * topk_ids, const float * topk_w,
        float * partials, float * out, int top_k, int D_lat, int F_exp, cudaStream_t stream,
        const uint8_t * const * exp_ptrs) {
    dim3 grid((D_lat + 15) / 16, top_k);
    const size_t smem = (size_t)(F_exp >> 5) * sizeof(BlockQ8_1);
    k_mxfp4_repacked_down_accum<<<grid, 256, smem, stream>>>(
        qs_dn_exps, e_dn_exps, exp_ptrs, qh_in, topk_ids, topk_w, partials, D_lat, F_exp);
    k_mxfp4_reduce_partials_det<<<(D_lat + 255) / 256, 256, 0, stream>>>(
        partials, out, top_k, D_lat);
}

void launch_q8_0_gemv_f32(
        const BlockQ8_0 * W, const float * x, float * y,
        int N, int K, float relu_clamp, bool accumulate, cudaStream_t stream) {
    const int blocks = (N + 15) / 16;
    const size_t smem = (size_t)(K >> 5) * sizeof(BlockQ8_1);
    k_q8_0_gemv_f32<<<blocks, 256, smem, stream>>>(W, x, y, N, K, relu_clamp, accumulate);
}

void launch_q8_0_embed_lookup(
        const BlockQ8_0 * tok_embd, int32_t token_id, float * out, int n_embd, cudaStream_t stream) {
    k_q8_0_embed_lookup<<<(n_embd + 255) / 256, 256, 0, stream>>>(tok_embd, token_id, out, n_embd);
}

void launch_q8_0_vocab_argmax(
        const BlockQ8_0 * W_output_local, const float * h,
        float * block_vals, int32_t * block_ids, float * out_val, int32_t * out_id,
        int N_local, int n_embd, int vocab_offset, cudaStream_t stream) {
    const int grid = 512;
    const size_t smem = (size_t)(n_embd >> 5) * sizeof(BlockQ8_1);
    k_q8_0_vocab_argmax_stage1<<<grid, GEMV_WARPS * 32, smem, stream>>>(
        W_output_local, h, block_vals, block_ids, N_local, n_embd, vocab_offset);
    k_argmax_stage2<<<1, 256, 0, stream>>>(block_vals, block_ids, out_val, out_id, grid);
}

void launch_hc_init_streams(const float * x, float * streams, int D, cudaStream_t stream) {
    k_hc_init_streams<<<(D + 255) / 256, 256, 0, stream>>>(x, streams, D);
}

void launch_hc_read_rmsnorm(
        const float * streams, const float * hc_read, const float * norm_w,
        float * out, int D, float rms_eps, cudaStream_t stream) {
    k_hc_read_rmsnorm<<<1, 512, 0, stream>>>(streams, hc_read, norm_w, out, D, rms_eps);
}

void launch_hc_write(
        float * streams, const float * hc_mix, const float * hc_write,
        const float * update, int D, cudaStream_t stream) {
    k_hc_write<<<(D + 255) / 256, 256, 0, stream>>>(streams, hc_mix, hc_write, update, D);
}

void launch_hc_ablate_streams_batch(
        float * streams, const float * dir, int B, int D, float scale, int mode, cudaStream_t stream) {
    if (B <= 0 || D <= 0 || dir == nullptr || scale == 0.0f) return;
    k_hc_ablate_streams_batch<<<B, 256, 0, stream>>>(streams, dir, B, D, scale, mode);
}

void launch_rmsnorm_f32(const float * x, const float * w, float * out, int D, float eps, cudaStream_t stream) {
    k_rmsnorm_f32<<<1, 256, 0, stream>>>(x, w, out, D, eps);
}

void launch_layernorm_f32(
        const float * x, const float * w, const float * b, float * out, int D, float eps, cudaStream_t stream) {
    k_layernorm_f32<<<1, 256, 0, stream>>>(x, w, b, out, D, eps);
}

void launch_vec_add_f32(const float * a, const float * b, float * out, int N, cudaStream_t stream) {
    k_vec_add_f32<<<(N + 255) / 256, 256, 0, stream>>>(a, b, out, N);
}

void launch_gdp_decode_f32(
        const float * qkv_in, float * conv_state, const float * conv_w, float * mixed_scratch,
        const float * alpha_raw, const float * dt_bias, const float * ssm_a,
        const float * beta_raw, const float * gate_raw, const float * ssm_norm,
        float * state, float * out, int n_heads, float rms_eps, cudaStream_t stream) {
    const int channels = n_heads * (128 + 3 * (128 + 64));
    k_gdp_conv1d_silu_decode<<<(channels + 255) / 256, 256, 0, stream>>>(
        qkv_in, conv_state, conv_w, mixed_scratch, channels);
    k_gdp_householder3_decode<<<n_heads, 256, 0, stream>>>(
        mixed_scratch, alpha_raw, dt_bias, ssm_a, beta_raw, gate_raw, ssm_norm, state, out, n_heads, rms_eps);
}

void launch_kv_cache_append_f16(
        const float * k_cur, const float * v_cur, const float * idx_k_cur,
        half * k_cache, half * v_cache, half * idx_k_cache,
        int pos, int d_head, int d_idx, cudaStream_t stream) {
    k_kv_cache_append_f16<<<1, 256, 0, stream>>>(k_cur, v_cur, idx_k_cur, k_cache, v_cache, idx_k_cache, pos, d_head, d_idx);
}

void launch_lightning_indexer_scores(
        const float * q_idx, const half * idx_k_cache, const float * proj_raw,
        float * scores_out, int n_kv, int idx_heads, int d_idx, cudaStream_t stream) {
    k_lightning_indexer_scores<<<(n_kv + 7) / 8, 256, 0, stream>>>(
        q_idx, idx_k_cache, proj_raw, scores_out, n_kv, idx_heads, d_idx);
}

void launch_indexer_topk(const float * scores, int32_t * top_pos, int n_kv, int top_k, cudaStream_t stream) {
    k_indexer_topk_radix<<<1, 256, 0, stream>>>(scores, top_pos, n_kv, top_k);
}


// =============================================================================
// Split-KV (flash-decoding style) sparse/dense decode attention.
// Each of the 8 KV stripes (t = warp, warp+8, ...) that the original kernel runs
// inside one block is run by its own 32-thread block, with the identical
// per-stripe online-softmax sequence. A merge kernel then combines the 8 stripe
// partials in the identical warp order 0..7 with the identical expressions, so
// the result is bit-identical while using 8x more blocks.
// partial layout per (call slot, head): [0..7]=m, [8..15]=l, [16 + w*256 + d]=o
// =============================================================================
__global__ void k_nope_mqa_decode_split(
        const float * __restrict__ Q,
        const half * __restrict__ k_cache,
        const half * __restrict__ v_cache,
        const int32_t * __restrict__ top_pos,
        const int32_t * __restrict__ d_step_args,
        float * __restrict__ partial,
        int d_head, int n_attend_arg) {
    const int n_attend = d_step_args ? (d_step_args[1] + 1) : n_attend_arg;
    const int h = blockIdx.x;
    const int warp = blockIdx.y;
    const int lane = threadIdx.x;
    const float scale = rsqrtf((float) d_head);
    __shared__ float s_q[256];
    s_q[lane] = Q[(size_t) h * d_head + lane];
    s_q[lane + 32] = Q[(size_t) h * d_head + lane + 32];
    s_q[lane + 64] = Q[(size_t) h * d_head + lane + 64];
    s_q[lane + 96] = Q[(size_t) h * d_head + lane + 96];
    s_q[lane + 128] = Q[(size_t) h * d_head + lane + 128];
    s_q[lane + 160] = Q[(size_t) h * d_head + lane + 160];
    s_q[lane + 192] = Q[(size_t) h * d_head + lane + 192];
    s_q[lane + 224] = Q[(size_t) h * d_head + lane + 224];
    __syncthreads();
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i = -1e38f;
    float l_i = 0.0f;
    float4 q0v = *reinterpret_cast<const float4 *>(s_q + lane * 8);
    float4 q1v = *reinterpret_cast<const float4 *>(s_q + lane * 8 + 4);
    q0v.x *= scale; q0v.y *= scale; q0v.z *= scale; q0v.w *= scale;
    q1v.x *= scale; q1v.y *= scale; q1v.z *= scale; q1v.w *= scale;
    for (int idx = warp; idx < n_attend; idx += 8) {
        const int pos = top_pos ? top_pos[idx] : idx;
        const uint4 ku = __ldg((const uint4 *)(k_cache + (size_t) pos * 256 + lane * 8));
        const uint4 vu = __ldg((const uint4 *)(v_cache + (size_t) pos * 256 + lane * 8));
        float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));
        float2 k2 = __half22float2(*reinterpret_cast<const half2 *>(&ku.z));
        float2 k3 = __half22float2(*reinterpret_cast<const half2 *>(&ku.w));
        float dot = __fmul_rn(q0v.x, k0.x);
        dot = __fmaf_rn(q0v.y, k0.y, dot); dot = __fmaf_rn(q0v.z, k1.x, dot); dot = __fmaf_rn(q0v.w, k1.y, dot);
        dot = __fmaf_rn(q1v.x, k2.x, dot); dot = __fmaf_rn(q1v.y, k2.y, dot); dot = __fmaf_rn(q1v.z, k3.x, dot);
        dot = __fmaf_rn(q1v.w, k3.y, dot);
        dot = warp_sum(dot);
        float score = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
        float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vu.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vu.y));
        float2 v2 = __half22float2(*reinterpret_cast<const half2 *>(&vu.z));
        float2 v3 = __half22float2(*reinterpret_cast<const half2 *>(&vu.w));
        o_reg[0] = __fmaf_rn(o_reg[0], alpha, __fmul_rn(p, v0.x)); o_reg[1] = __fmaf_rn(o_reg[1], alpha, __fmul_rn(p, v0.y));
        o_reg[2] = __fmaf_rn(o_reg[2], alpha, __fmul_rn(p, v1.x)); o_reg[3] = __fmaf_rn(o_reg[3], alpha, __fmul_rn(p, v1.y));
        o_reg[4] = __fmaf_rn(o_reg[4], alpha, __fmul_rn(p, v2.x)); o_reg[5] = __fmaf_rn(o_reg[5], alpha, __fmul_rn(p, v2.y));
        o_reg[6] = __fmaf_rn(o_reg[6], alpha, __fmul_rn(p, v3.x)); o_reg[7] = __fmaf_rn(o_reg[7], alpha, __fmul_rn(p, v3.y));
    }
    float * pp = partial + (size_t) h * (16 + 8 * 256);
    if (lane == 0) { pp[warp] = m_i; pp[8 + warp] = l_i; }
    #pragma unroll
    for (int g = 0; g < 8; ++g) pp[16 + warp * 256 + lane * 8 + g] = o_reg[g];
}

__global__ void k_nope_mqa_decode_split_merge(
        const float * __restrict__ partial, float * __restrict__ out) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const float * pp = partial + (size_t) h * (16 + 8 * 256);
    float m_global = -1e38f;
    for (int w = 0; w < 8; ++w) m_global = fmaxf(m_global, pp[w]);
    float l_global = 0.0f;
    float o_global = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (pp[8 + w] > 0.0f) {
            float fac = expf(pp[w] - m_global);
            l_global = __fmaf_rn(pp[8 + w], fac, l_global);
            o_global = __fmaf_rn(pp[16 + w * 256 + tid], fac, o_global);
        }
    }
    out[(size_t) h * 256 + tid] = (l_global > 0.0f) ? (o_global / l_global) : 0.0f;
}


// Two-stage bit-exact MQA decode: stage 1 computes every attention score in parallel
// across the GPU; stage 2 runs the original per-stripe online softmax in the same order.
// Per-device scratch: callers must issue these launches on a single stream per device.
__device__ float g_mqaf_scores[4 * 16 * 2048];

struct mqafArgs {
    const float * Q; const half * k_cache; const half * v_cache;
    const int32_t * top_pos; const int32_t * d_args; float * out;
    int n_head; int q_stride; int n_attend_arg; int mode; int top_k;
};
__device__ __forceinline__ void mqaf_range(const mqafArgs & a, int b, int & n_attend, const int32_t * & tp) {
    if (a.mode == 0) { n_attend = a.d_args ? (a.d_args[1] + 1) : a.n_attend_arg; tp = a.top_pos; }
    else if (a.mode == 1) { n_attend = a.d_args[4] + b + 1; tp = nullptr; }
    else { int n_kv = a.d_args[4] + b + 1; bool u = n_kv > a.top_k; n_attend = u ? a.top_k : n_kv; tp = u ? a.top_pos + (size_t) b * a.top_k : nullptr; }
}
__global__ void k_mqaf_score(mqafArgs a) {
    const int b = blockIdx.z;
    const int h0 = blockIdx.y * 4;
    int n_attend; const int32_t * tp; mqaf_range(a, b, n_attend, tp);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int idx = blockIdx.x * 8 + warp;
    if (idx >= n_attend) return;
    const int pos = tp ? tp[idx] : idx;
    const uint4 ku = __ldg((const uint4 *)(a.k_cache + (size_t) pos * 256 + lane * 8));
    float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
    float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));
    float2 k2 = __half22float2(*reinterpret_cast<const half2 *>(&ku.z));
    float2 k3 = __half22float2(*reinterpret_cast<const half2 *>(&ku.w));
    const float scale = rsqrtf(256.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int h = h0 + j;
        const float * qp = a.Q + (size_t) b * a.q_stride + (size_t) h * 256;
        float4 q0 = __ldg((const float4 *)(qp + lane * 8));
        float4 q1 = __ldg((const float4 *)(qp + lane * 8 + 4));
        q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
        q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;
        float dot = __fmul_rn(q0.x, k0.x);
        dot = __fmaf_rn(q0.y, k0.y, dot); dot = __fmaf_rn(q0.z, k1.x, dot); dot = __fmaf_rn(q0.w, k1.y, dot);
        dot = __fmaf_rn(q1.x, k2.x, dot); dot = __fmaf_rn(q1.y, k2.y, dot); dot = __fmaf_rn(q1.z, k3.x, dot);
        dot = __fmaf_rn(q1.w, k3.y, dot);
        dot = warp_sum(dot);
        if (lane == 0) g_mqaf_scores[((size_t) b * 16 + h) * 2048 + idx] = dot;
    }
}
__global__ void k_mqaf_accum(mqafArgs a) {
    const int h = blockIdx.x, b = blockIdx.y;
    int n_attend; const int32_t * tp; mqaf_range(a, b, n_attend, tp);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float s_sc[2048];
    __shared__ int32_t s_pos[2048];
    const float * sc = g_mqaf_scores + ((size_t) b * 16 + h) * 2048;
    for (int i = tid; i < n_attend; i += 256) { s_sc[i] = sc[i]; s_pos[i] = tp ? tp[i] : i; }
    __syncthreads();
    // Running max is a prefix maximum over each stripe; compute it and the
    // alpha/p weights in parallel, then keep only the accumulations serial.
    __shared__ float s_al[2048];
    __shared__ float s_p[2048];
    const int n_st = (n_attend - warp + 7) / 8;
    float carry = -1e38f;
    for (int base = 0; base < n_st; base += 32) {
        const int j = base + lane;
        float v = (j < n_st) ? s_sc[warp + j * 8] : -1e38f;
        float pm = v;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) { float t = __shfl_up_sync(0xFFFFFFFFu, pm, off); if (lane >= off) pm = fmaxf(pm, t); }
        pm = fmaxf(pm, carry);
        float prev = __shfl_up_sync(0xFFFFFFFFu, pm, 1);
        if (lane == 0) prev = carry;
        if (j < n_st) {
            s_al[warp + j * 8] = (prev > -1e30f) ? expf(prev - pm) : 0.0f;
            s_p[warp + j * 8] = expf(v - pm);
        }
        carry = __shfl_sync(0xFFFFFFFFu, pm, 31);
    }
    __syncwarp();
    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float l_i = 0.0f;
    const float m_i = carry;
    uint4 vn = make_uint4(0, 0, 0, 0);
    if (warp < n_attend) vn = __ldg((const uint4 *)(a.v_cache + (size_t) s_pos[warp] * 256 + lane * 8));
    for (int idx = warp; idx < n_attend; idx += 8) {
        const uint4 vu = vn;
        if (idx + 8 < n_attend) vn = __ldg((const uint4 *)(a.v_cache + (size_t) s_pos[idx + 8] * 256 + lane * 8));
        const float alpha = s_al[idx];
        const float p = s_p[idx];
        l_i = l_i * alpha + p;
        float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vu.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vu.y));
        float2 v2 = __half22float2(*reinterpret_cast<const half2 *>(&vu.z));
        float2 v3 = __half22float2(*reinterpret_cast<const half2 *>(&vu.w));
        o[0] = __fmaf_rn(o[0], alpha, __fmul_rn(p, v0.x)); o[1] = __fmaf_rn(o[1], alpha, __fmul_rn(p, v0.y));
        o[2] = __fmaf_rn(o[2], alpha, __fmul_rn(p, v1.x)); o[3] = __fmaf_rn(o[3], alpha, __fmul_rn(p, v1.y));
        o[4] = __fmaf_rn(o[4], alpha, __fmul_rn(p, v2.x)); o[5] = __fmaf_rn(o[5], alpha, __fmul_rn(p, v2.y));
        o[6] = __fmaf_rn(o[6], alpha, __fmul_rn(p, v3.x)); o[7] = __fmaf_rn(o[7], alpha, __fmul_rn(p, v3.y));
    }
    __shared__ float s_m[8], s_l[8], s_o[8][256];
    if (lane == 0) { s_m[warp] = m_i; s_l[warp] = l_i; }
    #pragma unroll
    for (int g = 0; g < 8; ++g) s_o[warp][lane * 8 + g] = o[g];
    __syncthreads();
    float m_max = -1e38f;
    for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);
    float l_tot = 0.0f, o_tot = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            float f = expf(s_m[w] - m_max);
            l_tot = __fmaf_rn(s_l[w], f, l_tot); o_tot = __fmaf_rn(s_o[w][tid], f, o_tot);
        }
    }
    a.out[(size_t) b * (a.n_head * 256) + (size_t) h * 256 + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}
static void mqaf_launch(mqafArgs a, int B, int max_att, cudaStream_t stream) {
    k_mqaf_score<<<dim3((max_att + 7) / 8, a.n_head / 4, B), 256, 0, stream>>>(a);
    k_mqaf_accum<<<dim3(a.n_head, B), 256, 0, stream>>>(a);
}

static bool g_mqa_two_stage = true;
void nemochonk_set_mqa_two_stage(bool on) { g_mqa_two_stage = on; }
bool nemochonk_get_mqa_two_stage() { return g_mqa_two_stage; }

void launch_nope_mqa_decode(
        const float * Q, const half * k_cache, const half * v_cache,
        const int32_t * top_pos, float * out, int n_head_local, int d_head, int n_attend, cudaStream_t stream) {
    if (g_mqa_two_stage && d_head == 256 && n_head_local > 0 && n_head_local % 4 == 0 && n_head_local <= 16 && n_attend > 0 && n_attend <= 2048) {
        mqaf_launch(mqafArgs{Q, k_cache, v_cache, top_pos, nullptr, out, n_head_local, 0, n_attend, 0, 0}, 1, n_attend, stream);
        return;
    }
    k_nope_mqa_decode<<<n_head_local, 256, 0, stream>>>(Q, k_cache, v_cache, top_pos, nullptr, out, d_head, n_attend);
}

static bool g_splitkv = false;
void nemochonk_set_splitkv(bool on) { g_splitkv = on; }
void launch_nope_mqa_decode_splitkv(
        const float * Q, const half * k_cache, const half * v_cache,
        const int32_t * top_pos, float * out, float * partial, int n_head_local, int n_attend, cudaStream_t stream) {
    if (!g_splitkv || partial == nullptr) {
        launch_nope_mqa_decode(Q, k_cache, v_cache, top_pos, out, n_head_local, 256, n_attend, stream);
        return;
    }
    k_nope_mqa_decode_split<<<dim3(n_head_local, 8), 32, 0, stream>>>(Q, k_cache, v_cache, top_pos, nullptr, partial, 256, n_attend);
    k_nope_mqa_decode_split_merge<<<n_head_local, 256, 0, stream>>>(partial, out);
}

void launch_p2p_sentinel_init(uint32_t * ring, int n_words, cudaStream_t stream) {
    k_p2p_sentinel_init<<<(n_words + 255) / 256, 256, 0, stream>>>(ring, n_words);
}

void launch_p2p_allreduce_sum_f32(
        float * local_buf, uint32_t * peer_recv_slot, uint32_t * own_recv_slot, int N, cudaStream_t stream) {
    k_p2p_allreduce_sum_f32<<<(N + 255) / 256, 256, 0, stream>>>(local_buf, peer_recv_slot, own_recv_slot, N);
}

void launch_p2p_greedy_sync(
        float * local_val, int32_t * local_id, uint32_t * peer_recv_slot, uint32_t * own_recv_slot, cudaStream_t stream) {
    k_p2p_greedy_sync<<<1, 32, 0, stream>>>(local_val, local_id, peer_recv_slot, own_recv_slot);
}


void launch_moe_route_f16(
        const half * W_gate_f16, const float * routed, const float * exp_bias,
        float * logits_scratch, int32_t * topk_ids, float * topk_weights,
        int n_embd, int n_expert, int top_k, float scale, bool bias_on_logits, cudaStream_t stream) {
    k_router_gemv_f16<<<(n_expert + 15) / 16, 256, 0, stream>>>(W_gate_f16, routed, logits_scratch, n_embd, n_expert);
    k_router_topk_f32<<<1, 512, 0, stream>>>(
        logits_scratch, exp_bias, topk_ids, topk_weights, n_expert, top_k, scale, bias_on_logits);
}

void launch_q8_0_embed_lookup_dev(
        const BlockQ8_0 * tok_embd, const int32_t * d_step_args, float * out, int n_embd, cudaStream_t stream) {
    k_q8_0_embed_lookup_dev<<<(n_embd + 255) / 256, 256, 0, stream>>>(tok_embd, d_step_args, out, n_embd);
}

void launch_kv_cache_append_f16_dev(
        const float * k_in, const float * v_in, const float * idx_k_in,
        half * k_cache, half * v_cache, half * idx_k_cache,
        const int32_t * d_step_args, int d_head, int d_idx, cudaStream_t stream) {
    const int n = (d_head > d_idx) ? d_head : d_idx;
    k_kv_cache_append_f16_dev<<<(n + 255) / 256, 256, 0, stream>>>(
        k_in, v_in, idx_k_in, k_cache, v_cache, idx_k_cache, d_step_args, d_head, d_idx);
}

__global__ void k_lightning_indexer_scores_dev(
        const float * __restrict__ idx_q,
        const half * __restrict__ idx_k_cache,
        const float * __restrict__ idx_weights,
        float * __restrict__ scores_out,
        const int32_t * __restrict__ d_step_args,
        int n_idx_heads, int d_idx) {
    const int n_kv = d_step_args[1] + 1;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (blockIdx.x * 8 >= n_kv) return;

    __shared__ float s_q[512];
    __shared__ float s_w[4];
    const int tid = threadIdx.x;
    s_q[tid]       = idx_q[tid];
    s_q[tid + 256] = idx_q[tid + 256];
    if (tid < 4) s_w[tid] = idx_weights[tid] * rsqrtf((float)(n_idx_heads * d_idx));
    __syncthreads();
    for (int t = blockIdx.x * 8 + warp; t < n_kv; t += gridDim.x * 8) {
        const half * kt = idx_k_cache + (size_t) t * d_idx;
        // Chinook-inspired vectorized LDG.64 (uint2) load: 4 contiguous FP16 elements per lane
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
        if (lane == 0) scores_out[t] = total;
    }
}

__global__ void k_indexer_topk_radix_dev(
        const float * __restrict__ scores,
        int32_t * __restrict__ top_pos,
        const int32_t * __restrict__ d_step_args,
        int top_k) {
    const int n_kv = d_step_args[1] + 1;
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
            if ((k & mask) == pref) atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int32_t acc = 0;
            for (int b = 255; b >= 0; --b) {
                int32_t c = (int32_t) s_hist[b];
                if (acc + c >= s_rem) { s_prefix = pref | ((uint32_t) b << shift); s_rem -= acc; break; }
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

void launch_lightning_indexer_scores_dev(
        const float * idx_q, const half * idx_k_cache, const float * idx_weights,
        float * scores_out, const int32_t * d_step_args, int max_ctx,
        int n_idx_heads, int d_idx, cudaStream_t stream) {
    // Cap the grid and stride over positions so a large max_ctx does not launch
    // tens of thousands of empty blocks on every decode step.
    int nbk = (max_ctx + 7) / 8;
    if (nbk > 1024) nbk = 1024;
    k_lightning_indexer_scores_dev<<<nbk, 256, 0, stream>>>(
        idx_q, idx_k_cache, idx_weights, scores_out, d_step_args, n_idx_heads, d_idx);
}

void launch_indexer_topk_dev(
        const float * scores, int32_t * top_pos,
        const int32_t * d_step_args, int top_k, cudaStream_t stream) {
    k_indexer_topk_radix_dev<<<1, 256, 0, stream>>>(scores, top_pos, d_step_args, top_k);
}

// =============================================================================
// Multi-Block Parallel Deterministic Radix Top-K (32 blocks/tok x B tokens)
// 100% bit-identical to k_indexer_topk_radix_dev (exact same ascending-i order
// for >thresh followed by ==thresh). Uses 3 passes (11 + 11 + 10 = 32 bits)
// across all 80 V100 SMs instead of 1 block per token.
// =============================================================================
static constexpr int TOPK_MBLK_G = 32;

__global__ void k_topk_mblk_hist(
        const float * __restrict__ scores,
        const int32_t * __restrict__ d_args,
        uint32_t * __restrict__ d_hist,
        const uint32_t * __restrict__ d_state,
        int max_ctx, int top_k, int nkv_arg_idx, int nkv_add,
        int pass, int shift, int n_bins, uint32_t mask) {
    const int b   = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int n_kv = d_args[nkv_arg_idx] + nkv_add + tok;
    if (n_kv <= top_k) return;

    __shared__ uint32_t s_hist[2048];
    for (int j = tid; j < n_bins; j += 256) s_hist[j] = 0u;
    __syncthreads();

    const int chunk = (n_kv + TOPK_MBLK_G - 1) / TOPK_MBLK_G;
    const int start = b * chunk;
    const int end   = min(n_kv, start + chunk);
    const float * sc = scores + (size_t) tok * max_ctx;
    const uint32_t pref = (pass == 0) ? 0u : d_state[tok * 4 + 0];
    const uint32_t bin_mask = (uint32_t)(n_bins - 1);

    for (int i = start + tid; i < end; i += 256) {
        const uint32_t k = float_to_sortable_u32(__ldg(sc + i));
        if (pass == 0 || (k & mask) == pref) {
            atomicAdd(&s_hist[(k >> shift) & bin_mask], 1u);
        }
    }
    __syncthreads();

    uint32_t * out_h = d_hist + ((size_t)(tok * TOPK_MBLK_G + b) * 2048u);
    for (int j = tid; j < n_bins; j += 256) out_h[j] = s_hist[j];
}

// Parallel, exact replacement for the single-thread histogram scan: each thread owns
// a run of bins, a block-wide suffix sum finds the run holding the k-th element, and
// only that thread walks its few bins. Same integer result as the serial scan.
__global__ void k_topk_mblk_reduce(
        const int32_t * __restrict__ d_args,
        const uint32_t * __restrict__ d_hist,
        uint32_t * __restrict__ d_state,
        int top_k, int nkv_arg_idx, int nkv_add, int pass, int shift, int n_bins) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int n_kv = d_args[nkv_arg_idx] + nkv_add + tok;
    if (n_kv <= top_k) return;

    __shared__ uint32_t s_tot[2048];
    __shared__ int32_t s_scan[256];
    const uint32_t * hb = d_hist + (size_t) tok * TOPK_MBLK_G * 2048u;
    for (int bin = tid; bin < n_bins; bin += 256) {
        uint32_t sum = 0u;
        #pragma unroll 8
        for (int g = 0; g < TOPK_MBLK_G; ++g) sum += __ldg(hb + g * 2048 + bin);
        s_tot[bin] = sum;
    }
    __syncthreads();
    const uint32_t pref = (pass == 0) ? 0u : d_state[tok * 4 + 0];
    const int32_t  rem  = (pass == 0) ? top_k : (int32_t) d_state[tok * 4 + 1];
    const int per = n_bins / 256;
    const int hi = n_bins - 1 - tid * per;
    int32_t mine = 0;
    for (int j = 0; j < per; ++j) mine += (int32_t) s_tot[hi - j];
    s_scan[tid] = mine;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        int32_t v = s_scan[tid] + (tid >= off ? s_scan[tid - off] : 0);
        __syncthreads();
        s_scan[tid] = v;
        __syncthreads();
    }
    int32_t acc = s_scan[tid] - mine;
    if (acc < rem && s_scan[tid] >= rem) {
        for (int j = 0; j < per; ++j) {
            const int bin = hi - j;
            const int32_t c = (int32_t) s_tot[bin];
            if (acc + c >= rem) {
                d_state[tok * 4 + 0] = pref | ((uint32_t) bin << shift);
                d_state[tok * 4 + 1] = (uint32_t)(rem - acc);
                break;
            }
            acc += c;
        }
    }
}

__global__ void k_topk_mblk_count(
        const float * __restrict__ scores,
        const int32_t * __restrict__ d_args,
        const uint32_t * __restrict__ d_state,
        int32_t * __restrict__ d_blk_gt,
        int32_t * __restrict__ d_blk_eq,
        int max_ctx, int top_k, int nkv_arg_idx, int nkv_add) {
    const int b   = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int n_kv = d_args[nkv_arg_idx] + nkv_add + tok;
    if (n_kv <= top_k) return;

    const uint32_t thresh = d_state[tok * 4 + 0];
    const int chunk = (n_kv + TOPK_MBLK_G - 1) / TOPK_MBLK_G;
    const int start = b * chunk;
    const int end   = min(n_kv, start + chunk);
    const float * sc = scores + (size_t) tok * max_ctx;

    int c_gt = 0, c_eq = 0;
    for (int i = start + tid; i < end; i += 256) {
        const uint32_t k = float_to_sortable_u32(__ldg(sc + i));
        c_gt += (k > thresh);
        c_eq += (k == thresh);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        c_gt += __shfl_down_sync(0xFFFFFFFFu, c_gt, off);
        c_eq += __shfl_down_sync(0xFFFFFFFFu, c_eq, off);
    }
    __shared__ int s_gt[8], s_eq[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) { s_gt[warp] = c_gt; s_eq[warp] = c_eq; }
    __syncthreads();
    if (tid == 0) {
        int tot_gt = 0, tot_eq = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tot_gt += s_gt[w]; tot_eq += s_eq[w]; }
        d_blk_gt[tok * TOPK_MBLK_G + b] = tot_gt;
        d_blk_eq[tok * TOPK_MBLK_G + b] = tot_eq;
    }
}

__global__ void k_topk_mblk_prefix(
        const int32_t * __restrict__ d_args,
        const int32_t * __restrict__ d_blk_gt,
        const int32_t * __restrict__ d_blk_eq,
        int32_t * __restrict__ d_blk_gt_off,
        int32_t * __restrict__ d_blk_eq_off,
        int top_k, int nkv_arg_idx, int nkv_add) {
    const int tok  = blockIdx.x;
    const int lane = threadIdx.x; // 0..31 == TOPK_MBLK_G
    const int n_kv = d_args[nkv_arg_idx] + nkv_add + tok;
    if (n_kv <= top_k) return;

    const int gt = d_blk_gt[tok * TOPK_MBLK_G + lane];
    const int eq = d_blk_eq[tok * TOPK_MBLK_G + lane];
    int p_gt = gt, p_eq = eq;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v_gt = __shfl_up_sync(0xFFFFFFFFu, p_gt, off);
        const int v_eq = __shfl_up_sync(0xFFFFFFFFu, p_eq, off);
        if (lane >= off) { p_gt += v_gt; p_eq += v_eq; }
    }
    const int total_gt = __shfl_sync(0xFFFFFFFFu, p_gt, 31);
    d_blk_gt_off[tok * TOPK_MBLK_G + lane] = p_gt - gt;
    d_blk_eq_off[tok * TOPK_MBLK_G + lane] = total_gt + (p_eq - eq);
}

__global__ void k_topk_mblk_scatter(
        const float * __restrict__ scores,
        int32_t * __restrict__ top_pos,
        const int32_t * __restrict__ d_args,
        const uint32_t * __restrict__ d_state,
        const int32_t * __restrict__ d_blk_gt,
        const int32_t * __restrict__ d_blk_eq,
        const int32_t * __restrict__ d_blk_gt_off,
        const int32_t * __restrict__ d_blk_eq_off,
        int max_ctx, int top_k, int nkv_arg_idx, int nkv_add) {
    const int b   = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;
    const int n_kv = d_args[nkv_arg_idx] + nkv_add + tok;
    int32_t * tp = top_pos + (size_t) tok * top_k;

    if (n_kv <= top_k) {
        if (b == 0) {
            for (int i = tid; i < n_kv; i += 256) tp[i] = i;
        }
        return;
    }

    const int gt_cnt  = d_blk_gt[tok * TOPK_MBLK_G + b];
    const int eq_cnt  = d_blk_eq[tok * TOPK_MBLK_G + b];
    int gt_base       = d_blk_gt_off[tok * TOPK_MBLK_G + b];
    int eq_base       = d_blk_eq_off[tok * TOPK_MBLK_G + b];
    const bool do_gt  = (gt_cnt > 0);
    const bool do_eq  = (eq_cnt > 0 && eq_base < top_k);
    if (!do_gt && !do_eq) return;

    const uint32_t thresh = d_state[tok * 4 + 0];
    const int chunk = (n_kv + TOPK_MBLK_G - 1) / TOPK_MBLK_G;
    const int start = b * chunk;
    const int end   = min(n_kv, start + chunk);
    const float * sc = scores + (size_t) tok * max_ctx;

    __shared__ int32_t s_warp_gt[8];
    __shared__ int32_t s_warp_eq[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask = (1u << lane) - 1u;

    for (int base = start; base < end; base += 256) {
        const int i = base + tid;
        uint32_t k = 0u;
        const bool valid = (i < end);
        if (valid) k = float_to_sortable_u32(__ldg(sc + i));
        const bool hit_gt = valid && do_gt && (k > thresh);
        const bool hit_eq = valid && do_eq && (eq_base < top_k) && (k == thresh);

        const uint32_t bm_gt = __ballot_sync(0xFFFFFFFFu, hit_gt);
        const uint32_t bm_eq = __ballot_sync(0xFFFFFFFFu, hit_eq);
        const int r_gt = __popc(bm_gt & lane_mask);
        const int r_eq = __popc(bm_eq & lane_mask);
        if (lane == 0) {
            s_warp_gt[warp] = __popc(bm_gt);
            s_warp_eq[warp] = __popc(bm_eq);
        }
        __syncthreads();
        int off_gt = 0, tot_gt = 0, off_eq = 0, tot_eq = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) { off_gt += s_warp_gt[w]; off_eq += s_warp_eq[w]; }
            tot_gt += s_warp_gt[w];
            tot_eq += s_warp_eq[w];
        }
        if (hit_gt) {
            const int32_t p = gt_base + off_gt + r_gt;
            if (p < top_k) tp[p] = i;
        }
        if (hit_eq) {
            const int32_t p = eq_base + off_eq + r_eq;
            if (p < top_k) tp[p] = i;
        }
        gt_base += tot_gt;
        eq_base += tot_eq;
        __syncthreads();
    }
}

void launch_indexer_topk_mblk_dev(
        const float * scores, int32_t * top_pos, const int32_t * d_args,
        uint32_t * d_scratch, int B, int max_ctx, int top_k, int nkv_arg_idx, int nkv_add, cudaStream_t stream) {
    uint32_t * d_hist   = d_scratch;
    uint32_t * d_state  = d_hist + (size_t) 4u * TOPK_MBLK_G * 2048u;
    int32_t  * d_blk_gt = (int32_t *)(d_state + 16u);
    int32_t  * d_blk_eq = d_blk_gt + 4 * TOPK_MBLK_G;
    int32_t  * d_gt_off = d_blk_eq + 4 * TOPK_MBLK_G;
    int32_t  * d_eq_off = d_gt_off + 4 * TOPK_MBLK_G;

    dim3 grid(TOPK_MBLK_G, B);
    // Pass 0: top 11 bits (31..21)
    k_topk_mblk_hist<<<grid, 256, 0, stream>>>(scores, d_args, d_hist, d_state, max_ctx, top_k, nkv_arg_idx, nkv_add, 0, 21, 2048, 0u);
    k_topk_mblk_reduce<<<B, 256, 0, stream>>>(d_args, d_hist, d_state, top_k, nkv_arg_idx, nkv_add, 0, 21, 2048);
    // Pass 1: middle 11 bits (20..10)
    k_topk_mblk_hist<<<grid, 256, 0, stream>>>(scores, d_args, d_hist, d_state, max_ctx, top_k, nkv_arg_idx, nkv_add, 1, 10, 2048, 0xFFE00000u);
    k_topk_mblk_reduce<<<B, 256, 0, stream>>>(d_args, d_hist, d_state, top_k, nkv_arg_idx, nkv_add, 1, 10, 2048);
    // Pass 2: bottom 10 bits (9..0)
    k_topk_mblk_hist<<<grid, 256, 0, stream>>>(scores, d_args, d_hist, d_state, max_ctx, top_k, nkv_arg_idx, nkv_add, 2,  0, 1024, 0xFFFFFC00u);
    k_topk_mblk_reduce<<<B, 256, 0, stream>>>(d_args, d_hist, d_state, top_k, nkv_arg_idx, nkv_add, 2,  0, 1024);
    // Count + prefix + deterministic ascending-i scatter
    k_topk_mblk_count<<<grid, 256, 0, stream>>>(scores, d_args, d_state, d_blk_gt, d_blk_eq, max_ctx, top_k, nkv_arg_idx, nkv_add);
    k_topk_mblk_prefix<<<B, 32, 0, stream>>>(d_args, d_blk_gt, d_blk_eq, d_gt_off, d_eq_off, top_k, nkv_arg_idx, nkv_add);
    k_topk_mblk_scatter<<<grid, 256, 0, stream>>>(scores, top_pos, d_args, d_state, d_blk_gt, d_blk_eq, d_gt_off, d_eq_off, max_ctx, top_k, nkv_arg_idx, nkv_add);
}


void launch_nope_mqa_decode_dev(
        const float * Q, const half * k_cache, const half * v_cache,
        const int32_t * d_step_args, float * out, int n_head_local, int d_head, cudaStream_t stream) {
    // Dense device-args path is only used while n_attend <= 2048 (enforced by indexer_top_k <= 2048).
    if (g_mqa_two_stage && d_head == 256 && n_head_local > 0 && n_head_local % 4 == 0 && n_head_local <= 16) {
        mqaf_launch(mqafArgs{Q, k_cache, v_cache, nullptr, d_step_args, out, n_head_local, 0, 0, 0, 0}, 1, 2048, stream);
        return;
    }
    k_nope_mqa_decode<<<n_head_local, 256, 0, stream>>>(Q, k_cache, v_cache, nullptr, d_step_args, out, d_head, 0);
}


void repack_q8_0_host(const BlockQ8_0 * src, uint4 * dst_qs2, uint16_t * dst_d, size_t n_blocks) {
    for (size_t i = 0; i < n_blocks; ++i) {
        dst_d[i] = src[i].d_f16;
        uint4 u0, u1;
        std::memcpy(&u0, src[i].qs, 16);
        std::memcpy(&u1, src[i].qs + 16, 16);
        dst_qs2[i * 2]     = u0;
        dst_qs2[i * 2 + 1] = u1;
    }
}

void launch_q8_0_repacked_gemv_f32(
        const uint4 * qs2, const uint16_t * d_f16, const float * x, float * y,
        int N, int K, float relu_clamp, bool accumulate, cudaStream_t stream) {
    const int blocks = (N + 15) / 16;
    const size_t smem = (size_t)(K >> 5) * sizeof(BlockQ8_1);
    k_q8_0_repacked_gemv_f32<<<blocks, 256, smem, stream>>>(qs2, d_f16, x, y, N, K, relu_clamp, accumulate);
}

void launch_q8_0_repacked_vocab_argmax(
        const uint4 * qs2, const uint16_t * d_f16, const float * x,
        float * block_vals, int32_t * block_ids, float * out_val, int32_t * out_id,
        int V_local, int K, int vocab_offset, cudaStream_t stream) {
    const int grid = 512;
    const size_t smem = (size_t)(K >> 5) * sizeof(BlockQ8_1);
    k_q8_0_repacked_vocab_argmax_stage1<<<grid, 256, smem, stream>>>(
        qs2, d_f16, x, block_vals, block_ids, V_local, K, vocab_offset);
    k_argmax_stage2<<<1, 256, 0, stream>>>(block_vals, block_ids, out_val, out_id, grid);
}

} // namespace fn::nemochonk
