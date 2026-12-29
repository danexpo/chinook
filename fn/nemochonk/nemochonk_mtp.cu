// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#include "nemochonk_kernels.cuh"
// Phase 3B: Fused Depth-3 MTP Speculative Decoding & Bit-Exact B=4 Trunk Verification Kernels (sm_70).

#include "fn/nemochonk/nemochonk_mtp.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace fn::nemochonk {

namespace {

// Use the shared P2P_SENTINEL_U32 (0x7FC0BEEF) from nemochonk_kernels.cuh. A local
// 0xDEADBEEF copy here made the verify4 greedy sync treat freshly initialised ring
// slots as already-arrived data.

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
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

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ void quantize_x_to_smem_q8_1(
        const float * __restrict__ x, BlockQ8_1 * __restrict__ s_qx,
        int nb, int warp, int lane, int n_warps) {
    for (int b = warp; b < nb; b += n_warps) {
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

// ---------------- 1. MTP Input Fusion & RMSNorm / Add ----------------

__global__ void k_mtp_enorm_hnorm_concat_dev(
        const BlockQ8_0 * __restrict__ tok_embd,
        const int32_t * __restrict__ d_mtp_args,
        const float * __restrict__ h_in,
        const float * __restrict__ enorm_w,
        const float * __restrict__ hnorm_w,
        float * __restrict__ eh_out,
        int D, float eps) {
    const int is_h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = D >> 5;
    const int32_t tok = d_mtp_args[0];

    float ss = 0.0f;
    float * dst = eh_out + (size_t) is_h * D;
    const float * nw = is_h ? hnorm_w : enorm_w;

    for (int i = tid; i < D; i += 256) {
        float v;
        if (is_h) {
            v = h_in[i];
        } else {
            const BlockQ8_0 & blk = tok_embd[(size_t) tok * nb + (i >> 5)];
            v = f16_bits_to_f32(blk.d_f16) * (float) blk.qs[i & 31];
        }
        dst[i] = v;
        ss += v * v;
    }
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
    for (int i = tid; i < D; i += 256) {
        dst[i] = dst[i] * inv * nw[i];
    }
}

__global__ void k_mtp_enorm_hnorm_concat_batch(
        const BlockQ8_0 * __restrict__ tok_embd,
        const int32_t * __restrict__ d_tokens,
        const float * __restrict__ pending_h,
        const float * __restrict__ h_trunk_batch,
        const float * __restrict__ enorm_w,
        const float * __restrict__ hnorm_w,
        float * __restrict__ eh_out_batch,
        int B, int D, float eps,
        const float * __restrict__ embd_f32) {
    const int is_h = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = D >> 5;
    const int32_t tok = d_tokens[b];
    const float * h_src = (b == 0) ? pending_h : (h_trunk_batch + (size_t)(b - 1) * D);

    float ss = 0.0f;
    float * dst = eh_out_batch + (size_t) b * (2 * D) + (size_t) is_h * D;
    const float * nw = is_h ? hnorm_w : enorm_w;

    for (int i = tid; i < D; i += 256) {
        float v;
        if (is_h) {
            v = h_src[i];
        } else if (embd_f32 != nullptr) {
            v = embd_f32[(size_t) b * D + i];
        } else {
            const BlockQ8_0 & blk = tok_embd[(size_t) tok * nb + (i >> 5)];
            v = f16_bits_to_f32(blk.d_f16) * (float) blk.qs[i & 31];
        }
        dst[i] = v;
        ss += v * v;
    }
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
    for (int i = tid; i < D; i += 256) {
        dst[i] = dst[i] * inv * nw[i];
    }
}

__global__ void k_rmsnorm_batch_f32(
        const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
        int B, int D, float eps) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float * xb = x + (size_t) b * D;
    float * ob = out + (size_t) b * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = xb[i];
        ss += v * v;
    }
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
    for (int i = tid; i < D; i += 256) {
        ob[i] = xb[i] * inv * w[i];
    }
}

__global__ void k_vec_add2_f32(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// ---------------- 2. Bit-Exact B=4 Repacked Q8_0 GEMM + Router + Vocab Argmax ----------------

__global__ void k_q8_0_repacked_gemm4_f32(
        const uint4 * __restrict__ qs2,
        const uint16_t * __restrict__ d_f16,
        const float * __restrict__ x_batch,
        float * __restrict__ y_batch,
        int N, int K, float relu_clamp, bool accumulate) {
    extern __shared__ BlockQ8_1 s_qx[]; // [4 * nb]
    const int nb = K >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        quantize_x_to_smem_q8_1(x_batch + (size_t) t * K, s_qx + t * nb, nb, warp, lane, 8);
    }
    __syncthreads();

    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const size_t base = (size_t) row * nb;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const size_t idx = base + b;
        const uint4 ua = __ldg(qs2 + idx * 2);
        const uint4 ub = __ldg(qs2 + idx * 2 + 1);
        const float dw = f16_bits_to_f32(__ldg(d_f16 + idx));

        #define GEMM4_TOK(tok, acc) do { \
            const BlockQ8_1 & qx = s_qx[(tok) * nb + b]; \
            int32_t id = 0; \
            id = __dp4a((int32_t) ua.x, qx.q_lo[0], id); \
            id = __dp4a((int32_t) ua.y, qx.q_lo[1], id); \
            id = __dp4a((int32_t) ua.z, qx.q_lo[2], id); \
            id = __dp4a((int32_t) ua.w, qx.q_lo[3], id); \
            id = __dp4a((int32_t) ub.x, qx.q_hi[0], id); \
            id = __dp4a((int32_t) ub.y, qx.q_hi[1], id); \
            id = __dp4a((int32_t) ub.z, qx.q_hi[2], id); \
            id = __dp4a((int32_t) ub.w, qx.q_hi[3], id); \
            (acc) = fmaf((float) id, dw * qx.d, (acc)); \
        } while (0)
        GEMM4_TOK(0, acc0);
        GEMM4_TOK(1, acc1);
        GEMM4_TOK(2, acc2);
        GEMM4_TOK(3, acc3);
        #undef GEMM4_TOK
    }
    acc0 = warp_sum(acc0); acc1 = warp_sum(acc1); acc2 = warp_sum(acc2); acc3 = warp_sum(acc3);

    if (lane == 0) {
        if (relu_clamp > 0.0f) {
            acc0 = soft_relu_sqr(acc0, relu_clamp);
            acc1 = soft_relu_sqr(acc1, relu_clamp);
            acc2 = soft_relu_sqr(acc2, relu_clamp);
            acc3 = soft_relu_sqr(acc3, relu_clamp);
        }
        if (accumulate) {
            y_batch[(size_t) 0 * N + row] += acc0;
            y_batch[(size_t) 1 * N + row] += acc1;
            y_batch[(size_t) 2 * N + row] += acc2;
            y_batch[(size_t) 3 * N + row] += acc3;
        } else {
            y_batch[(size_t) 0 * N + row] = acc0;
            y_batch[(size_t) 1 * N + row] = acc1;
            y_batch[(size_t) 2 * N + row] = acc2;
            y_batch[(size_t) 3 * N + row] = acc3;
        }
    }
}

__global__ void k_router_gemm4_f16(
        const half * __restrict__ W_gate_f16,
        const float * __restrict__ x_batch,
        float * __restrict__ logits_batch,
        int n_embd, int n_expert) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + warp;
    if (e >= n_expert) return;

    const uint4 * wp = (const uint4 *)(W_gate_f16 + (size_t) e * n_embd);
    const float4 * x0p = (const float4 *)(x_batch + (size_t) 0 * n_embd);
    const float4 * x1p = (const float4 *)(x_batch + (size_t) 1 * n_embd);
    const float4 * x2p = (const float4 *)(x_batch + (size_t) 2 * n_embd);
    const float4 * x3p = (const float4 *)(x_batch + (size_t) 3 * n_embd);
    const int n8 = n_embd >> 3;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        uint4 u = __ldg(wp + i);
        float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&u.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&u.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2 *>(&u.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2 *>(&u.w));

        #define ACC_TOK(xp, acc) do { \
            float4 v0 = __ldg((xp) + i * 2); \
            float4 v1 = __ldg((xp) + i * 2 + 1); \
            (acc) = fmaf(f0.x, v0.x, fmaf(f0.y, v0.y, (acc))); \
            (acc) = fmaf(f1.x, v0.z, fmaf(f1.y, v0.w, (acc))); \
            (acc) = fmaf(f2.x, v1.x, fmaf(f2.y, v1.y, (acc))); \
            (acc) = fmaf(f3.x, v1.z, fmaf(f3.y, v1.w, (acc))); \
        } while (0)
        ACC_TOK(x0p, a0);
        ACC_TOK(x1p, a1);
        ACC_TOK(x2p, a2);
        ACC_TOK(x3p, a3);
        #undef ACC_TOK
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (lane == 0) {
        logits_batch[(size_t) 0 * n_expert + e] = a0;
        logits_batch[(size_t) 1 * n_expert + e] = a1;
        logits_batch[(size_t) 2 * n_expert + e] = a2;
        logits_batch[(size_t) 3 * n_expert + e] = a3;
    }
}

__global__ void k_q8_0_repacked_vocab_argmax4_stage1(
        const uint4 * __restrict__ qs2,
        const uint16_t * __restrict__ d_f16,
        const float * __restrict__ x_batch,
        float * __restrict__ block_vals,
        int32_t * __restrict__ block_ids,
        int V_local, int K, int vocab_offset) {
    extern __shared__ BlockQ8_1 s_qx[]; // [4 * nb]
    const int nb = K >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        quantize_x_to_smem_q8_1(x_batch + (size_t) t * K, s_qx + t * nb, nb, warp, lane, 8);
    }
    __syncthreads();

    float bv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    int32_t bi[4] = {0, 0, 0, 0};

    for (int row = blockIdx.x * 8 + warp; row < V_local; row += gridDim.x * 8) {
        const size_t base = (size_t) row * nb;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const size_t idx = base + b;
            const uint4 ua = __ldg(qs2 + idx * 2);
            const uint4 ub = __ldg(qs2 + idx * 2 + 1);
            const float dw = f16_bits_to_f32(__ldg(d_f16 + idx));
            #define DO_DP4A(tok, acc) do { \
                const BlockQ8_1 & qx = s_qx[(tok) * nb + b]; \
                int32_t id = 0; \
                id = __dp4a((int32_t) ua.x, qx.q_lo[0], id); \
                id = __dp4a((int32_t) ua.y, qx.q_lo[1], id); \
                id = __dp4a((int32_t) ua.z, qx.q_lo[2], id); \
                id = __dp4a((int32_t) ua.w, qx.q_lo[3], id); \
                id = __dp4a((int32_t) ub.x, qx.q_hi[0], id); \
                id = __dp4a((int32_t) ub.y, qx.q_hi[1], id); \
                id = __dp4a((int32_t) ub.z, qx.q_hi[2], id); \
                id = __dp4a((int32_t) ub.w, qx.q_hi[3], id); \
                (acc) = fmaf((float) id, dw * qx.d, (acc)); \
            } while (0)
            DO_DP4A(0, acc0);
            DO_DP4A(1, acc1);
            DO_DP4A(2, acc2);
            DO_DP4A(3, acc3);
            #undef DO_DP4A
        }
        acc0 = warp_sum(acc0); acc1 = warp_sum(acc1); acc2 = warp_sum(acc2); acc3 = warp_sum(acc3);
        if (lane == 0) {
            const int32_t gid = row + vocab_offset;
            if (acc0 > bv[0] || (acc0 == bv[0] && gid < bi[0])) { bv[0] = acc0; bi[0] = gid; }
            if (acc1 > bv[1] || (acc1 == bv[1] && gid < bi[1])) { bv[1] = acc1; bi[1] = gid; }
            if (acc2 > bv[2] || (acc2 == bv[2] && gid < bi[2])) { bv[2] = acc2; bi[2] = gid; }
            if (acc3 > bv[3] || (acc3 == bv[3] && gid < bi[3])) { bv[3] = acc3; bi[3] = gid; }
        }
    }

    __shared__ float s_v[4][8];
    __shared__ int32_t s_i[4][8];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) { s_v[t][warp] = bv[t]; s_i[t][warp] = bi[t]; }
    }
    __syncthreads();
    if (warp < 4 && lane == 0) {
        float best_v = -1e38f;
        int32_t best_i = 0x7FFFFFFF;
        for (int w = 0; w < 8; ++w) {
            float v = s_v[warp][w];
            int32_t id = s_i[warp][w];
            if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
        }
        block_vals[(size_t) warp * gridDim.x + blockIdx.x] = best_v;
        block_ids[(size_t) warp * gridDim.x + blockIdx.x]  = best_i;
    }
}

__global__ void k_argmax4_stage2(
        const float * __restrict__ block_vals,
        const int32_t * __restrict__ block_ids,
        float * __restrict__ out_vals,
        int32_t * __restrict__ out_ids,
        int n_blocks) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float bv = -1e38f;
    int32_t bi = 0x7FFFFFFF;
    const float * vp = block_vals + (size_t) t * n_blocks;
    const int32_t * ip = block_ids + (size_t) t * n_blocks;
    for (int i = tid; i < n_blocks; i += 256) {
        float v = vp[i];
        int32_t id = ip[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float best_v = -1e38f;
        int32_t best_i = 0x7FFFFFFF;
        for (int w = 0; w < 8; ++w) {
            if (sv[w] > best_v || (sv[w] == best_v && si[w] < best_i)) { best_v = sv[w]; best_i = si[w]; }
        }
        out_vals[t] = best_v;
        out_ids[t]  = best_i;
    }
}

// ---------------- 3. Bit-Exact B=4 GDP Verify + Per-Step Snapshots ----------------

__global__ void k_gdp_conv4_silu_verify4(
        const float * __restrict__ proj_batch,
        float * __restrict__ conv_state,
        float * __restrict__ conv_snaps,
        const float * __restrict__ conv_w,
        float * __restrict__ mixed_batch,
        int channels, int proj_stride) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float s0 = conv_state[c * 3 + 0];
    float s1 = conv_state[c * 3 + 1];
    float s2 = conv_state[c * 3 + 2];
    const float w0 = conv_w[c * 4 + 0];
    const float w1 = conv_w[c * 4 + 1];
    const float w2 = conv_w[c * 4 + 2];
    const float w3 = conv_w[c * 4 + 3];
    const size_t snap_stride = (size_t) channels * 3;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        float x = proj_batch[(size_t) t * proj_stride + c];
        float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
        mixed_batch[(size_t) t * channels + c] = silu_f32(acc);
        s0 = s1; s1 = s2; s2 = x;
        if (t < 3) {
            float * sp = conv_snaps + (size_t) t * snap_stride + c * 3;
            sp[0] = s0; sp[1] = s1; sp[2] = s2;
        }
    }
    conv_state[c * 3 + 0] = s0;
    conv_state[c * 3 + 1] = s1;
    conv_state[c * 3 + 2] = s2;
}

__global__ void k_gdp_householder3_verify4(
        const float * __restrict__ mixed_batch,
        const float * __restrict__ proj_batch,
        const float * __restrict__ dt_bias,
        const float * __restrict__ ssm_a,
        const float * __restrict__ ssm_norm,
        float * __restrict__ ssm_state,
        float * __restrict__ ssm_snaps,
        float * __restrict__ out_batch,
        int n_heads, float rms_eps) {
    constexpr int D_K = 128;
    constexpr int D_V = 64;
    constexpr int R = 3;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_base = warp * 8;
    const int channels = n_heads * (D_K + R * (D_K + D_V));

    const size_t head_elems = (size_t) D_V * D_K;
    const size_t snap_stride = (size_t) n_heads * head_elems;
    float * S = ssm_state + (size_t) h * head_elems;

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

    for (int t = 0; t < 4; ++t) {
        const float * mx = mixed_batch + (size_t) t * channels;
        const float * pr = proj_batch + (size_t) t * proj_stride;
        const float * gate_t  = pr + gate_off + h * D_V;
        const float * alpha_t = pr + alpha_off;
        const float * beta_t  = pr + beta_off;

        constexpr float Q_SCALE = 0.08838834764831844f;
        if (warp == 0) {
            float4 qv = *(const float4 *)(mx + q_off + lane * 4);
            float n2 = warp_sum(qv.x*qv.x + qv.y*qv.y + qv.z*qv.z + qv.w*qv.w);
            float iq = rsqrtf(__shfl_sync(0xFFFFFFFFu, n2, 0) + 1e-6f);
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
        } else if (warp == 5 && lane == 0) {
            float g = softplus_f32(alpha_t[h] + dt_h) * a_h;
            s_decay = expf(g);
            for (int r = 0; r < R; ++r) s_beta[r] = 1.0f / (1.0f + expf(-beta_t[r * n_heads + h]));
        }
        __syncthreads();

        const float dec = s_decay;
        #pragma unroll
        for (int vi = 0; vi < 8; ++vi) {
            s_reg[vi][0] *= dec; s_reg[vi][1] *= dec; s_reg[vi][2] *= dec; s_reg[vi][3] *= dec;
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float4 kv = *(const float4 *)(s_k[r] + lane * 4);
            float br = s_beta[r];
            #pragma unroll
            for (int vi = 0; vi < 8; ++vi) {
                float dot = fmaf(s_reg[vi][0], kv.x, fmaf(s_reg[vi][1], kv.y, fmaf(s_reg[vi][2], kv.z, s_reg[vi][3] * kv.w)));
                dot = warp_sum(dot);
                float delta = (s_v[r][v_base + vi] - __shfl_sync(0xFFFFFFFFu, dot, 0)) * br;
                s_reg[vi][0] = fmaf(delta, kv.x, s_reg[vi][0]);
                s_reg[vi][1] = fmaf(delta, kv.y, s_reg[vi][1]);
                s_reg[vi][2] = fmaf(delta, kv.z, s_reg[vi][2]);
                s_reg[vi][3] = fmaf(delta, kv.w, s_reg[vi][3]);
            }
        }

        float * snap_h = (t < 3) ? (ssm_snaps + (size_t) t * snap_stride + (size_t) h * head_elems) : nullptr;
        float4 qv = *(const float4 *)(s_q + lane * 4);
        #pragma unroll
        for (int vi = 0; vi < 8; ++vi) {
            if (snap_h != nullptr) {
                float4 * row4 = (float4 *)(snap_h + (v_base + vi) * D_K);
                row4[lane] = make_float4(s_reg[vi][0], s_reg[vi][1], s_reg[vi][2], s_reg[vi][3]);
            }
            float dot = fmaf(s_reg[vi][0], qv.x, fmaf(s_reg[vi][1], qv.y, fmaf(s_reg[vi][2], qv.z, s_reg[vi][3] * qv.w)));
            dot = warp_sum(dot);
            if (lane == 0) {
                int j = v_base + vi;
                s_y[j] = (dot * Q_SCALE) * silu_f32(gate_t[j]);
            }
        }
        __syncthreads();

        if (warp == 0) {
            float y0 = s_y[lane], y1 = s_y[lane + 32];
            float sq = warp_sum(y0 * y0 + y1 * y1);
            if (lane == 0) s_red[0] = rsqrtf(sq * (1.0f / (float) D_V) + rms_eps);
            __syncwarp();
            float inv = s_red[0];
            float * out_t = out_batch + (size_t) t * (n_heads * D_V) + h * D_V;
            out_t[lane]      = y0 * inv * ssm_norm[h * D_V + lane];
            out_t[lane + 32] = y1 * inv * ssm_norm[h * D_V + lane + 32];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int vi = 0; vi < 8; ++vi) {
        float4 * row4 = (float4 *)(S + (v_base + vi) * D_K);
        row4[lane] = make_float4(s_reg[vi][0], s_reg[vi][1], s_reg[vi][2], s_reg[vi][3]);
    }
}

// ---------------- 4. Graph-Capturable B=4 Embed, KV Append, Dense & Sparse DSA ----------------

__global__ void k_q8_0_embed_lookup4_dev(
        const BlockQ8_0 * __restrict__ tok_embd,
        const int32_t * __restrict__ d_verify_args,
        float * __restrict__ out_batch, int D) {
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= 4 || i >= D) return;
    const int32_t tok = d_verify_args[b];
    const int nb = D >> 5;
    const BlockQ8_0 & blk = tok_embd[(size_t) tok * nb + (i >> 5)];
    out_batch[(size_t) b * D + i] = f16_bits_to_f32(blk.d_f16) * (float) blk.qs[i & 31];
}

__global__ void k_kv_cache_append4_f16_dev(
        const float * __restrict__ dsa_proj_batch,
        const float * __restrict__ idx_k_batch,
        half * __restrict__ k_cache, half * __restrict__ v_cache, half * __restrict__ idx_k_cache,
        const int32_t * __restrict__ d_verify_args,
        int n_head_local, int d_head, int d_idx) {
    const int b = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= 4) return;
    const int pos = d_verify_args[4] + b;
    const int q_dim = n_head_local * d_head;
    const int q_stride = q_dim + 2 * d_head + d_idx;
    const float * row = dsa_proj_batch + (size_t) b * q_stride;
    if (i < d_head) {
        k_cache[(size_t) pos * d_head + i] = __float2half(row[q_dim + i]);
        v_cache[(size_t) pos * d_head + i] = __float2half(row[q_dim + d_head + i]);
    }
    if (i < d_idx) {
        idx_k_cache[(size_t) pos * d_idx + i] = __float2half(idx_k_batch[(size_t) b * d_idx + i]);
    }
}

__global__ void k_nope_mqa_verify4_dense_dev(
        const float * __restrict__ dsa_proj_batch,
        const half * __restrict__ k_cache,
        const half * __restrict__ v_cache,
        const int32_t * __restrict__ d_verify_args,
        float * __restrict__ out_batch,
        int n_head_local, int d_head) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int n_attend = d_verify_args[4] + b + 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float) d_head);
    const int q_stride = n_head_local * 256 + 640;

    const float * qp = dsa_proj_batch + (size_t) b * q_stride + (size_t) h * 256;
    float4 q0 = __ldg((const float4 *)(qp + lane * 8));
    float4 q1 = __ldg((const float4 *)(qp + lane * 8 + 4));
    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;

    float o[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i = -1e38f;
    float l_i = 0.0f;

    for (int pos = warp; pos < n_attend; pos += 8) {
        const uint4 ku = __ldg((const uint4 *)(k_cache + (size_t) pos * 256 + lane * 8));
        const uint4 vu = __ldg((const uint4 *)(v_cache + (size_t) pos * 256 + lane * 8));
        float2 k0 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));
        float2 k2 = __half22float2(*reinterpret_cast<const half2 *>(&ku.z));
        float2 k3 = __half22float2(*reinterpret_cast<const half2 *>(&ku.w));
        float dot = __fmul_rn(q0.x, k0.x);
        dot = __fmaf_rn(q0.y, k0.y, dot); dot = __fmaf_rn(q0.z, k1.x, dot); dot = __fmaf_rn(q0.w, k1.y, dot);
        dot = __fmaf_rn(q1.x, k2.x, dot); dot = __fmaf_rn(q1.y, k2.y, dot); dot = __fmaf_rn(q1.z, k3.x, dot);
        dot = __fmaf_rn(q1.w, k3.y, dot);
        dot = warp_sum(dot);
        float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float pv = expf(sc - m_new);
        l_i = l_i * alpha + pv;
        m_i = m_new;
        float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vu.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vu.y));
        float2 v2 = __half22float2(*reinterpret_cast<const half2 *>(&vu.z));
        float2 v3 = __half22float2(*reinterpret_cast<const half2 *>(&vu.w));
        o[0] = __fmaf_rn(o[0], alpha, __fmul_rn(pv, v0.x)); o[1] = __fmaf_rn(o[1], alpha, __fmul_rn(pv, v0.y));
        o[2] = __fmaf_rn(o[2], alpha, __fmul_rn(pv, v1.x)); o[3] = __fmaf_rn(o[3], alpha, __fmul_rn(pv, v1.y));
        o[4] = __fmaf_rn(o[4], alpha, __fmul_rn(pv, v2.x)); o[5] = __fmaf_rn(o[5], alpha, __fmul_rn(pv, v2.y));
        o[6] = __fmaf_rn(o[6], alpha, __fmul_rn(pv, v3.x)); o[7] = __fmaf_rn(o[7], alpha, __fmul_rn(pv, v3.y));
    }

    __shared__ float s_m[8], s_l[8], s_o[8][256];
    if (lane == 0) { s_m[warp] = m_i; s_l[warp] = l_i; }
    #pragma unroll
    for (int g = 0; g < 8; ++g) s_o[warp][lane * 8 + g] = o[g];
    __syncthreads();
    float m_max = -1e38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);
    float l_tot = 0.0f, o_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            float sc = expf(s_m[w] - m_max);
            l_tot = __fmaf_rn(s_l[w], sc, l_tot);
            o_tot = __fmaf_rn(s_o[w][tid], sc, o_tot);
        }
    }
    out_batch[(size_t) b * (n_head_local * 256) + (size_t) h * 256 + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

// Chinook-inspired fused B=4 multi-query vectorized LDG.64 Lightning Indexer:
// reads idx_k_cache ONCE for all 4 verify tokens (4x less HBM traffic, bit-exact with k_lightning_indexer_scores_dev!)
__global__ void k_idx_scores4_dev(
        const float * __restrict__ idx_q_batch,
        const float * __restrict__ idx_w_batch,
        const half * __restrict__ idx_k_cache,
        float * __restrict__ scores_batch,
        const int32_t * __restrict__ d_verify_args,
        int n_idx_heads, int d_idx, int max_ctx) {
    const int pos0 = d_verify_args[4];
    const int max_pos = pos0 + 3;
    const int t0 = blockIdx.x * 8;
    if (t0 > max_pos) return;

    __shared__ float s_q[4][512];
    __shared__ float s_w[4][4];
    const int tid = threadIdx.x;
    const float w_scale = rsqrtf((float)(n_idx_heads * d_idx));
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float * qb = idx_q_batch + (size_t) b * 512;
        s_q[b][tid]       = qb[tid];
        s_q[b][tid + 256] = qb[tid + 256];
    }
    if (tid < 16) {
        const int b = tid >> 2;
        const int h = tid & 3;
        s_w[b][h] = idx_w_batch[(size_t) b * 4 + h] * w_scale;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int t = t0 + warp; t <= max_pos; t += gridDim.x * 8) {
        const half * kt = idx_k_cache + (size_t) t * d_idx;
        const uint2 ku = __ldg((const uint2 *)(kt + lane * 4));
        const float2 k01 = __half22float2(*reinterpret_cast<const half2 *>(&ku.x));
        const float2 k23 = __half22float2(*reinterpret_cast<const half2 *>(&ku.y));

        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (t <= pos0 + b) {
                float total = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float * qh = s_q[b] + h * 128 + lane * 4;
                    float dot = __fmul_rn(qh[0], k01.x);
                    dot = __fmaf_rn(qh[1], k01.y, dot);
                    dot = __fmaf_rn(qh[2], k23.x, dot);
                    dot = __fmaf_rn(qh[3], k23.y, dot);
                    dot = warp_sum(dot);
                    if (lane == 0) total = __fmaf_rn(fmaxf(dot, 0.0f), s_w[b][h], total);
                }
                if (lane == 0) scores_batch[(size_t) b * max_ctx + t] = total;
            }
        }
    }
}

__global__ void k_idx_topk4_dev(
        const float * __restrict__ scores_batch,
        int32_t * __restrict__ topk_batch,
        const int32_t * __restrict__ d_verify_args,
        int top_k, int max_ctx) {
    const int b = blockIdx.x;
    const int n_kv = d_verify_args[4] + b + 1;
    if (n_kv <= top_k) return;

    const float * scores = scores_batch + (size_t) b * max_ctx;
    int32_t * top_pos = topk_batch + (size_t) b * top_k;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t  s_rem, s_out_cnt;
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
            for (int bin = 255; bin >= 0; --bin) {
                int32_t c = (int32_t) s_hist[bin];
                if (acc + c >= s_rem) { s_prefix = pref | ((uint32_t) bin << shift); s_rem -= acc; break; }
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

__global__ void k_nope_mqa_verify4_sparse_dev(
        const float * __restrict__ dsa_proj_batch,
        const half * __restrict__ k_cache,
        const half * __restrict__ v_cache,
        const int32_t * __restrict__ topk_batch,
        const int32_t * __restrict__ d_verify_args,
        float * __restrict__ out_batch,
        int n_head_local, int d_head, int top_k) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int n_kv = d_verify_args[4] + b + 1;
    const bool use_topk = (n_kv > top_k);
    const int n_attend = use_topk ? top_k : n_kv;
    const int32_t * top_pos = use_topk ? (topk_batch + (size_t) b * top_k) : nullptr;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale = rsqrtf((float) d_head);
    const int q_stride = n_head_local * 256 + 640;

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
        float dot = __fmul_rn(q0.x, k0.x);
        dot = __fmaf_rn(q0.y, k0.y, dot); dot = __fmaf_rn(q0.z, k1.x, dot); dot = __fmaf_rn(q0.w, k1.y, dot);
        dot = __fmaf_rn(q1.x, k2.x, dot); dot = __fmaf_rn(q1.y, k2.y, dot); dot = __fmaf_rn(q1.z, k3.x, dot);
        dot = __fmaf_rn(q1.w, k3.y, dot);
        dot = warp_sum(dot);
        float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float m_new = fmaxf(m_i, sc);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float pv = expf(sc - m_new);
        l_i = l_i * alpha + pv;
        m_i = m_new;
        float2 v0 = __half22float2(*reinterpret_cast<const half2 *>(&vu.x));
        float2 v1 = __half22float2(*reinterpret_cast<const half2 *>(&vu.y));
        float2 v2 = __half22float2(*reinterpret_cast<const half2 *>(&vu.z));
        float2 v3 = __half22float2(*reinterpret_cast<const half2 *>(&vu.w));
        o[0] = __fmaf_rn(o[0], alpha, __fmul_rn(pv, v0.x)); o[1] = __fmaf_rn(o[1], alpha, __fmul_rn(pv, v0.y));
        o[2] = __fmaf_rn(o[2], alpha, __fmul_rn(pv, v1.x)); o[3] = __fmaf_rn(o[3], alpha, __fmul_rn(pv, v1.y));
        o[4] = __fmaf_rn(o[4], alpha, __fmul_rn(pv, v2.x)); o[5] = __fmaf_rn(o[5], alpha, __fmul_rn(pv, v2.y));
        o[6] = __fmaf_rn(o[6], alpha, __fmul_rn(pv, v3.x)); o[7] = __fmaf_rn(o[7], alpha, __fmul_rn(pv, v3.y));
    }

    __shared__ float s_m[8], s_l[8], s_o[8][256];
    if (lane == 0) { s_m[warp] = m_i; s_l[warp] = l_i; }
    #pragma unroll
    for (int g = 0; g < 8; ++g) s_o[warp][lane * 8 + g] = o[g];
    __syncthreads();
    float m_max = -1e38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);
    float l_tot = 0.0f, o_tot = 0.0f;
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

// ---------------- 5. 4-Token P2P Greedy Sync ----------------
__global__ void k_p2p_greedy_sync4(
        float * __restrict__ local_vals,
        int32_t * __restrict__ local_ids,
        uint32_t * __restrict__ peer_recv_slot,
        volatile uint32_t * __restrict__ own_recv_slot) {
    const int t = threadIdx.x;
    if (t >= 4) return;
    float mv = local_vals[t];
    int32_t mi = local_ids[t];
    uint32_t vb = __float_as_uint(mv);
    if (vb == P2P_SENTINEL_U32) vb = 0x7FC00000u;
    uint32_t ib = (uint32_t) mi;
    if (ib == P2P_SENTINEL_U32) ib = 0u;

#ifdef FNFL_HIP
    fnfl_hip_store_u32_coherent(&peer_recv_slot[t * 2 + 0], vb);
    fnfl_hip_store_u32_coherent(&peer_recv_slot[t * 2 + 1], ib);

    uint32_t pvb, pib;
    const uint32_t * own0 = const_cast<const uint32_t *>(own_recv_slot + t * 2 + 0);
    const uint32_t * own1 = const_cast<const uint32_t *>(own_recv_slot + t * 2 + 1);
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
    fnfl_hip_store_u32_coherent(const_cast<uint32_t *>(own_recv_slot + t * 2 + 0), P2P_SENTINEL_U32);
    fnfl_hip_store_u32_coherent(const_cast<uint32_t *>(own_recv_slot + t * 2 + 1), P2P_SENTINEL_U32);
#else
    peer_recv_slot[t * 2 + 0] = vb;
    peer_recv_slot[t * 2 + 1] = ib;

    uint32_t pvb, pib;
    do { pvb = own_recv_slot[t * 2 + 0]; } while (pvb == P2P_SENTINEL_U32);
    do { pib = own_recv_slot[t * 2 + 1]; } while (pib == P2P_SENTINEL_U32);
    own_recv_slot[t * 2 + 0] = P2P_SENTINEL_U32;
    own_recv_slot[t * 2 + 1] = P2P_SENTINEL_U32;
#endif

    float pv = __uint_as_float(pvb);
    int32_t pi = (int32_t) pib;
    if (pv > mv || (pv == mv && pi < mi)) {
        local_vals[t] = pv;
        local_ids[t]  = pi;
    }
}

} // namespace

// ---------------- Launchers ----------------

void launch_mtp_enorm_hnorm_concat_dev(
        const BlockQ8_0 * tok_embd, const int32_t * d_mtp_args, const float * h_in,
        const float * enorm_w, const float * hnorm_w, float * eh_out,
        int D, float rms_eps, cudaStream_t stream) {
    k_mtp_enorm_hnorm_concat_dev<<<2, 256, 0, stream>>>(
        tok_embd, d_mtp_args, h_in, enorm_w, hnorm_w, eh_out, D, rms_eps);
}

void launch_mtp_enorm_hnorm_concat_batch(
        const BlockQ8_0 * tok_embd, const int32_t * d_tokens,
        const float * pending_h, const float * h_trunk_batch,
        const float * enorm_w, const float * hnorm_w, float * eh_out_batch,
        int B, int D, float rms_eps, cudaStream_t stream,
        const float * embd_f32) {
    k_mtp_enorm_hnorm_concat_batch<<<dim3(2, B), 256, 0, stream>>>(
        tok_embd, d_tokens, pending_h, h_trunk_batch, enorm_w, hnorm_w, eh_out_batch, B, D, rms_eps, embd_f32);
}

void launch_rmsnorm_batch_f32(
        const float * x, const float * w, float * out, int B, int D, float rms_eps, cudaStream_t stream) {
    k_rmsnorm_batch_f32<<<B, 256, 0, stream>>>(x, w, out, B, D, rms_eps);
}

void launch_vec_add2_f32(
        const float * a, const float * b, float * out, int64_t n, cudaStream_t stream) {
    k_vec_add2_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(a, b, out, n);
}

void launch_q8_0_repacked_gemm4_f32(
        const uint4 * qs2, const uint16_t * d_f16,
        const float * x_batch, float * y_batch,
        int N, int K, float relu_clamp, bool accumulate, cudaStream_t stream) {
    const int blocks = (N + 7) / 8;
    const size_t smem = (size_t) 4 * (K >> 5) * sizeof(BlockQ8_1);
    k_q8_0_repacked_gemm4_f32<<<blocks, 256, smem, stream>>>(
        qs2, d_f16, x_batch, y_batch, N, K, relu_clamp, accumulate);
}

void launch_router_topk_batch(
    const float * logits, const float * bias,
    int32_t * topk_ids, float * topk_w,
    int B, int n_expert, int top_k, float weights_scale, bool router_bias_on_logits, cudaStream_t stream);

void launch_moe_route4_f16(
        const half * W_gate_f16, const float * x_batch, const float * bias,
        float * logits_batch, int32_t * topk_ids_batch, float * topk_w_batch,
        int D, int n_expert, int top_k, float weights_scale, bool router_bias_on_logits,
        cudaStream_t stream) {
    k_router_gemm4_f16<<<(n_expert + 7) / 8, 256, 0, stream>>>(
        W_gate_f16, x_batch, logits_batch, D, n_expert);
    launch_router_topk_batch(logits_batch, bias, topk_ids_batch, topk_w_batch,
                             4, n_expert, top_k, weights_scale, router_bias_on_logits, stream);
}

void launch_q8_0_repacked_vocab_argmax4(
        const uint4 * qs2, const uint16_t * d_f16, const float * x_batch,
        float * block_vals, int32_t * block_ids, float * out_vals, int32_t * out_ids,
        int V_local, int K, int vocab_offset, cudaStream_t stream) {
    const int grid = 512;
    const size_t smem = (size_t) 4 * (K >> 5) * sizeof(BlockQ8_1);
    k_q8_0_repacked_vocab_argmax4_stage1<<<grid, 256, smem, stream>>>(
        qs2, d_f16, x_batch, block_vals, block_ids, V_local, K, vocab_offset);
    k_argmax4_stage2<<<4, 256, 0, stream>>>(block_vals, block_ids, out_vals, out_ids, grid);
}

void launch_gdp_verify4_f32(
        const float * proj_batch, float * conv_state, float * conv_snaps,
        const float * conv_w, float * mixed_batch,
        const float * dt_bias, const float * ssm_a, const float * ssm_norm,
        float * ssm_state, float * ssm_snaps, float * out_batch,
        int n_heads, float rms_eps, cudaStream_t stream) {
    const int channels = n_heads * (128 + 3 * (128 + 64));
    const int proj_stride = n_heads * (128 + 3 * (128 + 64) + 64 + 1 + 3);
    k_gdp_conv4_silu_verify4<<<(channels + 255) / 256, 256, 0, stream>>>(
        proj_batch, conv_state, conv_snaps, conv_w, mixed_batch, channels, proj_stride);
    k_gdp_householder3_verify4<<<n_heads, 256, 0, stream>>>(
        mixed_batch, proj_batch, dt_bias, ssm_a, ssm_norm, ssm_state, ssm_snaps, out_batch, n_heads, rms_eps);
}

void launch_gdp_commit_snapshot(
        const float * conv_snaps, float * conv_state,
        const float * ssm_snaps,  float * ssm_state,
        int accept_idx, int conv_floats, int ssm_floats, cudaStream_t stream) {
    if (accept_idx < 0 || accept_idx >= 3) return;
    cudaMemcpyAsync(conv_state, conv_snaps + (size_t) accept_idx * conv_floats,
                    (size_t) conv_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(ssm_state,  ssm_snaps  + (size_t) accept_idx * ssm_floats,
                    (size_t) ssm_floats  * sizeof(float), cudaMemcpyDeviceToDevice, stream);
}

void launch_q8_0_embed_lookup4_dev(
        const BlockQ8_0 * tok_embd, const int32_t * d_verify_args, float * out_batch, int D, cudaStream_t stream) {
    k_q8_0_embed_lookup4_dev<<<dim3((D + 255) / 256, 4), 256, 0, stream>>>(tok_embd, d_verify_args, out_batch, D);
}

void launch_kv_cache_append4_f16_dev(
        const float * dsa_proj_batch, const float * idx_k_batch,
        half * k_cache, half * v_cache, half * idx_k_cache,
        const int32_t * d_verify_args, int d_head, int d_idx, cudaStream_t stream, int n_head_local) {
    const int n = (d_head > d_idx) ? d_head : d_idx;
    k_kv_cache_append4_f16_dev<<<dim3((n + 255) / 256, 4), 256, 0, stream>>>(
        dsa_proj_batch, idx_k_batch, k_cache, v_cache, idx_k_cache, d_verify_args, n_head_local, d_head, d_idx);
}


// Two-stage bit-exact MQA decode: stage 1 computes every attention score in parallel
// across the GPU; stage 2 runs the original per-stripe online softmax in the same order.
// Per-device scratch: callers must issue these launches on a single stream per device.
__device__ float g_mqav_scores[4 * 16 * 2048];

struct mqavArgs {
    const float * Q; const half * k_cache; const half * v_cache;
    const int32_t * top_pos; const int32_t * d_args; float * out;
    int n_head; int q_stride; int n_attend_arg; int mode; int top_k;
};
__device__ __forceinline__ void mqav_range(const mqavArgs & a, int b, int & n_attend, const int32_t * & tp) {
    if (a.mode == 0) { n_attend = a.d_args ? (a.d_args[1] + 1) : a.n_attend_arg; tp = a.top_pos; }
    else if (a.mode == 1) { n_attend = a.d_args[4] + b + 1; tp = nullptr; }
    else { int n_kv = a.d_args[4] + b + 1; bool u = n_kv > a.top_k; n_attend = u ? a.top_k : n_kv; tp = u ? a.top_pos + (size_t) b * a.top_k : nullptr; }
}
__global__ void k_mqav_score(mqavArgs a) {
    const int b = blockIdx.z;
    const int h0 = blockIdx.y * 4;
    int n_attend; const int32_t * tp; mqav_range(a, b, n_attend, tp);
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
        if (lane == 0) g_mqav_scores[((size_t) b * 16 + h) * 2048 + idx] = dot;
    }
}
__global__ void k_mqav_accum(mqavArgs a) {
    const int h = blockIdx.x, b = blockIdx.y;
    int n_attend; const int32_t * tp; mqav_range(a, b, n_attend, tp);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float s_sc[2048];
    __shared__ int32_t s_pos[2048];
    const float * sc = g_mqav_scores + ((size_t) b * 16 + h) * 2048;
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
            if (a.mode == 2) { l_tot += s_l[w] * f; o_tot += s_o[w][tid] * f; } else { l_tot = __fmaf_rn(s_l[w], f, l_tot); o_tot = __fmaf_rn(s_o[w][tid], f, o_tot); }
        }
    }
    a.out[(size_t) b * (a.n_head * 256) + (size_t) h * 256 + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}
static void mqav_launch(mqavArgs a, int B, int max_att, cudaStream_t stream) {
    k_mqav_score<<<dim3((max_att + 7) / 8, a.n_head / 4, B), 256, 0, stream>>>(a);
    k_mqav_accum<<<dim3(a.n_head, B), 256, 0, stream>>>(a);
}

void launch_nope_mqa_verify4_dense_dev(
        const float * dsa_proj_batch, const half * k_cache, const half * v_cache,
        const int32_t * d_verify_args, float * out_batch, int n_head_local, int d_head, cudaStream_t stream) {
    // Dense device-args path is only used while n_attend <= 2048 (enforced by indexer_top_k <= 2048).
    if (nemochonk_get_mqa_two_stage() && d_head == 256 && n_head_local > 0 && n_head_local % 4 == 0 && n_head_local <= 16) {
        const int q_stride = n_head_local * 256 + 640;
        mqav_launch(mqavArgs{dsa_proj_batch, k_cache, v_cache, nullptr, d_verify_args, out_batch, n_head_local, q_stride, 0, 1, 0}, 4, 2048, stream);
        return;
    }
    k_nope_mqa_verify4_dense_dev<<<dim3(n_head_local, 4), 256, 0, stream>>>(
        dsa_proj_batch, k_cache, v_cache, d_verify_args, out_batch, n_head_local, d_head);
}

void launch_idx_scores_topk4_dev(
        const float * idx_q_batch, const float * idx_w_batch,
        const half * idx_k_cache, float * scores_batch, int32_t * topk_batch,
        uint32_t * d_topk_scratch, const int32_t * d_verify_args,
        int n_idx_heads, int d_idx, int top_k, int max_ctx, cudaStream_t stream) {
    int nbk = (max_ctx + 7) / 8;
    if (nbk > 1024) nbk = 1024;
    k_idx_scores4_dev<<<nbk, 256, 0, stream>>>(
        idx_q_batch, idx_w_batch, idx_k_cache, scores_batch, d_verify_args, n_idx_heads, d_idx, max_ctx);
    launch_indexer_topk_mblk_dev(scores_batch, topk_batch, d_verify_args, d_topk_scratch, 4, max_ctx, top_k, 4, 1, stream);
}

void launch_nope_mqa_verify4_sparse_dev(
        const float * dsa_proj_batch, const half * k_cache, const half * v_cache,
        const int32_t * topk_batch, const int32_t * d_verify_args,
        float * out_batch, int n_head_local, int d_head, int top_k, cudaStream_t stream) {
    if (nemochonk_get_mqa_two_stage() && d_head == 256 && n_head_local > 0 && n_head_local % 4 == 0 && n_head_local <= 16 && top_k > 0 && top_k <= 2048) {
        const int q_stride = n_head_local * 256 + 640;
        mqav_launch(mqavArgs{dsa_proj_batch, k_cache, v_cache, topk_batch, d_verify_args, out_batch, n_head_local, q_stride, 0, 2, top_k}, 4, top_k, stream);
        return;
    }
    k_nope_mqa_verify4_sparse_dev<<<dim3(n_head_local, 4), 256, 0, stream>>>(
        dsa_proj_batch, k_cache, v_cache, topk_batch, d_verify_args, out_batch, n_head_local, d_head, top_k);
}

void launch_dsa_verify4_sparse_dev(
        const float * dsa_proj_batch, const float * idx_q_batch, const float * idx_w_batch,
        const half * k_cache, const half * v_cache, const half * idx_k_cache,
        float * scores_batch, int32_t * topk_batch, uint32_t * d_topk_scratch, const int32_t * d_verify_args,
        float * out_batch, int n_head_local, int d_head, int n_idx_heads, int d_idx, int top_k, int max_ctx,
        cudaStream_t stream) {
    launch_idx_scores_topk4_dev(
        idx_q_batch, idx_w_batch, idx_k_cache, scores_batch, topk_batch,
        d_topk_scratch, d_verify_args, n_idx_heads, d_idx, top_k, max_ctx, stream);
    launch_nope_mqa_verify4_sparse_dev(
        dsa_proj_batch, k_cache, v_cache, topk_batch, d_verify_args,
        out_batch, n_head_local, d_head, top_k, stream);
}

void launch_p2p_greedy_sync4(
        float * local_vals, int32_t * local_ids,
        uint32_t * peer_recv_slot, uint32_t * own_recv_slot, cudaStream_t stream) {
    k_p2p_greedy_sync4<<<1, 32, 0, stream>>>(local_vals, local_ids, peer_recv_slot, own_recv_slot);
}


// =============================================================================
// Turbo Pre-Quantized Q8_1 Batch-4 Kernels (reads W ONCE, ZERO in-GEMM quant!)
// =============================================================================
__global__ void k_quant_q8_1_batch4(const float * __restrict__ x, BlockQ8_1 * __restrict__ qx, int nb) {
    const int b = blockIdx.y;
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const float v = __ldg(x + ((size_t) b * nb + blk) * 32 + lane);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    uint8_t qb = (uint8_t)(int8_t) q;

    __shared__ uint8_t sq[32];
    sq[lane] = qb;
    __syncwarp();
    if (lane == 0) {
        BlockQ8_1 & out = qx[(size_t) b * nb + blk];
        out.d = d;
        const int32_t * sp = (const int32_t *) sq;
        out.q_lo[0] = sp[0]; out.q_lo[1] = sp[1]; out.q_lo[2] = sp[2]; out.q_lo[3] = sp[3];
        out.q_hi[0] = sp[4]; out.q_hi[1] = sp[5]; out.q_hi[2] = sp[6]; out.q_hi[3] = sp[7];
    }
}

void launch_quant_q8_1_batch4(const float * x, BlockQ8_1 * qx, int K, cudaStream_t stream) {
    const int nb = K / 32;
    k_quant_q8_1_batch4<<<dim3(nb, 4), 32, 0, stream>>>(x, qx, nb);
}

__global__ void k_q8_0_repacked_gemm4_preq_f32(
        const uint4 * __restrict__ W_qs2,
        const uint16_t * __restrict__ W_d,
        const BlockQ8_1 * __restrict__ qx,  // [4, nb]
        float * __restrict__ y,             // [4, N]
        int N, int nb,
        float relu_clamp, bool accum) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const size_t row_off = (size_t) row * nb;
    const uint4 * wq = W_qs2 + row_off * 2;
    const uint16_t * wd = W_d + row_off;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int blk = lane; blk < nb; blk += 32) {
        const uint4 q0 = __ldg(wq + blk * 2);
        const uint4 q1 = __ldg(wq + blk * 2 + 1);
        const float dw = __half2float(__ushort_as_half(__ldg(wd + blk)));

        auto fma_b = [&](int b, float acc) -> float {
            const BlockQ8_1 & xb = qx[(size_t) b * nb + blk];
            int32_t id = 0;
            id = __dp4a((int32_t) q0.x, xb.q_lo[0], id);
            id = __dp4a((int32_t) q0.y, xb.q_lo[1], id);
            id = __dp4a((int32_t) q0.z, xb.q_lo[2], id);
            id = __dp4a((int32_t) q0.w, xb.q_lo[3], id);
            id = __dp4a((int32_t) q1.x, xb.q_hi[0], id);
            id = __dp4a((int32_t) q1.y, xb.q_hi[1], id);
            id = __dp4a((int32_t) q1.z, xb.q_hi[2], id);
            id = __dp4a((int32_t) q1.w, xb.q_hi[3], id);
            return fmaf((float) id, dw * xb.d, acc);
        };
        acc0 = fma_b(0, acc0); acc1 = fma_b(1, acc1); acc2 = fma_b(2, acc2); acc3 = fma_b(3, acc3);
    }

    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    acc2 = warp_sum(acc2);
    acc3 = warp_sum(acc3);

    if (lane == 0) {
        float vals[4] = {acc0, acc1, acc2, acc3};
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float v = vals[b];
            if (relu_clamp > 0.0f) {
                if (v <= 0.0f) v = 0.0f;
                else { float t = relu_clamp * tanhf(v * (1.0f / relu_clamp)); v = t * t; }
            }
            if (accum) y[(size_t) b * N + row] += v;
            else       y[(size_t) b * N + row]  = v;
        }
    }
}

void launch_q8_0_repacked_gemm4_preq_f32(
        const uint4 * W_qs2, const uint16_t * W_d, const BlockQ8_1 * qx,
        float * y, int N, int K, float relu_clamp, bool accum, cudaStream_t stream) {
    const int nb = K / 32;
    const int grid = (N + 3) / 4;
    k_q8_0_repacked_gemm4_preq_f32<<<grid, 128, 0, stream>>>(W_qs2, W_d, qx, y, N, nb, relu_clamp, accum);
}

__global__ void k_q8_0_repacked_vocab_argmax4_preq_stage1(
        const uint4 * __restrict__ W_qs2,
        const uint16_t * __restrict__ W_d,
        const BlockQ8_1 * __restrict__ qx,
        float * __restrict__ block_vals,
        int32_t * __restrict__ block_ids,
        int V_local, int nb, int vocab_offset) {
    constexpr int NWARPS = 16;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float best_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t best_i[4] = {-1, -1, -1, -1};

    for (int row = blockIdx.x * NWARPS + warp; row < V_local; row += gridDim.x * NWARPS) {
        const size_t row_off = (size_t) row * nb;
        const uint4 * wq = W_qs2 + row_off * 2;
        const uint16_t * wd = W_d + row_off;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int blk = lane; blk < nb; blk += 32) {
            const uint4 q0 = __ldg(wq + blk * 2);
            const uint4 q1 = __ldg(wq + blk * 2 + 1);
            const float dw = __half2float(__ushort_as_half(__ldg(wd + blk)));
            auto fma_b = [&](int b, float acc) -> float {
                const BlockQ8_1 & xb = qx[(size_t) b * nb + blk];
                int32_t id = 0;
                id = __dp4a((int32_t) q0.x, xb.q_lo[0], id);
                id = __dp4a((int32_t) q0.y, xb.q_lo[1], id);
                id = __dp4a((int32_t) q0.z, xb.q_lo[2], id);
                id = __dp4a((int32_t) q0.w, xb.q_lo[3], id);
                id = __dp4a((int32_t) q1.x, xb.q_hi[0], id);
                id = __dp4a((int32_t) q1.y, xb.q_hi[1], id);
                id = __dp4a((int32_t) q1.z, xb.q_hi[2], id);
                id = __dp4a((int32_t) q1.w, xb.q_hi[3], id);
                return fmaf((float) id, dw * xb.d, acc);
            };
            acc0 = fma_b(0, acc0); acc1 = fma_b(1, acc1); acc2 = fma_b(2, acc2); acc3 = fma_b(3, acc3);
        }
        acc0 = warp_sum(acc0); acc1 = warp_sum(acc1);
        acc2 = warp_sum(acc2); acc3 = warp_sum(acc3);
        if (lane == 0) {
            const int32_t gid = row + vocab_offset;
            if (acc0 > best_v[0]) { best_v[0] = acc0; best_i[0] = gid; }
            if (acc1 > best_v[1]) { best_v[1] = acc1; best_i[1] = gid; }
            if (acc2 > best_v[2]) { best_v[2] = acc2; best_i[2] = gid; }
            if (acc3 > best_v[3]) { best_v[3] = acc3; best_i[3] = gid; }
        }
    }

    __shared__ float sv[4][NWARPS];
    __shared__ int32_t si[4][NWARPS];
    if (lane == 0) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) { sv[b][warp] = best_v[b]; si[b][warp] = best_i[b]; }
    }
    __syncthreads();
    if (warp < 4 && lane < NWARPS) {
        float v = sv[warp][lane];
        int32_t id = si[warp][lane];
        for (int off = NWARPS / 2; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFu, v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFu, id, off);
            if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
        }
        if (lane == 0) {
            block_vals[(size_t) warp * gridDim.x + blockIdx.x] = v;
            block_ids [(size_t) warp * gridDim.x + blockIdx.x] = id;
        }
    }
}

void launch_q8_0_repacked_vocab_argmax4_preq(
        const uint4 * W_qs2, const uint16_t * W_d, const BlockQ8_1 * qx,
        float * block_vals, int32_t * block_ids, float * out_vals, int32_t * out_ids,
        int V_local, int K, int vocab_offset, cudaStream_t stream) {
    const int nb = K / 32;
    constexpr int GRID = 256;
    k_q8_0_repacked_vocab_argmax4_preq_stage1<<<GRID, 512, 0, stream>>>(
        W_qs2, W_d, qx, block_vals, block_ids, V_local, nb, vocab_offset);
    k_argmax4_stage2<<<4, 256, 0, stream>>>(block_vals, block_ids, out_vals, out_ids, GRID);
}

// =============================================================================
// 4-Tile SM-Saturating Deterministic MXFP4 Grouped MoE for B=4 Verify
// =============================================================================
__device__ __forceinline__ int32_t decode_4_mxfp4_lo_v4(uint32_t w) {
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

__device__ __forceinline__ float e8m0_to_fp32_half_v4(uint8_t e) {
    uint32_t bits = (e >= 2) ? ((uint32_t)(e - 1) << 23) : (e == 1 ? 0x00400000u : 0x00200000u);
    return __uint_as_float(bits);
}

// Map a sorted (token, expert) slot to its expert; only the first slot of each
// expert does work, so the grid is sized by the 4 * top_k routed slots, not n_expert.
__device__ __forceinline__ int v4_slot_expert(const int32_t * __restrict__ exp_off, int slot, int n_expert) {
    int lo = 0, hi = n_expert - 1;
    while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (exp_off[mid] <= slot) lo = mid; else hi = mid - 1; }
    return exp_off[lo] == slot ? lo : -1;
}
__global__ void k_mxfp4_v4_up_tiled_s(
        const uint4 * __restrict__ up_qs, const uint8_t * __restrict__ up_e,
        const uint8_t * const * __restrict__ exp_ptrs,
        const BlockQ8_1 * __restrict__ qx,
        const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sort_tok,
        BlockQ8_1 * __restrict__ qh,
        int F_loc, float relu_clamp, int n_expert) {
    const int e = v4_slot_expert(exp_off, blockIdx.y, n_expert);
    if (e < 0) return;
    const int beg = exp_off[e];
    const int end = exp_off[e + 1];
    const int cnt = end - beg;
    if (cnt == 0) return;

    const int n_t = min(cnt, 4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_row = lane >> 3;
    const int l8 = lane & 7;
    constexpr int NB = 24;

    __shared__ BlockQ8_1 s_qx[4][NB];
    for (int i = threadIdx.x; i < n_t * NB; i += blockDim.x) {
        int ti = i / NB, blk = i % NB;
        s_qx[ti][blk] = qx[(size_t) sort_tok[beg + ti] * NB + blk];
    }
    __syncthreads();

    __shared__ float s_out[4][32];
    // gridDim.x tiles evenly partition (F_loc / 32) chunks of 32 rows (16 tiles -> 4 chunks/tile at TP=2 F_loc=2048, 8 at TP=1 F_loc=4096).
    const int chunks_per_tile = (F_loc / 32) / gridDim.x;
    const int c_beg = blockIdx.x * chunks_per_tile;
    const int c_end = c_beg + chunks_per_tile;

    const uint4 * exp_qs;
    const uint8_t * exp_e;
    if (exp_ptrs != nullptr) {
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_loc, 768);
        const uint8_t * ep = exp_ptrs[e];
        exp_qs = reinterpret_cast<const uint4 *>(ep + lay.off_up_qs);
        exp_e  = ep + lay.off_up_e;
    } else {
        const size_t eb = (size_t) e * F_loc * NB;
        exp_qs = up_qs + eb;
        exp_e  = up_e + eb;
    }

    for (int c = c_beg; c < c_end; ++c) {
        const int row = c * 32 + warp * 4 + sub_row;
        const size_t row_base = (size_t) row * NB;

        // 100% COALESCED 128-byte uint4 loads: read weights ONCE for all n_t tokens!
        const uint4 q0 = __ldg(exp_qs + row_base + l8);
        const uint8_t e0 = __ldg(exp_e + row_base + l8);
        const uint4 q1 = __ldg(exp_qs + row_base + l8 + 8);
        const uint8_t e1 = __ldg(exp_e + row_base + l8 + 8);
        const uint4 q2 = __ldg(exp_qs + row_base + l8 + 16);
        const uint8_t e2 = __ldg(exp_e + row_base + l8 + 16);

        const float dw0 = e8m0_to_fp32_half_v4(e0);
        const float dw1 = e8m0_to_fp32_half_v4(e1);
        const float dw2 = e8m0_to_fp32_half_v4(e2);

        const int32_t m0l0 = decode_4_mxfp4_lo_v4(q0.x), m0h0 = decode_4_mxfp4_lo_v4(q0.x >> 4);
        const int32_t m0l1 = decode_4_mxfp4_lo_v4(q0.y), m0h1 = decode_4_mxfp4_lo_v4(q0.y >> 4);
        const int32_t m0l2 = decode_4_mxfp4_lo_v4(q0.z), m0h2 = decode_4_mxfp4_lo_v4(q0.z >> 4);
        const int32_t m0l3 = decode_4_mxfp4_lo_v4(q0.w), m0h3 = decode_4_mxfp4_lo_v4(q0.w >> 4);

        const int32_t m1l0 = decode_4_mxfp4_lo_v4(q1.x), m1h0 = decode_4_mxfp4_lo_v4(q1.x >> 4);
        const int32_t m1l1 = decode_4_mxfp4_lo_v4(q1.y), m1h1 = decode_4_mxfp4_lo_v4(q1.y >> 4);
        const int32_t m1l2 = decode_4_mxfp4_lo_v4(q1.z), m1h2 = decode_4_mxfp4_lo_v4(q1.z >> 4);
        const int32_t m1l3 = decode_4_mxfp4_lo_v4(q1.w), m1h3 = decode_4_mxfp4_lo_v4(q1.w >> 4);

        const int32_t m2l0 = decode_4_mxfp4_lo_v4(q2.x), m2h0 = decode_4_mxfp4_lo_v4(q2.x >> 4);
        const int32_t m2l1 = decode_4_mxfp4_lo_v4(q2.y), m2h1 = decode_4_mxfp4_lo_v4(q2.y >> 4);
        const int32_t m2l2 = decode_4_mxfp4_lo_v4(q2.z), m2h2 = decode_4_mxfp4_lo_v4(q2.z >> 4);
        const int32_t m2l3 = decode_4_mxfp4_lo_v4(q2.w), m2h3 = decode_4_mxfp4_lo_v4(q2.w >> 4);

        for (int ti = 0; ti < n_t; ++ti) {
            float acc = 0.0f;
            {
                const BlockQ8_1 & xb = s_qx[ti][l8];
                int32_t id = 0;
                id = __dp4a(m0l0, xb.q_lo[0], id); id = __dp4a(m0h0, xb.q_hi[0], id);
                id = __dp4a(m0l1, xb.q_lo[1], id); id = __dp4a(m0h1, xb.q_hi[1], id);
                id = __dp4a(m0l2, xb.q_lo[2], id); id = __dp4a(m0h2, xb.q_hi[2], id);
                id = __dp4a(m0l3, xb.q_lo[3], id); id = __dp4a(m0h3, xb.q_hi[3], id);
                acc = fmaf((float) id, dw0 * xb.d, acc);
            }
            {
                const BlockQ8_1 & xb = s_qx[ti][l8 + 8];
                int32_t id = 0;
                id = __dp4a(m1l0, xb.q_lo[0], id); id = __dp4a(m1h0, xb.q_hi[0], id);
                id = __dp4a(m1l1, xb.q_lo[1], id); id = __dp4a(m1h1, xb.q_hi[1], id);
                id = __dp4a(m1l2, xb.q_lo[2], id); id = __dp4a(m1h2, xb.q_hi[2], id);
                id = __dp4a(m1l3, xb.q_lo[3], id); id = __dp4a(m1h3, xb.q_hi[3], id);
                acc = fmaf((float) id, dw1 * xb.d, acc);
            }
            {
                const BlockQ8_1 & xb = s_qx[ti][l8 + 16];
                int32_t id = 0;
                id = __dp4a(m2l0, xb.q_lo[0], id); id = __dp4a(m2h0, xb.q_hi[0], id);
                id = __dp4a(m2l1, xb.q_lo[1], id); id = __dp4a(m2h1, xb.q_hi[1], id);
                id = __dp4a(m2l2, xb.q_lo[2], id); id = __dp4a(m2h2, xb.q_hi[2], id);
                id = __dp4a(m2l3, xb.q_lo[3], id); id = __dp4a(m2h3, xb.q_hi[3], id);
                acc = fmaf((float) id, dw2 * xb.d, acc);
            }
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, 4);
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, 2);
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, 1);
            if (l8 == 0) {
                float v = 0.0f;
                if (acc > 0.0f) { float t = (relu_clamp > 0.0f) ? (relu_clamp * tanhf(acc * (1.0f / relu_clamp))) : acc; v = t * t; }
                s_out[ti][warp * 4 + sub_row] = v;
            }
        }
        __syncthreads();

        if (warp < n_t) {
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
            BlockQ8_1 * dst = qh + (size_t)(beg + warp) * (F_loc >> 5) + c;
            if (lane == 0) dst->d = d;
            if ((lane & 3) == 0) {
                int g = lane >> 2;
                if (g < 4) dst->q_lo[g] = packed;
                else       dst->q_hi[g - 4] = packed;
            }
        }
        __syncthreads();
    }
}

template <int MAX_NB>
__global__ void k_mxfp4_v4_dn_tiled_s(
        const uint4 * __restrict__ dn_qs, const uint8_t * __restrict__ dn_e,
        const uint8_t * const * __restrict__ exp_ptrs,
        const BlockQ8_1 * __restrict__ qh,
        const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sort_tok,
        const int32_t * __restrict__ sort_slot,
        const float * __restrict__ sort_w,
        float * __restrict__ partials,
        int top_k, int D_lat, int F_loc, int n_expert) {
    const int e = v4_slot_expert(exp_off, blockIdx.y, n_expert);
    if (e < 0) return;
    const int beg = exp_off[e];
    const int end = exp_off[e + 1];
    const int cnt = end - beg;
    if (cnt == 0) return;

    const int n_t = min(cnt, 4);
    const int rows_per_tile = D_lat / gridDim.x;
    const int row_beg = blockIdx.x * rows_per_tile;
    const int row_end = row_beg + rows_per_tile;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = F_loc / 32; // 64 (TP=2) or 128 (TP=1)
    const uint4 * exp_qs;
    const uint8_t * exp_e;
    if (exp_ptrs != nullptr) {
        const Mxfp4ExpertLayout lay = mxfp4_expert_layout(F_loc, D_lat);
        const uint8_t * ep = exp_ptrs[e];
        exp_qs = reinterpret_cast<const uint4 *>(ep + lay.off_dn_qs);
        exp_e  = ep + lay.off_dn_e;
    } else {
        const size_t e_base = (size_t) e * D_lat * nb;
        exp_qs = dn_qs + e_base;
        exp_e  = dn_e + e_base;
    }

    // Cache qh[0..n_t-1][nb] in shared memory (9 KB for TP=2, 18 KB for TP=1).
    __shared__ BlockQ8_1 s_qh[4][MAX_NB];
    for (int i = threadIdx.x; i < n_t * nb; i += blockDim.x) {
        int ti = i / nb, blk = i % nb;
        s_qh[ti][blk] = qh[(size_t)(beg + ti) * nb + blk];
    }
    __syncthreads();

    for (int row = row_beg + warp; row < row_end; row += 4) {
        const uint4 * rq = exp_qs + (size_t) row * nb;
        const uint8_t * re = exp_e + (size_t) row * nb;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int blk = lane; blk < nb; blk += 32) {
            const uint4 w = __ldg(rq + blk);
            const float dw = e8m0_to_fp32_half_v4(__ldg(re + blk));
            const int32_t ml0 = decode_4_mxfp4_lo_v4(w.x), mh0 = decode_4_mxfp4_lo_v4(w.x >> 4);
            const int32_t ml1 = decode_4_mxfp4_lo_v4(w.y), mh1 = decode_4_mxfp4_lo_v4(w.y >> 4);
            const int32_t ml2 = decode_4_mxfp4_lo_v4(w.z), mh2 = decode_4_mxfp4_lo_v4(w.z >> 4);
            const int32_t ml3 = decode_4_mxfp4_lo_v4(w.w), mh3 = decode_4_mxfp4_lo_v4(w.w >> 4);
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                if (ti >= n_t) break;
                const BlockQ8_1 & hb = s_qh[ti][blk];
                int32_t id = 0;
                id = __dp4a(ml0, hb.q_lo[0], id); id = __dp4a(mh0, hb.q_hi[0], id);
                id = __dp4a(ml1, hb.q_lo[1], id); id = __dp4a(mh1, hb.q_hi[1], id);
                id = __dp4a(ml2, hb.q_lo[2], id); id = __dp4a(mh2, hb.q_hi[2], id);
                id = __dp4a(ml3, hb.q_lo[3], id); id = __dp4a(mh3, hb.q_hi[3], id);
                acc[ti] = fmaf((float) id, dw * hb.d, acc[ti]);
            }
        }
        #pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (ti >= n_t) break;
            float v = warp_sum(acc[ti]);
            if (lane == 0) {
                int tok = sort_tok[beg + ti];
                int slot = sort_slot[beg + ti];
                partials[((size_t) tok * top_k + slot) * D_lat + row] = v * sort_w[beg + ti];
            }
        }
    }
}

__global__ void k_mxfp4_v4_reduce_partials(const float * __restrict__ partials, float * __restrict__ out, int top_k, int D_lat) {
    const int tok = blockIdx.y;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= D_lat) return;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) s += partials[((size_t) tok * top_k + k) * D_lat + row];
    out[(size_t) tok * D_lat + row] = s;
}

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
        const uint8_t * const * exp_ptrs) {
    launch_quant_q8_1_batch4(lat_in, qx, D_lat, stream);
    const int gx = ((F_loc % 512 == 0) && (D_lat % 16 == 0)) ? 16 : 8;
    k_mxfp4_v4_up_tiled_s<<<dim3(gx, 4 * top_k), 256, 0, stream>>>(
        up_qs, up_e, exp_ptrs, qx, exp_off, sort_tok, qh, F_loc, relu_clamp, n_expert);
    if (F_loc <= 2048) {
        k_mxfp4_v4_dn_tiled_s<64><<<dim3(gx, 4 * top_k), 128, 0, stream>>>(
            dn_qs, dn_e, exp_ptrs, qh, exp_off, sort_tok, sort_slot, sort_w, partials, top_k, D_lat, F_loc, n_expert);
    } else {
        k_mxfp4_v4_dn_tiled_s<128><<<dim3(gx, 4 * top_k), 128, 0, stream>>>(
            dn_qs, dn_e, exp_ptrs, qh, exp_off, sort_tok, sort_slot, sort_w, partials, top_k, D_lat, F_loc, n_expert);
    }
    k_mxfp4_v4_reduce_partials<<<dim3((D_lat + 255) / 256, 4), 256, 0, stream>>>(
        partials, out, top_k, D_lat);
}

} // namespace fn::nemochonk
