// HIP (RDNA2 Wave32), CUDA (Volta sm_70+) and Pascal (sm_61) kernels for the Qwen3.5 / Qwen3.6 MoE-hybrid engine:
// the GDN / full-attention / dense kernels of fn/qwen35 (copied, extended with F16 and every GGUF quant format through
// a generic 32-weight sub-block decoder) plus the routed-expert MoE (router, top-k routing, expert tiles).

#include "fn/qwen35moe/qwen35moe_kernels.cuh"
#include "fn/kernels/common/blas_prefill.cuh"
#include "fn/kernels/common/fattn_prefill.cuh"
#include "fn/kernels/common/iq4nl.cuh"
#include "fn/kernels/common/load_2al.cuh"
#include "fn/kernels/common/p2p_batch.cuh"
#include "fn/kernels/sm61_compat.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>

namespace fn::qwen35moe::kern {
namespace {

// ---- Low-level device helpers (HIP Wave32 + CUDA sm_70 compatible) ----

__device__ __forceinline__ float half_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t f32_to_half(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t ld_u16(const uint8_t * p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, off);
        v = o > v ? o : v;
    }
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// Q8_1 activation block: 36 bytes per 32 elements
struct __align__(4) q8_1_blk {
    uint16_t d;       // FP16 scale
    uint16_t s;       // FP16 d * sum(qs[0..31])
    int8_t   qs[32];  // 32 int8 codes
};
static_assert(sizeof(q8_1_blk) == 36, "q8_1_blk size");

// Coherent P2P loads/stores (RDNA2/3/4 bypasses stale L1/L2)
__device__ __forceinline__ uint32_t p2p_load_u32(const uint32_t * p) {
#ifdef FNFL_HIP
    return fnfl_hip_load_u32_coherent(p);
#else
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}

__device__ __forceinline__ void p2p_store_u32(uint32_t * p, uint32_t v) {
#ifdef FNFL_HIP
    fnfl_hip_store_u32_coherent(p, v);
#else
    asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ float4 p2p_load_f4(const float4 * p) {
#ifdef FNFL_HIP
    const uint4 v = fnfl_hip_load_u128_coherent_nowait(p);
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
#else
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
#endif
}

__device__ __forceinline__ void p2p_store_f4(float4 * p, float4 val) {
#ifdef FNFL_HIP
    fnfl_hip_store_f4_coherent(p, val);
#else
    *p = val;
#endif
}

// ---- K-quant 6-bit scale / min pair j of the 12 packed bytes q ----

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

// ---- P2P All-Gather & All-Reduce (2 GPUs, 1-block coherent ping-pong) ----
// send_buf holds 4 slots of slot_stride floats: 0 / 1 the multi-block (prefill) all-reduce, 2 / 3 the flag-lane-0
// exchanges (the all-gather and the 1-block all-reduce). Each lane only waits for the peer's previous round of its own
// lane, so lane 0 and lanes 1..16 must not share slots: a card past a 16-block round (its peer data read) could
// otherwise overwrite the slot the peer is still reading with the next all-gather / decode round, and vice versa.
// Flag waits compare wrap-safe: the 32-bit round counters wrap after 2^32 exchanges (a plain `<` then passes on the
// peer's stale flags); the first round's target seq - 1 = 0 passes against the zeroed flags.

__device__ __forceinline__ void p2p_wait_ge(const uint32_t * f, uint32_t target) {
    while (static_cast<int32_t>(p2p_load_u32(f) - target) < 0) {}
#ifndef FNFL_HIP
    __threadfence_system();
#endif
}

__global__ void p2p_allgather_embed_kernel(p2p_card p2p, int32_t card_idx, const float * local_half,
                                           float * full_out, int32_t B, int32_t D_card) {
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t nthr  = static_cast<int32_t>(blockDim.x);
    const int32_t total = B * D_card;
    const int32_t D     = 2 * D_card;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        const uint32_t seq = *p2p.seq_dev + 1u;
        *p2p.seq_dev = seq;
        s_seq = seq;
        p2p_wait_ge(p2p.flag_rem + 1, seq - 1u);
    }
    __syncthreads();
    const uint32_t seq  = s_seq;
    const int32_t  slot = static_cast<int32_t>(seq & 1u);
    const size_t   slot_stride = static_cast<size_t>(p2p.slot_stride);
    float * my_send   = p2p.send_buf + (2 + slot) * slot_stride; // flag lane 0: slots 2 / 3
    const float * peer_send = p2p.peer_buf + (2 + slot) * slot_stride;

    const int32_t total4 = total >> 2;
    for (int32_t i = tid; i < total4; i += nthr) {
        p2p_store_f4(reinterpret_cast<float4 *>(my_send) + i,
                     reinterpret_cast<const float4 *>(local_half)[i]);
    }
#ifdef FNFL_HIP
    fnfl_hip_store_fence();
#endif
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        p2p_store_u32(p2p.flag_loc + 0, seq);
        p2p_wait_ge(p2p.flag_rem + 0, seq);
    }
    __syncthreads();

    const int32_t d4 = D_card >> 2;
    for (int32_t idx = tid; idx < total4; idx += nthr) {
        const int32_t b = idx / d4;
        const int32_t c = idx - b * d4;
        const float4 lv = reinterpret_cast<const float4 *>(local_half)[idx];
        const float4 pv = p2p_load_f4(reinterpret_cast<const float4 *>(peer_send) + idx);
        float4 * row_out = reinterpret_cast<float4 *>(full_out + static_cast<int64_t>(b) * D);
        if (card_idx == 0) {
            row_out[c]      = lv;
            row_out[d4 + c] = pv;
        } else {
            row_out[c]      = pv;
            row_out[d4 + c] = lv;
        }
    }
    __syncthreads();
    if (tid == 0) {
        p2p_store_u32(p2p.flag_loc + 1, seq);
    }
}

__global__ void p2p_allreduce_kernel(p2p_card p2p, const float * local_in, float * dst,
                                     int32_t n_elems, int32_t add_to_dst, int32_t slot_stride_elems) {
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t nthr = static_cast<int32_t>(blockDim.x);
    const int32_t blk  = static_cast<int32_t>(blockIdx.x);
    const int32_t nblk = static_cast<int32_t>(gridDim.x);
    const int32_t n4   = n_elems >> 2;
    const int32_t per  = (n4 + nblk - 1) / nblk;
    const int32_t i0   = blk * per;
    const int32_t i1   = min(i0 + per, n4);

    // Separate flag lanes per block (lane 0 for single-block decode, lanes 1..16 for multi-block prefill)
    const int32_t lane_idx = (nblk == 1) ? 0 : (1 + blk);
    uint32_t *       fl_loc = p2p.flag_loc + lane_idx * 16;
    const uint32_t * fl_rem = p2p.flag_rem + lane_idx * 16;
    uint32_t *       sq_ptr = p2p.seq_dev  + lane_idx;

    __shared__ uint32_t s_seq;
    if (tid == 0) {
        const uint32_t seq = *sq_ptr + 1u;
        *sq_ptr = seq;
        s_seq = seq;
        p2p_wait_ge(fl_rem + 1, seq - 1u);
    }
    __syncthreads();
    const uint32_t seq  = s_seq;
    const int32_t  slot = static_cast<int32_t>(seq & 1u) + (lane_idx == 0 ? 2 : 0); // lane 0: slots 2 / 3
    float *       my_send   = p2p.send_buf + static_cast<size_t>(slot) * slot_stride_elems;
    const float * peer_send = p2p.peer_buf + static_cast<size_t>(slot) * slot_stride_elems;

    for (int32_t i = i0 + tid; i < i1; i += nthr) {
        p2p_store_f4(reinterpret_cast<float4 *>(my_send) + i,
                     reinterpret_cast<const float4 *>(local_in)[i]);
    }
#ifdef FNFL_HIP
    fnfl_hip_store_fence();
#endif
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        p2p_store_u32(fl_loc + 0, seq);
        p2p_wait_ge(fl_rem + 0, seq);
    }
    __syncthreads();

    const float4 * peer4 = reinterpret_cast<const float4 *>(peer_send);
    int32_t        i     = i0 + tid;
    for (; i + 3 * nthr < i1; i += 4 * nthr) {
        const float4 * ptrs[4] = { peer4 + i, peer4 + i + nthr, peer4 + i + 2 * nthr, peer4 + i + 3 * nthr };
        float4         pv[4];
        fn::p2p::load_f4_batch<4>(ptrs, pv);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int32_t idx = i + u * nthr;
            const float4  lv  = reinterpret_cast<const float4 *>(local_in)[idx];
            float4        sum = make_float4(lv.x + pv[u].x, lv.y + pv[u].y, lv.z + pv[u].z, lv.w + pv[u].w);
            if (add_to_dst) {
                const float4 dv = reinterpret_cast<const float4 *>(dst)[idx];
                sum.x += dv.x; sum.y += dv.y; sum.z += dv.z; sum.w += dv.w;
            }
            reinterpret_cast<float4 *>(dst)[idx] = sum;
        }
    }
    for (; i < i1; i += nthr) {
        const float4 lv = reinterpret_cast<const float4 *>(local_in)[i];
        const float4 pv = p2p_load_f4(peer4 + i);
        float4 sum = make_float4(lv.x + pv.x, lv.y + pv.y, lv.z + pv.z, lv.w + pv.w);
        if (add_to_dst) {
            const float4 dv = reinterpret_cast<const float4 *>(dst)[i];
            sum.x += dv.x; sum.y += dv.y; sum.z += dv.z; sum.w += dv.w;
        }
        reinterpret_cast<float4 *>(dst)[i] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        p2p_store_u32(fl_loc + 1, seq);
    }
}

__global__ void add_residual_kernel(float * dst, const float * src, int32_t n4) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n4) return;
    const float4 a = reinterpret_cast<const float4 *>(dst)[i];
    const float4 b = reinterpret_cast<const float4 *>(src)[i];
    reinterpret_cast<float4 *>(dst)[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// ---- RMSNorm & Q8_1 Quantization ----

__global__ void rms_norm_kernel(const float * x, const float * w, float * out, int32_t D, float eps) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5, lane = tid & 31;
    const float * xr = x + static_cast<int64_t>(b) * D;
    float *       yr = out + static_cast<int64_t>(b) * D;

    float ss = 0.0f;
    for (int32_t i = tid; i < D; i += static_cast<int32_t>(blockDim.x)) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float s_w[16];
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        const int32_t nw = static_cast<int32_t>(blockDim.x) >> 5;
        float tot = lane < nw ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float sc = s_w[0];
    for (int32_t i = tid; i < D; i += static_cast<int32_t>(blockDim.x)) {
        yr[i] = xr[i] * sc * w[i];
    }
}

__global__ void quantize_q8_kernel(const float * x, uint8_t * out, int32_t B, int32_t K) {
    const int32_t nblk = K >> 5;
    const int32_t blk  = static_cast<int32_t>(blockIdx.x * blockDim.y + threadIdx.y);
    const int32_t b    = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    if (b >= B || blk >= nblk) return;

    const float v = x[static_cast<int64_t>(b) * K + (blk << 5) + lane];
    const float amax = warp_max(fabsf(v));
    const float d    = amax / 127.0f;
    const float invd = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const int32_t q  = max(-127, min(127, __float2int_rn(v * invd)));
    const float qsum = warp_sum(static_cast<float>(q));

    q8_1_blk * dst = reinterpret_cast<q8_1_blk *>(out) + static_cast<int64_t>(b) * nblk + blk;
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst->d = f32_to_half(d);
        dst->s = f32_to_half(d * qsum);
    }
}

__global__ void rms_norm_q8_kernel(const float * x, const float * w, float * out_f32, uint8_t * out, int32_t D, float eps) {
    // 1 block per row b, 256 threads (8 warps); each warp handles 32-elem blocks directly into q8_1_blk
    const int32_t b    = static_cast<int32_t>(blockIdx.x);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5, lane = tid & 31;
    const int32_t nw   = static_cast<int32_t>(blockDim.x) >> 5;
    const float * xr   = x + static_cast<int64_t>(b) * D;
    float *       yr   = out_f32 ? (out_f32 + static_cast<int64_t>(b) * D) : nullptr;

    float ss = 0.0f;
    for (int32_t i = tid; i < D; i += static_cast<int32_t>(blockDim.x)) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float s_w[16];
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < nw ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float sc   = s_w[0];
    const int32_t nblk = D >> 5;
    q8_1_blk * dst_row = reinterpret_cast<q8_1_blk *>(out) + static_cast<int64_t>(b) * nblk;
    for (int32_t blk = warp; blk < nblk; blk += nw) {
        const int32_t idx = (blk << 5) + lane;
        const float v     = xr[idx] * sc * w[idx];
        if (yr) yr[idx] = v;
        const float amax  = warp_max(fabsf(v));
        const float d     = amax / 127.0f;
        const float invd  = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int32_t q   = max(-127, min(127, __float2int_rn(v * invd)));
        const float qsum  = warp_sum(static_cast<float>(q));
        dst_row[blk].qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            dst_row[blk].d = f32_to_half(d);
            dst_row[blk].s = f32_to_half(d * qsum);
        }
    }
}

__global__ void mtp_norm_concat_kernel(const float * embd, const float * h,
                                       const float * enorm, const float * hnorm,
                                       float * out_f32, uint8_t * out_q8, int32_t D, float eps) {
    // blockIdx.x = b, blockIdx.y = 0 (embd -> [0..D-1]) or 1 (h -> [D..2D-1])
    const int32_t b    = static_cast<int32_t>(blockIdx.x);
    const int32_t half = static_cast<int32_t>(blockIdx.y);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5, lane = tid & 31;
    const int32_t nw   = static_cast<int32_t>(blockDim.x) >> 5;

    const float * src = (half == 0 ? embd : h) + static_cast<int64_t>(b) * D;
    const float * w   = (half == 0 ? enorm : hnorm);

    float ss = 0.0f;
    for (int32_t i = tid; i < D; i += static_cast<int32_t>(blockDim.x)) {
        const float v = src[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float s_w[16];
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < nw ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float sc = s_w[0];

    const int32_t nblk_half = D >> 5;
    float * out_row = out_f32 ? (out_f32 + static_cast<int64_t>(b) * (2 * D) + half * D) : nullptr;
    q8_1_blk * q_row = out_q8 ? (reinterpret_cast<q8_1_blk *>(out_q8) + static_cast<int64_t>(b) * (2 * nblk_half) + half * nblk_half) : nullptr;

    for (int32_t blk = warp; blk < nblk_half; blk += nw) {
        const int32_t idx = (blk << 5) + lane;
        const float v = src[idx] * sc * w[idx];
        if (out_row) out_row[idx] = v;
        if (q_row) {
            const float amax = warp_max(fabsf(v));
            const float d    = amax / 127.0f;
            const float invd = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const int32_t q  = max(-127, min(127, __float2int_rn(v * invd)));
            const float qsum = warp_sum(static_cast<float>(q));
            q_row[blk].qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                q_row[blk].d = f32_to_half(d);
                q_row[blk].s = f32_to_half(d * qsum);
            }
        }
    }
}

// ---- High-Bandwidth Coalesced DP4A Quantized Decode GEMV / Small-B GEMM (475+ GB/s on gfx1030!) ----
// Uses 2 rows/warp (shared xq in registers), 16 lanes/superblock with 8B uint2 coalesced loads (128B/half-warp),
// 16B uint4 header loads for Q4_K/Q5_K, and fused single-pass SwiGLU (shared xq across gate+up).

__device__ __forceinline__ uint32_t iq4_nibbles_lo(uint32_t u) {
    return fn::iq4nl::lut4_lo(u);
}
__device__ __forceinline__ uint32_t iq4_nibbles_hi(uint32_t u) {
    return fn::iq4nl::lut4_hi(u);
}

__device__ __forceinline__ int32_t q6_signed4(uint32_t q) {
    const uint32_t neg = ~q & 0x20202020u;
    return static_cast<int32_t>((q & 0x1f1f1f1fu) | neg | (neg << 1) | (neg << 2));
}

__device__ __forceinline__ uint2 ld_u64_2aligned(const uint8_t * p) {
    return fn::ld2::u64(p);
}

__device__ __forceinline__ void decode_k4_scales_pair(uint32_t s_lo, uint32_t s_mid, uint32_t s_hi,
                                                      int32_t chunk, int32_t sh0, int32_t sh1,
                                                      uint32_t & s0, uint32_t & m0, uint32_t & s1, uint32_t & m1) {
    if (chunk < 2) {
        s0 = (s_lo  >> (8 * sh0)) & 63u; m0 = (s_mid >> (8 * sh0)) & 63u;
        s1 = (s_lo  >> (8 * sh1)) & 63u; m1 = (s_mid >> (8 * sh1)) & 63u;
    } else {
        const int32_t j0 = sh0 - 4, j1 = sh1 - 4;
        s0 = ((s_hi >> (8 * j0))     & 0xFu) | (((s_lo  >> (8 * j0 + 6)) & 3u) << 4);
        m0 = ((s_hi >> (8 * j0 + 4)) & 0xFu) | (((s_mid >> (8 * j0 + 6)) & 3u) << 4);
        s1 = ((s_hi >> (8 * j1))     & 0xFu) | (((s_lo  >> (8 * j1 + 6)) & 3u) << 4);
        m1 = ((s_hi >> (8 * j1 + 4)) & 0xFu) | (((s_mid >> (8 * j1 + 6)) & 3u) << 4);
    }
}

// 2-byte aligned 32-bit load (every GGUF block size of the engine is even)
__device__ __forceinline__ uint32_t ld32_a2(const uint8_t * p) {
    const uint16_t * q = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
}

// bit k of x (k < 4) -> bit 0 of byte k
__device__ __forceinline__ uint32_t spread4(uint32_t x) {
    return ((x & 0xFu) * 0x00204081u) & 0x01010101u;
}

// 0xFF in byte k where bit k of s is set (k < 4)
__device__ __forceinline__ uint32_t smask4(uint32_t s) {
    return spread4(s) * 0xFFu;
}

// negate the bytes of w selected by m (0xFF bytes); every grid byte is nonzero, so no byte borrows from the next
__device__ __forceinline__ uint32_t apply_sign(uint32_t w, uint32_t m) {
    return (w ^ m) + (m & 0x01010101u);
}

// the 8 sign bits of a 7-bit IQ2/IQ3_XXS sign index (ksigns_iq2xs: bit 7 = parity)
__device__ __forceinline__ uint32_t ksign7(uint32_t i) {
    i &= 0x7Fu;
    return i | ((static_cast<uint32_t>(__popc(i)) & 1u) << 7);
}

// ---- IQ grid formats, 4 lanes a 32-weight sub-block (the coalesced decode GEMV / MoE layout) ----

template <qfmt F> __host__ __device__ constexpr bool is_iq_quarter_fmt() {
    return F == qfmt::iq3_xxs || F == qfmt::iq3_s || F == qfmt::iq2_xxs || F == qfmt::iq2_xs || F == qfmt::iq2_s;
}

template <qfmt F> __host__ __device__ constexpr int32_t iq_block_bytes() {
    return F == qfmt::iq3_xxs ? 98 : F == qfmt::iq3_s ? 110 : F == qfmt::iq2_xxs ? 66 : F == qfmt::iq2_xs ? 74 : 82;
}

// quarter q (0..3) of sub-block t (0..7) of the IQ superblock bp: weights 8q .. 8q + 7 as 2 int8 words (dec32's words
// 2q and 2q + 1, bit for bit) and their scale (dec32's d0 for q < 2, d1 for q >= 2). grid: the card's grid buffer.
template <qfmt F>
__device__ __forceinline__ void iq_quarter(const uint8_t * __restrict__ bp, int32_t t, int32_t q,
                                           const uint8_t * __restrict__ grid, uint32_t & w0, uint32_t & w1,
                                           float & sc) {
    const float d = half_to_f32(ld_u16(bp));
    if constexpr (F == qfmt::iq3_xxs) {
        const uint32_t qs2 = ld_u16(bp + 2 + 8 * t + 2 * q);
        const uint32_t aux = ld32_a2(bp + 66 + 4 * t);
        const uint32_t sg  = ksign7(aux >> (7 * q));
        const uint32_t * g = reinterpret_cast<const uint32_t *>(grid + k_grid_iq3xxs);
        w0 = apply_sign(g[qs2 & 0xFFu], smask4(sg));
        w1 = apply_sign(g[qs2 >> 8], smask4(sg >> 4));
        sc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    } else if constexpr (F == qfmt::iq3_s) {
        const uint32_t qs2 = ld_u16(bp + 2 + 8 * t + 2 * q);
        const uint32_t qh  = bp[66 + t];
        const uint32_t sg  = bp[74 + 4 * t + q];
        const uint32_t nib = (bp[106 + (t >> 1)] >> (4 * (t & 1))) & 0xFu;
        const uint32_t * g = reinterpret_cast<const uint32_t *>(grid + k_grid_iq3s);
        w0 = apply_sign(g[(qs2 & 0xFFu) | ((qh << (8 - 2 * q)) & 256u)], smask4(sg));
        w1 = apply_sign(g[(qs2 >> 8) | ((qh << (7 - 2 * q)) & 256u)], smask4(sg >> 4));
        sc = d * static_cast<float>(1 + 2 * static_cast<int32_t>(nib));
    } else if constexpr (F == qfmt::iq2_xxs) {
        const uint32_t a1 = ld32_a2(bp + 6 + 8 * t);
        const uint2    gv = reinterpret_cast<const uint2 *>(grid + k_grid_iq2xxs)[bp[2 + 8 * t + q]];
        const uint32_t sg = ksign7(a1 >> (7 * q));
        w0 = apply_sign(gv.x, smask4(sg));
        w1 = apply_sign(gv.y, smask4(sg >> 4));
        sc = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
    } else if constexpr (F == qfmt::iq2_xs) {
        const uint32_t v  = ld_u16(bp + 2 + 2 * (4 * t + q));
        const uint32_t s8 = bp[66 + t];
        const uint2    gv = reinterpret_cast<const uint2 *>(grid + k_grid_iq2xs)[v & 511u];
        const uint32_t sg = ksign7(v >> 9);
        w0 = apply_sign(gv.x, smask4(sg));
        w1 = apply_sign(gv.y, smask4(sg >> 4));
        sc = d * (0.5f + static_cast<float>(q < 2 ? (s8 & 0xF) : (s8 >> 4))) * 0.25f;
    } else { // iq2_s
        const uint32_t s8  = bp[74 + t];
        const uint32_t qh  = bp[66 + t];
        const uint32_t idx = bp[2 + 4 * t + q] | ((qh << (8 - 2 * q)) & 0x300u);
        const uint2    gv  = reinterpret_cast<const uint2 *>(grid + k_grid_iq2s)[idx];
        const uint32_t sg  = bp[34 + 4 * t + q];
        w0 = apply_sign(gv.x, smask4(sg));
        w1 = apply_sign(gv.y, smask4(sg >> 4));
        sc = d * (0.5f + static_cast<float>(q < 2 ? (s8 & 0xF) : (s8 >> 4))) * 0.25f;
    }
}

// Multi-row shared-x dot product: computes R weight rows simultaneously reusing x_q8/x_f32 in registers!
// xr(b, blk): Q8_1 block blk of x-row b (dense: xq[b * nblk + blk], the old indexing, so no per-row pointers stay in
// registers; MoE: the tile's gathered token rows). x-rows nb_valid.. are skipped (block-uniform; the
// dense kernels pass B): no loads, no FMAs for the empty slots of a MoE tile, and the real rows' sums do not depend
// on nb_valid or B (batch-invariant).
// XB (a divisor of B, default B): the K-quant / 4-bit layouts stage the x-rows in groups of XB a superblock step (the
// weights are decoded once a group, L1 hits after the first), so an 8-token MoE prefill tile holds 4 x-rows in
// registers instead of 8 (see moe_q_xb for the gfx1030 VGPR counts). Every acc[r][b] sees the same FMAs in the
// same order for any XB, so the sums are bitwise identical to XB == B (and to the 1..4-token tiles). HIP: a scheduling
// fence between the groups keeps the scheduler from overlapping them (which would bring the 8-row live range back).
#ifdef FNFL_HIP
#define FNFL_Q35_XB_FENCE() __builtin_amdgcn_sched_barrier(0)
#else
#define FNFL_Q35_XB_FENCE() ((void) 0)
#endif
template <qfmt F, int B, int R, int XB = B, class XR>
__device__ __forceinline__ void multi_row_dot_t(const uint8_t * const (&rows)[R], int32_t n_valid,
                                                int32_t K, const float * __restrict__ x_f32,
                                                XR && xr, int32_t nb_valid,
                                                const uint8_t * __restrict__ grid, int32_t lane,
                                                float (&acc)[R][B]) {
    static_assert(XB >= 1 && XB <= B && B % XB == 0, "multi_row_dot_t: XB divides B");
    const int32_t nblk = K >> 5;

    if constexpr (F == qfmt::q5_k) {
        // 16 lanes per 256-elem superblock (2 superblocks/warp step), 8B uint2 coalesced qs loads
        const int32_t nsb     = nblk >> 3;
        const int32_t sb_lane = lane >> 4;
        const int32_t sub     = lane & 15;
        const int32_t chunk   = sub >> 2;
        const int32_t i2      = sub & 3;
        const int32_t sh0     = 2 * chunk;
        const int32_t sh1     = 2 * chunk + 1;
        for (int32_t sb = sb_lane; sb < nsb; sb += 2) {
            const int32_t blk0 = sb * 8 + sh0;
#pragma unroll
            for (int g = 0; g < B; g += XB) {
                if (XB < B && g >= nb_valid) break;
                int32_t xv0a[XB], xv0b[XB], xv1a[XB], xv1b[XB];
                float xd0[XB], xd1[XB], xs0[XB], xs1[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nb_valid) break;
                    const q8_1_blk & x0 = xr(g + b, blk0);
                    const q8_1_blk & x1 = xr(g + b, blk0 + 1);
                    const uint32_t * w0 = reinterpret_cast<const uint32_t *>(x0.qs);
                    const uint32_t * w1 = reinterpret_cast<const uint32_t *>(x1.qs);
                    xv0a[b] = static_cast<int32_t>(w0[2 * i2]);     xv0b[b] = static_cast<int32_t>(w0[2 * i2 + 1]);
                    xv1a[b] = static_cast<int32_t>(w1[2 * i2]);     xv1b[b] = static_cast<int32_t>(w1[2 * i2 + 1]);
                    xd0[b]  = half_to_f32(x0.d);                    xd1[b]  = half_to_f32(x1.d);
                    if (i2 == 0) { xs0[b] = half_to_f32(x0.s); xs1[b] = half_to_f32(x1.s); }
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
                    const uint8_t * bp = rows[rr] + sb * 176;
                    const uint4 hdr = *reinterpret_cast<const uint4 *>(bp);
                    const float d    = half_to_f32(hdr.x & 0xFFFFu);
                    const float dmin = half_to_f32(hdr.x >> 16);
                    uint32_t s0, m0, s1, m1;
                    decode_k4_scales_pair(hdr.y, hdr.z, hdr.w, chunk, sh0, sh1, s0, m0, s1, m1);
                    const float ds0 = d * static_cast<float>(s0), dm0 = dmin * static_cast<float>(m0);
                    const float ds1 = d * static_cast<float>(s1), dm1 = dmin * static_cast<float>(m1);
                    const uint2 h = *reinterpret_cast<const uint2 *>(bp + 16 + 8 * i2);
                    const uint2 u = *reinterpret_cast<const uint2 *>(bp + 48 + 8 * sub);
                    const int32_t w0a = static_cast<int32_t>((u.x & 0x0f0f0f0fu) | (((h.x >> sh0) & 0x01010101u) << 4));
                    const int32_t w0b = static_cast<int32_t>((u.y & 0x0f0f0f0fu) | (((h.y >> sh0) & 0x01010101u) << 4));
                    const int32_t w1a = static_cast<int32_t>(((u.x >> 4) & 0x0f0f0f0fu) | (((h.x >> sh1) & 0x01010101u) << 4));
                    const int32_t w1b = static_cast<int32_t>(((u.y >> 4) & 0x0f0f0f0fu) | (((h.y >> sh1) & 0x01010101u) << 4));
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nb_valid) break;
                        float & a = acc[rr][g + b];
                        const int32_t dp0 = __dp4a(w0a, xv0a[b], __dp4a(w0b, xv0b[b], 0));
                        const int32_t dp1 = __dp4a(w1a, xv1a[b], __dp4a(w1b, xv1b[b], 0));
                        a = fmaf(ds0 * xd0[b], static_cast<float>(dp0), a);
                        a = fmaf(ds1 * xd1[b], static_cast<float>(dp1), a);
                        if (i2 == 0) {
                            a = fmaf(-dm0, xs0[b], a);
                            a = fmaf(-dm1, xs1[b], a);
                        }
                    }
                }
                if constexpr (XB < B) FNFL_Q35_XB_FENCE();
            }
        }
    } else if constexpr (F == qfmt::q4_k) {
        const int32_t nsb     = nblk >> 3;
        const int32_t sb_lane = lane >> 4;
        const int32_t sub     = lane & 15;
        const int32_t chunk   = sub >> 2;
        const int32_t i2      = sub & 3;
        const int32_t sh0     = 2 * chunk;
        const int32_t sh1     = 2 * chunk + 1;
        for (int32_t sb = sb_lane; sb < nsb; sb += 2) {
            const int32_t blk0 = sb * 8 + sh0;
#pragma unroll
            for (int g = 0; g < B; g += XB) {
                if (XB < B && g >= nb_valid) break;
                int32_t xv0a[XB], xv0b[XB], xv1a[XB], xv1b[XB];
                float xd0[XB], xd1[XB], xs0[XB], xs1[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nb_valid) break;
                    const q8_1_blk & x0 = xr(g + b, blk0);
                    const q8_1_blk & x1 = xr(g + b, blk0 + 1);
                    const uint32_t * w0 = reinterpret_cast<const uint32_t *>(x0.qs);
                    const uint32_t * w1 = reinterpret_cast<const uint32_t *>(x1.qs);
                    xv0a[b] = static_cast<int32_t>(w0[2 * i2]);     xv0b[b] = static_cast<int32_t>(w0[2 * i2 + 1]);
                    xv1a[b] = static_cast<int32_t>(w1[2 * i2]);     xv1b[b] = static_cast<int32_t>(w1[2 * i2 + 1]);
                    xd0[b]  = half_to_f32(x0.d);                    xd1[b]  = half_to_f32(x1.d);
                    if (i2 == 0) { xs0[b] = half_to_f32(x0.s); xs1[b] = half_to_f32(x1.s); }
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
                    const uint8_t * bp = rows[rr] + sb * 144;
                    const uint4 hdr = *reinterpret_cast<const uint4 *>(bp);
                    const float d    = half_to_f32(hdr.x & 0xFFFFu);
                    const float dmin = half_to_f32(hdr.x >> 16);
                    uint32_t s0, m0, s1, m1;
                    decode_k4_scales_pair(hdr.y, hdr.z, hdr.w, chunk, sh0, sh1, s0, m0, s1, m1);
                    const float ds0 = d * static_cast<float>(s0), dm0 = dmin * static_cast<float>(m0);
                    const float ds1 = d * static_cast<float>(s1), dm1 = dmin * static_cast<float>(m1);
                    const uint2 u = *reinterpret_cast<const uint2 *>(bp + 16 + 8 * sub);
                    const int32_t w0a = static_cast<int32_t>(u.x & 0x0f0f0f0fu);
                    const int32_t w0b = static_cast<int32_t>(u.y & 0x0f0f0f0fu);
                    const int32_t w1a = static_cast<int32_t>((u.x >> 4) & 0x0f0f0f0fu);
                    const int32_t w1b = static_cast<int32_t>((u.y >> 4) & 0x0f0f0f0fu);
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nb_valid) break;
                        float & a = acc[rr][g + b];
                        const int32_t dp0 = __dp4a(w0a, xv0a[b], __dp4a(w0b, xv0b[b], 0));
                        const int32_t dp1 = __dp4a(w1a, xv1a[b], __dp4a(w1b, xv1b[b], 0));
                        a = fmaf(ds0 * xd0[b], static_cast<float>(dp0), a);
                        a = fmaf(ds1 * xd1[b], static_cast<float>(dp1), a);
                        if (i2 == 0) {
                            a = fmaf(-dm0, xs0[b], a);
                            a = fmaf(-dm1, xs1[b], a);
                        }
                    }
                }
                if constexpr (XB < B) FNFL_Q35_XB_FENCE();
            }
        }
    } else if constexpr (F == qfmt::q6_k) {
        const int32_t nsb     = nblk >> 3;
        const int32_t sb_lane = lane >> 4;
        const int32_t sub     = lane & 15;
        const int32_t n       = sub >> 3;       // 0..1
        const int32_t p       = (sub >> 2) & 1; // 0 -> (q1,q3), 1 -> (q2,q4)
        const int32_t i2      = sub & 3;        // 0..3 (8 bytes = 2 dwords)
        const int32_t is_half = i2 >> 1;        // 0 for 0..15, 1 for 16..31
        const int32_t shA     = 2 * p;
        const int32_t shB     = 2 * (p + 2);
        for (int32_t sb = sb_lane; sb < nsb; sb += 2) {
            const int32_t blkA = sb * 8 + 4 * n + p;
            const int32_t blkB = sb * 8 + 4 * n + p + 2;
#pragma unroll
            for (int g = 0; g < B; g += XB) {
                if (XB < B && g >= nb_valid) break;
                int32_t xvAa[XB], xvAb[XB], xvBa[XB], xvBb[XB];
                float xdA[XB], xdB[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nb_valid) break;
                    const q8_1_blk & xA = xr(g + b, blkA);
                    const q8_1_blk & xB = xr(g + b, blkB);
                    const uint32_t * wA = reinterpret_cast<const uint32_t *>(xA.qs);
                    const uint32_t * wB = reinterpret_cast<const uint32_t *>(xB.qs);
                    xvAa[b] = static_cast<int32_t>(wA[2 * i2]);     xvAb[b] = static_cast<int32_t>(wA[2 * i2 + 1]);
                    xvBa[b] = static_cast<int32_t>(wB[2 * i2]);     xvBb[b] = static_cast<int32_t>(wB[2 * i2 + 1]);
                    xdA[b]  = half_to_f32(xA.d);                    xdB[b]  = half_to_f32(xB.d);
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
                    const uint8_t * bp = rows[rr] + sb * 210;
                    const uint2 u = ld_u64_2aligned(bp + 8 * sub);
                    const uint2 h = ld_u64_2aligned(bp + 128 + 32 * n + 8 * i2);
                    const int8_t * sc = reinterpret_cast<const int8_t *>(bp + 192 + 8 * n);
                    const float d   = half_to_f32(ld_u16(bp + 208));
                    const float scA = d * static_cast<float>(sc[2 * p + is_half]);
                    const float scB = d * static_cast<float>(sc[2 * (p + 2) + is_half]);
                    const int32_t wAa = q6_signed4((u.x & 0x0f0f0f0fu) | (((h.x >> shA) & 0x03030303u) << 4));
                    const int32_t wAb = q6_signed4((u.y & 0x0f0f0f0fu) | (((h.y >> shA) & 0x03030303u) << 4));
                    const int32_t wBa = q6_signed4(((u.x >> 4) & 0x0f0f0f0fu) | (((h.x >> shB) & 0x03030303u) << 4));
                    const int32_t wBb = q6_signed4(((u.y >> 4) & 0x0f0f0f0fu) | (((h.y >> shB) & 0x03030303u) << 4));
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nb_valid) break;
                        float & a = acc[rr][g + b];
                        const int32_t dpA = __dp4a(wAa, xvAa[b], __dp4a(wAb, xvAb[b], 0));
                        const int32_t dpB = __dp4a(wBa, xvBa[b], __dp4a(wBb, xvBb[b], 0));
                        a = fmaf(scA * xdA[b], static_cast<float>(dpA), a);
                        a = fmaf(scB * xdB[b], static_cast<float>(dpB), a);
                    }
                }
                if constexpr (XB < B) FNFL_Q35_XB_FENCE();
            }
        }
    } else if constexpr (F == qfmt::iq4_xs) {
        const int32_t nsb     = nblk >> 3;
        const int32_t sb_lane = lane >> 4;
        const int32_t sub     = lane & 15;
        const int32_t ib      = sub >> 1; // 0..7
        const int32_t i2      = sub & 1;  // 0..1 (8 bytes = 2 dwords)
        for (int32_t sb = sb_lane; sb < nsb; sb += 2) {
            const int32_t blk = sb * 8 + ib;
#pragma unroll
            for (int g = 0; g < B; g += XB) {
                if (XB < B && g >= nb_valid) break;
                int32_t x0a[XB], x0b[XB], x1a[XB], x1b[XB];
                float xd[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nb_valid) break;
                    const q8_1_blk & xb = xr(g + b, blk);
                    const uint32_t * xw = reinterpret_cast<const uint32_t *>(xb.qs);
                    x0a[b] = static_cast<int32_t>(xw[2 * i2]);     x0b[b] = static_cast<int32_t>(xw[2 * i2 + 1]);
                    x1a[b] = static_cast<int32_t>(xw[2 * i2 + 4]); x1b[b] = static_cast<int32_t>(xw[2 * i2 + 5]);
                    xd[b]  = half_to_f32(xb.d);
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
                    const uint8_t * bp = rows[rr] + sb * 136;
                    const uint2 hdr = *reinterpret_cast<const uint2 *>(bp);
                    const float    d  = half_to_f32(hdr.x & 0xFFFFu);
                    const uint32_t sh = hdr.x >> 16;
                    const uint32_t sl = (hdr.y >> (4 * ib)) & 0xFu;
                    const int32_t  ls = static_cast<int32_t>(sl | (((sh >> (2 * ib)) & 3u) << 4));
                    const float    dl = d * static_cast<float>(ls - 32);
                    const uint2 u = *reinterpret_cast<const uint2 *>(bp + 8 + 8 * sub);
                    const int32_t w0a = static_cast<int32_t>(iq4_nibbles_lo(u.x));
                    const int32_t w0b = static_cast<int32_t>(iq4_nibbles_lo(u.y));
                    const int32_t w1a = static_cast<int32_t>(iq4_nibbles_hi(u.x));
                    const int32_t w1b = static_cast<int32_t>(iq4_nibbles_hi(u.y));
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nb_valid) break;
                        int32_t dp = __dp4a(w0a, x0a[b], __dp4a(w0b, x0b[b], 0));
                        dp         = __dp4a(w1a, x1a[b], __dp4a(w1b, x1b[b], dp));
                        acc[rr][g + b] = fmaf(dl * xd[b], static_cast<float>(dp), acc[rr][g + b]);
                    }
                }
                if constexpr (XB < B) FNFL_Q35_XB_FENCE();
            }
        }
    } else if constexpr (F == qfmt::q8_0) {
        // 4 lanes per 32-elem block (8 blocks = 256 elems/warp step), 8B uint2 loads!
        const int32_t blk0 = lane >> 2; // 0..7
        const int32_t i2   = lane & 3;  // 0..3
        for (int32_t blk = blk0; blk < nblk; blk += 8) {
            int32_t xva[B], xvb[B];
            float xd[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                if (b >= nb_valid) break;
                const q8_1_blk & xb = xr(b, blk);
                const uint32_t * xw = reinterpret_cast<const uint32_t *>(xb.qs);
                xva[b] = static_cast<int32_t>(xw[2 * i2]);
                xvb[b] = static_cast<int32_t>(xw[2 * i2 + 1]);
                xd[b]  = half_to_f32(xb.d);
            }
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const uint8_t * bp = rows[rr] + blk * 34;
                const float dw = half_to_f32(ld_u16(bp));
                const uint2 w  = ld_u64_2aligned(bp + 2 + 8 * i2);
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    if (b >= nb_valid) break;
                    const int32_t dp = __dp4a(static_cast<int32_t>(w.x), xva[b],
                                              __dp4a(static_cast<int32_t>(w.y), xvb[b], 0));
                    acc[rr][b] = fmaf(dw * xd[b], static_cast<float>(dp), acc[rr][b]);
                }
            }
        }
    } else if constexpr (F == qfmt::q4_0) {
        // 2 lanes per 32-elem block (16 blocks = 512 elems/warp step), 8B uint2 loads!
        const int32_t blk0 = lane >> 1; // 0..15
        const int32_t i2   = lane & 1;  // 0..1
        for (int32_t blk = blk0; blk < nblk; blk += 16) {
#pragma unroll
            for (int g = 0; g < B; g += XB) {
                if (XB < B && g >= nb_valid) break;
                int32_t x0a[XB], x0b[XB], x1a[XB], x1b[XB];
                float xd[XB], xs[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nb_valid) break;
                    const q8_1_blk & xb = xr(g + b, blk);
                    const uint32_t * xw = reinterpret_cast<const uint32_t *>(xb.qs);
                    x0a[b] = static_cast<int32_t>(xw[2 * i2]);     x0b[b] = static_cast<int32_t>(xw[2 * i2 + 1]);
                    x1a[b] = static_cast<int32_t>(xw[2 * i2 + 4]); x1b[b] = static_cast<int32_t>(xw[2 * i2 + 5]);
                    xd[b]  = half_to_f32(xb.d);
                    if (i2 == 0) xs[b] = 8.0f * half_to_f32(xb.s);
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
                    const uint8_t * bp = rows[rr] + blk * 18;
                    const float dw = half_to_f32(ld_u16(bp));
                    const uint2 u  = ld_u64_2aligned(bp + 2 + 8 * i2);
                    const int32_t w0a = static_cast<int32_t>(u.x & 0x0f0f0f0fu);
                    const int32_t w0b = static_cast<int32_t>(u.y & 0x0f0f0f0fu);
                    const int32_t w1a = static_cast<int32_t>((u.x >> 4) & 0x0f0f0f0fu);
                    const int32_t w1b = static_cast<int32_t>((u.y >> 4) & 0x0f0f0f0fu);
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nb_valid) break;
                        float & a = acc[rr][g + b];
                        int32_t dp = __dp4a(w0a, x0a[b], __dp4a(w0b, x0b[b], 0));
                        dp         = __dp4a(w1a, x1a[b], __dp4a(w1b, x1b[b], dp));
                        a = fmaf(dw * xd[b], static_cast<float>(dp), a);
                        if (i2 == 0) a = fmaf(-dw, xs[b], a);
                    }
                }
                if constexpr (XB < B) FNFL_Q35_XB_FENCE();
            }
        }
    } else if constexpr (F == qfmt::iq4_nl) {
        const int32_t blk0 = lane >> 1;
        const int32_t i2   = lane & 1;
        for (int32_t blk = blk0; blk < nblk; blk += 16) {
#pragma unroll
            for (int g = 0; g < B; g += XB) {
                if (XB < B && g >= nb_valid) break;
                int32_t x0a[XB], x0b[XB], x1a[XB], x1b[XB];
                float xd[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nb_valid) break;
                    const q8_1_blk & xb = xr(g + b, blk);
                    const uint32_t * xw = reinterpret_cast<const uint32_t *>(xb.qs);
                    x0a[b] = static_cast<int32_t>(xw[2 * i2]);     x0b[b] = static_cast<int32_t>(xw[2 * i2 + 1]);
                    x1a[b] = static_cast<int32_t>(xw[2 * i2 + 4]); x1b[b] = static_cast<int32_t>(xw[2 * i2 + 5]);
                    xd[b]  = half_to_f32(xb.d);
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
                    const uint8_t * bp = rows[rr] + blk * 18;
                    const float dw = half_to_f32(ld_u16(bp));
                    const uint2 u  = ld_u64_2aligned(bp + 2 + 8 * i2);
                    const int32_t w0a = static_cast<int32_t>(iq4_nibbles_lo(u.x));
                    const int32_t w0b = static_cast<int32_t>(iq4_nibbles_lo(u.y));
                    const int32_t w1a = static_cast<int32_t>(iq4_nibbles_hi(u.x));
                    const int32_t w1b = static_cast<int32_t>(iq4_nibbles_hi(u.y));
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nb_valid) break;
                        int32_t dp = __dp4a(w0a, x0a[b], __dp4a(w0b, x0b[b], 0));
                        dp         = __dp4a(w1a, x1a[b], __dp4a(w1b, x1b[b], dp));
                        acc[rr][g + b] = fmaf(dw * xd[b], static_cast<float>(dp), acc[rr][g + b]);
                    }
                }
                if constexpr (XB < B) FNFL_Q35_XB_FENCE();
            }
        }
    } else if constexpr (is_iq_quarter_fmt<F>()) {
        // 4 lanes per 32-weight sub-block (8 weights = 2 grid words + one 8B x pair a lane), one 256-weight superblock
        // per warp step: the step's weight bytes and Q8_1 blocks are contiguous across the warp (the generic kernels'
        // lane-per-sub-block layout strides every load by the block size: 4-9x L1 sector amplification on Volta)
        constexpr int32_t bb = iq_block_bytes<F>();
        const int32_t nsb = nblk >> 3;
        const int32_t t   = lane >> 2; // sub-block 0..7
        const int32_t q   = lane & 3;  // quarter 0..3
        for (int32_t sb = 0; sb < nsb; ++sb) {
            const int32_t blk = sb * 8 + t;
            int32_t xa[B], xb[B];
            float xd[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                if (b >= nb_valid) break;
                const q8_1_blk & x = xr(b, blk);
                const uint32_t * xw = reinterpret_cast<const uint32_t *>(x.qs);
                xa[b] = static_cast<int32_t>(xw[2 * q]);
                xb[b] = static_cast<int32_t>(xw[2 * q + 1]);
                xd[b] = half_to_f32(x.d);
            }
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                uint32_t w0, w1;
                float    sc;
                iq_quarter<F>(rows[rr] + sb * bb, t, q, grid, w0, w1, sc);
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    if (b >= nb_valid) break;
                    const int32_t dp = __dp4a(static_cast<int32_t>(w0), xa[b], __dp4a(static_cast<int32_t>(w1), xb[b], 0));
                    acc[rr][b] = fmaf(sc * xd[b], static_cast<float>(dp), acc[rr][b]);
                }
            }
        }
    } else if constexpr (F == qfmt::bf16) {
        const int32_t k4 = K >> 2;
        for (int32_t idx = lane; idx < k4; idx += 32) {
            float4 xv[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                if (b >= nb_valid) break;
                xv[b] = reinterpret_cast<const float4 *>(x_f32 + static_cast<int64_t>(b) * K)[idx];
            }
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const uint2 w = reinterpret_cast<const uint2 *>(rows[rr])[idx];
                const float w0 = bf16_to_f32(w.x & 0xFFFFu), w1 = bf16_to_f32(w.x >> 16);
                const float w2 = bf16_to_f32(w.y & 0xFFFFu), w3 = bf16_to_f32(w.y >> 16);
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    if (b >= nb_valid) break;
                    acc[rr][b] = fmaf(w0, xv[b].x, fmaf(w1, xv[b].y, fmaf(w2, xv[b].z, fmaf(w3, xv[b].w, acc[rr][b]))));
                }
            }
        }
    } else if constexpr (F == qfmt::f16) {
        const int32_t k4 = K >> 2;
        for (int32_t idx = lane; idx < k4; idx += 32) {
            float4 xv[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                if (b >= nb_valid) break;
                xv[b] = reinterpret_cast<const float4 *>(x_f32 + static_cast<int64_t>(b) * K)[idx];
            }
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const uint2 w = reinterpret_cast<const uint2 *>(rows[rr])[idx];
                const float w0 = half_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), w1 = half_to_f32(static_cast<uint16_t>(w.x >> 16));
                const float w2 = half_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), w3 = half_to_f32(static_cast<uint16_t>(w.y >> 16));
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    if (b >= nb_valid) break;
                    acc[rr][b] = fmaf(w0, xv[b].x, fmaf(w1, xv[b].y, fmaf(w2, xv[b].z, fmaf(w3, xv[b].w, acc[rr][b]))));
                }
            }
        }
    } else if constexpr (F == qfmt::f32) {
        const int32_t k4 = K >> 2;
        for (int32_t idx = lane; idx < k4; idx += 32) {
            float4 xv[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                if (b >= nb_valid) break;
                xv[b] = reinterpret_cast<const float4 *>(x_f32 + static_cast<int64_t>(b) * K)[idx];
            }
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const float4 w = reinterpret_cast<const float4 *>(rows[rr])[idx];
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    if (b >= nb_valid) break;
                    acc[rr][b] = fmaf(w.x, xv[b].x, fmaf(w.y, xv[b].y, fmaf(w.z, xv[b].z, fmaf(w.w, xv[b].w, acc[rr][b]))));
                }
            }
        }
    }
}

// Launch bound of the decode GEMV kernels. HIP: wide copy-burst batches (k_max_b < B <= k_max_verify) take a 128-thread
// bound, which lifts gfx1030's default 128-VGPR cap so the B-row K-quant accumulators stay in registers (no scratch
// spills); B <= k_max_b keeps 1024 = the HIP default, so the tuned MTP-verify kernels compile exactly as before.
// CUDA: no bound (nvcc already allows 255 registers; a 1024 bound would cap it at 64).
#ifdef FNFL_HIP
#define FNFL_Q35_GEMV_BOUNDS(B) __launch_bounds__((B) > k_max_b ? 128 : 1024)
#else
#define FNFL_Q35_GEMV_BOUNDS(B)
#endif

template <qfmt F, int B>
__global__ FNFL_Q35_GEMV_BOUNDS(B) void qgemv_decode_t_kernel(qmat w, const float * __restrict__ x_f32,
                                                               const q8_1_blk * __restrict__ xq,
                                                               float * __restrict__ y) {
    constexpr int R = 2;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r0   = static_cast<int32_t>((blockIdx.x * (blockDim.x >> 5) + warp) * R);
    if (r0 >= w.rows) return;
    const int32_t n_valid = min(R, w.rows - r0);

    const uint8_t * rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        rows[rr] = w.data + static_cast<int64_t>(min(r0 + rr, w.rows - 1)) * w.row_bytes;
    }

    float acc[R][B];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < B; ++b) acc[rr][b] = 0.0f;
    }

    const int32_t nblk = w.cols >> 5;
    multi_row_dot_t<F, B, R>(
        rows, n_valid, w.cols, x_f32, [&](int b, int32_t blk) -> const q8_1_blk & { return xq[b * nblk + blk]; }, B,
        w.grid, lane, acc);

#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        if (rr >= n_valid) break;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float sum = warp_sum(acc[rr][b]);
            if (lane == 0) {
                y[static_cast<int64_t>(b) * w.rows + r0 + rr] = sum;
            }
        }
    }
}

template <qfmt F, int B>
__global__ FNFL_Q35_GEMV_BOUNDS(B) void qgemv_swiglu_t_kernel(qmat w_gate, qmat w_up, const float * __restrict__ x_f32,
                                                               const q8_1_blk * __restrict__ xq,
                                                               float * __restrict__ out_f32) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r    = static_cast<int32_t>(blockIdx.x * (blockDim.x >> 5) + warp);
    if (r >= w_gate.rows) return;

    // Single pass: row[0] = gate[r], row[1] = up[r] -> x loaded ONCE and reused for BOTH!
    const uint8_t * rows[2] = {
        w_gate.data + static_cast<int64_t>(r) * w_gate.row_bytes,
        w_up.data   + static_cast<int64_t>(r) * w_up.row_bytes
    };
    float acc[2][B];
#pragma unroll
    for (int b = 0; b < B; ++b) { acc[0][b] = 0.0f; acc[1][b] = 0.0f; }

    const int32_t nblk = w_gate.cols >> 5;
    multi_row_dot_t<F, B, 2>(
        rows, 2, w_gate.cols, x_f32, [&](int b, int32_t blk) -> const q8_1_blk & { return xq[b * nblk + blk]; }, B,
        w_gate.grid, lane, acc);

#pragma unroll
    for (int b = 0; b < B; ++b) {
        const float gv = warp_sum(acc[0][b]);
        const float uv = warp_sum(acc[1][b]);
        if (lane == 0) {
            out_f32[static_cast<int64_t>(b) * w_gate.rows + r] = silu_f(gv) * uv;
        }
    }
}

// ---- Wide-B verify GEMV (DFlash2 B = 1 + n_draft up to k_max_verify) ----
// multi_row_dot_t keeps all B x-rows of a step in registers and, for Q4_K/Q5_K/Q4_0, guards the q8_1 sum term with
// `if (i2 == 0)`: at B = 8 that compiles to one divergent branch per x-row (~34 s_cbranch_execz), 6-8 separate x loads
// per row with 64-bit address math, and 150-190 VGPRs (5-6 waves/SIMD on gfx1030). The wide kernels below decode the
// R weight rows of a step ONCE into registers, then stream the B x-rows one at a time (4 loads per row: one dword for
// the {d, s} pair + one 8-byte qs pair per q8_1 block, 32-bit offsets from a uniform base), with the sum term applied
// through a select instead of a branch. Every acc[r][b] sees exactly the same fmaf sequence (same lane slice, same
// operands, same order) as multi_row_dot_t, and the same warp_sum tree, so the wide path stays bit-identical to B = 1.
namespace wide {

// x-row byte stride and loads (q8_1_blk is 4-byte aligned: never wider than 4-byte loads on CUDA)
__device__ __forceinline__ uint32_t ldx32(const uint8_t * __restrict__ p) {
    return *reinterpret_cast<const uint32_t *>(p);
}
__device__ __forceinline__ float x_d(uint32_t ds) { return half_to_f32(static_cast<uint16_t>(ds & 0xFFFFu)); }
__device__ __forceinline__ float x_s(uint32_t ds) { return half_to_f32(static_cast<uint16_t>(ds >> 16)); }

// 4 IQ4_NL codes for the low nibbles of the 4 bytes of n, packed as int8 (== iq4_nibbles_lo bit for bit). HIP: two
// v_perm_b32 table lookups + a byte select instead of 4 divergent constant-memory byte loads.
__device__ __forceinline__ uint32_t iq4_lut4(uint32_t n) {
    return fn::iq4nl::lut4_lo(n);
}

// Scheduling fence: keeps every load of a step issued ahead of its first use. Without it gfx1030's occupancy-first
// scheduler sinks each x-row load to its first dp4a (load, wait, compute per x-row). No-op on CUDA.
#ifdef FNFL_HIP
#define FNFL_Q35_SCHED_FENCE() __builtin_amdgcn_sched_barrier(0)
#else
#define FNFL_Q35_SCHED_FENCE() ((void) 0)
#endif

// Per-lane dot products of R weight rows against B q8_1 x-rows (x passed as bytes: row b starts at b * nblk * 36).
// Each step issues the raw weight loads of the R rows, then every x load of the step (at most 6 dwords per x-row),
// fences, decodes the weights and accumulates x-row by x-row (partial vmcnt waits), so all loads overlap without the
// 8 per-row float arrays of multi_row_dot_t.
template <qfmt F, int B, int R>
__device__ __forceinline__ void row_dot(const uint8_t * const (&rows)[R], int32_t K,
                                        const uint8_t * __restrict__ xb, int32_t lane, float (&acc)[R][B]) {
    const int32_t  nblk    = K >> 5;
    const uint32_t xstride = static_cast<uint32_t>(nblk) * 36u; // bytes per x-row

    if constexpr (F == qfmt::q5_k || F == qfmt::q4_k) {
        constexpr int32_t sbb = (F == qfmt::q5_k) ? 176 : 144;
        constexpr int32_t qso = (F == qfmt::q5_k) ? 48 : 16;
        const int32_t nsb     = nblk >> 3;
        const int32_t sb_lane = lane >> 4;
        const int32_t sub     = lane & 15;
        const int32_t chunk   = sub >> 2;
        const int32_t i2      = sub & 3;
        const int32_t sh0     = 2 * chunk;
        const int32_t sh1     = 2 * chunk + 1;
        const bool    sum_ln  = (i2 == 0);
        for (int32_t sb = sb_lane; sb < nsb; sb += 2) {
            uint4 hdr[R];
            uint2 hq[R], uq[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const uint8_t * bp = rows[rr] + sb * sbb;
                hdr[rr] = *reinterpret_cast<const uint4 *>(bp);
                uq[rr]  = *reinterpret_cast<const uint2 *>(bp + qso + 8 * sub);
                if constexpr (F == qfmt::q5_k) hq[rr] = *reinterpret_cast<const uint2 *>(bp + 16 + 8 * i2);
            }
            uint32_t xds[B][2], xv[B][4];
            const uint32_t o0 = static_cast<uint32_t>(sb * 8 + sh0) * 36u;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const uint8_t * x0 = xb + (b * xstride + o0);
                xds[b][0] = ldx32(x0);              xds[b][1] = ldx32(x0 + 36);
                xv[b][0]  = ldx32(x0 + 4 + 8 * i2);  xv[b][1]  = ldx32(x0 + 8 + 8 * i2);
                xv[b][2]  = ldx32(x0 + 40 + 8 * i2); xv[b][3]  = ldx32(x0 + 44 + 8 * i2);
            }
            FNFL_Q35_SCHED_FENCE();
            float   ds0[R], ds1[R], dm0[R], dm1[R];
            int32_t w0a[R], w0b[R], w1a[R], w1b[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const float d    = half_to_f32(hdr[rr].x & 0xFFFFu);
                const float dmin = half_to_f32(hdr[rr].x >> 16);
                uint32_t s0, m0, s1, m1;
                decode_k4_scales_pair(hdr[rr].y, hdr[rr].z, hdr[rr].w, chunk, sh0, sh1, s0, m0, s1, m1);
                ds0[rr] = d * static_cast<float>(s0); dm0[rr] = dmin * static_cast<float>(m0);
                ds1[rr] = d * static_cast<float>(s1); dm1[rr] = dmin * static_cast<float>(m1);
                const uint2 u = uq[rr];
                if constexpr (F == qfmt::q5_k) {
                    const uint2 h = hq[rr];
                    w0a[rr] = static_cast<int32_t>((u.x & 0x0f0f0f0fu) | (((h.x >> sh0) & 0x01010101u) << 4));
                    w0b[rr] = static_cast<int32_t>((u.y & 0x0f0f0f0fu) | (((h.y >> sh0) & 0x01010101u) << 4));
                    w1a[rr] = static_cast<int32_t>(((u.x >> 4) & 0x0f0f0f0fu) | (((h.x >> sh1) & 0x01010101u) << 4));
                    w1b[rr] = static_cast<int32_t>(((u.y >> 4) & 0x0f0f0f0fu) | (((h.y >> sh1) & 0x01010101u) << 4));
                } else {
                    w0a[rr] = static_cast<int32_t>(u.x & 0x0f0f0f0fu);
                    w0b[rr] = static_cast<int32_t>(u.y & 0x0f0f0f0fu);
                    w1a[rr] = static_cast<int32_t>((u.x >> 4) & 0x0f0f0f0fu);
                    w1b[rr] = static_cast<int32_t>((u.y >> 4) & 0x0f0f0f0fu);
                }
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float xd0 = x_d(xds[b][0]), xd1 = x_d(xds[b][1]);
                const float xs0 = x_s(xds[b][0]), xs1 = x_s(xds[b][1]);
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int32_t dp0 = __dp4a(w0a[rr], static_cast<int32_t>(xv[b][0]), __dp4a(w0b[rr], static_cast<int32_t>(xv[b][1]), 0));
                    const int32_t dp1 = __dp4a(w1a[rr], static_cast<int32_t>(xv[b][2]), __dp4a(w1b[rr], static_cast<int32_t>(xv[b][3]), 0));
                    float a = acc[rr][b];
                    a = fmaf(ds0[rr] * xd0, static_cast<float>(dp0), a);
                    a = fmaf(ds1[rr] * xd1, static_cast<float>(dp1), a);
                    const float am = fmaf(-dm1[rr], xs1, fmaf(-dm0[rr], xs0, a));
                    acc[rr][b] = sum_ln ? am : a;
                }
            }
        }
    } else if constexpr (F == qfmt::q6_k) {
        const int32_t nsb     = nblk >> 3;
        const int32_t sb_lane = lane >> 4;
        const int32_t sub     = lane & 15;
        const int32_t n       = sub >> 3;
        const int32_t p       = (sub >> 2) & 1;
        const int32_t i2      = sub & 3;
        const int32_t is_half = i2 >> 1;
        const int32_t shA     = 2 * p;
        const int32_t shB     = 2 * (p + 2);
        for (int32_t sb = sb_lane; sb < nsb; sb += 2) {
            uint2   uq[R], hq[R];
            int32_t scAi[R], scBi[R];
            uint16_t dh[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const uint8_t * bp = rows[rr] + sb * 210;
                uq[rr] = ld_u64_2aligned(bp + 8 * sub);
                hq[rr] = ld_u64_2aligned(bp + 128 + 32 * n + 8 * i2);
                const int8_t * sc = reinterpret_cast<const int8_t *>(bp + 192 + 8 * n);
                scAi[rr] = sc[2 * p + is_half];
                scBi[rr] = sc[2 * (p + 2) + is_half];
                dh[rr]   = ld_u16(bp + 208);
            }
            uint32_t xds[B][2], xv[B][4];
            const uint32_t oA = static_cast<uint32_t>(sb * 8 + 4 * n + p) * 36u;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const uint8_t * xA = xb + (b * xstride + oA);
                xds[b][0] = ldx32(xA);              xds[b][1] = ldx32(xA + 72);
                xv[b][0]  = ldx32(xA + 4 + 8 * i2);  xv[b][1]  = ldx32(xA + 8 + 8 * i2);
                xv[b][2]  = ldx32(xA + 76 + 8 * i2); xv[b][3]  = ldx32(xA + 80 + 8 * i2);
            }
            FNFL_Q35_SCHED_FENCE();
            float   scA[R], scB[R];
            int32_t wAa[R], wAb[R], wBa[R], wBb[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const float d = half_to_f32(dh[rr]);
                scA[rr] = d * static_cast<float>(scAi[rr]);
                scB[rr] = d * static_cast<float>(scBi[rr]);
                const uint2 u = uq[rr], h = hq[rr];
                wAa[rr] = q6_signed4((u.x & 0x0f0f0f0fu) | (((h.x >> shA) & 0x03030303u) << 4));
                wAb[rr] = q6_signed4((u.y & 0x0f0f0f0fu) | (((h.y >> shA) & 0x03030303u) << 4));
                wBa[rr] = q6_signed4(((u.x >> 4) & 0x0f0f0f0fu) | (((h.x >> shB) & 0x03030303u) << 4));
                wBb[rr] = q6_signed4(((u.y >> 4) & 0x0f0f0f0fu) | (((h.y >> shB) & 0x03030303u) << 4));
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float xdA = x_d(xds[b][0]), xdB = x_d(xds[b][1]);
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int32_t dpA = __dp4a(wAa[rr], static_cast<int32_t>(xv[b][0]), __dp4a(wAb[rr], static_cast<int32_t>(xv[b][1]), 0));
                    const int32_t dpB = __dp4a(wBa[rr], static_cast<int32_t>(xv[b][2]), __dp4a(wBb[rr], static_cast<int32_t>(xv[b][3]), 0));
                    acc[rr][b] = fmaf(scA[rr] * xdA, static_cast<float>(dpA), acc[rr][b]);
                    acc[rr][b] = fmaf(scB[rr] * xdB, static_cast<float>(dpB), acc[rr][b]);
                }
            }
        }
    } else if constexpr (F == qfmt::iq4_xs) {
        const int32_t nsb     = nblk >> 3;
        const int32_t sb_lane = lane >> 4;
        const int32_t sub     = lane & 15;
        const int32_t ib      = sub >> 1;
        const int32_t i2      = sub & 1;
        for (int32_t sb = sb_lane; sb < nsb; sb += 2) {
            uint2 hdr[R], uq[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const uint8_t * bp = rows[rr] + sb * 136;
                hdr[rr] = *reinterpret_cast<const uint2 *>(bp);
                uq[rr]  = *reinterpret_cast<const uint2 *>(bp + 8 + 8 * sub);
            }
            uint32_t xds[B], xv[B][4];
            const uint32_t o = static_cast<uint32_t>(sb * 8 + ib) * 36u;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const uint8_t * x = xb + (b * xstride + o);
                xds[b]   = ldx32(x);
                xv[b][0] = ldx32(x + 4 + 8 * i2);  xv[b][1] = ldx32(x + 8 + 8 * i2);
                xv[b][2] = ldx32(x + 20 + 8 * i2); xv[b][3] = ldx32(x + 24 + 8 * i2);
            }
            FNFL_Q35_SCHED_FENCE();
            float   dl[R];
            int32_t w0a[R], w0b[R], w1a[R], w1b[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const float    d  = half_to_f32(hdr[rr].x & 0xFFFFu);
                const uint32_t sh = hdr[rr].x >> 16;
                const uint32_t sl = (hdr[rr].y >> (4 * ib)) & 0xFu;
                const int32_t  ls = static_cast<int32_t>(sl | (((sh >> (2 * ib)) & 3u) << 4));
                dl[rr] = d * static_cast<float>(ls - 32);
                const uint2 u = uq[rr];
                w0a[rr] = static_cast<int32_t>(iq4_lut4(u.x));      w0b[rr] = static_cast<int32_t>(iq4_lut4(u.y));
                w1a[rr] = static_cast<int32_t>(iq4_lut4(u.x >> 4)); w1b[rr] = static_cast<int32_t>(iq4_lut4(u.y >> 4));
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float xd = x_d(xds[b]);
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    int32_t dp = __dp4a(w0a[rr], static_cast<int32_t>(xv[b][0]), __dp4a(w0b[rr], static_cast<int32_t>(xv[b][1]), 0));
                    dp         = __dp4a(w1a[rr], static_cast<int32_t>(xv[b][2]), __dp4a(w1b[rr], static_cast<int32_t>(xv[b][3]), dp));
                    acc[rr][b] = fmaf(dl[rr] * xd, static_cast<float>(dp), acc[rr][b]);
                }
            }
        }
    } else if constexpr (F == qfmt::q8_0) {
        const int32_t blk0 = lane >> 2;
        const int32_t i2   = lane & 3;
        for (int32_t blk = blk0; blk < nblk; blk += 8) {
            uint16_t dh[R];
            uint2    wq[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const uint8_t * bp = rows[rr] + blk * 34;
                dh[rr] = ld_u16(bp);
                wq[rr] = ld_u64_2aligned(bp + 2 + 8 * i2);
            }
            uint32_t xds[B], xv[B][2];
            const uint32_t o = static_cast<uint32_t>(blk) * 36u;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const uint8_t * x = xb + (b * xstride + o);
                xds[b]   = ldx32(x);
                xv[b][0] = ldx32(x + 4 + 8 * i2); xv[b][1] = ldx32(x + 8 + 8 * i2);
            }
            FNFL_Q35_SCHED_FENCE();
            float dw[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) dw[rr] = half_to_f32(dh[rr]);
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float xd = x_d(xds[b]);
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    const int32_t dp = __dp4a(static_cast<int32_t>(wq[rr].x), static_cast<int32_t>(xv[b][0]),
                                              __dp4a(static_cast<int32_t>(wq[rr].y), static_cast<int32_t>(xv[b][1]), 0));
                    acc[rr][b] = fmaf(dw[rr] * xd, static_cast<float>(dp), acc[rr][b]);
                }
            }
        }
    } else if constexpr (F == qfmt::q4_0 || F == qfmt::iq4_nl) {
        const int32_t blk0   = lane >> 1;
        const int32_t i2     = lane & 1;
        const bool    sum_ln = (i2 == 0);
        for (int32_t blk = blk0; blk < nblk; blk += 16) {
            uint16_t dh[R];
            uint2    uq[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const uint8_t * bp = rows[rr] + blk * 18;
                dh[rr] = ld_u16(bp);
                uq[rr] = ld_u64_2aligned(bp + 2 + 8 * i2);
            }
            uint32_t xds[B], xv[B][4];
            const uint32_t o = static_cast<uint32_t>(blk) * 36u;
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const uint8_t * x = xb + (b * xstride + o);
                xds[b]   = ldx32(x);
                xv[b][0] = ldx32(x + 4 + 8 * i2);  xv[b][1] = ldx32(x + 8 + 8 * i2);
                xv[b][2] = ldx32(x + 20 + 8 * i2); xv[b][3] = ldx32(x + 24 + 8 * i2);
            }
            FNFL_Q35_SCHED_FENCE();
            float   dw[R];
            int32_t w0a[R], w0b[R], w1a[R], w1b[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                dw[rr] = half_to_f32(dh[rr]);
                const uint2 u = uq[rr];
                if constexpr (F == qfmt::q4_0) {
                    w0a[rr] = static_cast<int32_t>(u.x & 0x0f0f0f0fu);
                    w0b[rr] = static_cast<int32_t>(u.y & 0x0f0f0f0fu);
                    w1a[rr] = static_cast<int32_t>((u.x >> 4) & 0x0f0f0f0fu);
                    w1b[rr] = static_cast<int32_t>((u.y >> 4) & 0x0f0f0f0fu);
                } else {
                    w0a[rr] = static_cast<int32_t>(iq4_lut4(u.x));      w0b[rr] = static_cast<int32_t>(iq4_lut4(u.y));
                    w1a[rr] = static_cast<int32_t>(iq4_lut4(u.x >> 4)); w1b[rr] = static_cast<int32_t>(iq4_lut4(u.y >> 4));
                }
            }
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float xd = x_d(xds[b]);
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    int32_t dp = __dp4a(w0a[rr], static_cast<int32_t>(xv[b][0]), __dp4a(w0b[rr], static_cast<int32_t>(xv[b][1]), 0));
                    dp         = __dp4a(w1a[rr], static_cast<int32_t>(xv[b][2]), __dp4a(w1b[rr], static_cast<int32_t>(xv[b][3]), dp));
                    const float a = fmaf(dw[rr] * xd, static_cast<float>(dp), acc[rr][b]);
                    if constexpr (F == qfmt::q4_0) {
                        const float xs = 8.0f * x_s(xds[b]);
                        acc[rr][b] = sum_ln ? fmaf(-dw[rr], xs, a) : a;
                    } else {
                        acc[rr][b] = a;
                    }
                }
            }
        }
    }
}

// Formats routed to the wide kernels. BF16/F32 keep the float x path of multi_row_dot_t. Q8_0 GEMV keeps it too (it is
// branch-free already: 101.6 vs 108.4 us at B = 8, K = 8704 on gfx1030), but Q8_0 SwiGLU goes wide (278 -> 204 us).
template <qfmt F>
constexpr bool has_wide_gemv = F == qfmt::q4_0 || F == qfmt::iq4_nl || F == qfmt::q4_k || F == qfmt::q5_k ||
                               F == qfmt::q6_k || F == qfmt::iq4_xs;
template <qfmt F>
constexpr bool has_wide_swiglu = has_wide_gemv<F> || F == qfmt::q8_0;

constexpr int k_rows  = 2; // GEMV weight rows per warp (8 rows / 128-thread block); R = 4 measured slower at B = 8
// SwiGLU (gate, up) row pairs per warp. gfx1030: 2 pairs (8 output rows / block; 1 pair measured 3-8% slower at
// B = 8). sm_70: 1 pair keeps ptxas at <= 128 registers like the old kernel (2 pairs = 164-168 at B = 8, unmeasured).
#ifdef FNFL_HIP
constexpr int k_pairs = 2;
#else
constexpr int k_pairs = 1;
#endif
constexpr int k_min_b = 2; // B = 1 keeps multi_row_dot_t (wide measured +5% slower for Q6_K at K = 8704)

template <qfmt F, int B>
__global__ __launch_bounds__(128) void gemv_kernel(qmat w, const uint8_t * __restrict__ xb, float * __restrict__ y) {
    constexpr int R = k_rows;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r0   = static_cast<int32_t>((blockIdx.x * (blockDim.x >> 5) + warp) * R);
    if (r0 >= w.rows) return;

    const uint8_t * rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        rows[rr] = w.data + static_cast<int64_t>(min(r0 + rr, w.rows - 1)) * w.row_bytes;
    }
    float acc[R][B];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < B; ++b) acc[rr][b] = 0.0f;
    }

    row_dot<F, B, R>(rows, w.cols, xb, lane, acc);

#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        if (r0 + rr >= w.rows) break;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float sum = warp_sum(acc[rr][b]);
            if (lane == 0) y[static_cast<int64_t>(b) * w.rows + r0 + rr] = sum;
        }
    }
}

// Fused SwiGLU: each warp takes P = k_pairs output rows as (gate, up) row pairs sharing every x load.
template <qfmt F, int B>
__global__ __launch_bounds__(128) void swiglu_kernel(qmat w_gate, qmat w_up, const uint8_t * __restrict__ xb,
                                                     float * __restrict__ out_f32) {
    constexpr int P = k_pairs;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r0   = static_cast<int32_t>((blockIdx.x * (blockDim.x >> 5) + warp) * P);
    if (r0 >= w_gate.rows) return;

    const uint8_t * rows[2 * P];
#pragma unroll
    for (int j = 0; j < P; ++j) {
        const int64_t r = min(r0 + j, w_gate.rows - 1);
        rows[2 * j]     = w_gate.data + r * w_gate.row_bytes;
        rows[2 * j + 1] = w_up.data   + r * w_up.row_bytes;
    }
    float acc[2 * P][B];
#pragma unroll
    for (int rr = 0; rr < 2 * P; ++rr) {
#pragma unroll
        for (int b = 0; b < B; ++b) acc[rr][b] = 0.0f;
    }

    row_dot<F, B, 2 * P>(rows, w_gate.cols, xb, lane, acc);

#pragma unroll
    for (int j = 0; j < P; ++j) {
        if (r0 + j >= w_gate.rows) break;
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float gv = warp_sum(acc[2 * j][b]);
            const float uv = warp_sum(acc[2 * j + 1][b]);
            if (lane == 0) out_f32[static_cast<int64_t>(b) * w_gate.rows + r0 + j] = silu_f(gv) * uv;
        }
    }
}

template <qfmt F, int B>
void launch_gemv(const qmat & w, const q8_1_blk * xq, float * y, cudaStream_t st) {
    const int32_t rows_per_blk = 4 * k_rows;
    gemv_kernel<F, B><<<(w.rows + rows_per_blk - 1) / rows_per_blk, 128, 0, st>>>(
        w, reinterpret_cast<const uint8_t *>(xq), y);
}

template <qfmt F, int B>
void launch_swiglu(const qmat & wg, const qmat & wu, const q8_1_blk * xq, float * out_f32, cudaStream_t st) {
    const int32_t rows_per_blk = 4 * k_pairs;
    swiglu_kernel<F, B><<<(wg.rows + rows_per_blk - 1) / rows_per_blk, 128, 0, st>>>(
        wg, wu, reinterpret_cast<const uint8_t *>(xq), out_f32);
}

} // namespace wide

// ---- Generic 32-weight sub-block decoder (every quantized GGUF format of the engine) ----
// dec32<F>(row, sb) decodes weights [32 sb, 32 sb + 32) of one row: q[i] packs weights 4i .. 4i + 3 as int8 (the
// signed formats) or unsigned codes < 128 (the formats with a min). A weight is d0 * q + m0 for words 0..3 and
// d1 * q + m1 for words 4..7 (split formats: a scale per 16 weights; else d1 == d0, m1 == m0). Layouts: the GGUF
// formats' definition (ggml-common.h). The IQ grids come from the card's grid buffer (k_grid_* offsets).

struct sub_dec {
    uint32_t q[8];
    float    d0, d1;
    float    m0, m1;
};

template <qfmt F> struct ftr {
    static constexpr bool split   = false;
    static constexpr bool has_min = false;
};
template <> struct ftr<qfmt::q4_0> { static constexpr bool split = false; static constexpr bool has_min = true; };
template <> struct ftr<qfmt::q4_1> { static constexpr bool split = false; static constexpr bool has_min = true; };
template <> struct ftr<qfmt::q5_0> { static constexpr bool split = false; static constexpr bool has_min = true; };
template <> struct ftr<qfmt::q5_1> { static constexpr bool split = false; static constexpr bool has_min = true; };
template <> struct ftr<qfmt::q2_0> { static constexpr bool split = false; static constexpr bool has_min = true; };
template <> struct ftr<qfmt::q4_k> { static constexpr bool split = false; static constexpr bool has_min = true; };
template <> struct ftr<qfmt::q5_k> { static constexpr bool split = false; static constexpr bool has_min = true; };
template <> struct ftr<qfmt::q2_k> { static constexpr bool split = true;  static constexpr bool has_min = true; };
template <> struct ftr<qfmt::q3_k> { static constexpr bool split = true;  static constexpr bool has_min = false; };
template <> struct ftr<qfmt::q6_k> { static constexpr bool split = true;  static constexpr bool has_min = false; };
template <> struct ftr<qfmt::iq2_xs> { static constexpr bool split = true; static constexpr bool has_min = false; };
template <> struct ftr<qfmt::iq2_s>  { static constexpr bool split = true; static constexpr bool has_min = false; };

__device__ __forceinline__ uint32_t pack_q2(uint32_t x) {
    return (x & 3u) | (((x >> 2) & 3u) << 8) | (((x >> 4) & 3u) << 16) | (((x >> 6) & 3u) << 24);
}

// Q3_K scale k (0..15) of the 12 packed bytes, minus 32
__device__ __forceinline__ int32_t q3k_scale(const uint8_t * sc, int32_t k) {
    const int32_t lo = k < 8 ? (sc[k] & 0xF) : (sc[k - 8] >> 4);
    const int32_t hi = (sc[8 + (k & 3)] >> (2 * (k >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

template <qfmt F>
__device__ __forceinline__ void dec32(const uint8_t * __restrict__ row, int32_t sb, const uint8_t * __restrict__ grid,
                                      sub_dec & o) {
    o.m0 = 0.0f;
    o.m1 = 0.0f;
    if constexpr (F == qfmt::q8_0) {
        const uint8_t * b = row + sb * 34;
        o.d0 = o.d1 = half_to_f32(ld_u16(b));
#pragma unroll
        for (int i = 0; i < 8; ++i) o.q[i] = ld32_a2(b + 2 + 4 * i);
    } else if constexpr (F == qfmt::q4_0 || F == qfmt::q4_1) {
        constexpr int32_t bb = F == qfmt::q4_0 ? 18 : 20;
        constexpr int32_t qo = F == qfmt::q4_0 ? 2 : 4;
        const uint8_t * b = row + sb * bb;
        const float d = half_to_f32(ld_u16(b));
        o.d0 = o.d1 = d;
        o.m0 = o.m1 = (F == qfmt::q4_0) ? -8.0f * d : half_to_f32(ld_u16(b + 2));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ld32_a2(b + qo + 4 * i);
            o.q[i]     = u & 0x0f0f0f0fu;
            o.q[i + 4] = (u >> 4) & 0x0f0f0f0fu;
        }
    } else if constexpr (F == qfmt::q5_0 || F == qfmt::q5_1) {
        constexpr int32_t bb = F == qfmt::q5_0 ? 22 : 24;
        constexpr int32_t ho = F == qfmt::q5_0 ? 2 : 4;
        const uint8_t * b = row + sb * bb;
        const float d = half_to_f32(ld_u16(b));
        o.d0 = o.d1 = d;
        o.m0 = o.m1 = (F == qfmt::q5_0) ? -16.0f * d : half_to_f32(ld_u16(b + 2));
        const uint32_t qh = ld32_a2(b + ho);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ld32_a2(b + ho + 4 + 4 * i);
            o.q[i]     = (u & 0x0f0f0f0fu) | (spread4(qh >> (4 * i)) << 4);
            o.q[i + 4] = ((u >> 4) & 0x0f0f0f0fu) | (spread4(qh >> (16 + 4 * i)) << 4);
        }
    } else if constexpr (F == qfmt::q2_0) {
        const uint8_t * b = row + (sb >> 1) * 18;
        const float d = half_to_f32(ld_u16(b));
        o.d0 = o.d1 = d;
        o.m0 = o.m1 = -d;
        const uint8_t * qs = b + 2 + 8 * (sb & 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) o.q[i] = pack_q2(qs[i]);
    } else if constexpr (F == qfmt::q2_k) {
        const uint8_t * b = row + (sb >> 3) * 84;
        const int32_t s = sb & 7, n = s >> 2, j = s & 3;
        const float d = half_to_f32(ld_u16(b + 80)), dmin = half_to_f32(ld_u16(b + 82));
        const uint32_t sc0 = b[8 * n + 2 * j], sc1 = b[8 * n + 2 * j + 1];
        o.d0 = d * static_cast<float>(sc0 & 0xF);
        o.d1 = d * static_cast<float>(sc1 & 0xF);
        o.m0 = -dmin * static_cast<float>(sc0 >> 4);
        o.m1 = -dmin * static_cast<float>(sc1 >> 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) o.q[i] = (ld32_a2(b + 16 + 32 * n + 4 * i) >> (2 * j)) & 0x03030303u;
    } else if constexpr (F == qfmt::q3_k) {
        const uint8_t * b = row + (sb >> 3) * 110;
        const int32_t s = sb & 7, n = s >> 2, j = s & 3;
        const float d = half_to_f32(ld_u16(b + 108));
        o.d0 = d * static_cast<float>(q3k_scale(b + 96, 8 * n + 2 * j));
        o.d1 = d * static_cast<float>(q3k_scale(b + 96, 8 * n + 2 * j + 1));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lo = (ld32_a2(b + 32 + 32 * n + 4 * i) >> (2 * j)) & 0x03030303u;
            const uint32_t hb = (ld32_a2(b + 4 * i) >> (4 * n + j)) & 0x01010101u;
            const uint32_t v  = lo | (hb << 2);                 // 0..7 = q + 4
            const uint32_t t  = v ^ 0x04040404u;                // q as 3-bit two's complement
            o.q[i] = t | ((~v & 0x04040404u) * 0x3Eu);          // sign-extended to int8
        }
    } else if constexpr (F == qfmt::q4_k || F == qfmt::q5_k) {
        constexpr int32_t bb = F == qfmt::q4_k ? 144 : 176;
        constexpr int32_t qo = F == qfmt::q4_k ? 16 : 48;
        const uint8_t * b = row + (sb >> 3) * bb;
        const int32_t s = sb & 7, chunk = s >> 1, hi = s & 1;
        const float d = half_to_f32(ld_u16(b)), dmin = half_to_f32(ld_u16(b + 2));
        uint8_t sc, mn;
        get_scale_min_k4(s, b + 4, sc, mn);
        o.d0 = o.d1 = d * static_cast<float>(sc);
        o.m0 = o.m1 = -(dmin * static_cast<float>(mn));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t q = (ld32_a2(b + qo + 32 * chunk + 4 * i) >> (4 * hi)) & 0x0f0f0f0fu;
            if constexpr (F == qfmt::q5_k) q |= ((ld32_a2(b + 16 + 4 * i) >> s) & 0x01010101u) << 4;
            o.q[i] = q;
        }
    } else if constexpr (F == qfmt::q6_k) {
        const uint8_t * b = row + (sb >> 3) * 210;
        const int32_t s = sb & 7, n = s >> 2, qi = s & 3;
        const float d = half_to_f32(ld_u16(b + 208));
        const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192);
        o.d0 = d * static_cast<float>(sc[8 * n + 2 * qi]);
        o.d1 = d * static_cast<float>(sc[8 * n + 2 * qi + 1]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lo4 = (ld32_a2(b + 64 * n + 32 * (qi & 1) + 4 * i) >> (4 * (qi >> 1))) & 0x0f0f0f0fu;
            const uint32_t hi2 = (ld32_a2(b + 128 + 32 * n + 4 * i) >> (2 * qi)) & 0x03030303u;
            o.q[i] = static_cast<uint32_t>(q6_signed4(lo4 | (hi2 << 4)));
        }
    } else if constexpr (F == qfmt::iq4_nl) {
        const uint8_t * b = row + sb * 18;
        o.d0 = o.d1 = half_to_f32(ld_u16(b));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ld32_a2(b + 2 + 4 * i);
            o.q[i]     = iq4_nibbles_lo(u);
            o.q[i + 4] = iq4_nibbles_hi(u);
        }
    } else if constexpr (F == qfmt::iq4_xs) {
        const uint8_t * b = row + (sb >> 3) * 136;
        const int32_t ib = sb & 7;
        const float d = half_to_f32(ld_u16(b));
        const uint32_t sh = ld_u16(b + 2);
        const int32_t ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3u) << 4);
        o.d0 = o.d1 = d * static_cast<float>(ls - 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ld32_a2(b + 8 + 16 * ib + 4 * i);
            o.q[i]     = iq4_nibbles_lo(u);
            o.q[i + 4] = iq4_nibbles_hi(u);
        }
    } else if constexpr (F == qfmt::iq2_xxs) {
        const uint8_t * b = row + (sb >> 3) * 66;
        const int32_t ib = sb & 7;
        const float d = half_to_f32(ld_u16(b));
        const uint32_t a0 = ld32_a2(b + 2 + 8 * ib), a1 = ld32_a2(b + 6 + 8 * ib);
        o.d0 = o.d1 = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        const uint2 * g = reinterpret_cast<const uint2 *>(grid + k_grid_iq2xxs);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2    gv = g[(a0 >> (8 * l)) & 0xFFu];
            const uint32_t sg = ksign7(a1 >> (7 * l));
            o.q[2 * l]     = apply_sign(gv.x, smask4(sg));
            o.q[2 * l + 1] = apply_sign(gv.y, smask4(sg >> 4));
        }
    } else if constexpr (F == qfmt::iq2_xs) {
        const uint8_t * b = row + (sb >> 3) * 74;
        const int32_t ib = sb & 7;
        const float d = half_to_f32(ld_u16(b));
        const uint32_t sc = b[66 + ib];
        o.d0 = d * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f;
        o.d1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const uint2 * g = reinterpret_cast<const uint2 *>(grid + k_grid_iq2xs);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t v  = ld_u16(b + 2 + 2 * (4 * ib + l));
            const uint2    gv = g[v & 511u];
            const uint32_t sg = ksign7(v >> 9);
            o.q[2 * l]     = apply_sign(gv.x, smask4(sg));
            o.q[2 * l + 1] = apply_sign(gv.y, smask4(sg >> 4));
        }
    } else if constexpr (F == qfmt::iq2_s) {
        const uint8_t * b = row + (sb >> 3) * 82;
        const int32_t ib = sb & 7;
        const float d = half_to_f32(ld_u16(b));
        const uint32_t sc = b[74 + ib];
        const uint32_t qh = b[66 + ib];
        o.d0 = d * (0.5f + static_cast<float>(sc & 0xF)) * 0.25f;
        o.d1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const uint2 * g = reinterpret_cast<const uint2 *>(grid + k_grid_iq2s);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u);
            const uint2    gv  = g[idx];
            const uint32_t sg  = b[34 + 4 * ib + l];
            o.q[2 * l]     = apply_sign(gv.x, smask4(sg));
            o.q[2 * l + 1] = apply_sign(gv.y, smask4(sg >> 4));
        }
    } else if constexpr (F == qfmt::iq3_xxs) {
        const uint8_t * b = row + (sb >> 3) * 98;
        const int32_t ib = sb & 7;
        const float d = half_to_f32(ld_u16(b));
        const uint32_t aux = ld32_a2(b + 66 + 4 * ib);
        o.d0 = o.d1 = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t * g = reinterpret_cast<const uint32_t *>(grid + k_grid_iq3xxs);
        const uint8_t * qs = b + 2 + 8 * ib;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = ksign7(aux >> (7 * l));
            o.q[2 * l]     = apply_sign(g[qs[2 * l]], smask4(sg));
            o.q[2 * l + 1] = apply_sign(g[qs[2 * l + 1]], smask4(sg >> 4));
        }
    } else if constexpr (F == qfmt::iq3_s) {
        const uint8_t * b = row + (sb >> 3) * 110;
        const int32_t ib = sb & 7;
        const float d = half_to_f32(ld_u16(b));
        const uint32_t nib = (b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu;
        o.d0 = o.d1 = d * static_cast<float>(1 + 2 * static_cast<int32_t>(nib));
        const uint32_t * g = reinterpret_cast<const uint32_t *>(grid + k_grid_iq3s);
        const uint8_t * qs = b + 2 + 8 * ib;
        const uint32_t qh = b[66 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i1 = qs[2 * l]     | ((qh << (8 - 2 * l)) & 256u);
            const uint32_t i2 = qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u);
            const uint32_t sg = b[74 + 4 * ib + l];
            o.q[2 * l]     = apply_sign(g[i1], smask4(sg));
            o.q[2 * l + 1] = apply_sign(g[i2], smask4(sg >> 4));
        }
    } else {
        // F32 / F16 / BF16 never reach the sub-block decoder (float paths)
#pragma unroll
        for (int i = 0; i < 8; ++i) o.q[i] = 0u;
        o.d0 = o.d1 = 0.0f;
    }
}

// one decoded sub-block against one Q8_1 activation block
template <qfmt F>
__device__ __forceinline__ float sub_dot(const sub_dec & w, const q8_1_blk & x) {
    const uint32_t * xw = reinterpret_cast<const uint32_t *>(x.qs);
    uint32_t xv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = xw[i];
    int32_t lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) lo = __dp4a(static_cast<int32_t>(w.q[i]), static_cast<int32_t>(xv[i]), lo);
#pragma unroll
    for (int i = 4; i < 8; ++i) hi = __dp4a(static_cast<int32_t>(w.q[i]), static_cast<int32_t>(xv[i]), hi);
    const float xd = half_to_f32(x.d);
    float r;
    if constexpr (ftr<F>::split) {
        r = fmaf(w.d1 * xd, static_cast<float>(hi), (w.d0 * xd) * static_cast<float>(lo));
    } else {
        r = (w.d0 * xd) * static_cast<float>(lo + hi);
    }
    if constexpr (ftr<F>::has_min) {
        if constexpr (ftr<F>::split) {
            int32_t slo = 0, shi = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) slo = __dp4a(static_cast<int32_t>(xv[i]), 0x01010101, slo);
#pragma unroll
            for (int i = 4; i < 8; ++i) shi = __dp4a(static_cast<int32_t>(xv[i]), 0x01010101, shi);
            r = fmaf(w.m0 * xd, static_cast<float>(slo), r);
            r = fmaf(w.m1 * xd, static_cast<float>(shi), r);
        } else {
            r = fmaf(w.m0, half_to_f32(x.s), r);
        }
    }
    return r;
}

// the 32 F32 values of a decoded sub-block
template <qfmt F>
__device__ __forceinline__ void sub_values(const sub_dec & w, float (&v)[32]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float d = i < 4 ? w.d0 : w.d1;
        const float m = i < 4 ? w.m0 : w.m1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float q = static_cast<float>(static_cast<int8_t>((w.q[i] >> (8 * k)) & 0xFFu));
            v[4 * i + k] = ftr<F>::has_min ? fmaf(d, q, m) : d * q;
        }
    }
}

// lanes a row takes in the generic kernels: the largest power of two <= min(32, sub-blocks a row)
inline int32_t gen_lanes(int32_t cols) {
    const int32_t nsb = cols >> 5;
    int32_t l = 32;
    while (l > 1 && l > nsb) l >>= 1;
    return l;
}

// Per-lane-group dot of R weight rows against NB Q8_1 x rows over a row's sub-blocks sb = sub, sub + L, ... (the
// group's partial sums; the caller reduces over the L lanes). x rows past nb_valid are skipped (block-uniform).
template <qfmt F, int NB, int R>
__device__ __forceinline__ void gen_dot(const uint8_t * const (&rows)[R], int32_t nsb, int32_t sub, int32_t L,
                                        const uint8_t * __restrict__ grid, const q8_1_blk * const (&xr)[NB],
                                        int32_t nb_valid, float (&acc)[R][NB]) {
    for (int32_t sb = sub; sb < nsb; sb += L) {
        sub_dec dd[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) dec32<F>(rows[rr], sb, grid, dd[rr]);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b >= nb_valid) break;
            const q8_1_blk & x = xr[b][sb];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) acc[rr][b] += sub_dot<F>(dd[rr], x);
        }
    }
}

__device__ __forceinline__ float group_sum(float v, int32_t L) {
    for (int32_t off = L >> 1; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Generic decode GEMV for the formats without a tuned kernel: each warp takes R rows a lane group (32 / L groups),
// 128 threads a block. Batch-invariant (row b's sums do not depend on B).
template <qfmt F, int B>
__global__ __launch_bounds__(128) void gen_gemv_kernel(qmat w, const q8_1_blk * __restrict__ xq, float * __restrict__ y,
                                                       int32_t L) {
    constexpr int R = 2;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t grp  = lane / L, sub = lane % L;
    const int32_t gpw  = 32 / L;
    const int32_t r0   = ((static_cast<int32_t>(blockIdx.x) * 4 + warp) * gpw + grp) * R;
    const int32_t nsb  = w.cols >> 5;

    const uint8_t * rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        rows[rr] = w.data + static_cast<int64_t>(min(r0 + rr, w.rows - 1)) * w.row_bytes;
    }
    const q8_1_blk * xr[B];
#pragma unroll
    for (int b = 0; b < B; ++b) xr[b] = xq + static_cast<int64_t>(b) * nsb;
    float acc[R][B];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < B; ++b) acc[rr][b] = 0.0f;
    }
    gen_dot<F, B, R>(rows, nsb, sub, L, w.grid, xr, B, acc);
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
            const float s = group_sum(acc[rr][b], L);
            if (sub == 0 && r0 + rr < w.rows) y[static_cast<int64_t>(b) * w.rows + r0 + rr] = s;
        }
    }
}

template <qfmt F, int B>
void launch_gen_gemv(const qmat & w, const q8_1_blk * xq, float * y, cudaStream_t st) {
    const int32_t L    = gen_lanes(w.cols);
    const int32_t rpb  = 4 * (32 / L) * 2;
    gen_gemv_kernel<F, B><<<(w.rows + rpb - 1) / rpb, 128, 0, st>>>(w, xq, y, L);
}

// ---- Generic embedding row lookup and FP16 dequantization (thread per 32-weight sub-block) ----

template <qfmt F>
__device__ __forceinline__ void row_sub_values(const uint8_t * row, int32_t sb, const uint8_t * grid, float (&v)[32]) {
    if constexpr (F == qfmt::f32) {
        const float * r = reinterpret_cast<const float *>(row) + 32 * sb;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = r[i];
    } else if constexpr (F == qfmt::f16) {
        const uint16_t * r = reinterpret_cast<const uint16_t *>(row) + 32 * sb;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = half_to_f32(r[i]);
    } else if constexpr (F == qfmt::bf16) {
        const uint16_t * r = reinterpret_cast<const uint16_t *>(row) + 32 * sb;
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = bf16_to_f32(r[i]);
    } else {
        sub_dec d;
        dec32<F>(row, sb, grid, d);
        sub_values<F>(d, v);
    }
}

template <qfmt F>
__global__ void embed_gen_kernel(qmat e, const int32_t * __restrict__ tokens, float * __restrict__ out) {
    const int32_t sb  = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t b   = static_cast<int32_t>(blockIdx.y);
    const int32_t nsb = e.cols >> 5;
    if (sb >= nsb) return;
    const uint8_t * row = e.data + static_cast<int64_t>(tokens[b]) * e.row_bytes;
    float v[32];
    row_sub_values<F>(row, sb, e.grid, v);
    float4 * o = reinterpret_cast<float4 *>(out + static_cast<int64_t>(b) * e.cols + 32 * sb);
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

template <qfmt F>
__global__ void dequant_gen_kernel(qmat w, uint16_t * __restrict__ dst) {
    const int64_t id  = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t nsb = w.cols >> 5;
    if (id >= static_cast<int64_t>(w.rows) * nsb) return;
    const int32_t r  = static_cast<int32_t>(id / nsb);
    const int32_t sb = static_cast<int32_t>(id - static_cast<int64_t>(r) * nsb);
    float v[32];
    row_sub_values<F>(w.data + static_cast<int64_t>(r) * w.row_bytes, sb, w.grid, v);
    uint16_t * o = dst + static_cast<int64_t>(r) * w.cols + 32 * sb;
#pragma unroll
    for (int i = 0; i < 32; i += 2) {
        const uint32_t p = static_cast<uint32_t>(f32_to_half(v[i])) | (static_cast<uint32_t>(f32_to_half(v[i + 1])) << 16);
        *reinterpret_cast<uint32_t *>(o + i) = p;
    }
}

// format -> template dispatch over every format of the engine (float formats included when FLOAT)
#define FNFL_Q35M_ALL_QUANT(X) \
    X(q4_0) X(q4_1) X(q5_0) X(q5_1) X(q8_0) X(q2_0) X(q2_k) X(q3_k) X(q4_k) X(q5_k) X(q6_k) \
    X(iq2_xxs) X(iq2_xs) X(iq2_s) X(iq3_xxs) X(iq3_s) X(iq4_nl) X(iq4_xs)

// ---- MoE ----

// F32 router: warp per 2 rows, 8 tokens a block row (masked), K in float4 steps
__global__ __launch_bounds__(128) void router_kernel(qmat w, const float * __restrict__ x, float * __restrict__ y,
                                                     int32_t T) {
    constexpr int R = 2, NB = 8;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r0   = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * R;
    const int32_t t0   = static_cast<int32_t>(blockIdx.y) * NB;
    if (r0 >= w.rows) return;
    const int32_t nt = min(NB, T - t0);
    const int32_t K  = w.cols;
    const int32_t k4 = K >> 2;
    const float4 * wr[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        wr[rr] = reinterpret_cast<const float4 *>(w.data + static_cast<int64_t>(min(r0 + rr, w.rows - 1)) * w.row_bytes);
    }
    float acc[R][NB];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[rr][b] = 0.0f;
    }
    for (int32_t i = lane; i < k4; i += 32) {
        float4 wv[R];
#pragma unroll
        for (int rr = 0; rr < R; ++rr) wv[rr] = wr[rr][i];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b >= nt) break;
            const float4 xv = reinterpret_cast<const float4 *>(x + static_cast<int64_t>(t0 + b) * K)[i];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                acc[rr][b] = fmaf(wv[rr].x, xv.x, fmaf(wv[rr].y, xv.y, fmaf(wv[rr].z, xv.z, fmaf(wv[rr].w, xv.w, acc[rr][b]))));
            }
        }
    }
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const float s = warp_sum(acc[rr][b]);
            if (lane == 0 && b < nt && r0 + rr < w.rows) y[static_cast<int64_t>(t0 + b) * w.rows + r0 + rr] = s;
        }
    }
}

// block-wide (256 threads) max / sum, every thread gets the result
__device__ __forceinline__ float block_max256(float v, float * s_red) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float t = lane < 8 ? s_red[lane] : -INFINITY;
    t = warp_max(t);
    return t;
}
__device__ __forceinline__ float block_sum256(float v, float * s_red) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    float t = lane < 8 ? s_red[lane] : 0.0f;
    t = warp_sum(t);
    return t;
}

// per token: softmax, top-k (ties: lower expert id), renormalize / scale, shared gate sigmoid. 256 threads.
__global__ __launch_bounds__(256) void moe_topk_kernel(const float * __restrict__ logits, int32_t n_exp, int32_t ld,
                                                       int32_t top_k, int32_t norm, float scale, int32_t has_sh,
                                                       int32_t * __restrict__ sel_e, float * __restrict__ sel_w,
                                                       float * __restrict__ sh_w) {
    __shared__ float   s_p[k_max_expert];
    __shared__ float   s_red[8];
    __shared__ float   s_bv[8];
    __shared__ int32_t s_bi[8];
    __shared__ float   s_w[k_max_top_k];
    __shared__ int32_t s_e[k_max_top_k];
    const int32_t t   = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const float * row = logits + static_cast<int64_t>(t) * ld;

    float mx = -INFINITY;
    for (int32_t e = tid; e < n_exp; e += 256) mx = fmaxf(mx, row[e]);
    mx = block_max256(mx, s_red);
    float sum = 0.0f;
    for (int32_t e = tid; e < n_exp; e += 256) {
        const float p = expf(row[e] - mx);
        s_p[e] = p;
        sum += p;
    }
    sum = block_sum256(sum, s_red);
    const float inv = 1.0f / sum;
    for (int32_t e = tid; e < n_exp; e += 256) s_p[e] *= inv;
    __syncthreads();

    for (int32_t j = 0; j < top_k; ++j) {
        float   bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        for (int32_t e = tid; e < n_exp; e += 256) {
            const float p = s_p[e];
            if (p > bv || (p == bv && e < bi)) { bv = p; bi = e; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_bv[warp] = bv; s_bi[warp] = bi; }
        __syncthreads();
        if (tid == 0) {
            float   v = s_bv[0];
            int32_t i = s_bi[0];
            for (int32_t w2 = 1; w2 < 8; ++w2) {
                if (s_bv[w2] > v || (s_bv[w2] == v && s_bi[w2] < i)) { v = s_bv[w2]; i = s_bi[w2]; }
            }
            if (i < 0 || i >= n_exp) { i = 0; v = 0.0f; }
            s_e[j] = i;
            s_w[j] = v;
            s_p[i] = -INFINITY;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float ws = 0.0f;
        for (int32_t j = 0; j < top_k; ++j) ws += s_w[j];
        const float div = norm ? fmaxf(ws, 6.103515625e-5f) : 1.0f;
        for (int32_t j = 0; j < top_k; ++j) {
            float w = norm ? s_w[j] / div : s_w[j];
            if (scale != 1.0f) w *= scale;
            sel_e[static_cast<int64_t>(t) * top_k + j] = s_e[j];
            sel_w[static_cast<int64_t>(t) * top_k + j] = w;
        }
        if (has_sh) sh_w[t] = sigmoid_f(row[n_exp]);
    }
}

// group the pairs by expert into tiles of nb tokens (one block). Placement inside a tile follows atomics, which never
// changes a result: each token's sums in a tile are computed with the same arithmetic whatever its position.
__global__ __launch_bounds__(512) void moe_tiles_kernel(const int32_t * __restrict__ sel_e, int32_t n_pairs,
                                                        int32_t top_k, int32_t n_exp, int32_t nb, int32_t max_tiles,
                                                        int32_t * __restrict__ tiles, int32_t * __restrict__ tiles_n) {
    __shared__ int32_t s_cnt[k_max_expert];
    __shared__ int32_t s_base[k_max_expert];
    __shared__ int32_t s_cur[k_max_expert];
    const int32_t tid = static_cast<int32_t>(threadIdx.x), nth = static_cast<int32_t>(blockDim.x);
    for (int32_t e = tid; e < n_exp; e += nth) { s_cnt[e] = 0; s_cur[e] = 0; }
    __syncthreads();
    for (int32_t p = tid; p < n_pairs; p += nth) {
        const int32_t e = sel_e[p];
        if (e >= 0 && e < n_exp) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int32_t run = 0;
        for (int32_t e = 0; e < n_exp; ++e) {
            s_base[e] = run;
            run += (s_cnt[e] + nb - 1) / nb;
        }
        *tiles_n = min(run, max_tiles);
    }
    __syncthreads();
    for (int32_t e = tid; e < n_exp; e += nth) {
        const int32_t c  = s_cnt[e];
        const int32_t nt = (c + nb - 1) / nb;
        for (int32_t i = 0; i < nt; ++i) {
            const int32_t tile = s_base[e] + i;
            if (tile >= max_tiles) break;
            tiles[static_cast<int64_t>(tile) * k_tile_ints + 0] = e;
            tiles[static_cast<int64_t>(tile) * k_tile_ints + 1] = min(nb, c - i * nb);
        }
    }
    for (int32_t p = tid; p < n_pairs; p += nth) {
        const int32_t e = sel_e[p];
        if (e < 0 || e >= n_exp) continue;
        const int32_t pos  = atomicAdd(&s_cur[e], 1);
        const int32_t tile = s_base[e] + pos / nb;
        if (tile >= max_tiles) continue;
        int32_t * tl = tiles + static_cast<int64_t>(tile) * k_tile_ints;
        tl[2 + pos % nb]            = p / top_k;
        tl[2 + k_moe_nb + pos % nb] = p;
    }
}

// Grouped prefill routing: experts with cnt >= blas_min populate exp_cnt/exp_off/grp_tok/grp_slot; experts with
// 1 <= cnt < blas_min populate tiles/tiles_n. exp_cnt[n_exp] stores *tiles_n (cold tile count).
__global__ __launch_bounds__(512) void moe_tiles_grouped_kernel(const int32_t * __restrict__ sel_e, int32_t n_pairs,
                                                                int32_t top_k, int32_t n_exp, int32_t nb,
                                                                int32_t max_tiles, int32_t blas_min,
                                                                int32_t * __restrict__ tiles,
                                                                int32_t * __restrict__ tiles_n,
                                                                int32_t * __restrict__ exp_cnt,
                                                                int32_t * __restrict__ exp_off,
                                                                int32_t * __restrict__ grp_tok,
                                                                int32_t * __restrict__ grp_slot) {
    __shared__ int32_t s_cnt[k_max_expert];
    __shared__ int32_t s_base[k_max_expert];
    __shared__ int32_t s_cur[k_max_expert];
    const int32_t tid = static_cast<int32_t>(threadIdx.x), nth = static_cast<int32_t>(blockDim.x);
    for (int32_t e = tid; e < n_exp; e += nth) { s_cnt[e] = 0; s_cur[e] = 0; }
    __syncthreads();
    for (int32_t p = tid; p < n_pairs; p += nth) {
        const int32_t e = sel_e[p];
        if (e >= 0 && e < n_exp) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int32_t t_run = 0;
        int32_t g_run = 0;
        for (int32_t e = 0; e < n_exp; ++e) {
            const int32_t c = s_cnt[e];
            exp_cnt[e]      = c;
            if (c >= blas_min) {
                s_base[e]  = g_run;
                exp_off[e] = g_run;
                g_run += c;
            } else {
                s_base[e]  = t_run;
                exp_off[e] = 0;
                t_run += (c + nb - 1) / nb;
            }
        }
        const int32_t nt = min(t_run, max_tiles);
        *tiles_n         = nt;
        exp_cnt[n_exp]   = nt;
    }
    __syncthreads();
    for (int32_t e = tid; e < n_exp; e += nth) {
        const int32_t c = s_cnt[e];
        if (c <= 0 || c >= blas_min) continue;
        const int32_t nt = (c + nb - 1) / nb;
        for (int32_t i = 0; i < nt; ++i) {
            const int32_t tile = s_base[e] + i;
            if (tile >= max_tiles) break;
            tiles[static_cast<int64_t>(tile) * k_tile_ints + 0] = e;
            tiles[static_cast<int64_t>(tile) * k_tile_ints + 1] = min(nb, c - i * nb);
        }
    }
    for (int32_t p = tid; p < n_pairs; p += nth) {
        const int32_t e = sel_e[p];
        if (e < 0 || e >= n_exp) continue;
        const int32_t c   = s_cnt[e];
        const int32_t pos = atomicAdd(&s_cur[e], 1);
        if (c >= blas_min) {
            const int32_t idx = s_base[e] + pos;
            grp_tok[idx]      = p / top_k;
            grp_slot[idx]     = p;
        } else {
            const int32_t tile = s_base[e] + pos / nb;
            if (tile >= max_tiles) continue;
            int32_t * tl = tiles + static_cast<int64_t>(tile) * k_tile_ints;
            tl[2 + pos % nb]            = p / top_k;
            tl[2 + k_moe_nb + pos % nb] = p;
        }
    }
}

// One expert matrix against a tile's tokens: out[slot * out_ld + r] = W_e[r] . x (MODE 0) or
// silu(out[...]) * (W_e[r] . x) (MODE 1). x row: the tile token (XSLOT false) or its pair slot (XSLOT true).
template <qfmt F, int NB, int MODE, bool XSLOT>
__global__ __launch_bounds__(128) void moe_mm_kernel(qexp w, const int32_t * __restrict__ tiles,
                                                     const int32_t * __restrict__ tiles_n,
                                                     const q8_1_blk * __restrict__ xq, float * __restrict__ out,
                                                     int32_t out_ld, int32_t L) {
    constexpr int R = 2;
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    if (t >= *tiles_n) return;
    const int32_t * tl = tiles + static_cast<int64_t>(t) * k_tile_ints;
    const int32_t e = tl[0];
    const int32_t n = min(tl[1], NB);
    if (e < 0 || e >= w.n_expert || n <= 0) return;

    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t grp  = lane / L, sub = lane % L;
    const int32_t gpw  = 32 / L;
    const int32_t r0   = ((static_cast<int32_t>(blockIdx.x) * 4 + warp) * gpw + grp) * R;
    const int32_t nsb  = w.cols >> 5;
    if ((static_cast<int32_t>(blockIdx.x) * 4 + warp) * gpw * R >= w.rows) return; // whole warp past the rows

    const uint8_t * base = w.data + static_cast<int64_t>(e) * w.stride;
    const uint8_t * rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) rows[rr] = base + static_cast<int64_t>(min(r0 + rr, w.rows - 1)) * w.row_bytes;

    const q8_1_blk * xr[NB];
    int32_t          slot[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int32_t bb = b < n ? b : 0;
        slot[b]          = tl[2 + k_moe_nb + bb];
        const int32_t xi = XSLOT ? slot[b] : tl[2 + bb];
        xr[b]            = xq + static_cast<int64_t>(xi) * nsb;
    }
    float acc[R][NB];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[rr][b] = 0.0f;
    }
    gen_dot<F, NB, R>(rows, nsb, sub, L, w.grid, xr, n, acc);
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const float s = group_sum(acc[rr][b], L);
            if (sub == 0 && b < n && r0 + rr < w.rows) {
                float * o = out + static_cast<int64_t>(slot[b]) * out_ld + r0 + rr;
                if constexpr (MODE == 0) {
                    *o = s;
                } else {
                    *o = silu_f(*o) * s;
                }
            }
        }
    }
}

// x-rows the coalesced MoE kernel stages a superblock step (multi_row_dot_t's XB): the 8-token prefill tiles of the
// K-quant / 4-bit layouts (8 x-row registers each) stage two groups of 4 x-rows instead of all 8 (gfx1030, no spills:
// Q4_0 / IQ4_NL / IQ4_XS 101-104 VGPRs vs 119-125 with all 8 staged, Q4_K / Q5_K / Q6_K 132-140 vs 143-160; the generic
// kernel takes 121-126); Q8_0 / IQ (3 x-row registers) keep all 8 (90-107). Bitwise neutral: a token's FMAs and their
// order do not depend on XB.
template <qfmt F, int NB> constexpr int moe_q_xb =
    (NB > k_moe_nb_decode && F != qfmt::q8_0 && !is_iq_quarter_fmt<F>()) ? k_moe_nb_decode : NB;

// The coalesced MoE tile kernel: multi_row_dot_t (the tuned dense decode layout: several lanes per sub-block, a warp's
// loads adjacent) against the tile's gathered token rows. 4 warps x 2 expert rows a block; empty slots (b >= n) take
// no loads and no FMAs. A token's sums do not depend on the tile width or its slot, so decode, verify and prefill
// tiles stay bitwise identical per token.
template <qfmt F, int NB, int MODE, bool XSLOT>
__global__ __launch_bounds__(128) void moe_q_kernel(qexp w, const int32_t * __restrict__ tiles,
                                                    const int32_t * __restrict__ tiles_n,
                                                    const q8_1_blk * __restrict__ xq, float * __restrict__ out,
                                                    int32_t out_ld) {
    constexpr int R = 2;
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    if (t >= *tiles_n) return;
    const int32_t * tl = tiles + static_cast<int64_t>(t) * k_tile_ints;
    const int32_t e = tl[0];
    const int32_t n = NB == 1 ? 1 : min(tl[1], NB);
    if (e < 0 || e >= w.n_expert || tl[1] <= 0) return;

    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r0   = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * R;
    if (r0 >= w.rows) return;
    const int32_t n_valid = min(R, w.rows - r0);
    const int32_t nsb     = w.cols >> 5;

    const uint8_t * base = w.data + static_cast<int64_t>(e) * w.stride;
    const uint8_t * rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) rows[rr] = base + static_cast<int64_t>(min(r0 + rr, w.rows - 1)) * w.row_bytes;

    const q8_1_blk * xr[NB];
    int32_t          slot[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int32_t bb = b < n ? b : 0;
        slot[b]          = tl[2 + k_moe_nb + bb];
        const int32_t xi = XSLOT ? slot[b] : tl[2 + bb];
        xr[b]            = xq + static_cast<int64_t>(xi) * nsb;
    }
    float acc[R][NB];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[rr][b] = 0.0f;
    }
    multi_row_dot_t<F, NB, R, moe_q_xb<F, NB>>(
        rows, n_valid, w.cols, nullptr, [&](int b, int32_t blk) -> const q8_1_blk & { return xr[b][blk]; }, n,
        w.grid, lane, acc);
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        if (rr >= n_valid) break;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b >= n) break;
            const float s = warp_sum(acc[rr][b]);
            if (lane == 0) {
                float * o = out + static_cast<int64_t>(slot[b]) * out_ld + r0 + rr;
                if constexpr (MODE == 0) {
                    *o = s;
                } else {
                    *o = silu_f(*o) * s;
                }
            }
        }
    }
}

// formats with a coalesced multi_row_dot_t path
template <qfmt F> constexpr bool moe_q_fmt =
    F == qfmt::q8_0 || F == qfmt::q4_0 || F == qfmt::iq4_nl || F == qfmt::q4_k || F == qfmt::q5_k ||
    F == qfmt::q6_k || F == qfmt::iq4_xs || is_iq_quarter_fmt<F>();

// The coalesced kernel fills a warp when a row has >= 8 Q8_0 / IQ (4 lanes a sub-block) or >= 16 other (2 lanes a
// sub-block, 16 lanes a K-quant superblock) sub-blocks; narrower rows (a TP2 card's 256-column expert down slice) keep
// the generic lane-group kernel. Every tile width (1, 2, 4 and the 8-token prefill tiles: moe_q_xb keeps the K-quant /
// 4-bit 8-token tiles at the 4-token register budget) takes the same kernel, chosen by the matrix shape only, so a
// token's expert sums are bitwise identical across decode, verify and prefill tiles of any chunk length.
template <qfmt F> bool moe_q_ok(int32_t cols, int32_t nb) {
    (void) nb;
    if constexpr (!moe_q_fmt<F>) {
        (void) cols;
        return false;
    } else if constexpr (F == qfmt::q8_0 || is_iq_quarter_fmt<F>()) {
        return cols >= 256;
    } else {
        return cols >= 512;
    }
}

template <qfmt F, int MODE, bool XSLOT>
void launch_moe_mm_f(const qexp & w, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
                     const q8_1_blk * xq, float * out, int32_t out_ld, cudaStream_t st) {
    if constexpr (moe_q_fmt<F>) {
        if (moe_q_ok<F>(w.cols, nb)) {
            const dim3 grid(static_cast<uint32_t>((w.rows + 7) / 8), static_cast<uint32_t>(max_tiles));
            switch (nb) {
                case 1: moe_q_kernel<F, 1, MODE, XSLOT><<<grid, 128, 0, st>>>(w, tiles, tiles_n, xq, out, out_ld); return;
                case 2: moe_q_kernel<F, 2, MODE, XSLOT><<<grid, 128, 0, st>>>(w, tiles, tiles_n, xq, out, out_ld); return;
                case 4: moe_q_kernel<F, 4, MODE, XSLOT><<<grid, 128, 0, st>>>(w, tiles, tiles_n, xq, out, out_ld); return;
                default:
                    moe_q_kernel<F, k_moe_nb, MODE, XSLOT><<<grid, 128, 0, st>>>(w, tiles, tiles_n, xq, out, out_ld);
                    return;
            }
        }
    }
    const int32_t L   = gen_lanes(w.cols);
    const int32_t rpb = 4 * (32 / L) * 2;
    const dim3 grid(static_cast<uint32_t>((w.rows + rpb - 1) / rpb), static_cast<uint32_t>(max_tiles));
    switch (nb) {
        case 1: moe_mm_kernel<F, 1, MODE, XSLOT><<<grid, 128, 0, st>>>(w, tiles, tiles_n, xq, out, out_ld, L); break;
        case 2: moe_mm_kernel<F, 2, MODE, XSLOT><<<grid, 128, 0, st>>>(w, tiles, tiles_n, xq, out, out_ld, L); break;
        case 4: moe_mm_kernel<F, 4, MODE, XSLOT><<<grid, 128, 0, st>>>(w, tiles, tiles_n, xq, out, out_ld, L); break;
        default: moe_mm_kernel<F, k_moe_nb, MODE, XSLOT><<<grid, 128, 0, st>>>(w, tiles, tiles_n, xq, out, out_ld, L); break;
    }
}

template <int MODE, bool XSLOT>
void launch_moe_mm(const qexp & w, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
                   const q8_1_blk * xq, float * out, int32_t out_ld, cudaStream_t st) {
    switch (w.fmt) {
#define FNFL_Q35M_CASE(f) \
        case qfmt::f: launch_moe_mm_f<qfmt::f, MODE, XSLOT>(w, tiles, tiles_n, max_tiles, nb, xq, out, out_ld, st); break;
        FNFL_Q35M_ALL_QUANT(FNFL_Q35M_CASE)
#undef FNFL_Q35M_CASE
        default: break; // float experts are converted to Q8_0 at load
    }
}

__global__ void moe_combine_kernel(const float * __restrict__ y, const float * __restrict__ sel_w,
                                   const float * __restrict__ sh_w, float * __restrict__ partial, int32_t top_k,
                                   int32_t D, int32_t has_sh) {
    const int32_t r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    if (r >= D) return;
    float * p = partial + static_cast<int64_t>(t) * D + r;
    float v = has_sh ? sh_w[t] * *p : 0.0f;
    for (int32_t j = 0; j < top_k; ++j) {
        const int64_t s = static_cast<int64_t>(t) * top_k + j;
        v = fmaf(sel_w[s], y[s * D + r], v);
    }
    *p = v;
}

// tuned decode GEMV formats (multi_row_dot_t / wide kernels); the rest take the generic kernel
inline bool fast_fmt(qfmt f) {
    return f == qfmt::q8_0 || f == qfmt::q4_0 || f == qfmt::iq4_nl || f == qfmt::q4_k || f == qfmt::q5_k ||
           f == qfmt::q6_k || f == qfmt::iq4_xs || f == qfmt::bf16 || f == qfmt::f16 || f == qfmt::f32 ||
           f == qfmt::iq2_xxs || f == qfmt::iq2_xs || f == qfmt::iq2_s || f == qfmt::iq3_xxs || f == qfmt::iq3_s;
}

template <qfmt F, int B>
void launch_qgemv_fmt(const qmat & w, const float * x_f32, const q8_1_blk * xq, float * y, cudaStream_t st) {
    if constexpr (wide::has_wide_gemv<F> && B >= wide::k_min_b) {
        wide::launch_gemv<F, B>(w, xq, y, st);
    } else {
        // 128 threads/block (4 warps x 2 rows/warp = 8 rows/block) -> 475 GB/s peak on gfx1030!
        qgemv_decode_t_kernel<F, B><<<(w.rows + 7) / 8, 128, 0, st>>>(w, x_f32, xq, y);
    }
}

template <qfmt F, int B>
void launch_swiglu_fmt(const qmat & wg, const qmat & wu, const float * x_f32, const q8_1_blk * xq,
                       float * out_f32, cudaStream_t st) {
    if constexpr (wide::has_wide_swiglu<F> && B >= wide::k_min_b) {
        wide::launch_swiglu<F, B>(wg, wu, xq, out_f32, st);
    } else {
        // 128 threads/block (4 warps x 1 row/warp x 2 matrices = 8 matrix-rows/block)
        qgemv_swiglu_t_kernel<F, B><<<(wg.rows + 3) / 4, 128, 0, st>>>(wg, wu, x_f32, xq, out_f32);
    }
}

template <int B>
void launch_qgemv_b(const qmat & w, const float * x_f32, const q8_1_blk * xq, float * y, cudaStream_t st) {
    switch (w.fmt) {
        case qfmt::q8_0:   launch_qgemv_fmt<qfmt::q8_0,   B>(w, x_f32, xq, y, st); break;
        case qfmt::q4_0:   launch_qgemv_fmt<qfmt::q4_0,   B>(w, x_f32, xq, y, st); break;
        case qfmt::iq4_nl: launch_qgemv_fmt<qfmt::iq4_nl, B>(w, x_f32, xq, y, st); break;
        case qfmt::q4_k:   launch_qgemv_fmt<qfmt::q4_k,   B>(w, x_f32, xq, y, st); break;
        case qfmt::q5_k:   launch_qgemv_fmt<qfmt::q5_k,   B>(w, x_f32, xq, y, st); break;
        case qfmt::q6_k:   launch_qgemv_fmt<qfmt::q6_k,   B>(w, x_f32, xq, y, st); break;
        case qfmt::iq4_xs: launch_qgemv_fmt<qfmt::iq4_xs, B>(w, x_f32, xq, y, st); break;
        case qfmt::bf16:   launch_qgemv_fmt<qfmt::bf16,   B>(w, x_f32, xq, y, st); break;
        case qfmt::f16:    launch_qgemv_fmt<qfmt::f16,    B>(w, x_f32, xq, y, st); break;
        case qfmt::f32:    launch_qgemv_fmt<qfmt::f32,    B>(w, x_f32, xq, y, st); break;
        case qfmt::q4_1:    launch_gen_gemv<qfmt::q4_1,    B>(w, xq, y, st); break;
        case qfmt::q5_0:    launch_gen_gemv<qfmt::q5_0,    B>(w, xq, y, st); break;
        case qfmt::q5_1:    launch_gen_gemv<qfmt::q5_1,    B>(w, xq, y, st); break;
        case qfmt::q2_0:    launch_gen_gemv<qfmt::q2_0,    B>(w, xq, y, st); break;
        case qfmt::q2_k:    launch_gen_gemv<qfmt::q2_k,    B>(w, xq, y, st); break;
        case qfmt::q3_k:    launch_gen_gemv<qfmt::q3_k,    B>(w, xq, y, st); break;
        case qfmt::iq2_xxs: launch_qgemv_fmt<qfmt::iq2_xxs, B>(w, x_f32, xq, y, st); break;
        case qfmt::iq2_xs:  launch_qgemv_fmt<qfmt::iq2_xs,  B>(w, x_f32, xq, y, st); break;
        case qfmt::iq2_s:   launch_qgemv_fmt<qfmt::iq2_s,   B>(w, x_f32, xq, y, st); break;
        case qfmt::iq3_xxs: launch_qgemv_fmt<qfmt::iq3_xxs, B>(w, x_f32, xq, y, st); break;
        case qfmt::iq3_s:   launch_qgemv_fmt<qfmt::iq3_s,   B>(w, x_f32, xq, y, st); break;
        default: break;
    }
}

template <int B>
void launch_swiglu_same_b(const qmat & wg, const qmat & wu, const float * x_f32, const q8_1_blk * xq,
                          float * out_f32, cudaStream_t st) {
    switch (wg.fmt) {
        case qfmt::q8_0:   launch_swiglu_fmt<qfmt::q8_0,   B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::q4_0:   launch_swiglu_fmt<qfmt::q4_0,   B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::iq4_nl: launch_swiglu_fmt<qfmt::iq4_nl, B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::q4_k:   launch_swiglu_fmt<qfmt::q4_k,   B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::q5_k:   launch_swiglu_fmt<qfmt::q5_k,   B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::q6_k:   launch_swiglu_fmt<qfmt::q6_k,   B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::iq4_xs: launch_swiglu_fmt<qfmt::iq4_xs, B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::bf16:   launch_swiglu_fmt<qfmt::bf16,   B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::f16:    launch_swiglu_fmt<qfmt::f16,    B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::f32:    launch_swiglu_fmt<qfmt::f32,    B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::iq2_xxs: launch_swiglu_fmt<qfmt::iq2_xxs, B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::iq2_xs:  launch_swiglu_fmt<qfmt::iq2_xs,  B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::iq2_s:   launch_swiglu_fmt<qfmt::iq2_s,   B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::iq3_xxs: launch_swiglu_fmt<qfmt::iq3_xxs, B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::iq3_s:   launch_swiglu_fmt<qfmt::iq3_s,   B>(wg, wu, x_f32, xq, out_f32, st); break;
        default: break;
    }
}

// Runtime B (1..k_max_verify) -> compile-time B. Each row b accumulates in the same lane/element order for every B,
// so the kernels are batch-invariant: row b of a B-row call is bit-identical to a B=1 call on that row alone.
template <int B>
void dispatch_qgemv_b(int32_t b, const qmat & w, const float * x_f32, const q8_1_blk * xq, float * y,
                      cudaStream_t st) {
    if (b == B) {
        launch_qgemv_b<B>(w, x_f32, xq, y, st);
    } else if constexpr (B < k_max_verify) {
        dispatch_qgemv_b<B + 1>(b, w, x_f32, xq, y, st);
    }
}

template <int B>
void dispatch_swiglu_same_b(int32_t b, const qmat & wg, const qmat & wu, const float * x_f32, const q8_1_blk * xq,
                            float * out_f32, cudaStream_t st) {
    if (b == B) {
        launch_swiglu_same_b<B>(wg, wu, x_f32, xq, out_f32, st);
    } else if constexpr (B < k_max_verify) {
        dispatch_swiglu_same_b<B + 1>(b, wg, wu, x_f32, xq, out_f32, st);
    }
}

// Fallback mixed-format fused SwiGLU (two separate tiny templated calls + fused swiglu)
__global__ void swiglu_mul_inplace_kernel(float * g, const float * u, int32_t n) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) g[i] = silu_f(g[i]) * u[i];
}

// ---- Vectorized Coalesced Prefill FP16 Dequantization + GEMM ----

__device__ __forceinline__ uint2 pack4_f16(float a, float b, float c, float d) {
    const uint32_t lo = static_cast<uint32_t>(f32_to_half(a)) | (static_cast<uint32_t>(f32_to_half(b)) << 16);
    const uint32_t hi = static_cast<uint32_t>(f32_to_half(c)) | (static_cast<uint32_t>(f32_to_half(d)) << 16);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ uint32_t ld_u32_2aligned(const uint8_t * p) {
    return fn::ld2::u32(p);
}

template <qfmt F>
__global__ void dequant_to_f16_sb_kernel(qmat w, uint16_t * __restrict__ dst) {
    // 1 warp (32 lanes) per 256-elem superblock; 128 threads = 4 warps/block
    const int32_t warp   = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane   = static_cast<int32_t>(threadIdx.x & 31);
    const int64_t sb_id  = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    const int32_t nsb_r  = w.cols >> 8;
    const int64_t tot_sb = static_cast<int64_t>(w.rows) * nsb_r;
    if (sb_id >= tot_sb) return;

    const int32_t r  = static_cast<int32_t>(sb_id / nsb_r);
    const int32_t sb = static_cast<int32_t>(sb_id - static_cast<int64_t>(r) * nsb_r);
    uint16_t * out_sb = dst + static_cast<int64_t>(r) * w.cols + (static_cast<int64_t>(sb) << 8);

    if constexpr (F == qfmt::q5_k) {
        const uint8_t * bp = w.data + static_cast<int64_t>(r) * w.row_bytes + sb * 176;
        const int32_t chunk = lane >> 3, i = lane & 7;
        const int32_t sh0 = 2 * chunk, sh1 = 2 * chunk + 1;
        const uint4 hdr = *reinterpret_cast<const uint4 *>(bp);
        const float d = half_to_f32(hdr.x & 0xFFFFu), dmin = half_to_f32(hdr.x >> 16);
        uint32_t s0, m0, s1, m1;
        decode_k4_scales_pair(hdr.y, hdr.z, hdr.w, chunk, sh0, sh1, s0, m0, s1, m1);
        const float ds0 = d * static_cast<float>(s0), dm0 = dmin * static_cast<float>(m0);
        const float ds1 = d * static_cast<float>(s1), dm1 = dmin * static_cast<float>(m1);
        const uint32_t h  = *reinterpret_cast<const uint32_t *>(bp + 16 + 4 * i);
        const uint32_t u  = *reinterpret_cast<const uint32_t *>(bp + 48 + 4 * lane);
        const uint32_t w0 = (u & 0x0f0f0f0fu) | (((h >> sh0) & 0x01010101u) << 4);
        const uint32_t w1 = ((u >> 4) & 0x0f0f0f0fu) | (((h >> sh1) & 0x01010101u) << 4);
        *reinterpret_cast<uint2 *>(out_sb + 64 * chunk + 4 * i) = pack4_f16(
            fmaf(ds0, static_cast<float>(w0 & 0xFFu), -dm0),
            fmaf(ds0, static_cast<float>((w0 >> 8) & 0xFFu), -dm0),
            fmaf(ds0, static_cast<float>((w0 >> 16) & 0xFFu), -dm0),
            fmaf(ds0, static_cast<float>(w0 >> 24), -dm0));
        *reinterpret_cast<uint2 *>(out_sb + 64 * chunk + 32 + 4 * i) = pack4_f16(
            fmaf(ds1, static_cast<float>(w1 & 0xFFu), -dm1),
            fmaf(ds1, static_cast<float>((w1 >> 8) & 0xFFu), -dm1),
            fmaf(ds1, static_cast<float>((w1 >> 16) & 0xFFu), -dm1),
            fmaf(ds1, static_cast<float>(w1 >> 24), -dm1));
    } else if constexpr (F == qfmt::q4_k) {
        const uint8_t * bp = w.data + static_cast<int64_t>(r) * w.row_bytes + sb * 144;
        const int32_t chunk = lane >> 3, i = lane & 7;
        const int32_t sh0 = 2 * chunk, sh1 = 2 * chunk + 1;
        const uint4 hdr = *reinterpret_cast<const uint4 *>(bp);
        const float d = half_to_f32(hdr.x & 0xFFFFu), dmin = half_to_f32(hdr.x >> 16);
        uint32_t s0, m0, s1, m1;
        decode_k4_scales_pair(hdr.y, hdr.z, hdr.w, chunk, sh0, sh1, s0, m0, s1, m1);
        const float ds0 = d * static_cast<float>(s0), dm0 = dmin * static_cast<float>(m0);
        const float ds1 = d * static_cast<float>(s1), dm1 = dmin * static_cast<float>(m1);
        const uint32_t u  = *reinterpret_cast<const uint32_t *>(bp + 16 + 4 * lane);
        const uint32_t w0 = u & 0x0f0f0f0fu;
        const uint32_t w1 = (u >> 4) & 0x0f0f0f0fu;
        *reinterpret_cast<uint2 *>(out_sb + 64 * chunk + 4 * i) = pack4_f16(
            fmaf(ds0, static_cast<float>(w0 & 0xFFu), -dm0),
            fmaf(ds0, static_cast<float>((w0 >> 8) & 0xFFu), -dm0),
            fmaf(ds0, static_cast<float>((w0 >> 16) & 0xFFu), -dm0),
            fmaf(ds0, static_cast<float>(w0 >> 24), -dm0));
        *reinterpret_cast<uint2 *>(out_sb + 64 * chunk + 32 + 4 * i) = pack4_f16(
            fmaf(ds1, static_cast<float>(w1 & 0xFFu), -dm1),
            fmaf(ds1, static_cast<float>((w1 >> 8) & 0xFFu), -dm1),
            fmaf(ds1, static_cast<float>((w1 >> 16) & 0xFFu), -dm1),
            fmaf(ds1, static_cast<float>(w1 >> 24), -dm1));
    } else if constexpr (F == qfmt::q6_k) {
        const uint8_t * bp = w.data + static_cast<int64_t>(r) * w.row_bytes + sb * 210;
        const int32_t n = lane >> 4, p = (lane >> 3) & 1, i = lane & 7, is_half = i >> 2;
        const int32_t shA = 2 * p, shB = 2 * (p + 2);
        const uint32_t u = ld_u32_2aligned(bp + 4 * lane);
        const uint32_t h = ld_u32_2aligned(bp + 128 + 32 * n + 4 * i);
        const int8_t * sc = reinterpret_cast<const int8_t *>(bp + 192 + 8 * n);
        const float d   = half_to_f32(ld_u16(bp + 208));
        const float scA = d * static_cast<float>(sc[2 * p + is_half]);
        const float scB = d * static_cast<float>(sc[2 * (p + 2) + is_half]);
        const uint32_t wA = static_cast<uint32_t>(q6_signed4((u & 0x0f0f0f0fu) | (((h >> shA) & 0x03030303u) << 4)));
        const uint32_t wB = static_cast<uint32_t>(q6_signed4(((u >> 4) & 0x0f0f0f0fu) | (((h >> shB) & 0x03030303u) << 4)));
        *reinterpret_cast<uint2 *>(out_sb + 128 * n + 32 * p + 4 * i) = pack4_f16(
            scA * static_cast<float>(static_cast<int8_t>(wA & 0xFFu)),
            scA * static_cast<float>(static_cast<int8_t>((wA >> 8) & 0xFFu)),
            scA * static_cast<float>(static_cast<int8_t>((wA >> 16) & 0xFFu)),
            scA * static_cast<float>(static_cast<int8_t>(wA >> 24)));
        *reinterpret_cast<uint2 *>(out_sb + 128 * n + 32 * (p + 2) + 4 * i) = pack4_f16(
            scB * static_cast<float>(static_cast<int8_t>(wB & 0xFFu)),
            scB * static_cast<float>(static_cast<int8_t>((wB >> 8) & 0xFFu)),
            scB * static_cast<float>(static_cast<int8_t>((wB >> 16) & 0xFFu)),
            scB * static_cast<float>(static_cast<int8_t>(wB >> 24)));
    } else if constexpr (F == qfmt::iq4_xs) {
        const uint8_t * bp = w.data + static_cast<int64_t>(r) * w.row_bytes + sb * 136;
        const int32_t ib = lane >> 2, i = lane & 3;
        const uint2 hdr = *reinterpret_cast<const uint2 *>(bp);
        const float d = half_to_f32(hdr.x & 0xFFFFu);
        const uint32_t sh = hdr.x >> 16;
        const uint32_t sl = (hdr.y >> (4 * ib)) & 0xFu;
        const float dl = d * static_cast<float>(static_cast<int32_t>(sl | (((sh >> (2 * ib)) & 3u) << 4)) - 32);
        const uint32_t u  = *reinterpret_cast<const uint32_t *>(bp + 8 + 4 * lane);
        const uint32_t w0 = iq4_nibbles_lo(u);
        const uint32_t w1 = iq4_nibbles_hi(u);
        *reinterpret_cast<uint2 *>(out_sb + 32 * ib + 4 * i) = pack4_f16(
            dl * static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)),
            dl * static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)),
            dl * static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)),
            dl * static_cast<float>(static_cast<int8_t>(w0 >> 24)));
        *reinterpret_cast<uint2 *>(out_sb + 32 * ib + 16 + 4 * i) = pack4_f16(
            dl * static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)),
            dl * static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)),
            dl * static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)),
            dl * static_cast<float>(static_cast<int8_t>(w1 >> 24)));
    }
}

template <qfmt F>
__global__ void dequant_to_f16_blk32_kernel(qmat w, uint16_t * __restrict__ dst) {
    // q8_0: 8 threads/block (4 elems/thr); q4_0 / iq4_nl: 4 threads/block (8 elems/thr)
    constexpr int32_t tpb = (F == qfmt::q8_0) ? 8 : 4;
    const int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t blk_id = tid / tpb;
    const int32_t i      = static_cast<int32_t>(tid % tpb);
    const int32_t nblk_r = w.cols >> 5;
    const int64_t tot_b  = static_cast<int64_t>(w.rows) * nblk_r;
    if (blk_id >= tot_b) return;

    const int32_t r   = static_cast<int32_t>(blk_id / nblk_r);
    const int32_t blk = static_cast<int32_t>(blk_id - static_cast<int64_t>(r) * nblk_r);
    uint16_t * out_b  = dst + static_cast<int64_t>(r) * w.cols + (static_cast<int64_t>(blk) << 5);

    if constexpr (F == qfmt::q8_0) {
        const uint8_t * bp = w.data + static_cast<int64_t>(r) * w.row_bytes + blk * 34;
        const float d = half_to_f32(ld_u16(bp));
        const uint32_t u = ld_u32_2aligned(bp + 2 + 4 * i);
        *reinterpret_cast<uint2 *>(out_b + 4 * i) = pack4_f16(
            d * static_cast<float>(static_cast<int8_t>(u & 0xFFu)),
            d * static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)),
            d * static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)),
            d * static_cast<float>(static_cast<int8_t>(u >> 24)));
    } else if constexpr (F == qfmt::q4_0) {
        const uint8_t * bp = w.data + static_cast<int64_t>(r) * w.row_bytes + blk * 18;
        const float d = half_to_f32(ld_u16(bp));
        const uint32_t u = ld_u32_2aligned(bp + 2 + 4 * i);
        *reinterpret_cast<uint2 *>(out_b + 4 * i) = pack4_f16(
            d * static_cast<float>(static_cast<int32_t>(u & 0xFu) - 8),
            d * static_cast<float>(static_cast<int32_t>((u >> 8) & 0xFu) - 8),
            d * static_cast<float>(static_cast<int32_t>((u >> 16) & 0xFu) - 8),
            d * static_cast<float>(static_cast<int32_t>((u >> 24) & 0xFu) - 8));
        *reinterpret_cast<uint2 *>(out_b + 16 + 4 * i) = pack4_f16(
            d * static_cast<float>(static_cast<int32_t>((u >> 4) & 0xFu) - 8),
            d * static_cast<float>(static_cast<int32_t>((u >> 12) & 0xFu) - 8),
            d * static_cast<float>(static_cast<int32_t>((u >> 20) & 0xFu) - 8),
            d * static_cast<float>(static_cast<int32_t>((u >> 28) & 0xFu) - 8));
    } else if constexpr (F == qfmt::iq4_nl) {
        const uint8_t * bp = w.data + static_cast<int64_t>(r) * w.row_bytes + blk * 18;
        const float d = half_to_f32(ld_u16(bp));
        const uint32_t u = ld_u32_2aligned(bp + 2 + 4 * i);
        const uint32_t w0 = iq4_nibbles_lo(u);
        const uint32_t w1 = iq4_nibbles_hi(u);
        *reinterpret_cast<uint2 *>(out_b + 4 * i) = pack4_f16(
            d * static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)),
            d * static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)),
            d * static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)),
            d * static_cast<float>(static_cast<int8_t>(w0 >> 24)));
        *reinterpret_cast<uint2 *>(out_b + 16 + 4 * i) = pack4_f16(
            d * static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)),
            d * static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)),
            d * static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)),
            d * static_cast<float>(static_cast<int8_t>(w1 >> 24)));
    }
}

template <qfmt F>
__global__ void dequant_to_f16_dense4_kernel(qmat w, uint16_t * __restrict__ dst) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot4 = (static_cast<int64_t>(w.rows) * w.cols) >> 2;
    if (idx4 >= tot4) return;
    if constexpr (F == qfmt::bf16) {
        const uint2 v = reinterpret_cast<const uint2 *>(w.data)[idx4];
        reinterpret_cast<uint2 *>(dst)[idx4] = pack4_f16(
            bf16_to_f32(v.x & 0xFFFFu), bf16_to_f32(v.x >> 16),
            bf16_to_f32(v.y & 0xFFFFu), bf16_to_f32(v.y >> 16));
    } else if constexpr (F == qfmt::f16) {
        reinterpret_cast<uint2 *>(dst)[idx4] = reinterpret_cast<const uint2 *>(w.data)[idx4];
    } else if constexpr (F == qfmt::f32) {
        const float4 v = reinterpret_cast<const float4 *>(w.data)[idx4];
        reinterpret_cast<uint2 *>(dst)[idx4] = pack4_f16(v.x, v.y, v.z, v.w);
    }
}

__global__ void f32_to_f16_vec4_kernel(const float * __restrict__ src, uint16_t * __restrict__ dst, int64_t n4) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4 *>(src)[i];
    reinterpret_cast<uint2 *>(dst)[i] = pack4_f16(v.x, v.y, v.z, v.w);
}

void launch_dequant_f16(const qmat & w, uint16_t * dst, cudaStream_t st) {
    switch (w.fmt) {
        case qfmt::q5_k: {
            const int64_t nsb = static_cast<int64_t>(w.rows) * (w.cols >> 8);
            dequant_to_f16_sb_kernel<qfmt::q5_k><<<static_cast<uint32_t>((nsb + 3) / 4), 128, 0, st>>>(w, dst);
            break;
        }
        case qfmt::q4_k: {
            const int64_t nsb = static_cast<int64_t>(w.rows) * (w.cols >> 8);
            dequant_to_f16_sb_kernel<qfmt::q4_k><<<static_cast<uint32_t>((nsb + 3) / 4), 128, 0, st>>>(w, dst);
            break;
        }
        case qfmt::q6_k: {
            const int64_t nsb = static_cast<int64_t>(w.rows) * (w.cols >> 8);
            dequant_to_f16_sb_kernel<qfmt::q6_k><<<static_cast<uint32_t>((nsb + 3) / 4), 128, 0, st>>>(w, dst);
            break;
        }
        case qfmt::iq4_xs: {
            const int64_t nsb = static_cast<int64_t>(w.rows) * (w.cols >> 8);
            dequant_to_f16_sb_kernel<qfmt::iq4_xs><<<static_cast<uint32_t>((nsb + 3) / 4), 128, 0, st>>>(w, dst);
            break;
        }
        case qfmt::q8_0: {
            const int64_t thr = static_cast<int64_t>(w.rows) * (w.cols >> 5) * 8;
            dequant_to_f16_blk32_kernel<qfmt::q8_0><<<static_cast<uint32_t>((thr + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        }
        case qfmt::q4_0: {
            const int64_t thr = static_cast<int64_t>(w.rows) * (w.cols >> 5) * 4;
            dequant_to_f16_blk32_kernel<qfmt::q4_0><<<static_cast<uint32_t>((thr + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        }
        case qfmt::iq4_nl: {
            const int64_t thr = static_cast<int64_t>(w.rows) * (w.cols >> 5) * 4;
            dequant_to_f16_blk32_kernel<qfmt::iq4_nl><<<static_cast<uint32_t>((thr + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        }
        case qfmt::bf16: {
            const int64_t n4 = (static_cast<int64_t>(w.rows) * w.cols) >> 2;
            dequant_to_f16_dense4_kernel<qfmt::bf16><<<static_cast<uint32_t>((n4 + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        }
        case qfmt::f32: {
            const int64_t n4 = (static_cast<int64_t>(w.rows) * w.cols) >> 2;
            dequant_to_f16_dense4_kernel<qfmt::f32><<<static_cast<uint32_t>((n4 + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        }
        case qfmt::f16: {
            const int64_t n4 = (static_cast<int64_t>(w.rows) * w.cols) >> 2;
            dequant_to_f16_dense4_kernel<qfmt::f16><<<static_cast<uint32_t>((n4 + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        }
#define FNFL_Q35M_CASE(f) \
        case qfmt::f: { \
            const int64_t n = static_cast<int64_t>(w.rows) * (w.cols >> 5); \
            dequant_gen_kernel<qfmt::f><<<static_cast<uint32_t>((n + 127) / 128), 128, 0, st>>>(w, dst); \
            break; \
        }
        FNFL_Q35M_CASE(q4_1) FNFL_Q35M_CASE(q5_0) FNFL_Q35M_CASE(q5_1) FNFL_Q35M_CASE(q2_0) FNFL_Q35M_CASE(q2_k)
        FNFL_Q35M_CASE(q3_k) FNFL_Q35M_CASE(iq2_xxs) FNFL_Q35M_CASE(iq2_xs) FNFL_Q35M_CASE(iq2_s)
        FNFL_Q35M_CASE(iq3_xxs) FNFL_Q35M_CASE(iq3_s)
#undef FNFL_Q35M_CASE
        default: break;
    }
}

__global__ void swiglu_f32_kernel(const float * g, const float * u, float * out, int32_t n) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    out[i] = silu_f(g[i]) * u[i];
}

// Grouped MoE prefill helpers: gather x -> FP16, fused SwiGLU -> FP16, unweighted scatter -> moe_y
__global__ __launch_bounds__(256) void moe_gather_act_f16_kernel(const float * __restrict__ x, int32_t D,
                                                                 const int32_t * __restrict__ grp_tok,
                                                                 uint16_t * __restrict__ a) {
    const int32_t  b   = static_cast<int32_t>(blockIdx.x);
    const int32_t  tid = static_cast<int32_t>(threadIdx.x);
    const int32_t  tok = grp_tok[b];
    const int32_t  D4  = D >> 2;
    const float4 * src = reinterpret_cast<const float4 *>(x + static_cast<int64_t>(tok) * D);
    uint2 *        dst = reinterpret_cast<uint2 *>(a + static_cast<int64_t>(b) * D);
    for (int32_t i4 = tid; i4 < D4; i4 += 256) {
        const float4 v = src[i4];
        dst[i4]        = pack4_f16(v.x, v.y, v.z, v.w);
    }
}

__global__ __launch_bounds__(256) void moe_swiglu_to_f16_kernel(const float * __restrict__ gu, int32_t n_ff,
                                                                uint16_t * __restrict__ a) {
    const int32_t  b     = static_cast<int32_t>(blockIdx.x);
    const int32_t  tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t  n4    = n_ff >> 2;
    const float4 * g_row = reinterpret_cast<const float4 *>(gu + static_cast<int64_t>(b) * 2 * n_ff);
    const float4 * u_row = reinterpret_cast<const float4 *>(gu + static_cast<int64_t>(b) * 2 * n_ff + n_ff);
    uint2 *        dst   = reinterpret_cast<uint2 *>(a + static_cast<int64_t>(b) * n_ff);
    for (int32_t i4 = tid; i4 < n4; i4 += 256) {
        const float4 g = g_row[i4];
        const float4 u = u_row[i4];
        dst[i4]        = pack4_f16(silu_f(g.x) * u.x, silu_f(g.y) * u.y, silu_f(g.z) * u.z, silu_f(g.w) * u.w);
    }
}

__global__ __launch_bounds__(256) void moe_scatter_f32_kernel(const float * __restrict__ y_tmp, int32_t D,
                                                              const int32_t * __restrict__ grp_slot,
                                                              float * __restrict__ moe_y) {
    const int32_t  b    = static_cast<int32_t>(blockIdx.x);
    const int32_t  tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t  slot = grp_slot[b];
    const int32_t  D4   = D >> 2;
    const float4 * src  = reinterpret_cast<const float4 *>(y_tmp + static_cast<int64_t>(b) * D);
    float4 *       dst  = reinterpret_cast<float4 *>(moe_y + static_cast<int64_t>(slot) * D);
    for (int32_t i4 = tid; i4 < D4; i4 += 256) {
        dst[i4] = src[i4];
    }
}

// ---- Full GQA Attention (QK-Norm + Partial NeoX RoPE + FP16 KV Cache + Split-KV Decode + Prefill) ----

__global__ void attn_qkv_prep_kernel(const float * q_full, const float * k_in, const float * v_in,
                                     const float * q_norm, const float * k_norm,
                                     float * q_out, float * gate_out,
                                     uint16_t * k_cache, uint16_t * v_cache,
                                     const int32_t * d_pos, int32_t host_pos, int32_t use_dev_pos,
                                     int32_t n_head, int32_t n_kv, int32_t head_dim,
                                     int32_t n_rot, float freq_base, float eps) {
    // grid: (n_head + n_kv, B), block: 256 threads (1 thread per head_dim element; head_dim == 256)
    const int32_t h_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t b     = static_cast<int32_t>(blockIdx.y);
    const int32_t d     = static_cast<int32_t>(threadIdx.x);
    if (d >= head_dim) return;

    const int32_t pos = (use_dev_pos ? *d_pos : host_pos) + b;
    const int32_t half_rot = n_rot >> 1;

    __shared__ float s_vec[256];
    __shared__ float s_w[8];

    auto rms_and_rope = [&](const float * src_vec, const float * nw, float * dst_f32, uint16_t * dst_f16) {
        const float v = src_vec[d];
        s_vec[d] = v;
        float ss = warp_sum(v * v);
        if ((d & 31) == 0) s_w[d >> 5] = ss;
        __syncthreads();
        if (d < 32) {
            const int32_t nw_cnt = head_dim >> 5;
            float tot = d < nw_cnt ? s_w[d] : 0.0f;
            tot = warp_sum(tot);
            if (d == 0) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
        }
        __syncthreads();
        const float normed = v * s_w[0] * nw[d];
        s_vec[d] = normed;
        __syncthreads();

        float out_v = normed;
        if (d < n_rot) {
            // NeoX RoPE pairs: (pair, pair + half_rot) for pair = 0..half_rot-1
            const int32_t pair = d < half_rot ? d : (d - half_rot);
            const float freq   = powf(freq_base, -2.0f * static_cast<float>(pair) / static_cast<float>(n_rot));
            const float ang    = static_cast<float>(pos) * freq;
            const float cs = cosf(ang), sn = sinf(ang);
            const float x0 = s_vec[pair];
            const float x1 = s_vec[pair + half_rot];
            out_v = (d < half_rot) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        if (dst_f32) dst_f32[d] = out_v;
        if (dst_f16) dst_f16[d] = f32_to_half(out_v);
    };

    if (h_idx < n_head) {
        // Interleaved layout in q_full: [b, h, 0..head_dim-1] = Q, [b, h, head_dim..2*head_dim-1] = gate
        const float * qh = q_full + (static_cast<int64_t>(b) * n_head + h_idx) * (2 * head_dim);
        float * qo = q_out    + (static_cast<int64_t>(b) * n_head + h_idx) * head_dim;
        float * go = gate_out + (static_cast<int64_t>(b) * n_head + h_idx) * head_dim;
        go[d] = qh[head_dim + d];
        rms_and_rope(qh, q_norm, qo, nullptr);
    } else {
        const int32_t kh = h_idx - n_head;
        const float * kin = k_in + (static_cast<int64_t>(b) * n_kv + kh) * head_dim;
        const float * vin = v_in + (static_cast<int64_t>(b) * n_kv + kh) * head_dim;
        uint16_t * kc = k_cache + (static_cast<int64_t>(pos) * n_kv + kh) * head_dim;
        uint16_t * vc = v_cache + (static_cast<int64_t>(pos) * n_kv + kh) * head_dim;
        vc[d] = f32_to_half(vin[d]);
        rms_and_rope(kin, k_norm, nullptr, kc);
    }
}

// Split-KV FlashDecoding Phase 1: grid = (n_splits, n_head, B), block = 256 (1 thread per head_dim elem!)
constexpr int32_t k_attn_splits = 16;

__global__ void attn_decode_split_kernel(const float * q, const uint16_t * k_cache, const uint16_t * v_cache,
                                         float * part, const int32_t * d_pos,
                                         int32_t n_head, int32_t n_kv, int32_t head_dim) {
    const int32_t sp = static_cast<int32_t>(blockIdx.x);
    const int32_t h  = static_cast<int32_t>(blockIdx.y);
    const int32_t b  = static_cast<int32_t>(blockIdx.z);
    const int32_t d  = static_cast<int32_t>(threadIdx.x);

    const int32_t kv_len = *d_pos + b + 1;
    const int32_t chunk  = (kv_len + k_attn_splits - 1) / k_attn_splits;
    const int32_t k0     = sp * chunk;
    const int32_t k1     = min(kv_len, k0 + chunk);

    const int32_t part_stride = head_dim + 2;
    float * pout = part + ((static_cast<int64_t>(b) * n_head + h) * k_attn_splits + sp) * part_stride;

    if (k0 >= k1) {
        if (d == 0) {
            pout[head_dim]     = -1e30f; // m
            pout[head_dim + 1] = 0.0f;   // l
        }
        if (d < head_dim) pout[d] = 0.0f;
        return;
    }

    const int32_t g_ratio = n_head / n_kv;
    const int32_t kh      = h / g_ratio;
    const float   scale   = rsqrtf(static_cast<float>(head_dim));
    const float   qv      = q[(static_cast<int64_t>(b) * n_head + h) * head_dim + d] * scale;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_i = 0.0f;

    __shared__ float s_w[8];
    const int32_t warp = d >> 5, lane = d & 31;

    for (int32_t k = k0; k < k1; ++k) {
        const int64_t kv_off = (static_cast<int64_t>(k) * n_kv + kh) * head_dim + d;
        const float kv = half_to_f32(k_cache[kv_off]);
        float dot = warp_sum(qv * kv);
        if (lane == 0) s_w[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float tot = lane < (head_dim >> 5) ? s_w[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_w[0] = tot;
        }
        __syncthreads();
        const float score = s_w[0];
        const float m_new = score > m_i ? score : m_i;
        const float alpha = expf(m_i - m_new);
        const float p     = expf(score - m_new);
        const float vv    = half_to_f32(v_cache[kv_off]);
        o_i = o_i * alpha + p * vv;
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    pout[d] = o_i;
    if (d == 0) {
        pout[head_dim]     = m_i;
        pout[head_dim + 1] = l_i;
    }
}

// Split-KV FlashDecoding Phase 2: reduce across k_attn_splits + fused sigmoid(gate) multiply!
__global__ void attn_decode_reduce_kernel(const float * part, const float * gate, float * out,
                                          int32_t n_head, int32_t head_dim) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    if (d >= head_dim) return;

    const int32_t part_stride = head_dim + 2;
    const float * base = part + (static_cast<int64_t>(b) * n_head + h) * k_attn_splits * part_stride;

    float m_max = -1e30f;
#pragma unroll
    for (int sp = 0; sp < k_attn_splits; ++sp) {
        const float ms = base[sp * part_stride + head_dim];
        if (ms > m_max) m_max = ms;
    }
    float o_acc = 0.0f;
    float l_acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < k_attn_splits; ++sp) {
        const float ms = base[sp * part_stride + head_dim];
        const float ls = base[sp * part_stride + head_dim + 1];
        if (ls > 0.0f) {
            const float w = expf(ms - m_max);
            o_acc += w * base[sp * part_stride + d];
            l_acc += w * ls;
        }
    }
    const int64_t off = (static_cast<int64_t>(b) * n_head + h) * head_dim + d;
    const float   val = l_acc > 0.0f ? (o_acc / l_acc) : 0.0f;
    out[off] = val * sigmoid_f(gate[off]);
}

// Prefill Causal FlashAttention (fallback for non-128/256 head_dim): grid = (n_head, T), block = head_dim
__global__ void attn_prefill_kernel(const float * q, const float * gate,
                                    const uint16_t * k_cache, const uint16_t * v_cache,
                                    float * out, int32_t host_pos,
                                    int32_t n_head, int32_t n_kv, int32_t head_dim) {
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    if (d >= head_dim) return;

    const int32_t kv_len  = host_pos + t + 1;
    const int32_t g_ratio = n_head / n_kv;
    const int32_t kh      = h / g_ratio;
    const float   scale   = rsqrtf(static_cast<float>(head_dim));
    const int64_t q_off   = (static_cast<int64_t>(t) * n_head + h) * head_dim + d;
    const float   qv      = q[q_off] * scale;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_i = 0.0f;

    __shared__ float s_w[8];
    const int32_t warp = d >> 5, lane = d & 31;

    for (int32_t k = 0; k < kv_len; ++k) {
        const int64_t kv_off = (static_cast<int64_t>(k) * n_kv + kh) * head_dim + d;
        const float kv = half_to_f32(k_cache[kv_off]);
        float dot = warp_sum(qv * kv);
        if (lane == 0) s_w[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float tot = lane < (head_dim >> 5) ? s_w[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_w[0] = tot;
        }
        __syncthreads();
        const float score = s_w[0];
        const float m_new = score > m_i ? score : m_i;
        const float alpha = expf(m_i - m_new);
        const float p     = expf(score - m_new);
        const float vv    = half_to_f32(v_cache[kv_off]);
        o_i = o_i * alpha + p * vv;
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    const float val = l_i > 0.0f ? (o_i / l_i) : 0.0f;
    out[q_off] = val * sigmoid_f(gate[q_off]);
}

// Tiled GQA FlashAttention-2 Prefill (HEAD_DIM = 128 or 256):
// Shares each BC=32 FP16 K/V tile in SMEM across BQ=16 flattened (token, q_head) queries of one KV head
// (8 warps x 2 queries/warp). Uses warp-level dot reductions (0 barriers inside K/V tile, 2 barriers per 32 KV tokens),
// 4-token online softmax micro-tiles in F32, exact causal masking (k <= host_pos + t), and fused sigmoid(gate).
// SMEM: 32 KiB for HEAD_DIM=256, 16 KiB for HEAD_DIM=128 (<= 48 KiB on Pascal sm_61, 2 CTAs/CU on RDNA2 gfx1030).
template <int HEAD_DIM>
__global__ void __launch_bounds__(256, 2)
attn_prefill_gqa_kernel(const float * __restrict__ q, const float * __restrict__ gate,
                        const uint16_t * __restrict__ k_cache, const uint16_t * __restrict__ v_cache,
                        float * __restrict__ out, int32_t host_pos, int32_t T,
                        int32_t n_head, int32_t n_kv) {
    static_assert(HEAD_DIM == 128 || HEAD_DIM == 256, "attn_prefill_gqa_kernel expects HEAD_DIM 128 or 256");
    constexpr int32_t E  = HEAD_DIM >> 5; // 4 or 8 elements per lane
    constexpr int32_t BC = 32;
    constexpr int32_t BQ = 16;

    __shared__ uint16_t s_k[BC * HEAD_DIM];
    __shared__ uint16_t s_v[BC * HEAD_DIM];

    const int32_t g_ratio = n_head / n_kv;
    const int32_t kh      = static_cast<int32_t>(blockIdx.y);
    const int32_t cta_q0  = static_cast<int32_t>(blockIdx.x) * BQ;
    const int32_t n_q     = T * g_ratio;
    const int32_t warp    = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane    = static_cast<int32_t>(threadIdx.x & 31);

    const int32_t q_idx0 = cta_q0 + warp;
    const int32_t q_idx1 = cta_q0 + 8 + warp;
    const bool    valid0 = (q_idx0 < n_q);
    const bool    valid1 = (q_idx1 < n_q);

    const int32_t t0     = valid0 ? (q_idx0 / g_ratio) : 0;
    const int32_t h0     = valid0 ? (kh * g_ratio + (q_idx0 - t0 * g_ratio)) : 0;
    const int32_t limit0 = valid0 ? (host_pos + t0) : -1;

    const int32_t t1     = valid1 ? (q_idx1 / g_ratio) : 0;
    const int32_t h1     = valid1 ? (kh * g_ratio + (q_idx1 - t1 * g_ratio)) : 0;
    const int32_t limit1 = valid1 ? (host_pos + t1) : -1;

    const int32_t q_last     = min(n_q - 1, cta_q0 + BQ - 1);
    const int32_t kv_len_cta = host_pos + (q_last / g_ratio) + 1;

    const float scale = rsqrtf(static_cast<float>(HEAD_DIM));
    float q0_r[E], q1_r[E];
    float o0_r[E], o1_r[E];
#pragma unroll
    for (int32_t e = 0; e < E; ++e) {
        q0_r[e] = 0.0f; q1_r[e] = 0.0f;
        o0_r[e] = 0.0f; o1_r[e] = 0.0f;
    }

    auto load_q_vec = [&](int32_t tok, int32_t head, float (&dst)[E]) {
        const float * qp = q + (static_cast<int64_t>(tok) * n_head + head) * HEAD_DIM + lane * E;
        if constexpr (E == 8) {
            const float4 a = *reinterpret_cast<const float4 *>(qp);
            const float4 b = *reinterpret_cast<const float4 *>(qp + 4);
            dst[0] = a.x * scale; dst[1] = a.y * scale; dst[2] = a.z * scale; dst[3] = a.w * scale;
            dst[4] = b.x * scale; dst[5] = b.y * scale; dst[6] = b.z * scale; dst[7] = b.w * scale;
        } else {
            const float4 a = *reinterpret_cast<const float4 *>(qp);
            dst[0] = a.x * scale; dst[1] = a.y * scale; dst[2] = a.z * scale; dst[3] = a.w * scale;
        }
    };
    if (valid0) load_q_vec(t0, h0, q0_r);
    if (valid1) load_q_vec(t1, h1, q1_r);

    auto load_kv_smem = [&](const uint16_t * row, float (&dst)[E]) {
        if constexpr (E == 8) {
            const uint4 v = reinterpret_cast<const uint4 *>(row)[lane];
            dst[0] = half_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
            dst[1] = half_to_f32(static_cast<uint16_t>(v.x >> 16));
            dst[2] = half_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
            dst[3] = half_to_f32(static_cast<uint16_t>(v.y >> 16));
            dst[4] = half_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
            dst[5] = half_to_f32(static_cast<uint16_t>(v.z >> 16));
            dst[6] = half_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
            dst[7] = half_to_f32(static_cast<uint16_t>(v.w >> 16));
        } else {
            const uint2 v = reinterpret_cast<const uint2 *>(row)[lane];
            dst[0] = half_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
            dst[1] = half_to_f32(static_cast<uint16_t>(v.x >> 16));
            dst[2] = half_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
            dst[3] = half_to_f32(static_cast<uint16_t>(v.y >> 16));
        }
    };

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    for (int32_t k_base = 0; k_base < kv_len_cta; k_base += BC) {
        const int32_t tile_len = min(BC, kv_len_cta - k_base);

        // Cooperative coalesced load of BC rows of K and V into FP16 SMEM (4 rows per warp)
#pragma unroll
        for (int32_t r = 0; r < 4; ++r) {
            const int32_t c = warp + 8 * r;
            uint16_t * sk_row = s_k + c * HEAD_DIM;
            uint16_t * sv_row = s_v + c * HEAD_DIM;
            if (c < tile_len) {
                const int64_t kv_row = (static_cast<int64_t>(k_base + c) * n_kv + kh) * HEAD_DIM;
                if constexpr (E == 8) {
                    reinterpret_cast<uint4 *>(sk_row)[lane] = reinterpret_cast<const uint4 *>(k_cache + kv_row)[lane];
                    reinterpret_cast<uint4 *>(sv_row)[lane] = reinterpret_cast<const uint4 *>(v_cache + kv_row)[lane];
                } else {
                    reinterpret_cast<uint2 *>(sk_row)[lane] = reinterpret_cast<const uint2 *>(k_cache + kv_row)[lane];
                    reinterpret_cast<uint2 *>(sv_row)[lane] = reinterpret_cast<const uint2 *>(v_cache + kv_row)[lane];
                }
            } else {
                if constexpr (E == 8) {
                    reinterpret_cast<uint4 *>(sk_row)[lane] = make_uint4(0u, 0u, 0u, 0u);
                    reinterpret_cast<uint4 *>(sv_row)[lane] = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    reinterpret_cast<uint2 *>(sk_row)[lane] = make_uint2(0u, 0u);
                    reinterpret_cast<uint2 *>(sv_row)[lane] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        // Process 4 KV tokens per micro-tile with zero barriers inside the tile
        for (int32_t c = 0; c < tile_len; c += 4) {
            const bool do0 = valid0 && (k_base + c <= limit0);
            const bool do1 = valid1 && (k_base + c <= limit1);
            if (!do0 && !do1) break;

            if (do0 && do1) {
                float s0[4], s1[4];
#pragma unroll
                for (int32_t u = 0; u < 4; ++u) {
                    float kv[E];
                    load_kv_smem(s_k + (c + u) * HEAD_DIM, kv);
                    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                    for (int32_t e = 0; e < E; ++e) {
                        d0 = fmaf(q0_r[e], kv[e], d0);
                        d1 = fmaf(q1_r[e], kv[e], d1);
                    }
                    s0[u] = warp_sum(d0);
                    s1[u] = warp_sum(d1);
                }

                float p0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float p1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                // Online softmax update for q0
                {
                    float mb = -1e30f;
#pragma unroll
                    for (int32_t u = 0; u < 4; ++u) {
                        if (k_base + c + u <= limit0 && s0[u] > mb) mb = s0[u];
                    }
                    if (mb > -1e29f) {
                        const float m_new = mb > m0 ? mb : m0;
                        const float alpha = l0 > 0.0f ? expf(m0 - m_new) : 0.0f;
#pragma unroll
                        for (int32_t e = 0; e < E; ++e) o0_r[e] *= alpha;
                        float ps = 0.0f;
#pragma unroll
                        for (int32_t u = 0; u < 4; ++u) {
                            const float pv = (k_base + c + u <= limit0) ? expf(s0[u] - m_new) : 0.0f;
                            p0[u] = pv;
                            ps += pv;
                        }
                        l0 = l0 * alpha + ps;
                        m0 = m_new;
                    }
                }
                // Online softmax update for q1
                {
                    float mb = -1e30f;
#pragma unroll
                    for (int32_t u = 0; u < 4; ++u) {
                        if (k_base + c + u <= limit1 && s1[u] > mb) mb = s1[u];
                    }
                    if (mb > -1e29f) {
                        const float m_new = mb > m1 ? mb : m1;
                        const float alpha = l1 > 0.0f ? expf(m1 - m_new) : 0.0f;
#pragma unroll
                        for (int32_t e = 0; e < E; ++e) o1_r[e] *= alpha;
                        float ps = 0.0f;
#pragma unroll
                        for (int32_t u = 0; u < 4; ++u) {
                            const float pv = (k_base + c + u <= limit1) ? expf(s1[u] - m_new) : 0.0f;
                            p1[u] = pv;
                            ps += pv;
                        }
                        l1 = l1 * alpha + ps;
                        m1 = m_new;
                    }
                }

                // Shared V tile reads for both q0 and q1
#pragma unroll
                for (int32_t u = 0; u < 4; ++u) {
                    float vv[E];
                    load_kv_smem(s_v + (c + u) * HEAD_DIM, vv);
#pragma unroll
                    for (int32_t e = 0; e < E; ++e) {
                        o0_r[e] = fmaf(p0[u], vv[e], o0_r[e]);
                        o1_r[e] = fmaf(p1[u], vv[e], o1_r[e]);
                    }
                }
            } else {
                // Single active query in this warp (either tail of T or causal boundary between q0 and q1)
                auto run_one = [&](const float (&qr)[E], float (&or_v)[E], float & mi, float & li, int32_t lim) {
                    float sc[4];
#pragma unroll
                    for (int32_t u = 0; u < 4; ++u) {
                        float kv[E];
                        load_kv_smem(s_k + (c + u) * HEAD_DIM, kv);
                        float dot = 0.0f;
#pragma unroll
                        for (int32_t e = 0; e < E; ++e) dot = fmaf(qr[e], kv[e], dot);
                        sc[u] = warp_sum(dot);
                    }
                    float mb = -1e30f;
#pragma unroll
                    for (int32_t u = 0; u < 4; ++u) {
                        if (k_base + c + u <= lim && sc[u] > mb) mb = sc[u];
                    }
                    if (mb > -1e29f) {
                        const float m_new = mb > mi ? mb : mi;
                        const float alpha = li > 0.0f ? expf(mi - m_new) : 0.0f;
#pragma unroll
                        for (int32_t e = 0; e < E; ++e) or_v[e] *= alpha;
                        float ps = 0.0f;
                        float pv[4];
#pragma unroll
                        for (int32_t u = 0; u < 4; ++u) {
                            pv[u] = (k_base + c + u <= lim) ? expf(sc[u] - m_new) : 0.0f;
                            ps += pv[u];
                        }
                        li = li * alpha + ps;
                        mi = m_new;
#pragma unroll
                        for (int32_t u = 0; u < 4; ++u) {
                            float vv[E];
                            load_kv_smem(s_v + (c + u) * HEAD_DIM, vv);
#pragma unroll
                            for (int32_t e = 0; e < E; ++e) or_v[e] = fmaf(pv[u], vv[e], or_v[e]);
                        }
                    }
                };
                if (do0) run_one(q0_r, o0_r, m0, l0, limit0);
                else     run_one(q1_r, o1_r, m1, l1, limit1);
            }
        }
        __syncthreads();
    }

    auto store_out = [&](int32_t tok, int32_t head, const float (&or_v)[E], float li) {
        const float inv_l = li > 0.0f ? (1.0f / li) : 0.0f;
        const int64_t off = (static_cast<int64_t>(tok) * n_head + head) * HEAD_DIM + lane * E;
        const float * gp  = gate + off;
        float *       op  = out + off;
        if constexpr (E == 8) {
            const float4 g0 = *reinterpret_cast<const float4 *>(gp);
            const float4 g1 = *reinterpret_cast<const float4 *>(gp + 4);
            *reinterpret_cast<float4 *>(op) = make_float4(
                (or_v[0] * inv_l) * sigmoid_f(g0.x), (or_v[1] * inv_l) * sigmoid_f(g0.y),
                (or_v[2] * inv_l) * sigmoid_f(g0.z), (or_v[3] * inv_l) * sigmoid_f(g0.w));
            *reinterpret_cast<float4 *>(op + 4) = make_float4(
                (or_v[4] * inv_l) * sigmoid_f(g1.x), (or_v[5] * inv_l) * sigmoid_f(g1.y),
                (or_v[6] * inv_l) * sigmoid_f(g1.z), (or_v[7] * inv_l) * sigmoid_f(g1.w));
        } else {
            const float4 g0 = *reinterpret_cast<const float4 *>(gp);
            *reinterpret_cast<float4 *>(op) = make_float4(
                (or_v[0] * inv_l) * sigmoid_f(g0.x), (or_v[1] * inv_l) * sigmoid_f(g0.y),
                (or_v[2] * inv_l) * sigmoid_f(g0.z), (or_v[3] * inv_l) * sigmoid_f(g0.w));
        }
    };
    if (valid0) store_out(t0, h0, o0_r, l0);
    if (valid1) store_out(t1, h1, o1_r, l1);
}

// ---- Gated Delta Net (GDN): Conv1D + SiLU + L2-Norm + Recurrent State + Gated RMSNorm ----

// Step 1: 4-tap causal conv1d + SiLU over [T, conv_ch], updating gdn_conv (when !speculative) or saving raw inputs to rec_conv
__global__ void gdn_conv_silu_kernel(const float * qkv_in, const float * conv_w,
                                     float * gdn_conv, float * rec_conv, float * qkv_out,
                                     int32_t T, int32_t conv_ch, int32_t d_conv, int32_t speculative) {
    const int32_t ch = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= conv_ch) return;

    const float * cw = conv_w + static_cast<int64_t>(ch) * d_conv;
    float h0 = gdn_conv[0 * conv_ch + ch];
    float h1 = gdn_conv[1 * conv_ch + ch];
    float h2 = gdn_conv[2 * conv_ch + ch];

    for (int32_t t = 0; t < T; ++t) {
        const float x = qkv_in[static_cast<int64_t>(t) * conv_ch + ch];
        if (speculative && rec_conv != nullptr) {
            rec_conv[static_cast<int64_t>(t) * conv_ch + ch] = x;
        }
        const float c = h0 * cw[0] + h1 * cw[1] + h2 * cw[2] + x * cw[3];
        qkv_out[static_cast<int64_t>(t) * conv_ch + ch] = silu_f(c);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (!speculative) {
        gdn_conv[0 * conv_ch + ch] = h0;
        gdn_conv[1 * conv_ch + ch] = h1;
        gdn_conv[2 * conv_ch + ch] = h2;
    }
}

// Prefill Step 1a: 2D-tiled vectorized 4-tap causal conv1d + SiLU (inspired by sunjeewa/amperegen).
// Tiles time (BT=32) and channels (64 threads x float4 = 256 channels/CTA), read-only on qkv_in and gdn_conv
// so all (channel_tile, time_tile) CTAs run concurrently with zero races. Exact FP order matches gdn_conv_silu_kernel.
__global__ void gdn_conv_silu_prefill_kernel(const float * __restrict__ qkv_in,
                                             const float * __restrict__ conv_w,
                                             const float * __restrict__ gdn_conv,
                                             float * __restrict__ qkv_out,
                                             int32_t T, int32_t conv_ch) {
    constexpr int32_t BT = 32;
    const int32_t ch4 = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch4 >= (conv_ch >> 2)) return;

    const int32_t ch = ch4 << 2;
    const int32_t t0 = static_cast<int32_t>(blockIdx.y) * BT;

    const float4 w0 = reinterpret_cast<const float4 *>(conv_w)[ch + 0];
    const float4 w1 = reinterpret_cast<const float4 *>(conv_w)[ch + 1];
    const float4 w2 = reinterpret_cast<const float4 *>(conv_w)[ch + 2];
    const float4 w3 = reinterpret_cast<const float4 *>(conv_w)[ch + 3];

    auto load_x4 = [&](int32_t t_idx) -> float4 {
        if (t_idx >= 0) {
            return reinterpret_cast<const float4 *>(qkv_in + static_cast<int64_t>(t_idx) * conv_ch)[ch4];
        }
        return reinterpret_cast<const float4 *>(gdn_conv + static_cast<int64_t>(3 + t_idx) * conv_ch)[ch4];
    };

    float4 h0 = load_x4(t0 - 3);
    float4 h1 = load_x4(t0 - 2);
    float4 h2 = load_x4(t0 - 1);

    const int32_t t1 = min(T, t0 + BT);
    for (int32_t t = t0; t < t1; ++t) {
        const float4 x = reinterpret_cast<const float4 *>(qkv_in + static_cast<int64_t>(t) * conv_ch)[ch4];
        float4 y;
        y.x = silu_f(h0.x * w0.x + h1.x * w0.y + h2.x * w0.z + x.x * w0.w);
        y.y = silu_f(h0.y * w1.x + h1.y * w1.y + h2.y * w1.z + x.y * w1.w);
        y.z = silu_f(h0.z * w2.x + h1.z * w2.y + h2.z * w2.z + x.z * w2.w);
        y.w = silu_f(h0.w * w3.x + h1.w * w3.y + h2.w * w3.z + x.w * w3.w);
        reinterpret_cast<float4 *>(qkv_out + static_cast<int64_t>(t) * conv_ch)[ch4] = y;
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

// Prefill Step 1b: race-free state-update epilogue for gdn_conv[0..2, conv_ch] after gdn_conv_silu_prefill_kernel.
__global__ void gdn_conv_state_update_kernel(const float * __restrict__ qkv_in,
                                             float * __restrict__ gdn_conv,
                                             int32_t T, int32_t conv_ch) {
    const int32_t ch4 = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch4 >= (conv_ch >> 2)) return;

    float4 * gc0 = reinterpret_cast<float4 *>(gdn_conv + static_cast<int64_t>(0) * conv_ch) + ch4;
    float4 * gc1 = reinterpret_cast<float4 *>(gdn_conv + static_cast<int64_t>(1) * conv_ch) + ch4;
    float4 * gc2 = reinterpret_cast<float4 *>(gdn_conv + static_cast<int64_t>(2) * conv_ch) + ch4;

    if (T >= 3) {
        *gc0 = reinterpret_cast<const float4 *>(qkv_in + static_cast<int64_t>(T - 3) * conv_ch)[ch4];
        *gc1 = reinterpret_cast<const float4 *>(qkv_in + static_cast<int64_t>(T - 2) * conv_ch)[ch4];
        *gc2 = reinterpret_cast<const float4 *>(qkv_in + static_cast<int64_t>(T - 1) * conv_ch)[ch4];
    } else if (T == 2) {
        const float4 old2 = *gc2;
        *gc0 = old2;
        *gc1 = reinterpret_cast<const float4 *>(qkv_in + static_cast<int64_t>(0) * conv_ch)[ch4];
        *gc2 = reinterpret_cast<const float4 *>(qkv_in + static_cast<int64_t>(1) * conv_ch)[ch4];
    } else if (T == 1) {
        const float4 old1 = *gc1;
        const float4 old2 = *gc2;
        *gc0 = old1;
        *gc1 = old2;
        *gc2 = reinterpret_cast<const float4 *>(qkv_in + static_cast<int64_t>(0) * conv_ch)[ch4];
    }
}

// Step 2: L2-norm Q and K groups in-place inside qkv_out [T, conv_ch], and compute decay/beta gates
__global__ void gdn_qk_norm_kernel(float * qkv, int32_t conv_ch, int32_t head_dim, float eps) {
    // grid: (2 * n_group, T), block: 128 threads (head_dim == 128)
    const int32_t idx = static_cast<int32_t>(blockIdx.x); // 0..n_group-1 = Q, n_group..2*n_group-1 = K
    const int32_t t   = static_cast<int32_t>(blockIdx.y);
    const int32_t d   = static_cast<int32_t>(threadIdx.x);
    if (d >= head_dim) return;

    float * vec = qkv + static_cast<int64_t>(t) * conv_ch + static_cast<int64_t>(idx) * head_dim;
    const float v = vec[d];
    float ss = warp_sum(v * v);
    __shared__ float s_w[4];
    const int32_t warp = d >> 5, lane = d & 31;
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < (head_dim >> 5) ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot + eps);
    }
    __syncthreads();
    vec[d] = v * s_w[0];
}

// Step 3: GDN recurrence (decode OR prefill!):
// Each block handles 8 value rows j of head h (8 warps = 256 threads; 1 warp per row j, 4 K-elements per lane -> 4 regs/thread!).
// S stays 100% in registers across all T tokens!
__global__ void gdn_recur_kernel(const float * qkv, const float * alpha_in, const float * beta_in,
                                 const float * ssm_a, const float * ssm_dt_bias,
                                 float * gdn_state,
                                 float * rec_k, float * rec_v, float * rec_gb,
                                 float * out_raw, int32_t T, int32_t speculative,
                                 int32_t n_group, int32_t n_v_head, int32_t head_dim) {
    // grid: (n_v_head * (head_dim / 8)), block: 256 (8 warps, 1 warp per row j)
    const int32_t blocks_per_head = head_dim >> 3; // 16 for head_dim=128
    const int32_t h     = static_cast<int32_t>(blockIdx.x) / blocks_per_head;
    const int32_t j_blk = static_cast<int32_t>(blockIdx.x) - h * blocks_per_head;
    const int32_t warp  = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane  = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t j     = j_blk * 8 + warp; // value row 0..127
    const int32_t g     = h % n_group;      // modulo grouping matching ggml_gated_delta_net!

    const int32_t conv_ch = (2 * n_group + n_v_head) * head_dim;
    const int32_t q_off0  = g * head_dim;
    const int32_t k_off0  = (n_group + g) * head_dim;
    const int32_t v_off0  = (2 * n_group + h) * head_dim;
    const float   q_scale = rsqrtf(static_cast<float>(head_dim));
    const float   a_val   = ssm_a[h];
    const float   dt_val  = ssm_dt_bias[h];

    // Load 4 state elements S[h, j, 4*lane + 0..3] into registers ONCE
    float * s_row = gdn_state + (static_cast<int64_t>(h) * head_dim + j) * head_dim;
    float4 s4 = reinterpret_cast<const float4 *>(s_row)[lane];

    for (int32_t t = 0; t < T; ++t) {
        const float * row_qkv = qkv + static_cast<int64_t>(t) * conv_ch;
        const float4 q4 = reinterpret_cast<const float4 *>(row_qkv + q_off0)[lane];
        const float4 k4 = reinterpret_cast<const float4 *>(row_qkv + k_off0)[lane];
        const float  vj = row_qkv[v_off0 + j];

        const float alpha_v = alpha_in[static_cast<int64_t>(t) * n_v_head + h];
        const float beta_v  = beta_in[static_cast<int64_t>(t) * n_v_head + h];
        const float decay   = expf(softplus_f(alpha_v + dt_val) * a_val);
        const float beta    = sigmoid_f(beta_v);

        // Save speculative rollback records (written once per group/head/row)
        if (speculative) {
            if (h < n_group && j == 0) {
                reinterpret_cast<float4 *>(rec_k + (static_cast<int64_t>(t) * n_group + g) * head_dim)[lane] = k4;
            }
            if (j == 0 && lane == 0) {
                rec_gb[(static_cast<int64_t>(t) * n_v_head + h) * 2 + 0] = decay;
                rec_gb[(static_cast<int64_t>(t) * n_v_head + h) * 2 + 1] = beta;
            }
            if (lane == 0) {
                rec_v[(static_cast<int64_t>(t) * n_v_head + h) * head_dim + j] = vj;
            }
        }

        // S = decay * S
        s4.x *= decay; s4.y *= decay; s4.z *= decay; s4.w *= decay;

        // sk = sum_i S[j, i] * k[i]
        const float sk = warp_sum(s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w);
        const float delta = (vj - sk) * beta;

        // S += delta * k
        s4.x = fmaf(delta, k4.x, s4.x);
        s4.y = fmaf(delta, k4.y, s4.y);
        s4.z = fmaf(delta, k4.z, s4.z);
        s4.w = fmaf(delta, k4.w, s4.w);

        // o_j = (sum_i S[j, i] * q[i]) / sqrt(128)
        const float oj = warp_sum(s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w) * q_scale;
        if (lane == 0) {
            out_raw[(static_cast<int64_t>(t) * n_v_head + h) * head_dim + j] = oj;
        }
    }

    if (!speculative) {
        reinterpret_cast<float4 *>(s_row)[lane] = s4;
    }
}

// ---- Chunked WY GDN Prefill (BT = 32, head_dim = 128, exact F32, <= 48 KiB SMEM) ----
// Matches gdn_recur_kernel with modulo grouping g = h % n_group:
//   G[t] = sum_{r<=t} softplus(alpha_r + dt_bias[h]) * ssm_a[h]
//   A[t, s] = (s < t)  ? beta[t] * exp(G[t] - G[s]) * (k_t . k_s) : 0
//   P[t, s] = (s <= t) ? exp(G[t] - G[s]) * (q_t . k_s)           : 0
//   T = (I + A)^{-1},  W = T @ diag(beta * exp(G)) @ K,  U = T @ diag(beta) @ V
//   Delta = U - W @ S^T,  O = (diag(exp(G)) @ Q @ S^T + P @ Delta) * q_scale
//   S_next = exp(G_end) * S + (diag(exp(G_end - G)) @ Delta)^T @ K

constexpr int32_t k_wy_bt   = k_gdn_wy_bt; // 32
constexpr int32_t k_wy_d    = 128;
constexpr int32_t k_wy_w    = 0;
constexpr int32_t k_wy_u    = k_wy_w + k_wy_bt * k_wy_d;
constexpr int32_t k_wy_p    = k_wy_u + k_wy_bt * k_wy_d;
constexpr int32_t k_wy_eg   = k_wy_p + k_wy_bt * k_wy_bt;
constexpr int32_t k_wy_wd   = k_wy_eg + k_wy_bt;
static_assert(k_wy_wd + k_wy_bt == k_gdn_wy_item_floats, "GDN WY item layout mismatch");

// Phase 1: Intra-chunk WY prep. Grid = (n_chunks, n_group), Block = 256.
// Computes Q@K^T and K@K^T once per (chunk, group), then builds P, W, U, eg, wd for every v_head h with h % n_group == grp.
// Static SMEM = 46,080 B (45.0 KiB <= 48 KiB on Pascal sm_61 / Volta sm_70 / RDNA2 gfx1030).
__global__ void __launch_bounds__(256, 1)
gdn_wy_prep_kernel(const float * __restrict__ qkv, const float * __restrict__ alpha_in,
                   const float * __restrict__ beta_in, const float * __restrict__ ssm_a,
                   const float * __restrict__ ssm_dt_bias, float * __restrict__ wy_buf,
                   int32_t T, int32_t n_group, int32_t n_v_head) {
    constexpr int32_t C   = k_wy_bt; // 32
    constexpr int32_t D   = k_wy_d;  // 128
    constexpr int32_t DLD = D + 1;   // 129 (bank-conflict-free)
    constexpr int32_t CLD = C + 1;   // 33  (bank-conflict-free)

    __shared__ float K_s[C * DLD];
    __shared__ float QV_s[C * DLD]; // holds Q for Gram, then aliases A_s + X_s, then holds V
    __shared__ float QK_s[C * CLD];
    __shared__ float KK_s[C * CLD];
    __shared__ float T_s[C * CLD];
    __shared__ float G_s[C];
    __shared__ float B_s[C];
    __shared__ float SB_s[C];

    const int32_t bi      = static_cast<int32_t>(blockIdx.x);
    const int32_t grp     = static_cast<int32_t>(blockIdx.y);
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t t0      = bi * C;
    const int32_t nt      = min(C, T - t0);
    const int32_t conv_ch = (2 * n_group + n_v_head) * D;
    const int32_t q_off0  = grp * D;
    const int32_t k_off0  = (n_group + grp) * D;

    // 1. Load Q and K of group grp into SMEM (rows >= nt zeroed)
#pragma unroll 4
    for (int32_t i = 0; i < 16; ++i) {
        const int32_t idx = tid + i * 256;
        const int32_t r   = idx >> 7;
        const int32_t c   = idx & 127;
        if (r < nt) {
            const float * row = qkv + static_cast<int64_t>(t0 + r) * conv_ch;
            QV_s[r * DLD + c] = row[q_off0 + c];
            K_s[r * DLD + c]  = row[k_off0 + c];
        } else {
            QV_s[r * DLD + c] = 0.0f;
            K_s[r * DLD + c]  = 0.0f;
        }
    }
    __syncthreads();

    // 2. Raw Gram matrices QK = Q @ K^T and KK = K @ K^T (16x16 threads, 2x2 tile per thread)
    const int32_t ty = tid >> 4;
    const int32_t tx = tid & 15;
    {
        float qk00 = 0.0f, qk01 = 0.0f, qk10 = 0.0f, qk11 = 0.0f;
        float kk00 = 0.0f, kk01 = 0.0f, kk10 = 0.0f, kk11 = 0.0f;
#pragma unroll 4
        for (int32_t k = 0; k < D; ++k) {
            const float qr0 = QV_s[ty * DLD + k],        qr1 = QV_s[(ty + 16) * DLD + k];
            const float kr0 = K_s[ty * DLD + k],         kr1 = K_s[(ty + 16) * DLD + k];
            const float kc0 = K_s[tx * DLD + k],         kc1 = K_s[(tx + 16) * DLD + k];
            qk00 = fmaf(qr0, kc0, qk00); qk01 = fmaf(qr0, kc1, qk01);
            qk10 = fmaf(qr1, kc0, qk10); qk11 = fmaf(qr1, kc1, qk11);
            kk00 = fmaf(kr0, kc0, kk00); kk01 = fmaf(kr0, kc1, kk01);
            kk10 = fmaf(kr1, kc0, kk10); kk11 = fmaf(kr1, kc1, kk11);
        }
        QK_s[ty * CLD + tx]             = qk00;
        QK_s[ty * CLD + tx + 16]        = qk01;
        QK_s[(ty + 16) * CLD + tx]      = qk10;
        QK_s[(ty + 16) * CLD + tx + 16] = qk11;
        KK_s[ty * CLD + tx]             = kk00;
        KK_s[ty * CLD + tx + 16]        = kk01;
        KK_s[(ty + 16) * CLD + tx]      = kk10;
        KK_s[(ty + 16) * CLD + tx + 16] = kk11;
    }
    __syncthreads();

    // Alias A_s[32*33] and X_s[16*17] inside QV_s (1328 floats <= 4128 floats)
    float * A_s = QV_s;
    float * X_s = QV_s + C * CLD;

    // 3. Loop over all value heads h mapped to group grp via modulo grouping (g = h % n_group)
    for (int32_t h = grp; h < n_v_head; h += n_group) {
        float * item    = wy_buf + (static_cast<int64_t>(bi) * n_v_head + h) * k_gdn_wy_item_floats;
        float * item_w  = item + k_wy_w;
        float * item_u  = item + k_wy_u;
        float * item_p  = item + k_wy_p;
        float * item_eg = item + k_wy_eg;
        float * item_wd = item + k_wy_wd;

        const float a_val  = ssm_a[h];
        const float dt_val = ssm_dt_bias[h];

        // 3a. Cumulative log decay G[0..31], beta, beta*exp(G), exp(G), and exp(G_end - G)
        if (tid < C) {
            const int32_t lane = tid;
            float g_val = 0.0f;
            float b_val = 0.0f;
            if (lane < nt) {
                const float alpha_v = alpha_in[static_cast<int64_t>(t0 + lane) * n_v_head + h];
                const float beta_v  = beta_in[static_cast<int64_t>(t0 + lane) * n_v_head + h];
                g_val = softplus_f(alpha_v + dt_val) * a_val;
                b_val = sigmoid_f(beta_v);
            }
            float g_cum = g_val;
#pragma unroll
            for (int32_t off = 1; off < 32; off <<= 1) {
                const float up = __shfl_up_sync(0xffffffffu, g_cum, off);
                if (lane >= off) g_cum += up;
            }
            const float g_end = __shfl_sync(0xffffffffu, g_cum, 31);
            const float eg_v  = expf(g_cum);
            const float wd_v  = (lane < nt) ? expf(g_end - g_cum) : 0.0f;
            G_s[lane]     = g_cum;
            B_s[lane]     = b_val;
            SB_s[lane]    = b_val * eg_v;
            item_eg[lane] = eg_v;
            item_wd[lane] = wd_v;
        }
        __syncthreads();

        // 3b. Build causal P (written to global) and strictly lower A (written to A_s)
#pragma unroll
        for (int32_t ii = 0; ii < 2; ++ii) {
            const int32_t t = ty + 16 * ii;
            const bool live = (t < nt);
            const float gt  = G_s[t];
            const float bt  = B_s[t];
#pragma unroll
            for (int32_t jj = 0; jj < 2; ++jj) {
                const int32_t s   = tx + 16 * jj;
                const float   dec = (live && s <= t) ? expf(gt - G_s[s]) : 0.0f;
                item_p[t * C + s] = (live && s <= t) ? (dec * QK_s[t * CLD + s]) : 0.0f;
                A_s[t * CLD + s]  = (live && s < t)  ? (bt * dec * KK_s[t * CLD + s]) : 0.0f;
            }
        }
        __syncthreads();

        // 3c. Invert unit lower triangular (I + A) -> T_s via two 16x16 diagonal blocks + one off-diagonal block
        if (tid < 32) {
            const int32_t blk = tid >> 4;
            const int32_t c   = tid & 15;
            const int32_t b0  = blk * 16;
            for (int32_t r = 0; r < 16; ++r) {
                float v = (r == c) ? 1.0f : 0.0f;
                for (int32_t q = 0; q < r; ++q) {
                    v = fmaf(-A_s[(b0 + r) * CLD + (b0 + q)], T_s[(b0 + q) * CLD + (b0 + c)], v);
                }
                T_s[(b0 + r) * CLD + (b0 + c)] = v;
            }
        }
        __syncthreads();
        {
            // X_s = A_10 @ T_00 (256 threads = 16x16 elements)
            float v = 0.0f;
            for (int32_t q = tx; q < 16; ++q) {
                v = fmaf(A_s[(16 + ty) * CLD + q], T_s[q * CLD + tx], v);
            }
            X_s[ty * 17 + tx] = v;
        }
        __syncthreads();
        {
            // T_10 = -T_11 @ X_s, zero upper-right T_01
            float v = 0.0f;
            for (int32_t q = 0; q <= ty; ++q) {
                v = fmaf(T_s[(16 + ty) * CLD + (16 + q)], X_s[q * 17 + tx], v);
            }
            T_s[(16 + ty) * CLD + tx] = -v;
            T_s[ty * CLD + (16 + tx)] = 0.0f;
        }
        __syncthreads();

        // 3d. Load V of head h into QV_s (A_s and X_s are no longer needed)
        const int32_t v_off0 = (2 * n_group + h) * D;
#pragma unroll 4
        for (int32_t i = 0; i < 16; ++i) {
            const int32_t idx = tid + i * 256;
            const int32_t r   = idx >> 7;
            const int32_t c   = idx & 127;
            QV_s[r * DLD + c] = (r < nt) ? qkv[static_cast<int64_t>(t0 + r) * conv_ch + v_off0 + c] : 0.0f;
        }
        __syncthreads();

        // 3e. Compute W = T @ diag(beta*exp(G)) @ K and U = T @ diag(beta) @ V (8 warps, 2 passes x 2 rows/warp)
        const int32_t warp = tid >> 5;
        const int32_t lane = tid & 31;
        for (int32_t pass = 0; pass < 2; ++pass) {
            const int32_t t0_w = pass * 16 + warp * 2;
            const int32_t t1_w = t0_w + 1;
            float aw0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float aw1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float au0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float au1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (t0_w < nt) {
                const int32_t s_end = min(t1_w + 1, nt);
                for (int32_t s = 0; s < s_end; ++s) {
                    const float tv0 = (s <= t0_w) ? T_s[t0_w * CLD + s] : 0.0f;
                    const float tv1 = (t1_w < nt) ? T_s[t1_w * CLD + s] : 0.0f;
                    const float sb  = SB_s[s];
                    const float bv  = B_s[s];
                    const float cw0 = tv0 * sb, cu0 = tv0 * bv;
                    const float cw1 = tv1 * sb, cu1 = tv1 * bv;
#pragma unroll
                    for (int32_t m = 0; m < 4; ++m) {
                        const float kv = K_s[s * DLD + lane + m * 32];
                        const float vv = QV_s[s * DLD + lane + m * 32];
                        aw0[m] = fmaf(cw0, kv, aw0[m]);
                        aw1[m] = fmaf(cw1, kv, aw1[m]);
                        au0[m] = fmaf(cu0, vv, au0[m]);
                        au1[m] = fmaf(cu1, vv, au1[m]);
                    }
                }
            }
#pragma unroll
            for (int32_t m = 0; m < 4; ++m) {
                const int32_t col = lane + m * 32;
                item_w[t0_w * D + col] = (t0_w < nt) ? aw0[m] : 0.0f;
                item_w[t1_w * D + col] = (t1_w < nt) ? aw1[m] : 0.0f;
                item_u[t0_w * D + col] = (t0_w < nt) ? au0[m] : 0.0f;
                item_u[t1_w * D + col] = (t1_w < nt) ? au1[m] : 0.0f;
            }
        }
        __syncthreads();
    }
}

// Phase 2: Inter-chunk state recurrence & output. Grid = (n_v_head * 4), Block = 256.
// Keeps 32 value rows of S[h, j0..j0+31, 0..127] resident in SMEM across all chunks.
// Static SMEM = 25,216 B (24.6 KiB <= 48 KiB on Pascal sm_61, 2 CTAs/CU on RDNA2 gfx1030, 3 CTAs/SM on Volta sm_70).
__global__ void __launch_bounds__(256, 2)
gdn_wy_scan_kernel(const float * __restrict__ qkv, const float * __restrict__ wy_buf,
                   float * __restrict__ gdn_state, float * __restrict__ out_raw,
                   int32_t T, int32_t n_group, int32_t n_v_head) {
    constexpr int32_t C    = k_wy_bt; // 32
    constexpr int32_t D    = k_wy_d;  // 128
    constexpr int32_t SROW = 32;
    constexpr int32_t DLD  = D + 1;   // 129
    constexpr int32_t CLD  = C + 1;   // 33

    __shared__ float S_s[SROW * DLD];
    __shared__ float Buf0[C * CLD];
    __shared__ float Buf1[C * CLD];
    __shared__ float eg_s[C];
    __shared__ float wd_s[C];

    const int32_t h       = static_cast<int32_t>(blockIdx.x) >> 2;
    const int32_t slice   = static_cast<int32_t>(blockIdx.x) & 3;
    const int32_t j0      = slice * SROW;
    const int32_t grp     = h % n_group;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t ty      = tid >> 4;
    const int32_t tx      = tid & 15;
    const int32_t conv_ch = (2 * n_group + n_v_head) * D;
    const int32_t q_off0  = grp * D;
    const int32_t k_off0  = (n_group + grp) * D;
    const float   q_scale = rsqrtf(static_cast<float>(D));
    const int32_t n_chunks = (T + C - 1) / C;

    // Load S[h, j0..j0+31, 0..127] once into SMEM
    float * s_base = gdn_state + (static_cast<int64_t>(h) * D + j0) * D;
#pragma unroll 4
    for (int32_t i = 0; i < 16; ++i) {
        const int32_t idx = tid + i * 256;
        const int32_t r   = idx >> 7;
        const int32_t c   = idx & 127;
        S_s[r * DLD + c]  = s_base[r * D + c];
    }
    __syncthreads();

    for (int32_t bi = 0; bi < n_chunks; ++bi) {
        const int32_t t0 = bi * C;
        const int32_t nt = min(C, T - t0);
        const float * item    = wy_buf + (static_cast<int64_t>(bi) * n_v_head + h) * k_gdn_wy_item_floats;
        const float * item_w  = item + k_wy_w;
        const float * item_u  = item + k_wy_u;
        const float * item_p  = item + k_wy_p;
        const float * item_eg = item + k_wy_eg;
        const float * item_wd = item + k_wy_wd;

        if (tid < C) {
            eg_s[tid] = item_eg[tid];
            wd_s[tid] = item_wd[tid];
        }

        // Phase A: aw = W @ S^T and aq = Q @ S^T (tiled along D in 4 chunks of 32)
        float aw00 = 0.0f, aw01 = 0.0f, aw10 = 0.0f, aw11 = 0.0f;
        float aq00 = 0.0f, aq01 = 0.0f, aq10 = 0.0f, aq11 = 0.0f;
#pragma unroll 1
        for (int32_t k0 = 0; k0 < D; k0 += 32) {
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t idx = tid + i * 256;
                const int32_t r   = idx >> 5;
                const int32_t c   = idx & 31;
                Buf0[r * CLD + c] = item_w[r * D + k0 + c];
                Buf1[r * CLD + c] = (r < nt) ? qkv[static_cast<int64_t>(t0 + r) * conv_ch + q_off0 + k0 + c] : 0.0f;
            }
            __syncthreads();
#pragma unroll 4
            for (int32_t k = 0; k < 32; ++k) {
                const float w0 = Buf0[ty * CLD + k],        w1 = Buf0[(ty + 16) * CLD + k];
                const float q0 = Buf1[ty * CLD + k],        q1 = Buf1[(ty + 16) * CLD + k];
                const float s0 = S_s[tx * DLD + k0 + k],    s1 = S_s[(tx + 16) * DLD + k0 + k];
                aw00 = fmaf(w0, s0, aw00); aw01 = fmaf(w0, s1, aw01);
                aw10 = fmaf(w1, s0, aw10); aw11 = fmaf(w1, s1, aw11);
                aq00 = fmaf(q0, s0, aq00); aq01 = fmaf(q0, s1, aq01);
                aq10 = fmaf(q1, s0, aq10); aq11 = fmaf(q1, s1, aq11);
            }
            __syncthreads();
        }

        // Write Delta = U - W @ S^T into Buf0, scale Y = eg * (Q @ S^T) in registers, load P into Buf1
        const float eg0 = eg_s[ty];
        const float eg1 = eg_s[ty + 16];
        Buf0[ty * CLD + tx]             = (ty < nt)      ? (item_u[ty * D + j0 + tx]             - aw00) : 0.0f;
        Buf0[ty * CLD + tx + 16]        = (ty < nt)      ? (item_u[ty * D + j0 + tx + 16]        - aw01) : 0.0f;
        Buf0[(ty + 16) * CLD + tx]      = (ty + 16 < nt) ? (item_u[(ty + 16) * D + j0 + tx]      - aw10) : 0.0f;
        Buf0[(ty + 16) * CLD + tx + 16] = (ty + 16 < nt) ? (item_u[(ty + 16) * D + j0 + tx + 16] - aw11) : 0.0f;
        aq00 = (ty < nt)      ? (eg0 * aq00) : 0.0f;
        aq01 = (ty < nt)      ? (eg0 * aq01) : 0.0f;
        aq10 = (ty + 16 < nt) ? (eg1 * aq10) : 0.0f;
        aq11 = (ty + 16 < nt) ? (eg1 * aq11) : 0.0f;
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t idx = tid + i * 256;
            const int32_t r   = idx >> 5;
            const int32_t c   = idx & 31;
            Buf1[r * CLD + c] = item_p[r * C + c];
        }
        __syncthreads();

        // Phase B: O = (Y + P @ Delta) * q_scale
#pragma unroll 4
        for (int32_t s = 0; s < C; ++s) {
            const float p0 = Buf1[ty * CLD + s],        p1 = Buf1[(ty + 16) * CLD + s];
            const float d0 = Buf0[s * CLD + tx],        d1 = Buf0[s * CLD + tx + 16];
            aq00 = fmaf(p0, d0, aq00); aq01 = fmaf(p0, d1, aq01);
            aq10 = fmaf(p1, d0, aq10); aq11 = fmaf(p1, d1, aq11);
        }
        if (ty < nt) {
            float * o0 = out_raw + (static_cast<int64_t>(t0 + ty) * n_v_head + h) * D + j0;
            o0[tx]      = aq00 * q_scale;
            o0[tx + 16] = aq01 * q_scale;
        }
        if (ty + 16 < nt) {
            float * o1 = out_raw + (static_cast<int64_t>(t0 + ty + 16) * n_v_head + h) * D + j0;
            o1[tx]      = aq10 * q_scale;
            o1[tx + 16] = aq11 * q_scale;
        }
        __syncthreads();

        // Phase C: S = exp(G_end) * S + (diag(wd) @ Delta)^T @ K
        const float eg_end = eg_s[C - 1];
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t idx = tid + i * 256;
            const int32_t r   = idx >> 5;
            const int32_t c   = idx & 31;
            Buf0[r * CLD + c] *= wd_s[r];
        }
#pragma unroll 1
        for (int32_t k0 = 0; k0 < D; k0 += 32) {
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t idx = tid + i * 256;
                const int32_t r   = idx >> 5;
                const int32_t c   = idx & 31;
                Buf1[r * CLD + c] = (r < nt) ? qkv[static_cast<int64_t>(t0 + r) * conv_ch + k_off0 + k0 + c] : 0.0f;
            }
            __syncthreads();
            float ds00 = 0.0f, ds01 = 0.0f, ds10 = 0.0f, ds11 = 0.0f;
#pragma unroll 4
            for (int32_t s = 0; s < C; ++s) {
                const float d0  = Buf0[s * CLD + ty],        d1  = Buf0[s * CLD + ty + 16];
                const float k0v = Buf1[s * CLD + tx],        k1v = Buf1[s * CLD + tx + 16];
                ds00 = fmaf(d0, k0v, ds00); ds01 = fmaf(d0, k1v, ds01);
                ds10 = fmaf(d1, k0v, ds10); ds11 = fmaf(d1, k1v, ds11);
            }
            S_s[ty * DLD + k0 + tx]             = fmaf(eg_end, S_s[ty * DLD + k0 + tx],             ds00);
            S_s[ty * DLD + k0 + tx + 16]        = fmaf(eg_end, S_s[ty * DLD + k0 + tx + 16],        ds01);
            S_s[(ty + 16) * DLD + k0 + tx]      = fmaf(eg_end, S_s[(ty + 16) * DLD + k0 + tx],      ds10);
            S_s[(ty + 16) * DLD + k0 + tx + 16] = fmaf(eg_end, S_s[(ty + 16) * DLD + k0 + tx + 16], ds11);
            __syncthreads();
        }
    }

    // Store updated S[h, j0..j0+31, 0..127] back to gdn_state once
#pragma unroll 4
    for (int32_t i = 0; i < 16; ++i) {
        const int32_t idx = tid + i * 256;
        const int32_t r   = idx >> 7;
        const int32_t c   = idx & 127;
        s_base[r * D + c] = S_s[r * DLD + c];
    }
}

// Step 4: Gated RMSNorm finish: out = rms_norm(out_raw, ssm_norm, eps) * silu(z)
__global__ void gdn_gated_norm_kernel(float * out, const float * z, const float * ssm_norm,
                                      int32_t n_v_head, int32_t head_dim, float eps) {
    // grid: (n_v_head, T), block: 128 threads (head_dim == 128)
    const int32_t h = static_cast<int32_t>(blockIdx.x);
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    const int32_t d = static_cast<int32_t>(threadIdx.x);
    if (d >= head_dim) return;

    const int64_t off = (static_cast<int64_t>(t) * n_v_head + h) * head_dim + d;
    const float v = out[off];
    float ss = warp_sum(v * v);
    __shared__ float s_w[4];
    const int32_t warp = d >> 5, lane = d & 31;
    if (lane == 0) s_w[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < (head_dim >> 5) ? s_w[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    out[off] = v * s_w[0] * ssm_norm[d] * silu_f(z[off]);
}

// Commit n_accept (1..k_max_verify) speculative GDN steps across ALL n_gdn layers in one launch!
__global__ void gdn_commit_state_kernel(float * gdn_state, const float * rec_k, const float * rec_v,
                                        const float * rec_gb, const int32_t * d_n_accept,
                                        int32_t n_gdn, int32_t n_group, int32_t n_v_head, int32_t head_dim) {
    const int32_t n_acc = *d_n_accept;
    if (n_acc <= 0) return;

    const int32_t blocks_per_head = head_dim >> 3;
    const int32_t layer = static_cast<int32_t>(blockIdx.y);
    if (layer >= n_gdn) return;

    const int32_t h     = static_cast<int32_t>(blockIdx.x) / blocks_per_head;
    const int32_t j_blk = static_cast<int32_t>(blockIdx.x) - h * blocks_per_head;
    const int32_t warp  = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane  = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t j     = j_blk * 8 + warp;
    const int32_t g     = h % n_group;

    const size_t s_layer_stride  = static_cast<size_t>(n_v_head) * head_dim * head_dim;
    const size_t k_layer_stride  = static_cast<size_t>(k_max_verify) * n_group * head_dim;
    const size_t v_layer_stride  = static_cast<size_t>(k_max_verify) * n_v_head * head_dim;
    const size_t gb_layer_stride = static_cast<size_t>(k_max_verify) * n_v_head * 2;

    float * s_row = gdn_state + layer * s_layer_stride + (static_cast<size_t>(h) * head_dim + j) * head_dim;
    const float * lk  = rec_k  + layer * k_layer_stride;
    const float * lv  = rec_v  + layer * v_layer_stride;
    const float * lgb = rec_gb + layer * gb_layer_stride;

    float4 s4 = reinterpret_cast<const float4 *>(s_row)[lane];
    for (int32_t t = 0; t < n_acc; ++t) {
        const float4 k4    = reinterpret_cast<const float4 *>(lk + (static_cast<size_t>(t) * n_group + g) * head_dim)[lane];
        const float  vj    = lv[(static_cast<size_t>(t) * n_v_head + h) * head_dim + j];
        const float  decay = lgb[(static_cast<size_t>(t) * n_v_head + h) * 2 + 0];
        const float  beta  = lgb[(static_cast<size_t>(t) * n_v_head + h) * 2 + 1];

        s4.x *= decay; s4.y *= decay; s4.z *= decay; s4.w *= decay;
        const float sk    = warp_sum(s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w);
        const float delta = (vj - sk) * beta;
        s4.x = fmaf(delta, k4.x, s4.x);
        s4.y = fmaf(delta, k4.y, s4.y);
        s4.z = fmaf(delta, k4.z, s4.z);
        s4.w = fmaf(delta, k4.w, s4.w);
    }
    reinterpret_cast<float4 *>(s_row)[lane] = s4;
}

__global__ void gdn_commit_conv_kernel(float * gdn_conv, const float * rec_conv, const int32_t * d_n_accept,
                                       int32_t n_gdn, int32_t conv_ch, int32_t d_conv) {
    const int32_t n_acc = *d_n_accept;
    if (n_acc <= 0) return;

    const int32_t ch    = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t layer = static_cast<int32_t>(blockIdx.y);
    if (ch >= conv_ch || layer >= n_gdn) return;

    float *       lc = gdn_conv + static_cast<size_t>(layer) * (d_conv - 1) * conv_ch;
    const float * rc = rec_conv + static_cast<size_t>(layer) * k_max_verify * conv_ch;

    float h0 = lc[0 * conv_ch + ch];
    float h1 = lc[1 * conv_ch + ch];
    float h2 = lc[2 * conv_ch + ch];
    for (int32_t t = 0; t < n_acc; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = rc[static_cast<size_t>(t) * conv_ch + ch];
    }
    lc[0 * conv_ch + ch] = h0;
    lc[1 * conv_ch + ch] = h1;
    lc[2 * conv_ch + ch] = h2;
}

// ---- Fast GPU Logits Argmax ----

__global__ void logits_argmax_kernel(const float * logits, int32_t vocab_n,
                                     int32_t vocab_off, const int32_t * subset_ids,
                                     int32_t * d_id, float * d_val) {
    // 1 block per row b, 256 threads
    const int32_t b    = static_cast<int32_t>(blockIdx.x);
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5, lane = tid & 31;
    const float * row  = logits + static_cast<int64_t>(b) * vocab_n;

    float   best_v = -1e30f;
    int32_t best_i = 0;
    for (int32_t i = tid; i < vocab_n; i += static_cast<int32_t>(blockDim.x)) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    // Warp reduce
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        const int32_t nw = static_cast<int32_t>(blockDim.x) >> 5;
        best_v = lane < nw ? s_v[lane] : -1e30f;
        best_i = lane < nw ? s_i[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            d_val[b] = best_v;
            d_id[b]  = subset_ids ? subset_ids[best_i] : (vocab_off + best_i);
        }
    }
}

__global__ void copy_f32_kernel(float * dst, const float * src, int32_t n) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = src[i];
}

} // namespace

// ---- Public Host Launchers ----

void embed_lookup(const qmat & embd, const int32_t * d_tokens, int32_t B, float * out, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t nsb = embd.cols >> 5;
    const dim3 grid(static_cast<uint32_t>((nsb + 63) / 64), static_cast<uint32_t>(B));
    switch (embd.fmt) {
#define FNFL_Q35M_CASE(f) \
        case qfmt::f: embed_gen_kernel<qfmt::f><<<grid, 64, 0, st>>>(embd, d_tokens, out); break;
        FNFL_Q35M_ALL_QUANT(FNFL_Q35M_CASE)
        FNFL_Q35M_CASE(f32) FNFL_Q35M_CASE(f16) FNFL_Q35M_CASE(bf16)
#undef FNFL_Q35M_CASE
        default: break;
    }
}

void p2p_allgather_embed(const p2p_card & p2p, int32_t card_idx, const float * local_half,
                         float * full_out, int32_t B, int32_t D_card, void * stream) {
    p2p_allgather_embed_kernel<<<1, 512, 0, static_cast<cudaStream_t>(stream)>>>(
        p2p, card_idx, local_half, full_out, B, D_card);
}

void p2p_allreduce(const p2p_card & p2p, const float * local_in, float * dst,
                   int32_t n_elems, bool add_to_dst, void * stream) {
    const int32_t nblk = (n_elems > 65536) ? 16 : 1;
    const int32_t nthr = (nblk == 1) ? 512 : 256;
    p2p_allreduce_kernel<<<nblk, nthr, 0, static_cast<cudaStream_t>(stream)>>>(
        p2p, local_in, dst, n_elems, add_to_dst ? 1 : 0, p2p.slot_stride);
}

void add_residual(float * dst, const float * src, int32_t n_elems, void * stream) {
    const int32_t n4 = n_elems >> 2;
    add_residual_kernel<<<(n4 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, n4);
}

void rms_norm(const float * x, const float * w, float * out, int32_t B, int32_t D, float eps, void * stream) {
    rms_norm_kernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, w, out, D, eps);
}

void rms_norm_q8(const float * x, const float * w, float * out_f32, uint8_t * x_q8,
                 int32_t B, int32_t D, float eps, void * stream) {
    rms_norm_q8_kernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, w, out_f32, x_q8, D, eps);
}

void quantize_q8(const float * x, uint8_t * x_q8, int32_t B, int32_t K, void * stream) {
    const int32_t nblk = K >> 5;
    const dim3 block(32, 8);
    const dim3 grid((nblk + 7) / 8, static_cast<uint32_t>(B));
    quantize_q8_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(x, x_q8, B, K);
}

void mtp_norm_concat(const float * embd, const float * h, const float * enorm, const float * hnorm,
                     float * out_f32, uint8_t * out_q8, int32_t B, int32_t D, float eps, void * stream) {
    const dim3 grid(static_cast<uint32_t>(B), 2);
    mtp_norm_concat_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        embd, h, enorm, hnorm, out_f32, out_q8, D, eps);
}

void qgemv_decode(const qmat & w, const float * x_f32, const uint8_t * x_q8,
                  float * y, int32_t B, void * stream) {
    dispatch_qgemv_b<1>(B, w, x_f32, reinterpret_cast<const q8_1_blk *>(x_q8), y, static_cast<cudaStream_t>(stream));
}

void qgemv_swiglu_decode(const qmat & w_gate, const qmat & w_up,
                         const float * x_f32, const uint8_t * x_q8,
                         float * out_f32, float * tmp_u, uint8_t * out_q8, int32_t B, void * stream) {
    const auto * xq = reinterpret_cast<const q8_1_blk *>(x_q8);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (w_gate.fmt == w_up.fmt && fast_fmt(w_gate.fmt)) {
        dispatch_swiglu_same_b<1>(B, w_gate, w_up, x_f32, xq, out_f32, st);
    } else {
        qgemv_decode(w_gate, x_f32, x_q8, out_f32, B, stream);
        qgemv_decode(w_up,   x_f32, x_q8, tmp_u,   B, stream);
        const int32_t n = B * w_gate.rows;
        swiglu_mul_inplace_kernel<<<(n + 255) / 256, 256, 0, st>>>(out_f32, tmp_u, n);
    }
    if (out_q8 != nullptr) {
        quantize_q8(out_f32, out_q8, B, w_gate.rows, stream);
    }
}

void qgemm_prefill(void * blas, const qmat & w, const float * x_f32, float * y_f32,
                   uint16_t * w_f16, uint16_t * a_f16, int32_t T, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const uint16_t * wa = w_f16;
    if (w.fmt == qfmt::f16) {
        wa = reinterpret_cast<const uint16_t *>(w.data); // already FP16: no dequant pass
    } else {
        launch_dequant_f16(w, w_f16, st);
    }

    const int64_t a_n4 = (static_cast<int64_t>(T) * w.cols) >> 2;
    f32_to_f16_vec4_kernel<<<static_cast<uint32_t>((a_n4 + 255) / 256), 256, 0, st>>>(x_f32, a_f16, a_n4);

    fn::blas_prefill::gemm_f16_to_f32(static_cast<cublasHandle_t>(blas), wa, a_f16, w.rows, T, w.cols, y_f32,
                                      w.rows, nullptr, st);
}

void swiglu_f32(const float * g, const float * u, float * out, int32_t n_elems, void * stream) {
    swiglu_f32_kernel<<<(n_elems + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(g, u, out, n_elems);
}

void attn_qkv_prep(const float * q_full, const float * k_in, const float * v_in,
                   const float * q_norm, const float * k_norm,
                   float * q_out, float * gate_out,
                   uint16_t * k_cache, uint16_t * v_cache,
                   const int32_t * d_pos, int32_t host_pos, bool use_dev_pos,
                   int32_t B, int32_t n_head, int32_t n_kv, int32_t head_dim,
                   int32_t n_rot, float rope_freq_base, float rms_eps, void * stream) {
    const dim3 grid(static_cast<uint32_t>(n_head + n_kv), static_cast<uint32_t>(B));
    attn_qkv_prep_kernel<<<grid, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_full, k_in, v_in, q_norm, k_norm, q_out, gate_out, k_cache, v_cache,
        d_pos, host_pos, use_dev_pos ? 1 : 0, n_head, n_kv, head_dim, n_rot, rope_freq_base, rms_eps);
}

void attn_decode(const float * q, const float * gate,
                 const uint16_t * k_cache, const uint16_t * v_cache,
                 float * part, float * out,
                 const int32_t * d_pos, int32_t B,
                 int32_t n_head, int32_t n_kv, int32_t head_dim, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 g1(static_cast<uint32_t>(k_attn_splits), static_cast<uint32_t>(n_head), static_cast<uint32_t>(B));
    attn_decode_split_kernel<<<g1, head_dim, 0, st>>>(q, k_cache, v_cache, part, d_pos, n_head, n_kv, head_dim);
    const dim3 g2(static_cast<uint32_t>(n_head), static_cast<uint32_t>(B));
    attn_decode_reduce_kernel<<<g2, head_dim, 0, st>>>(part, gate, out, n_head, head_dim);
}

void attn_prefill(const float * q, const float * gate,
                  const uint16_t * k_cache, const uint16_t * v_cache,
                  float * out, int32_t host_pos, int32_t T,
                  int32_t n_head, int32_t n_kv, int32_t head_dim, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (fn::fattn::enabled() && (head_dim == 256 || head_dim == 128)) {
        fn::fattn::params fp;
        fp.q        = q;
        fp.ldq      = n_head * head_dim;
        fp.gate     = gate;
        fp.k_cache  = k_cache;
        fp.v_cache  = v_cache;
        fp.out      = out;
        fp.ldo      = n_head * head_dim;
        fp.n_q      = n_head;
        fp.n_kv     = n_kv;
        fp.host_pos = host_pos;
        fp.T        = T;
        fp.scale    = 1.0f / std::sqrt(static_cast<float>(head_dim));
        if (head_dim == 256) {
            fn::fattn::launch_prefill<256, false, true>(fp, st);
        } else {
            fn::fattn::launch_prefill<128, false, true>(fp, st);
        }
        return;
    }
    if (head_dim == 256 || head_dim == 128) {
        const int32_t g_ratio = n_head / n_kv;
        const int32_t n_q     = T * g_ratio;
        const dim3    grid(static_cast<uint32_t>((n_q + 15) / 16), static_cast<uint32_t>(n_kv));
        if (head_dim == 256) {
            attn_prefill_gqa_kernel<256><<<grid, 256, 0, st>>>(q, gate, k_cache, v_cache, out, host_pos, T, n_head, n_kv);
        } else {
            attn_prefill_gqa_kernel<128><<<grid, 256, 0, st>>>(q, gate, k_cache, v_cache, out, host_pos, T, n_head, n_kv);
        }
        return;
    }
    const dim3 grid(static_cast<uint32_t>(n_head), static_cast<uint32_t>(T));
    attn_prefill_kernel<<<grid, head_dim, 0, st>>>(
        q, gate, k_cache, v_cache, out, host_pos, n_head, n_kv, head_dim);
}

void gdn_decode(const float * qkv_in, const float * z_in, const float * alpha_in, const float * beta_in,
                const float * conv_w, const float * ssm_a, const float * ssm_dt_bias, const float * ssm_norm,
                float * gdn_state, float * gdn_conv,
                float * rec_k, float * rec_v, float * rec_gb, float * rec_conv,
                float * out, int32_t B, bool speculative,
                int32_t n_group, int32_t n_v_head, int32_t head_dim, int32_t d_conv,
                float rms_eps, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int32_t conv_ch = (2 * n_group + n_v_head) * head_dim;
    float * qkv_rw = const_cast<float *>(qkv_in);
    gdn_conv_silu_kernel<<<(conv_ch + 255) / 256, 256, 0, st>>>(
        qkv_in, conv_w, gdn_conv, rec_conv, qkv_rw, B, conv_ch, d_conv, speculative ? 1 : 0);

    const dim3 g_qk(static_cast<uint32_t>(2 * n_group), static_cast<uint32_t>(B));
    gdn_qk_norm_kernel<<<g_qk, head_dim, 0, st>>>(qkv_rw, conv_ch, head_dim, rms_eps);

    const int32_t r_blocks = n_v_head * (head_dim >> 3);
    gdn_recur_kernel<<<r_blocks, 256, 0, st>>>(
        qkv_rw, alpha_in, beta_in, ssm_a, ssm_dt_bias, gdn_state, rec_k, rec_v, rec_gb, out,
        B, speculative ? 1 : 0, n_group, n_v_head, head_dim);

    const dim3 g_gn(static_cast<uint32_t>(n_v_head), static_cast<uint32_t>(B));
    gdn_gated_norm_kernel<<<g_gn, head_dim, 0, st>>>(out, z_in, ssm_norm, n_v_head, head_dim, rms_eps);
}

void gdn_commit_all(float * gdn_state, float * gdn_conv,
                    const float * rec_k, const float * rec_v, const float * rec_gb, const float * rec_conv,
                    const int32_t * d_n_accept,
                    int32_t n_gdn, int32_t n_group, int32_t n_v_head, int32_t head_dim, int32_t d_conv,
                    void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3 g_s(static_cast<uint32_t>(n_v_head * (head_dim >> 3)), static_cast<uint32_t>(n_gdn));
    gdn_commit_state_kernel<<<g_s, 256, 0, st>>>(
        gdn_state, rec_k, rec_v, rec_gb, d_n_accept, n_gdn, n_group, n_v_head, head_dim);

    const int32_t conv_ch = (2 * n_group + n_v_head) * head_dim;
    const dim3 g_c(static_cast<uint32_t>((conv_ch + 255) / 256), static_cast<uint32_t>(n_gdn));
    gdn_commit_conv_kernel<<<g_c, 256, 0, st>>>(
        gdn_conv, rec_conv, d_n_accept, n_gdn, conv_ch, d_conv);
}

void gdn_prefill(const float * qkv_in, const float * z_in, const float * alpha_in, const float * beta_in,
                 const float * conv_w, const float * ssm_a, const float * ssm_dt_bias, const float * ssm_norm,
                 float * gdn_state, float * gdn_conv, float * prefill_ws,
                 float * out, int32_t T,
                 int32_t n_group, int32_t n_v_head, int32_t head_dim, int32_t d_conv,
                 float rms_eps, void * stream) {
    // Keep T == 1 (or missing workspace) on the bit-exact decode path.
    if (T <= 1 || prefill_ws == nullptr) {
        gdn_decode(qkv_in, z_in, alpha_in, beta_in, conv_w, ssm_a, ssm_dt_bias, ssm_norm,
                   gdn_state, gdn_conv, nullptr, nullptr, nullptr, nullptr,
                   out, T, false, n_group, n_v_head, head_dim, d_conv, rms_eps, stream);
        return;
    }

    const cudaStream_t st      = static_cast<cudaStream_t>(stream);
    const int32_t      conv_ch = (2 * n_group + n_v_head) * head_dim;
    float *            qkv_out = prefill_ws;

    // 1. 2D-tiled vectorized conv1d + SiLU into separate scratch buffer + race-free conv state epilogue
    if ((conv_ch & 3) == 0 && d_conv == 4) {
        const int32_t ch4 = conv_ch >> 2;
        const dim3 g_conv(static_cast<uint32_t>((ch4 + 63) / 64), static_cast<uint32_t>((T + 31) / 32));
        gdn_conv_silu_prefill_kernel<<<g_conv, 64, 0, st>>>(qkv_in, conv_w, gdn_conv, qkv_out, T, conv_ch);
        gdn_conv_state_update_kernel<<<static_cast<uint32_t>((ch4 + 255) / 256), 256, 0, st>>>(
            qkv_in, gdn_conv, T, conv_ch);
    } else {
        qkv_out = const_cast<float *>(qkv_in);
        gdn_conv_silu_kernel<<<(conv_ch + 255) / 256, 256, 0, st>>>(
            qkv_in, conv_w, gdn_conv, nullptr, qkv_out, T, conv_ch, d_conv, 0);
    }

    // 2. L2-norm Q and K groups in-place on qkv_out
    const dim3 g_qk(static_cast<uint32_t>(2 * n_group), static_cast<uint32_t>(T));
    gdn_qk_norm_kernel<<<g_qk, head_dim, 0, st>>>(qkv_out, conv_ch, head_dim, rms_eps);

    // 3. Chunk-32 WY recurrence for T >= 32 (head_dim == 128); fall back to serial recurrence for short T < 32
    if (T >= k_wy_bt && head_dim == k_wy_d) {
        float *       wy_buf   = prefill_ws + static_cast<size_t>(T) * conv_ch;
        const int32_t n_chunks = (T + k_wy_bt - 1) / k_wy_bt;
        const dim3    g_prep(static_cast<uint32_t>(n_chunks), static_cast<uint32_t>(n_group));
        gdn_wy_prep_kernel<<<g_prep, 256, 0, st>>>(
            qkv_out, alpha_in, beta_in, ssm_a, ssm_dt_bias, wy_buf, T, n_group, n_v_head);
        gdn_wy_scan_kernel<<<static_cast<uint32_t>(n_v_head * 4), 256, 0, st>>>(
            qkv_out, wy_buf, gdn_state, out, T, n_group, n_v_head);
    } else {
        const int32_t r_blocks = n_v_head * (head_dim >> 3);
        gdn_recur_kernel<<<r_blocks, 256, 0, st>>>(
            qkv_out, alpha_in, beta_in, ssm_a, ssm_dt_bias, gdn_state, nullptr, nullptr, nullptr, out,
            T, 0, n_group, n_v_head, head_dim);
    }

    // 4. Gated RMSNorm finish
    const dim3 g_gn(static_cast<uint32_t>(n_v_head), static_cast<uint32_t>(T));
    gdn_gated_norm_kernel<<<g_gn, head_dim, 0, st>>>(out, z_in, ssm_norm, n_v_head, head_dim, rms_eps);
}

void logits_argmax(const float * logits, int32_t B, int32_t vocab_n,
                   int32_t vocab_off, const int32_t * subset_ids,
                   int32_t * d_id, float * d_val, void * stream) {
    logits_argmax_kernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, vocab_n, vocab_off, subset_ids, d_id, d_val);
}

void router_f32(const qmat & w, const float * x, float * y, int32_t T, void * stream) {
    const dim3 grid(static_cast<uint32_t>((w.rows + 7) / 8), static_cast<uint32_t>((T + 7) / 8));
    router_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(w, x, y, T);
}

void moe_route(const float * logits, int32_t T, int32_t n_exp, int32_t top_k, bool norm, float scale, bool has_sh,
               int32_t nb, int32_t max_tiles, int32_t * sel_e, float * sel_w, float * sh_w,
               int32_t * tiles, int32_t * tiles_n, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    moe_topk_kernel<<<T, 256, 0, st>>>(logits, n_exp, n_exp + (has_sh ? 1 : 0), top_k, norm ? 1 : 0, scale,
                                       has_sh ? 1 : 0, sel_e, sel_w, sh_w);
    moe_tiles_kernel<<<1, 512, 0, st>>>(sel_e, T * top_k, top_k, n_exp, nb, max_tiles, tiles, tiles_n);
}

void moe_route_grouped(const float * logits, int32_t T, int32_t n_exp, int32_t top_k, bool norm, float scale,
                       bool has_sh, int32_t nb, int32_t max_tiles, int32_t blas_min, int32_t * sel_e, float * sel_w,
                       float * sh_w, int32_t * tiles, int32_t * tiles_n, int32_t * exp_cnt, int32_t * exp_off,
                       int32_t * grp_tok, int32_t * grp_slot, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    moe_topk_kernel<<<T, 256, 0, st>>>(logits, n_exp, n_exp + (has_sh ? 1 : 0), top_k, norm ? 1 : 0, scale,
                                       has_sh ? 1 : 0, sel_e, sel_w, sh_w);
    moe_tiles_grouped_kernel<<<1, 512, 0, st>>>(sel_e, T * top_k, top_k, n_exp, nb, max_tiles, blas_min, tiles,
                                                tiles_n, exp_cnt, exp_off, grp_tok, grp_slot);
}

void moe_prefill_expert_blas(void * blas, const qexp & gate, const qexp & up, const qexp & down, int32_t e,
                             int32_t cnt, const float * x_f32, const int32_t * grp_tok, const int32_t * grp_slot,
                             float * moe_y, uint16_t * w_f16, uint16_t * a_f16, float * gu_buf, float * y_tmp,
                             void * stream) {
    if (cnt <= 0) {
        return;
    }
    const cudaStream_t st   = static_cast<cudaStream_t>(stream);
    auto *             bh   = static_cast<cublasHandle_t>(blas);
    const int32_t      n_ff = gate.rows;
    const int32_t      D    = gate.cols;

    moe_gather_act_f16_kernel<<<static_cast<uint32_t>(cnt), 256, 0, st>>>(x_f32, D, grp_tok, a_f16);

    const uint8_t * g_ptr = gate.data + static_cast<int64_t>(e) * gate.stride;
    const uint8_t * u_ptr = up.data + static_cast<int64_t>(e) * up.stride;
    if (gate.fmt == up.fmt && u_ptr == g_ptr + static_cast<int64_t>(n_ff) * gate.row_bytes) {
        const qmat wgu{g_ptr, gate.fmt, 2 * n_ff, D, gate.row_bytes, gate.grid};
        launch_dequant_f16(wgu, w_f16, st);
    } else {
        const qmat wg{g_ptr, gate.fmt, n_ff, D, gate.row_bytes, gate.grid};
        const qmat wu{u_ptr, up.fmt, n_ff, D, up.row_bytes, up.grid};
        launch_dequant_f16(wg, w_f16, st);
        launch_dequant_f16(wu, w_f16 + static_cast<size_t>(n_ff) * D, st);
    }
    fn::blas_prefill::gemm_f16_to_f32(bh, w_f16, a_f16, 2 * n_ff, cnt, D, gu_buf, 2 * n_ff, nullptr, st);

    moe_swiglu_to_f16_kernel<<<static_cast<uint32_t>(cnt), 256, 0, st>>>(gu_buf, n_ff, a_f16);

    const uint8_t * d_ptr = down.data + static_cast<int64_t>(e) * down.stride;
    const uint16_t * wd_f16 = w_f16;
    if (down.fmt == qfmt::f16) {
        wd_f16 = reinterpret_cast<const uint16_t *>(d_ptr);
    } else {
        const qmat wd{d_ptr, down.fmt, down.rows, down.cols, down.row_bytes, down.grid};
        launch_dequant_f16(wd, w_f16, st);
    }
    fn::blas_prefill::gemm_f16_to_f32(bh, wd_f16, a_f16, down.rows, cnt, down.cols, y_tmp, down.rows, nullptr, st);

    moe_scatter_f32_kernel<<<static_cast<uint32_t>(cnt), 256, 0, st>>>(y_tmp, down.rows, grp_slot, moe_y);
}

void moe_gate_up(const qexp & gate, const qexp & up, const int32_t * tiles, const int32_t * tiles_n,
                 int32_t max_tiles, int32_t nb, const uint8_t * x_q8, float * h, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const auto * xq = reinterpret_cast<const q8_1_blk *>(x_q8);
    launch_moe_mm<0, false>(gate, tiles, tiles_n, max_tiles, nb, xq, h, gate.rows, st);
    launch_moe_mm<1, false>(up,   tiles, tiles_n, max_tiles, nb, xq, h, gate.rows, st);
}

void moe_down(const qexp & down, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
              const uint8_t * h_q8, float * y, void * stream) {
    launch_moe_mm<0, true>(down, tiles, tiles_n, max_tiles, nb, reinterpret_cast<const q8_1_blk *>(h_q8), y, down.rows,
                           static_cast<cudaStream_t>(stream));
}

void moe_combine(const float * y, const float * sel_w, const float * sh_w, float * partial,
                 int32_t T, int32_t top_k, int32_t D, bool has_sh, void * stream) {
    const dim3 grid(static_cast<uint32_t>((D + 255) / 256), static_cast<uint32_t>(T));
    moe_combine_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(y, sel_w, sh_w, partial, top_k, D,
                                                                             has_sh ? 1 : 0);
}

void copy_f32(float * dst, const float * src, int32_t n_elems, void * stream) {
    copy_f32_kernel<<<(n_elems + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, n_elems);
}

} // namespace fn::qwen35moe::kern
