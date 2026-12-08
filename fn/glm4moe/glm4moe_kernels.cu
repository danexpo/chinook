// HIP (RDNA2 Wave32, gfx1030), CUDA (Volta sm_70+) and Pascal (sm_61, FNFL_PASCAL) kernels of the GLM-4.5 MoE engine
// (fn/glm4moe/).
//
// Numerics (llama.cpp src/models/glm4-moe.cpp + llm_graph_context::build_moe_ffn): RMSNorm x / sqrt(mean(x^2) + eps) * w,
// SwiGLU silu(g) * u, NeoX RoPE theta = pos * freq_scale * base^(-2i / n_rot) over the first n_rot dims of a head
// (pairs (i, i + n_rot / 2)), attention scale 1 / sqrt(head_dim), routing sigmoid (or softmax) with the selection bias
// added for the top-k only, the picks' unbiased probabilities renormalized (sum clamped at 6.103515625e-5) and scaled.
//
// Weights stay in their GGUF blocks: the decode GEMVs take q8a activations and integer dot products (dp4a) for every
// quantized format (Q8_0 Q5_0 Q4_0 Q2_0 IQ4_NL Q4_K Q5_K Q6_K IQ4_XS IQ3_S IQ3_XXS IQ2_S IQ2_XS IQ2_XXS), F32 / F16 /
// BF16 take F32 activations; prefill dequantizes to FP16 for BLAS. Shared memory stays <= 48 KiB a block (Pascal).

#include "fn/glm4moe/glm4moe_kernels.cuh"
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

namespace fn::glm4moe::kern {
namespace {

// ---- Device helpers ----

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
    return *reinterpret_cast<const uint16_t *>(p);
}

__device__ __forceinline__ uint32_t ld_u32_2aligned(const uint8_t * p) {
    return fn::ld2::u32(p);
}

__device__ __forceinline__ uint2 ld_u64_2aligned(const uint8_t * p) {
    return fn::ld2::u64(p);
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
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// over the lane's group of 8 (lanes 8g .. 8g + 7)
__device__ __forceinline__ float group8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v;
}

__device__ __forceinline__ float group8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

// ggml silu: x / (1 + exp(-x))
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

// block-wide sum, every thread gets it; s holds >= 32 floats; blockDim.x a multiple of 32
__device__ __forceinline__ float block_sum(float v, float * s) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t nw   = static_cast<int32_t>(blockDim.x >> 5);
    v = warp_sum(v);
    __syncthreads(); // s may still be read by an earlier call
    if (lane == 0) {
        s[warp] = v;
    }
    __syncthreads();
    float t = lane < nw ? s[lane] : 0.0f;
    t       = warp_sum(t);
    return t;
}

__device__ __forceinline__ uint32_t pack4_i8(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (static_cast<uint32_t>(a) & 0xffu) | ((static_cast<uint32_t>(b) & 0xffu) << 8) |
           ((static_cast<uint32_t>(c) & 0xffu) << 16) | ((static_cast<uint32_t>(d) & 0xffu) << 24);
}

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

// bits 0..3 of x to bit 0 of bytes 0..3
__device__ __forceinline__ uint32_t spread4(uint32_t x) {
    x &= 0xFu;
    return (x | (x << 7) | (x << 14) | (x << 21)) & 0x01010101u;
}

// 2-bit fields 0..3 of byte x to bytes 0..3
__device__ __forceinline__ uint32_t spread2(uint32_t x) {
    x &= 0xFFu;
    return (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u;
}

// 4 sign bits -> 0xFF byte masks
__device__ __forceinline__ uint32_t sign_mask4(uint32_t bits) {
    return spread4(bits) * 0xFFu;
}

// the 4 non-zero int8 grid magnitudes of g, negated where the sign bit is set (two's complement per byte: no grid
// byte is 0, so no carry crosses a byte)
__device__ __forceinline__ int32_t signed_grid(uint32_t g, uint32_t bits4) {
    const uint32_t m = sign_mask4(bits4);
    return static_cast<int32_t>((g ^ m) + (m & 0x01010101u));
}

// ksigns_iq2xs: the 7 stored sign bits plus the parity bit
__device__ __forceinline__ uint32_t ksigns(uint32_t v) {
    return v | ((static_cast<uint32_t>(__popc(v)) & 1u) << 7);
}

__device__ __forceinline__ void decode_k4_scales_pair(uint32_t s_lo, uint32_t s_mid, uint32_t s_hi, int32_t chunk,
                                                      int32_t sh0, int32_t sh1, uint32_t & s0, uint32_t & m0,
                                                      uint32_t & s1, uint32_t & m1) {
    if (chunk < 2) {
        s0 = (s_lo >> (8 * sh0)) & 63u;
        m0 = (s_mid >> (8 * sh0)) & 63u;
        s1 = (s_lo >> (8 * sh1)) & 63u;
        m1 = (s_mid >> (8 * sh1)) & 63u;
    } else {
        const int32_t j0 = sh0 - 4, j1 = sh1 - 4;
        s0 = ((s_hi >> (8 * j0)) & 0xFu) | (((s_lo >> (8 * j0 + 6)) & 3u) << 4);
        m0 = ((s_hi >> (8 * j0 + 4)) & 0xFu) | (((s_mid >> (8 * j0 + 6)) & 3u) << 4);
        s1 = ((s_hi >> (8 * j1)) & 0xFu) | (((s_lo >> (8 * j1 + 6)) & 3u) << 4);
        m1 = ((s_hi >> (8 * j1 + 4)) & 0xFu) | (((s_mid >> (8 * j1 + 6)) & 3u) << 4);
    }
}

// IQ3_S: the 4 int8 weights of qs byte k (0..7) of a 32-weight sub-block, signed: grid index qs | qh bit k << 8, sign
// byte k / 2, nibble k % 2
__device__ __forceinline__ int32_t iq3s_word(const uint32_t * gtab, uint2 qs8, uint32_t qh, uint32_t sg, int32_t k) {
    const uint32_t qb  = ((k < 4 ? qs8.x : qs8.y) >> (8 * (k & 3))) & 0xffu;
    const uint32_t idx = qb | (((qh >> k) & 1u) << 8);
    const uint32_t sb  = (sg >> (8 * (k >> 1))) & 0xffu;
    return signed_grid(gtab[idx], (k & 1) ? (sb >> 4) : sb);
}

// The 8 int8 words (32 weights) of sub-block t of an IQ superblock bp, and its scale(s): sc0 for words 0..3, sc1 for
// words 4..7 (equal for the one-scale formats). gtab: the format's grid in LDS (u64 grids as word pairs).
template <qfmt F>
__device__ __forceinline__ void iq_sub(const uint8_t * bp, int32_t t, const uint32_t * gtab, int32_t (&w)[8],
                                       float & sc0, float & sc1) {
    const float d = half_to_f32(ld_u16(bp));
    if constexpr (F == qfmt::iq3_s) {
        const uint2    qs8 = ld_u64_2aligned(bp + 2 + 8 * t);
        const uint32_t qh  = bp[66 + t];
        const uint32_t sg  = ld_u32_2aligned(bp + 74 + 4 * t);
        const uint32_t sc  = (bp[106 + (t >> 1)] >> (4 * (t & 1))) & 0xFu;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = iq3s_word(gtab, qs8, qh, sg, k);
        }
        sc0 = sc1 = d * static_cast<float>(1 + 2 * static_cast<int32_t>(sc));
    } else if constexpr (F == qfmt::iq3_xxs) {
        const uint2    qs8 = ld_u64_2aligned(bp + 2 + 8 * t);
        const uint32_t aux = ld_u32_2aligned(bp + 66 + 4 * t);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t s  = ksigns((aux >> (7 * l)) & 127u);
            const uint32_t qw = l < 2 ? qs8.x : qs8.y;
            const uint32_t i1 = (qw >> (16 * (l & 1))) & 0xffu;
            const uint32_t i2 = (qw >> (16 * (l & 1) + 8)) & 0xffu;
            w[2 * l]          = signed_grid(gtab[i1], s);
            w[2 * l + 1]      = signed_grid(gtab[i2], s >> 4);
        }
        sc0 = sc1 = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    } else if constexpr (F == qfmt::iq2_xxs) {
        const uint2 q = ld_u64_2aligned(bp + 2 + 8 * t);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (q.x >> (8 * l)) & 0xffu;
            const uint32_t s   = ksigns((q.y >> (7 * l)) & 127u);
            w[2 * l]           = signed_grid(gtab[2 * idx], s);
            w[2 * l + 1]       = signed_grid(gtab[2 * idx + 1], s >> 4);
        }
        sc0 = sc1 = d * (0.5f + static_cast<float>(q.y >> 28)) * 0.25f;
    } else if constexpr (F == qfmt::iq2_xs) {
        const uint2    q  = ld_u64_2aligned(bp + 2 + 8 * t);
        const uint32_t sc = bp[66 + t];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t v   = ((l < 2 ? q.x : q.y) >> (16 * (l & 1))) & 0xffffu;
            const uint32_t idx = v & 511u;
            const uint32_t s   = ksigns(v >> 9);
            w[2 * l]           = signed_grid(gtab[2 * idx], s);
            w[2 * l + 1]       = signed_grid(gtab[2 * idx + 1], s >> 4);
        }
        sc0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        sc1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    } else { // iq2_s
        const uint32_t qs4 = ld_u32_2aligned(bp + 2 + 4 * t);
        const uint32_t sg4 = ld_u32_2aligned(bp + 34 + 4 * t);
        const uint32_t qh  = bp[66 + t];
        const uint32_t sc  = bp[74 + t];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((qs4 >> (8 * l)) & 0xffu) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint32_t s   = (sg4 >> (8 * l)) & 0xffu;
            w[2 * l]           = signed_grid(gtab[2 * idx], s);
            w[2 * l + 1]       = signed_grid(gtab[2 * idx + 1], s >> 4);
        }
        sc0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        sc1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    }
}

// the block bytes of F (compile time, device side: qfmt_block_bytes is a host function)
template <qfmt F> __host__ __device__ constexpr int32_t blk_bytes() {
    return F == qfmt::q8_0 ? 34 : F == qfmt::q5_0 ? 22 : (F == qfmt::q4_0 || F == qfmt::iq4_nl || F == qfmt::q2_0) ? 18
         : F == qfmt::q4_k ? 144 : F == qfmt::q5_k ? 176 : F == qfmt::q6_k ? 210 : F == qfmt::iq4_xs ? 136
         : F == qfmt::iq3_s ? 110 : F == qfmt::iq3_xxs ? 98 : F == qfmt::iq2_s ? 82 : F == qfmt::iq2_xs ? 74
         : F == qfmt::iq2_xxs ? 66 : F == qfmt::f32 ? 4 : 2;
}

// quarter q (0..3) of 32-weight sub-block t (0..7) of an IQ grid superblock bp: weights 8q .. 8q + 7 as 2 int8 words
// (iq_sub's words 2q, 2q + 1) and their scale. 4 lanes share a sub-block, so a warp's loads are adjacent bytes (the
// coalesced decode GEMV / MoE layout)
template <qfmt F>
__device__ __forceinline__ void iq_quarter(const uint8_t * bp, int32_t t, int32_t q, const uint32_t * gtab,
                                           int32_t & w0, int32_t & w1, float & sc) {
    const float d = half_to_f32(ld_u16(bp));
    if constexpr (F == qfmt::iq3_s) {
        const uint32_t qs2 = ld_u16(bp + 2 + 8 * t + 2 * q); // qs bytes 2q, 2q + 1
        const uint32_t qh  = static_cast<uint32_t>(bp[66 + t]) >> (2 * q);
        const uint32_t sb  = bp[74 + 4 * t + q]; // sign byte (2q) / 2
        const uint32_t nib = (bp[106 + (t >> 1)] >> (4 * (t & 1))) & 0xFu;
        w0 = signed_grid(gtab[(qs2 & 0xffu) | ((qh & 1u) << 8)], sb);
        w1 = signed_grid(gtab[(qs2 >> 8) | (((qh >> 1) & 1u) << 8)], sb >> 4);
        sc = d * static_cast<float>(1 + 2 * static_cast<int32_t>(nib));
    } else if constexpr (F == qfmt::iq3_xxs) {
        const uint32_t qs2 = ld_u16(bp + 2 + 8 * t + 2 * q);
        const uint32_t aux = ld_u32_2aligned(bp + 66 + 4 * t);
        const uint32_t s   = ksigns((aux >> (7 * q)) & 127u);
        w0 = signed_grid(gtab[qs2 & 0xffu], s);
        w1 = signed_grid(gtab[qs2 >> 8], s >> 4);
        sc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    } else if constexpr (F == qfmt::iq2_xxs) {
        const uint32_t idx = bp[2 + 8 * t + q];
        const uint32_t aux = ld_u32_2aligned(bp + 6 + 8 * t);
        const uint32_t s   = ksigns((aux >> (7 * q)) & 127u);
        w0 = signed_grid(gtab[2 * idx], s);
        w1 = signed_grid(gtab[2 * idx + 1], s >> 4);
        sc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
    } else if constexpr (F == qfmt::iq2_xs) {
        const uint32_t v   = ld_u16(bp + 2 + 8 * t + 2 * q);
        const uint32_t idx = v & 511u;
        const uint32_t s   = ksigns(v >> 9);
        const uint32_t s4  = q < 2 ? (bp[66 + t] & 0xFu) : (bp[66 + t] >> 4);
        w0 = signed_grid(gtab[2 * idx], s);
        w1 = signed_grid(gtab[2 * idx + 1], s >> 4);
        sc = d * (0.5f + static_cast<float>(s4)) * 0.25f;
    } else { // iq2_s
        const uint32_t qh  = bp[66 + t];
        const uint32_t idx = bp[2 + 4 * t + q] | ((qh << (8 - 2 * q)) & 0x300u);
        const uint32_t s   = bp[34 + 4 * t + q];
        const uint32_t s4  = q < 2 ? (bp[74 + t] & 0xFu) : (bp[74 + t] >> 4);
        w0 = signed_grid(gtab[2 * idx], s);
        w1 = signed_grid(gtab[2 * idx + 1], s >> 4);
        sc = d * (0.5f + static_cast<float>(s4)) * 0.25f;
    }
}

template <qfmt F> struct is_iq_grid {
    static constexpr bool value =
        F == qfmt::iq3_s || F == qfmt::iq3_xxs || F == qfmt::iq2_s || F == qfmt::iq2_xs || F == qfmt::iq2_xxs;
};

// ---- Coherent cross-card access (RDNA2/3/4 bypasses local caches; CUDA volatile) ----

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
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ void p2p_store_f4(float4 * p, float4 val) {
#ifdef FNFL_HIP
    fnfl_hip_store_f4_coherent(p, val);
#else
    asm volatile("st.volatile.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(val.x), "f"(val.y), "f"(val.z),
                 "f"(val.w)
                 : "memory");
#endif
}

// a poll of the peer's flag until it reaches target (a short sleep between reads: the flag may sit across PCIe).
// Wrap-safe: the 32-bit round counters wrap after 2^32 exchanges (weeks of serving); a plain `<` then passes on stale
// flags. The first rounds' targets (seq - 2 = 0xFFFFFFFF, 0) pass against the zeroed flags.
__device__ __forceinline__ void wait_flag(const uint32_t * f, uint32_t target) {
    while (static_cast<int32_t>(p2p_load_u32(f) - target) < 0) {
        fnfl_nanosleep(32);
    }
#ifndef FNFL_HIP
    __threadfence_system();
#endif
}

// ---- One element of a row (embedding lookup) ----

__device__ __forceinline__ void get_scale_min_k4(int32_t j, const uint8_t * q, uint32_t & d, uint32_t & m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// grid: the packed tables in global memory
__device__ float decode_elem(const uint8_t * row, qfmt f, int32_t col, const uint32_t * grid) {
    switch (f) {
        case qfmt::f32:
            return reinterpret_cast<const float *>(row)[col];
        case qfmt::f16:
            return half_to_f32(reinterpret_cast<const uint16_t *>(row)[col]);
        case qfmt::bf16:
            return bf16_to_f32(reinterpret_cast<const uint16_t *>(row)[col]);
        case qfmt::q8_0: {
            const uint8_t * b = row + (col >> 5) * 34;
            return half_to_f32(ld_u16(b)) * static_cast<float>(reinterpret_cast<const int8_t *>(b + 2)[col & 31]);
        }
        case qfmt::q4_0:
        case qfmt::iq4_nl: {
            const uint8_t * b    = row + (col >> 5) * 18;
            const int32_t   i    = col & 31;
            const uint8_t   byte = b[2 + (i & 15)];
            const int32_t   q    = (i < 16) ? (byte & 0xF) : (byte >> 4);
            const float     d    = half_to_f32(ld_u16(b));
            return f == qfmt::q4_0 ? d * static_cast<float>(q - 8) : d * static_cast<float>(fn::iq4nl::val(q));
        }
        case qfmt::q5_0: {
            const uint8_t * b    = row + (col >> 5) * 22;
            const int32_t   i    = col & 31;
            const uint32_t  qh   = ld_u32_2aligned(b + 2);
            const uint8_t   byte = b[6 + (i & 15)];
            const int32_t   q    = ((i < 16) ? (byte & 0xF) : (byte >> 4)) | static_cast<int32_t>(((qh >> i) & 1u) << 4);
            return half_to_f32(ld_u16(b)) * static_cast<float>(q - 16);
        }
        case qfmt::q2_0: {
            const uint8_t * b = row + (col >> 6) * 18;
            const int32_t   j = col & 63;
            const int32_t   q = (b[2 + (j >> 2)] >> (2 * (j & 3))) & 3;
            return half_to_f32(ld_u16(b)) * static_cast<float>(q - 1);
        }
        case qfmt::q4_k:
        case qfmt::q5_k: {
            const bool      q5    = f == qfmt::q5_k;
            const uint8_t * b     = row + (col >> 8) * (q5 ? 176 : 144);
            const float     d     = half_to_f32(ld_u16(b));
            const float     dmin  = half_to_f32(ld_u16(b + 2));
            const int32_t   i     = col & 255;
            const int32_t   chunk = i >> 6, off = i & 63, l = off & 31;
            const int32_t   is    = 2 * chunk + (off >= 32 ? 1 : 0);
            uint32_t        s, m;
            get_scale_min_k4(is, b + 4, s, m);
            const uint8_t byte = b[(q5 ? 48 : 16) + 32 * chunk + l];
            int32_t       q    = (off < 32) ? (byte & 0xF) : (byte >> 4);
            if (q5) {
                q |= ((b[16 + l] >> is) & 1) << 4;
            }
            return d * static_cast<float>(s) * static_cast<float>(q) - dmin * static_cast<float>(m);
        }
        case qfmt::q6_k: {
            const uint8_t * b    = row + (col >> 8) * 210;
            const int32_t   i    = col & 255;
            const int32_t   n    = i >> 7, r = i & 127, qi = r >> 5, l = r & 31;
            const int32_t   is   = 8 * n + 2 * qi + (l >> 4);
            const uint8_t   lo_b = b[64 * n + l + ((qi & 1) ? 32 : 0)];
            const int32_t   lo4  = (qi < 2) ? (lo_b & 0xF) : (lo_b >> 4);
            const int32_t   hi2  = (b[128 + 32 * n + l] >> (2 * qi)) & 3;
            const float     d    = half_to_f32(ld_u16(b + 208));
            return d * static_cast<float>(reinterpret_cast<const int8_t *>(b + 192)[is]) *
                   static_cast<float>((lo4 | (hi2 << 4)) - 32);
        }
        case qfmt::iq4_xs: {
            const uint8_t * b    = row + (col >> 8) * 136;
            const float     d    = half_to_f32(ld_u16(b));
            const uint32_t  sh   = ld_u16(b + 2);
            const int32_t   i    = col & 255;
            const int32_t   ib   = i >> 5, j = i & 31;
            const int32_t   ls   = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const uint8_t   byte = b[8 + 16 * ib + (j & 15)];
            const int32_t   q    = (j < 16) ? (byte & 0xF) : (byte >> 4);
            return d * static_cast<float>(ls - 32) * static_cast<float>(fn::iq4nl::val(q));
        }
        case qfmt::iq3_s: {
            const uint8_t * b   = row + (col >> 8) * 110;
            const int32_t   i   = col & 255;
            const int32_t   r   = i >> 5, t = (i & 31) >> 2, e = i & 3;
            const uint32_t  sc  = (b[106 + (r >> 1)] >> (4 * (r & 1))) & 0xFu;
            const float     db  = half_to_f32(ld_u16(b)) * static_cast<float>(1 + 2 * static_cast<int32_t>(sc));
            const uint32_t  idx = b[2 + 8 * r + t] | (((static_cast<uint32_t>(b[66 + r]) >> t) & 1u) << 8);
            const int32_t   g   = static_cast<int32_t>((grid[k_grid_iq3s_off + idx] >> (8 * e)) & 0xffu);
            const bool      neg = (b[74 + 4 * r + (t >> 1)] >> (4 * (t & 1) + e)) & 1;
            return db * static_cast<float>(neg ? -g : g);
        }
        case qfmt::iq3_xxs: {
            const uint8_t * b   = row + (col >> 8) * 98;
            const int32_t   i   = col & 255;
            const int32_t   ib  = i >> 5, l = (i & 31) >> 3, e = i & 7;
            const uint32_t  aux = ld_u32_2aligned(b + 66 + 4 * ib);
            const float     db  = half_to_f32(ld_u16(b)) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint32_t  idx = b[2 + 8 * ib + 2 * l + (e >> 2)];
            const int32_t   g   = static_cast<int32_t>((grid[k_grid_iq3xxs_off + idx] >> (8 * (e & 3))) & 0xffu);
            const bool      neg = (ksigns((aux >> (7 * l)) & 127u) >> e) & 1u;
            return db * static_cast<float>(neg ? -g : g);
        }
        case qfmt::iq2_xxs: {
            const uint8_t * b    = row + (col >> 8) * 66;
            const int32_t   i    = col & 255;
            const int32_t   ib   = i >> 5, l = (i & 31) >> 3, e = i & 7;
            const uint32_t  aux0 = ld_u32_2aligned(b + 2 + 8 * ib);
            const uint32_t  aux1 = ld_u32_2aligned(b + 6 + 8 * ib);
            const float     db   = half_to_f32(ld_u16(b)) * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
            const uint32_t  idx  = (aux0 >> (8 * l)) & 0xffu;
            const int32_t   g    = static_cast<int32_t>(
                (grid[k_grid_iq2xxs_off + 2 * idx + (e >> 2)] >> (8 * (e & 3))) & 0xffu);
            const bool neg = (ksigns((aux1 >> (7 * l)) & 127u) >> e) & 1u;
            return db * static_cast<float>(neg ? -g : g);
        }
        case qfmt::iq2_xs: {
            const uint8_t * b   = row + (col >> 8) * 74;
            const int32_t   i   = col & 255;
            const int32_t   ib  = i >> 5, l = (i & 31) >> 3, e = i & 7;
            const uint32_t  v   = ld_u16(b + 2 + 2 * (4 * ib + l));
            const uint32_t  sc  = (b[66 + ib] >> (4 * (l >> 1))) & 0xFu;
            const float     db  = half_to_f32(ld_u16(b)) * (0.5f + static_cast<float>(sc)) * 0.25f;
            const uint32_t  idx = v & 511u;
            const int32_t   g   = static_cast<int32_t>(
                (grid[k_grid_iq2xs_off + 2 * idx + (e >> 2)] >> (8 * (e & 3))) & 0xffu);
            const bool neg = (ksigns(v >> 9) >> e) & 1u;
            return db * static_cast<float>(neg ? -g : g);
        }
        case qfmt::iq2_s: {
            const uint8_t * b   = row + (col >> 8) * 82;
            const int32_t   i   = col & 255;
            const int32_t   ib  = i >> 5, l = (i & 31) >> 3, e = i & 7;
            const uint32_t  qh  = b[66 + ib];
            const uint32_t  idx = b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u);
            const uint32_t  sc  = (b[74 + ib] >> (4 * (l >> 1))) & 0xFu;
            const float     db  = half_to_f32(ld_u16(b)) * (0.5f + static_cast<float>(sc)) * 0.25f;
            const int32_t   g   = static_cast<int32_t>(
                (grid[k_grid_iq2s_off + 2 * idx + (e >> 2)] >> (8 * (e & 3))) & 0xffu);
            const bool neg = (b[34 + 4 * ib + l] >> e) & 1u;
            return db * static_cast<float>(neg ? -g : g);
        }
        default:
            return 0.0f;
    }
}

// ---- Shared-activation multi-row dot products (decode GEMV, MoE tiles) ----
// rows[R] weight rows of K columns, NB activation rows: xq[b] (q8a, quantized formats) or xf[b] (F32 / F16 / BF16).
// gtab: the format's grid (in LDS). acc[r][b] holds the lane's partial sum (warp_sum completes it).

// XB (a divisor of NB, default NB): the quantized layouts stage the activation rows in groups of XB a K step (the
// weights are decoded once a group, L1 hits after the first), so the 8-token MoE prefill tiles of the wide layouts
// need not hold 8 rows of x registers (moe_xb). Every acc[r][b] sees the same FMAs in the same order for any XB, so
// the sums are bitwise identical to XB == NB. HIP: a scheduling fence between the groups keeps the scheduler from
// overlapping them (which would bring the NB-row live range back).
#ifdef FNFL_HIP
#define GLM_XB_FENCE() __builtin_amdgcn_sched_barrier(0)
#else
#define GLM_XB_FENCE() ((void) 0)
#endif

template <qfmt F, int NB, int R, int XB = NB>
__device__ __forceinline__ void dot_rows(const uint8_t * const (&rows)[R], int32_t n_valid, int32_t K,
                                         const float * const (&xf)[NB], const q8a_blk * const (&xq)[NB],
                                         int32_t nact, int32_t lane, const uint32_t * gtab, float (&acc)[R][NB]) {
    static_assert(XB >= 1 && XB <= NB && NB % XB == 0, "dot_rows: XB divides NB");
    const int32_t nblk = K >> 5;
    if constexpr (F == qfmt::q4_k || F == qfmt::q5_k) {
        constexpr int32_t bb    = F == qfmt::q5_k ? 176 : 144;
        const int32_t     nsb   = nblk >> 3;
        const int32_t     sub   = lane & 15;
        const int32_t     chunk = sub >> 2;
        const int32_t     i2    = sub & 3;
        const int32_t     sh0   = 2 * chunk;
        const int32_t     sh1   = 2 * chunk + 1;
        for (int32_t sb = lane >> 4; sb < nsb; sb += 2) {
            const int32_t blk0 = sb * 8 + sh0;
#pragma unroll
            for (int g = 0; g < NB; g += XB) {
                if (XB < NB && g >= nact) {
                    break;
                }
                uint2         xv0[XB], xv1[XB];
                float         xd0[XB], xd1[XB], xs0[XB], xs1[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nact) {
                        break;
                    }
                    const q8a_blk & x0 = xq[g + b][blk0];
                    const q8a_blk & x1 = xq[g + b][blk0 + 1];
                    xv0[b] = reinterpret_cast<const uint2 *>(x0.qs)[i2];
                    xv1[b] = reinterpret_cast<const uint2 *>(x1.qs)[i2];
                    xd0[b] = x0.d;
                    xd1[b] = x1.d;
                    xs0[b] = x0.s;
                    xs1[b] = x1.s;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) {
                        break;
                    }
                    const uint8_t * bp   = rows[rr] + sb * bb;
                    const uint4     hdr  = *reinterpret_cast<const uint4 *>(bp);
                    const float     d    = half_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
                    const float     dmin = half_to_f32(static_cast<uint16_t>(hdr.x >> 16));
                    uint32_t        s0, m0, s1, m1;
                    decode_k4_scales_pair(hdr.y, hdr.z, hdr.w, chunk, sh0, sh1, s0, m0, s1, m1);
                    const float ds0 = d * static_cast<float>(s0), dm0 = dmin * static_cast<float>(m0);
                    const float ds1 = d * static_cast<float>(s1), dm1 = dmin * static_cast<float>(m1);
                    int32_t     w0a, w0b, w1a, w1b;
                    if constexpr (F == qfmt::q5_k) {
                        const uint2 h = *reinterpret_cast<const uint2 *>(bp + 16 + 8 * i2);
                        const uint2 u = *reinterpret_cast<const uint2 *>(bp + 48 + 8 * sub);
                        w0a = static_cast<int32_t>((u.x & 0x0f0f0f0fu) | (((h.x >> sh0) & 0x01010101u) << 4));
                        w0b = static_cast<int32_t>((u.y & 0x0f0f0f0fu) | (((h.y >> sh0) & 0x01010101u) << 4));
                        w1a = static_cast<int32_t>(((u.x >> 4) & 0x0f0f0f0fu) | (((h.x >> sh1) & 0x01010101u) << 4));
                        w1b = static_cast<int32_t>(((u.y >> 4) & 0x0f0f0f0fu) | (((h.y >> sh1) & 0x01010101u) << 4));
                    } else {
                        const uint2 u = *reinterpret_cast<const uint2 *>(bp + 16 + 8 * sub);
                        w0a = static_cast<int32_t>(u.x & 0x0f0f0f0fu);
                        w0b = static_cast<int32_t>(u.y & 0x0f0f0f0fu);
                        w1a = static_cast<int32_t>((u.x >> 4) & 0x0f0f0f0fu);
                        w1b = static_cast<int32_t>((u.y >> 4) & 0x0f0f0f0fu);
                    }
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nact) {
                            break;
                        }
                        const int32_t dp0 = __dp4a(w0a, static_cast<int32_t>(xv0[b].x),
                                                   __dp4a(w0b, static_cast<int32_t>(xv0[b].y), 0));
                        const int32_t dp1 = __dp4a(w1a, static_cast<int32_t>(xv1[b].x),
                                                   __dp4a(w1b, static_cast<int32_t>(xv1[b].y), 0));
                        acc[rr][g + b] = fmaf(ds0 * xd0[b], static_cast<float>(dp0), acc[rr][g + b]);
                        acc[rr][g + b] = fmaf(ds1 * xd1[b], static_cast<float>(dp1), acc[rr][g + b]);
                        if (i2 == 0) {
                            acc[rr][g + b] = fmaf(-dm0, xs0[b], acc[rr][g + b]);
                            acc[rr][g + b] = fmaf(-dm1, xs1[b], acc[rr][g + b]);
                        }
                    }
                }
                if constexpr (XB < NB) {
                    GLM_XB_FENCE();
                }
            }
        }
    } else if constexpr (F == qfmt::q6_k) {
        const int32_t nsb     = nblk >> 3;
        const int32_t sub     = lane & 15;
        const int32_t n       = sub >> 3;
        const int32_t p       = (sub >> 2) & 1;
        const int32_t i2      = sub & 3;
        const int32_t is_half = i2 >> 1;
        const int32_t shA     = 2 * p;
        const int32_t shB     = 2 * (p + 2);
        for (int32_t sb = lane >> 4; sb < nsb; sb += 2) {
            const int32_t blkA = sb * 8 + 4 * n + p;
            const int32_t blkB = blkA + 2;
#pragma unroll
            for (int g = 0; g < NB; g += XB) {
                if (XB < NB && g >= nact) {
                    break;
                }
                uint2         xvA[XB], xvB[XB];
                float         xdA[XB], xdB[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nact) {
                        break;
                    }
                    xvA[b] = reinterpret_cast<const uint2 *>(xq[g + b][blkA].qs)[i2];
                    xvB[b] = reinterpret_cast<const uint2 *>(xq[g + b][blkB].qs)[i2];
                    xdA[b] = xq[g + b][blkA].d;
                    xdB[b] = xq[g + b][blkB].d;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) {
                        break;
                    }
                    const uint8_t * bp  = rows[rr] + sb * 210;
                    const uint2     u   = ld_u64_2aligned(bp + 8 * sub);
                    const uint2     h   = ld_u64_2aligned(bp + 128 + 32 * n + 8 * i2);
                    const int8_t *  sc  = reinterpret_cast<const int8_t *>(bp + 192 + 8 * n);
                    const float     d   = half_to_f32(ld_u16(bp + 208));
                    const float     scA = d * static_cast<float>(sc[2 * p + is_half]);
                    const float     scB = d * static_cast<float>(sc[2 * (p + 2) + is_half]);
                    const int32_t   wAa = q6_signed4((u.x & 0x0f0f0f0fu) | (((h.x >> shA) & 0x03030303u) << 4));
                    const int32_t   wAb = q6_signed4((u.y & 0x0f0f0f0fu) | (((h.y >> shA) & 0x03030303u) << 4));
                    const int32_t   wBa = q6_signed4(((u.x >> 4) & 0x0f0f0f0fu) | (((h.x >> shB) & 0x03030303u) << 4));
                    const int32_t   wBb = q6_signed4(((u.y >> 4) & 0x0f0f0f0fu) | (((h.y >> shB) & 0x03030303u) << 4));
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nact) {
                            break;
                        }
                        const int32_t dpA = __dp4a(wAa, static_cast<int32_t>(xvA[b].x),
                                                   __dp4a(wAb, static_cast<int32_t>(xvA[b].y), 0));
                        const int32_t dpB = __dp4a(wBa, static_cast<int32_t>(xvB[b].x),
                                                   __dp4a(wBb, static_cast<int32_t>(xvB[b].y), 0));
                        acc[rr][g + b] = fmaf(scA * xdA[b], static_cast<float>(dpA), acc[rr][g + b]);
                        acc[rr][g + b] = fmaf(scB * xdB[b], static_cast<float>(dpB), acc[rr][g + b]);
                    }
                }
                if constexpr (XB < NB) {
                    GLM_XB_FENCE();
                }
            }
        }
    } else if constexpr (F == qfmt::iq4_xs) {
        const int32_t nsb = nblk >> 3;
        const int32_t sub = lane & 15;
        const int32_t ib  = sub >> 1;
        const int32_t i2  = sub & 1;
        for (int32_t sb = lane >> 4; sb < nsb; sb += 2) {
            const int32_t blk = sb * 8 + ib;
#pragma unroll
            for (int g = 0; g < NB; g += XB) {
                if (XB < NB && g >= nact) {
                    break;
                }
                uint2         x0[XB], x1[XB];
                float         xd[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nact) {
                        break;
                    }
                    const uint2 * xw = reinterpret_cast<const uint2 *>(xq[g + b][blk].qs);
                    x0[b]            = xw[i2];
                    x1[b]            = xw[i2 + 2];
                    xd[b]            = xq[g + b][blk].d;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) {
                        break;
                    }
                    const uint8_t * bp  = rows[rr] + sb * 136;
                    const uint2     hdr = *reinterpret_cast<const uint2 *>(bp);
                    const float     d   = half_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
                    const uint32_t  sh  = hdr.x >> 16;
                    const uint32_t  sl  = (hdr.y >> (4 * ib)) & 0xFu;
                    const float     dl  = d * static_cast<float>(static_cast<int32_t>(sl | (((sh >> (2 * ib)) & 3u) << 4)) - 32);
                    const uint2     u   = *reinterpret_cast<const uint2 *>(bp + 8 + 8 * sub);
                    const int32_t   w0a = static_cast<int32_t>(iq4_nibbles_lo(u.x));
                    const int32_t   w0b = static_cast<int32_t>(iq4_nibbles_lo(u.y));
                    const int32_t   w1a = static_cast<int32_t>(iq4_nibbles_hi(u.x));
                    const int32_t   w1b = static_cast<int32_t>(iq4_nibbles_hi(u.y));
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nact) {
                            break;
                        }
                        int32_t dp = __dp4a(w0a, static_cast<int32_t>(x0[b].x), __dp4a(w0b, static_cast<int32_t>(x0[b].y), 0));
                        dp         = __dp4a(w1a, static_cast<int32_t>(x1[b].x), __dp4a(w1b, static_cast<int32_t>(x1[b].y), dp));
                        acc[rr][g + b] = fmaf(dl * xd[b], static_cast<float>(dp), acc[rr][g + b]);
                    }
                }
                if constexpr (XB < NB) {
                    GLM_XB_FENCE();
                }
            }
        }
    } else if constexpr (is_iq_grid<F>::value) {
        // 4 lanes a 32-weight sub-block (8 weights = 2 grid words and 8 B of the q8a block a lane), one 256-weight
        // superblock a warp step: a step's weight bytes and x blocks are contiguous across the warp (the old
        // lane-a-sub-block layout strided every load by the block size: 4-5x L1 sector amplification on Volta)
        constexpr int32_t bb  = blk_bytes<F>();
        const int32_t     nsb = nblk >> 3;
        const int32_t     t   = lane >> 2;
        const int32_t     q   = lane & 3;
        for (int32_t sb = 0; sb < nsb; ++sb) {
            const int32_t blk = sb * 8 + t;
#pragma unroll
            for (int g = 0; g < NB; g += XB) {
                if (XB < NB && g >= nact) {
                    break;
                }
                uint2         xv[XB];
                float         xd[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nact) {
                        break;
                    }
                    xv[b] = reinterpret_cast<const uint2 *>(xq[g + b][blk].qs)[q];
                    xd[b] = xq[g + b][blk].d;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) {
                        break;
                    }
                    int32_t w0, w1;
                    float   sc;
                    iq_quarter<F>(rows[rr] + sb * bb, t, q, gtab, w0, w1, sc);
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nact) {
                            break;
                        }
                        const int32_t dp = __dp4a(w0, static_cast<int32_t>(xv[b].x),
                                                  __dp4a(w1, static_cast<int32_t>(xv[b].y), 0));
                        acc[rr][g + b] = fmaf(sc * xd[b], static_cast<float>(dp), acc[rr][g + b]);
                    }
                }
                if constexpr (XB < NB) {
                    GLM_XB_FENCE();
                }
            }
        }
    } else if constexpr (F == qfmt::q8_0) {
        // 4 lanes a 32-weight block (8 blocks a warp step), 8 B each
        const int32_t i2 = lane & 3;
        for (int32_t blk = lane >> 2; blk < nblk; blk += 8) {
#pragma unroll
            for (int g = 0; g < NB; g += XB) {
                if (XB < NB && g >= nact) {
                    break;
                }
                uint2 xv[XB];
                float xd[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nact) {
                        break;
                    }
                    xv[b] = reinterpret_cast<const uint2 *>(xq[g + b][blk].qs)[i2];
                    xd[b] = xq[g + b][blk].d;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) {
                        break;
                    }
                    const uint8_t * bp = rows[rr] + blk * 34;
                    const float     dw = half_to_f32(ld_u16(bp));
                    const uint2     w  = ld_u64_2aligned(bp + 2 + 8 * i2);
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nact) {
                            break;
                        }
                        const int32_t dp = __dp4a(static_cast<int32_t>(w.x), static_cast<int32_t>(xv[b].x),
                                                  __dp4a(static_cast<int32_t>(w.y), static_cast<int32_t>(xv[b].y), 0));
                        acc[rr][g + b] = fmaf(dw * xd[b], static_cast<float>(dp), acc[rr][g + b]);
                    }
                }
                if constexpr (XB < NB) {
                    GLM_XB_FENCE();
                }
            }
        }
    } else if constexpr (F == qfmt::q4_0 || F == qfmt::iq4_nl || F == qfmt::q5_0) {
        // 2 lanes a 32-weight block (16 blocks a warp step): elements 8 i2 .. + 7 and 16 + 8 i2 .. + 7
        constexpr int32_t bb   = F == qfmt::q5_0 ? 22 : 18;
        constexpr int32_t qoff = F == qfmt::q5_0 ? 6 : 2;
        constexpr float   zero = F == qfmt::q5_0 ? 16.0f : 8.0f;
        const int32_t     i2   = lane & 1;
        for (int32_t blk = lane >> 1; blk < nblk; blk += 16) {
#pragma unroll
            for (int g = 0; g < NB; g += XB) {
                if (XB < NB && g >= nact) {
                    break;
                }
                uint2 x0[XB], x1[XB];
                float xd[XB], xs[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nact) {
                        break;
                    }
                    const uint2 * xw = reinterpret_cast<const uint2 *>(xq[g + b][blk].qs);
                    x0[b]            = xw[i2];
                    x1[b]            = xw[i2 + 2];
                    xd[b]            = xq[g + b][blk].d;
                    xs[b]            = zero * xq[g + b][blk].s;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) {
                        break;
                    }
                    const uint8_t * bp = rows[rr] + blk * bb;
                    const float     dw = half_to_f32(ld_u16(bp));
                    const uint2     u  = ld_u64_2aligned(bp + qoff + 8 * i2);
                    int32_t         w0a, w0b, w1a, w1b;
                    if constexpr (F == qfmt::iq4_nl) {
                        w0a = static_cast<int32_t>(iq4_nibbles_lo(u.x));
                        w0b = static_cast<int32_t>(iq4_nibbles_lo(u.y));
                        w1a = static_cast<int32_t>(iq4_nibbles_hi(u.x));
                        w1b = static_cast<int32_t>(iq4_nibbles_hi(u.y));
                    } else {
                        w0a = static_cast<int32_t>(u.x & 0x0f0f0f0fu);
                        w0b = static_cast<int32_t>(u.y & 0x0f0f0f0fu);
                        w1a = static_cast<int32_t>((u.x >> 4) & 0x0f0f0f0fu);
                        w1b = static_cast<int32_t>((u.y >> 4) & 0x0f0f0f0fu);
                        if constexpr (F == qfmt::q5_0) {
                            // the 5th bit of element j is qh bit j (j < 32)
                            const uint32_t qh = ld_u32_2aligned(bp + 2);
                            const uint32_t hl = qh >> (8 * i2);
                            const uint32_t hh = qh >> (16 + 8 * i2);
                            w0a |= static_cast<int32_t>(spread4(hl) << 4);
                            w0b |= static_cast<int32_t>(spread4(hl >> 4) << 4);
                            w1a |= static_cast<int32_t>(spread4(hh) << 4);
                            w1b |= static_cast<int32_t>(spread4(hh >> 4) << 4);
                        }
                    }
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nact) {
                            break;
                        }
                        int32_t dp = __dp4a(w0a, static_cast<int32_t>(x0[b].x), __dp4a(w0b, static_cast<int32_t>(x0[b].y), 0));
                        dp         = __dp4a(w1a, static_cast<int32_t>(x1[b].x), __dp4a(w1b, static_cast<int32_t>(x1[b].y), dp));
                        acc[rr][g + b] = fmaf(dw * xd[b], static_cast<float>(dp), acc[rr][g + b]);
                        if constexpr (F != qfmt::iq4_nl) {
                            if (i2 == 0) {
                                acc[rr][g + b] = fmaf(-dw, xs[b], acc[rr][g + b]);
                            }
                        }
                    }
                }
                if constexpr (XB < NB) {
                    GLM_XB_FENCE();
                }
            }
        }
    } else if constexpr (F == qfmt::q2_0) {
        // 8 lanes a 64-weight block (4 blocks a warp step), 8 weights (2 code bytes) a lane: codes 0..3 = -1..2
        const int32_t nb64 = K >> 6;
        const int32_t sub  = lane & 7;
        const int32_t i2   = sub & 3;
        for (int32_t blk = lane >> 3; blk < nb64; blk += 4) {
            const int32_t qb = 2 * blk + (sub >> 2);
#pragma unroll
            for (int g = 0; g < NB; g += XB) {
                if (XB < NB && g >= nact) {
                    break;
                }
                uint2         xv[XB];
                float         xd[XB];
                int32_t       xsum[XB];
#pragma unroll
                for (int b = 0; b < XB; ++b) {
                    if (g + b >= nact) {
                        break;
                    }
                    xv[b]   = reinterpret_cast<const uint2 *>(xq[g + b][qb].qs)[i2];
                    xd[b]   = xq[g + b][qb].d;
                    xsum[b] = __dp4a(0x01010101, static_cast<int32_t>(xv[b].x),
                                     __dp4a(0x01010101, static_cast<int32_t>(xv[b].y), 0));
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) {
                        break;
                    }
                    const uint8_t * bp = rows[rr] + blk * 18;
                    const float     dw = half_to_f32(ld_u16(bp));
                    const uint32_t  c  = ld_u16(bp + 2 + 2 * sub);
                    const int32_t   wa = static_cast<int32_t>(spread2(c));
                    const int32_t   wb = static_cast<int32_t>(spread2(c >> 8));
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nact) {
                            break;
                        }
                        const int32_t dp = __dp4a(wa, static_cast<int32_t>(xv[b].x),
                                                  __dp4a(wb, static_cast<int32_t>(xv[b].y), 0)) - xsum[b];
                        acc[rr][g + b] = fmaf(dw * xd[b], static_cast<float>(dp), acc[rr][g + b]);
                    }
                }
                if constexpr (XB < NB) {
                    GLM_XB_FENCE();
                }
            }
        }
    } else {
        // F32 / F16 / BF16 weights over F32 activations, 4 columns a lane step
        const int32_t k4 = K >> 2;
        for (int32_t idx = lane; idx < k4; idx += 32) {
            float4 xv[NB];
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (b >= nact) {
                    break;
                }
                xv[b] = reinterpret_cast<const float4 *>(xf[b])[idx];
            }
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) {
                    break;
                }
                float4 w;
                if constexpr (F == qfmt::f32) {
                    w = reinterpret_cast<const float4 *>(rows[rr])[idx];
                } else {
                    const uint2 u = reinterpret_cast<const uint2 *>(rows[rr])[idx];
                    if constexpr (F == qfmt::f16) {
                        w = make_float4(half_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)),
                                        half_to_f32(static_cast<uint16_t>(u.x >> 16)),
                                        half_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)),
                                        half_to_f32(static_cast<uint16_t>(u.y >> 16)));
                    } else {
                        w = make_float4(bf16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)),
                                        bf16_to_f32(static_cast<uint16_t>(u.x >> 16)),
                                        bf16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)),
                                        bf16_to_f32(static_cast<uint16_t>(u.y >> 16)));
                    }
                }
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (b >= nact) {
                        break;
                    }
                    acc[rr][b] = fmaf(w.x, xv[b].x,
                                      fmaf(w.y, xv[b].y, fmaf(w.z, xv[b].z, fmaf(w.w, xv[b].w, acc[rr][b]))));
                }
            }
        }
    }
}

// the format's grid in the packed buffer (32-bit words), staged into LDS by every thread of the block
template <qfmt F> struct grid_info {
    static constexpr int32_t off   = 0;
    static constexpr int32_t words = 0;
};
template <> struct grid_info<qfmt::iq3_s> {
    static constexpr int32_t off = k_grid_iq3s_off, words = 512;
};
template <> struct grid_info<qfmt::iq3_xxs> {
    static constexpr int32_t off = k_grid_iq3xxs_off, words = 256;
};
template <> struct grid_info<qfmt::iq2_xxs> {
    static constexpr int32_t off = k_grid_iq2xxs_off, words = 512;
};
template <> struct grid_info<qfmt::iq2_xs> {
    static constexpr int32_t off = k_grid_iq2xs_off, words = 1024;
};
template <> struct grid_info<qfmt::iq2_s> {
    static constexpr int32_t off = k_grid_iq2s_off, words = 2048;
};

template <qfmt F> __host__ __device__ constexpr int32_t grid_lds_words() {
    return grid_info<F>::words > 0 ? grid_info<F>::words : 1;
}

template <qfmt F> __device__ __forceinline__ const uint32_t * load_grid(const uint32_t * g, uint32_t * s) {
    if constexpr (grid_info<F>::words == 0) {
        (void) grid_info<F>::off;
        (void) g;
        (void) s;
        return nullptr;
    } else {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < grid_info<F>::words;
             i += static_cast<int32_t>(blockDim.x)) {
            s[i] = g[grid_info<F>::off + i];
        }
        __syncthreads();
        return s;
    }
}

// Output rows a warp of the dense GEMV and the MoE down projection: 2 (full wave occupancy on gfx1030 and Volta)
constexpr int32_t k_warp_rows = 2;

#ifdef FNFL_HIP
constexpr bool k_is_hip = true;
#else
constexpr bool k_is_hip = false;
#endif

// (gate, up) row pairs a warp step of the SwiGLU (MOE false) and MoE gate/up kernels: 2 pairs share each activation
// load where the register budget keeps the RDNA2 wave occupancy (the gemma4 engine's measured set); 1 elsewhere
template <qfmt F, int NB, bool MOE> struct gu_pairs {
    static constexpr bool flt    = F == qfmt::f32 || F == qfmt::f16 || F == qfmt::bf16;
    static constexpr bool hip_ok = MOE ? ((F == qfmt::q4_0 || F == qfmt::iq4_nl || F == qfmt::iq4_xs) && NB == 1) ||
                                             (F == qfmt::q8_0 && NB <= 2)
                                       : (flt && NB <= 5) || (F == qfmt::q8_0 && NB <= 3) || (F == qfmt::q4_0 && NB <= 2);
    static constexpr int value = (k_is_hip && hip_ok) ? 2 : 1;
};

// the verify launches of 6..8 rows share NB = k_nb_pad: rows nb.. repeat row nb - 1 and are not stored
constexpr int k_nb_pad = 8;

template <int NB> __device__ __forceinline__ int32_t act_row(int32_t b, int32_t nb) {
    return NB == k_nb_pad ? min(b, nb - 1) : b;
}

template <int NB> __device__ __forceinline__ bool act_real(int32_t b, int32_t nb) {
    return NB != k_nb_pad || b < nb;
}

// the activation rows a dense launch computes: NB, a compile-time bound. The padded NB = k_nb_pad launches (B = 6, 7)
// still compute rows nb.. (copies of row nb - 1, L1 hits, not stored): a runtime bound there costs 10-25 VGPRs at
// NB = 8 (16 -> 12 waves/SIMD on gfx1030 for the F16 / BF16 / Q8_0 GEMVs), more than the skipped FMAs save
template <int NB> __device__ __forceinline__ int32_t act_n(int32_t nb) {
    (void) nb;
    return NB;
}

// the token slots a MoE tile launch computes: decode / verify tiles (NB <= k_moe_tb_decode) stop at the tile's n
// tokens (mostly 1 of 2..4 slots: no loads, no FMAs, no reductions for the empty slots); NB 1 is always full; the
// prefill tiles (NB = k_moe_tb, nearly always full) keep the compile-time bound (a runtime one costs them occupancy).
// A token's sums do not depend on the tile width or its slot, so every NB stays bitwise identical per token
// The x-rows a MoE tile kernel stages a K step (dot_rows' XB). The 8-token prefill tiles (NB = k_moe_tb) of the formats
// below stage 2 groups of 4 tokens: measured on gfx1030 (hipcc -O3, kernel-resource-usage), each of these gains a wave
// a SIMD (e.g. Q4_K / Q6_K down 165 / 163 -> 157 / 154 VGPRs: 5 -> 6 waves; IQ2 / IQ3_XXS gate/up 134-140 -> 124-128:
// 7 -> 8) and none loses one; the rest (IQ4_NL / IQ4_XS down, Q5_K gate/up: 1 wave fewer when grouped) keep all 8.
// Decode / verify tiles (NB <= k_moe_tb_decode) and CUDA keep XB = NB. Bitwise neutral: a token's FMAs and their order
// do not depend on XB, so prefill tiles stay identical per token to the decode / verify ones.
enum : int { k_moe_gu = 0, k_moe_down = 2 };
template <qfmt F, int KIND> __host__ __device__ constexpr bool moe_xb4() {
    return KIND == k_moe_down ? (F == qfmt::q4_0 || F == qfmt::q2_0 || F == qfmt::q4_k || F == qfmt::q6_k ||
                                 F == qfmt::iq3_xxs || F == qfmt::iq2_s || F == qfmt::iq2_xxs)
         : (F == qfmt::q2_0 || F == qfmt::iq4_nl || F == qfmt::iq3_xxs || F == qfmt::iq2_s || F == qfmt::iq2_xs ||
            F == qfmt::iq2_xxs);
}
template <qfmt F, int NB, int KIND> constexpr int moe_xb =
    (k_is_hip && NB == k_moe_tb && NB > k_moe_tb_decode && moe_xb4<F, KIND>()) ? k_moe_tb_decode : NB;

template <int NB> __device__ __forceinline__ int32_t tile_n(int32_t n) {
    return NB == 1 ? 1 : (NB <= k_moe_tb_decode ? n : NB);
}

// ---- Dense GEMV: 4 warps x R rows a block ----

template <qfmt F, int NB>
__global__ __launch_bounds__(128) void gemv_kernel(qmat w, const float * __restrict__ x, int32_t ldx,
                                                   const q8a_blk * __restrict__ xq, int32_t q8_ld,
                                                   float * __restrict__ y, int32_t ldy, const uint32_t * grid,
                                                   int32_t nb) {
    constexpr int R = k_warp_rows;
    __shared__ uint32_t s_grid[grid_lds_words<F>()];
    const uint32_t *    gtab = load_grid<F>(grid, s_grid);

    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r0   = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * R;
    if (r0 >= w.rows) {
        return;
    }
    const int32_t   n_valid = min(R, w.rows - r0);
    const uint8_t * rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        rows[rr] = w.data + static_cast<int64_t>(min(r0 + rr, w.rows - 1)) * w.row_bytes;
    }
    const float *   xf[NB];
    const q8a_blk * xr[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int64_t bb = act_row<NB>(b, nb);
        xf[b]            = x != nullptr ? x + bb * ldx : nullptr;
        xr[b]            = xq != nullptr ? xq + bb * q8_ld : nullptr;
    }
    float acc[R][NB];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            acc[rr][b] = 0.0f;
        }
    }
    const int32_t nact = act_n<NB>(nb);
    dot_rows<F, NB, R>(rows, n_valid, w.cols, xf, xr, nact, lane, gtab, acc);
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b >= nact) {
                break;
            }
            const float s = warp_sum(acc[rr][b]);
            if (lane == 0 && rr < n_valid && act_real<NB>(b, nb)) {
                y[static_cast<int64_t>(b) * ldy + r0 + rr] = s;
            }
        }
    }
}

// out[b * ldo + r] = silu(G[r] . x) * (U[r] . x): P row pairs a warp (rows r and r + 4)
template <qfmt F, int NB>
__global__ __launch_bounds__(128) void swiglu_kernel(qmat wg, qmat wu, const float * __restrict__ x, int32_t ldx,
                                                     const q8a_blk * __restrict__ xq, int32_t q8_ld,
                                                     float * __restrict__ out, int32_t ldo, const uint32_t * grid,
                                                     int32_t nb) {
    constexpr int P = gu_pairs<F, NB, false>::value;
    __shared__ uint32_t s_grid[grid_lds_words<F>()];
    const uint32_t *    gtab = load_grid<F>(grid, s_grid);

    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r    = static_cast<int32_t>(blockIdx.x) * 4 * P + warp;
    if (r >= wg.rows) {
        return;
    }
    const uint8_t * rows[2 * P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int32_t rp = r + 4 * p < wg.rows ? r + 4 * p : r; // a missing pair repeats the first (not stored)
        rows[2 * p]      = wg.data + static_cast<int64_t>(rp) * wg.row_bytes;
        rows[2 * p + 1]  = wu.data + static_cast<int64_t>(rp) * wu.row_bytes;
    }
    const float *   xf[NB];
    const q8a_blk * xr[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int64_t bb = act_row<NB>(b, nb);
        xf[b]            = x != nullptr ? x + bb * ldx : nullptr;
        xr[b]            = xq != nullptr ? xq + bb * q8_ld : nullptr;
    }
    float acc[2 * P][NB];
#pragma unroll
    for (int rr = 0; rr < 2 * P; ++rr) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            acc[rr][b] = 0.0f;
        }
    }
    const int32_t nact = act_n<NB>(nb);
    dot_rows<F, NB, 2 * P>(rows, 2 * P, wg.cols, xf, xr, nact, lane, gtab, acc);
#pragma unroll
    for (int p = 0; p < P; ++p) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b >= nact) {
                break;
            }
            const float g = warp_sum(acc[2 * p][b]);
            const float u = warp_sum(acc[2 * p + 1][b]);
            if (lane == 0 && r + 4 * p < wg.rows && act_real<NB>(b, nb)) {
                out[static_cast<int64_t>(b) * ldo + r + 4 * p] = silu(g) * u;
            }
        }
    }
}

__global__ void swiglu_combine_kernel(const float * g, int32_t ldg, float * out, int32_t ldo, int32_t n, int32_t B) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (i >= n || b >= B) {
        return;
    }
    float * o = out + static_cast<int64_t>(b) * ldo + i;
    *o        = silu(g[static_cast<int64_t>(b) * ldg + i]) * *o;
}

// ---- Activation quantization: one warp a 32-value block ----

__global__ void quantize_q8_kernel(const float * x, int32_t ldx, q8a_blk * out, int32_t B, int32_t K) {
    const int32_t nblk = K >> 5;
    const int32_t blk  = static_cast<int32_t>(blockIdx.x * blockDim.y + threadIdx.y);
    const int32_t b    = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    if (b >= B || blk >= nblk) {
        return;
    }
    const float   v    = x[static_cast<int64_t>(b) * ldx + (blk << 5) + lane];
    const float   amax = warp_max(fabsf(v));
    const float   d    = amax / 127.0f;
    const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int32_t q    = max(-127, min(127, __float2int_rn(v * inv)));
    const float   qs   = warp_sum(static_cast<float>(q));
    q8a_blk *     dst  = out + static_cast<int64_t>(b) * nblk + blk;
    dst->qs[lane]      = static_cast<int8_t>(q);
    if (lane == 0) {
        dst->d = d;
        dst->s = d * qs;
    }
}

// ---- Embedding ----

__global__ void embed_rows_kernel(qmat t, int32_t vocab_off, const int32_t * tok, float * out, int32_t ldo,
                                  const uint32_t * grid) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= t.cols) {
        return;
    }
    const int32_t r = tok[b] - vocab_off;
    float         v = 0.0f;
    if (r >= 0 && r < t.rows) {
        v = decode_elem(t.data + static_cast<int64_t>(r) * t.row_bytes, t.fmt, i, grid);
    }
    out[static_cast<int64_t>(b) * ldo + i] = v;
}

// ---- Fused all-reduce + residual + RMSNorm epilogue ----
// k_ar_blocks blocks of 256 threads; block i takes rows i, i + k_ar_blocks, ... and exchanges them with the peer's
// block i (its own seq counter and flag pair). A thread holds float4 j * 256 + tid of a row, j < V4: V4 = 4 for
// D <= 4096 (GLM-4.5-Air), 8 for D <= 8192 (GLM-4.5 / 4.6 / 4.7: 5120).

constexpr int32_t k_red_threads = 256;
static_assert(k_max_embd <= 8 * 4 * k_red_threads, "fused_reduce: V4 <= 8");

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float f4_sq(float4 a) {
    return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
}

// the card's local value of row b, float4 i4: the dense / shared-expert partial plus this card's routed pairs
__device__ __forceinline__ float4 reduce_local(const reduce_args & a, int32_t b, int32_t i4) {
    const int64_t D = a.D;
    float4        s = a.has_in0 ? reinterpret_cast<const float4 *>(a.in0 + b * D)[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (a.moe_y != nullptr) {
        for (int32_t k = 0; k < a.top_k; ++k) {
            const int32_t slot = b * a.top_k + k;
            const int32_t e    = a.sel_e[slot];
            if (e >= a.e0 && e < a.e0 + a.e_n) {
                s = f4_add(s, reinterpret_cast<const float4 *>(a.moe_y + slot * D)[i4]);
            }
        }
    }
    return s;
}

template <int k_red_v4>
__global__ __launch_bounds__(k_red_threads) void fused_reduce_kernel(p2p_card p2p, int32_t use_p2p, reduce_args a,
                                                                     int32_t B) {
    __shared__ float    s_red[32];
    __shared__ uint32_t s_seq;
    const int32_t       tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t       blk  = static_cast<int32_t>(blockIdx.x);
    const int32_t       nblk = static_cast<int32_t>(gridDim.x);
    const int32_t       D    = a.D;
    const int32_t       D4   = D >> 2;

    const float * peer_send = nullptr;
    if (use_p2p) {
        if (tid == 0) {
            const uint32_t seq = p2p.seq_dev[blk] + 1u;
            p2p.seq_dev[blk]   = seq;
            s_seq              = seq;
            // the peer is done reading this slot's previous round (seq - 2)
            wait_flag(p2p.flag_rem + blk * k_flag_stride + 1, seq - 2u);
        }
        __syncthreads();
        const uint32_t seq  = s_seq;
        const int64_t  slot = static_cast<int64_t>(seq & 1u) * p2p.slot_stride;
        float *        mine = p2p.send_buf + slot;
        peer_send           = p2p.peer_buf + slot;
        for (int32_t b = blk; b < B; b += nblk) {
            float4 * dst = reinterpret_cast<float4 *>(mine + static_cast<int64_t>(b) * D);
            for (int32_t i4 = tid; i4 < D4; i4 += k_red_threads) {
                p2p_store_f4(dst + i4, reduce_local(a, b, i4));
            }
        }
#ifdef FNFL_HIP
        fnfl_hip_store_fence();
#endif
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            p2p_store_u32(p2p.flag_loc + blk * k_flag_stride, seq);
            wait_flag(p2p.flag_rem + blk * k_flag_stride, seq);
        }
        __syncthreads();
    }

    const float inv_d = 1.0f / static_cast<float>(D);
    for (int32_t b = blk; b < B; b += nblk) {
        float4 pv[k_red_v4];
        if (use_p2p) {
            const float4 * p_row = reinterpret_cast<const float4 *>(peer_send + static_cast<int64_t>(b) * D);
            const float4 * ptrs[k_red_v4];
#pragma unroll
            for (int j = 0; j < k_red_v4; ++j) {
                const int32_t i4 = j * k_red_threads + tid;
                ptrs[j]          = p_row + (i4 < D4 ? i4 : 0);
            }
            fn::p2p::load_f4_batch<k_red_v4>(ptrs, pv);
        }
        float4 y[k_red_v4];
        float  ss = 0.0f;
        float4 * xr = reinterpret_cast<float4 *>(a.x + static_cast<int64_t>(b) * D);
#pragma unroll
        for (int j = 0; j < k_red_v4; ++j) {
            const int32_t i4 = j * k_red_threads + tid;
            y[j]             = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i4 < D4) {
                float4 v = reduce_local(a, b, i4);
                if (use_p2p) {
                    // the same sum on both cards (a + b == b + a): their residual streams stay bitwise equal
                    v = f4_add(v, pv[j]);
                }
                const float4 xv = a.residual ? f4_add(xr[i4], v) : v;
                xr[i4]          = xv;
                y[j]            = xv;
                ss += f4_sq(xv);
            }
        }
        if (a.out_w == nullptr) {
            continue;
        }
        const float r = rsqrtf(block_sum(ss, s_red) * inv_d + a.eps);
#pragma unroll
        for (int j = 0; j < k_red_v4; ++j) {
            const int32_t i4 = j * k_red_threads + tid;
            if (i4 >= D4) {
                continue; // D % 32 == 0: a q8 group of 8 lanes is wholly in or out
            }
            const float4 wv = *reinterpret_cast<const float4 *>(a.out_w + 4 * i4);
            const float4 o  = make_float4(y[j].x * r * wv.x, y[j].y * r * wv.y, y[j].z * r * wv.z, y[j].w * r * wv.w);
            if (a.out_f32 != nullptr) {
                reinterpret_cast<float4 *>(a.out_f32 + static_cast<int64_t>(b) * D)[i4] = o;
            }
            if (a.out_q8 != nullptr) {
                const float   amax = group8_max(fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))));
                const float   d    = amax / 127.0f;
                const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
                const int32_t q0   = max(-127, min(127, __float2int_rn(o.x * inv)));
                const int32_t q1   = max(-127, min(127, __float2int_rn(o.y * inv)));
                const int32_t q2   = max(-127, min(127, __float2int_rn(o.z * inv)));
                const int32_t q3   = max(-127, min(127, __float2int_rn(o.w * inv)));
                const float   qs   = group8_sum(static_cast<float>(q0 + q1 + q2 + q3));
                q8a_blk * qb = reinterpret_cast<q8a_blk *>(a.out_q8) + static_cast<int64_t>(b) * (D >> 5) + (i4 >> 3);
                reinterpret_cast<uint32_t *>(qb->qs)[i4 & 7] = pack4_i8(q0, q1, q2, q3);
                if ((i4 & 7) == 0) {
                    qb->d = d;
                    qb->s = d * qs;
                }
            }
        }
    }
    if (use_p2p) {
        __syncthreads();
        if (tid == 0) {
            p2p_store_u32(p2p.flag_loc + blk * k_flag_stride + 1, s_seq);
        }
    }
}

// ---- Q/K/V prep: bias, per-head RMSNorm (Q, K optional), partial NeoX RoPE, FP16 cache store ----
// grid (n_q + 2 n_kv, B), hd / 2 threads: thread t holds elements t and t + hd / 2 of the head (staged in LDS for the
// RoPE pairs (i, i + n_rot / 2), i < n_rot / 2)

constexpr int32_t k_prep_max_hd = 256;

__global__ __launch_bounds__(k_prep_max_hd / 2) void qkv_prep_kernel(prep_args a) {
    __shared__ float s_red[32];
    __shared__ float s_h[k_prep_max_hd];
    const int32_t    h    = static_cast<int32_t>(blockIdx.x);
    const int32_t    b    = static_cast<int32_t>(blockIdx.y);
    const int32_t    t    = static_cast<int32_t>(threadIdx.x);
    const int32_t    half = a.hd >> 1;
    const int32_t    pos  = (a.d_pos != nullptr ? *a.d_pos : a.host_pos) + b;
    const float *    row  = a.qkv + static_cast<int64_t>(b) * a.ld;

    int32_t       kind = 0; // 0 Q, 1 K, 2 V
    int32_t       hh   = h;
    const float * src;
    const float * bias;
    const float * w;
    if (h < a.n_q) {
        src  = row + static_cast<int64_t>(h) * a.hd;
        bias = a.bq != nullptr ? a.bq + static_cast<int64_t>(h) * a.hd : nullptr;
        w    = a.q_norm;
    } else if (h < a.n_q + a.n_kv) {
        kind = 1;
        hh   = h - a.n_q;
        src  = row + a.k_off + static_cast<int64_t>(hh) * a.hd;
        bias = a.bk != nullptr ? a.bk + static_cast<int64_t>(hh) * a.hd : nullptr;
        w    = a.k_norm;
    } else {
        kind = 2;
        hh   = h - a.n_q - a.n_kv;
        src  = row + a.v_off + static_cast<int64_t>(hh) * a.hd;
        bias = a.bv != nullptr ? a.bv + static_cast<int64_t>(hh) * a.hd : nullptr;
        w    = nullptr;
    }
    float v0 = src[t];
    float v1 = src[t + half];
    if (bias != nullptr) {
        v0 += bias[t];
        v1 += bias[t + half];
    }
    if (w != nullptr) { // uniform over the block
        const float r = rsqrtf(block_sum(v0 * v0 + v1 * v1, s_red) / static_cast<float>(a.hd) + a.eps);
        v0 *= r * w[t];
        v1 *= r * w[t + half];
    }
    if (kind < 2 && a.n_rot > 0) {
        s_h[t]        = v0;
        s_h[t + half] = v1;
        __syncthreads();
        // ggml rope (NeoX): theta = pos * freq_scale * base^(-2i / n_rot); pair (i, i + n_rot / 2) for i < n_rot / 2
        const int32_t hr          = a.n_rot >> 1;
        const float   theta_scale = powf(a.freq_base, -2.0f / static_cast<float>(a.n_rot));
        float         o[2]        = {v0, v1};
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int32_t e = t + k * half;
            if (e < a.n_rot) {
                const int32_t i     = e < hr ? e : e - hr;
                const float   theta = static_cast<float>(pos) * a.freq_scale * powf(theta_scale, static_cast<float>(i));
                const float   c = cosf(theta), s = sinf(theta);
                const float   x0 = s_h[i], x1 = s_h[i + hr];
                o[k]             = e < hr ? x0 * c - x1 * s : x0 * s + x1 * c;
            }
        }
        v0 = o[0];
        v1 = o[1];
    }
    if (kind == 0) {
        float * q   = a.q_out + static_cast<int64_t>(b) * a.n_q * a.hd + static_cast<int64_t>(h) * a.hd;
        q[t]        = v0;
        q[t + half] = v1;
    } else {
        uint16_t * dst = (kind == 1 ? a.kc : a.vc) + (static_cast<int64_t>(hh) * a.cells + pos) * a.hd;
        dst[t]         = f32_to_half(v0);
        dst[t + half]  = f32_to_half(v1);
    }
}

// ---- Attention (FP16 KV, F32 math, online softmax, causal) ----
// grid (n_kv, n_split, ceil(B * gq / RPB)); a warp a query row (b, q head), RPB rows a block share the K/V tiles.
// Scores lane-per-key (TK keys a tile), K stored with an XOR swizzle of its 16-byte granules.

template <int HD> struct attn_cfg {
    static constexpr int TK  = 32;
    static constexpr int RPB = 8;
    static constexpr int G   = HD / 8;  // 16-byte granules a row
    static constexpr int DPL = HD / 32; // V dims a lane owns
    static_assert(G >= 8, "the K swizzle needs >= 8 granules a row");
};

template <int HD, bool PREFILL>
__global__ __launch_bounds__(attn_cfg<HD>::RPB * 32) void attention_kernel(attn_args a, int32_t B, int32_t n_split,
                                                                         float * part, float * out, int32_t ldo) {
    using C = attn_cfg<HD>;
    __shared__ uint4 s_k[C::TK * C::G];
    __shared__ uint4 s_v[C::TK * C::G];
    __shared__ float s_q[C::RPB * HD];

    const int32_t warp  = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane  = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t nthr  = C::RPB * 32;
    const int32_t g     = static_cast<int32_t>(blockIdx.x);
    const int32_t split = static_cast<int32_t>(blockIdx.y);
    const int32_t gq    = a.n_q / a.n_kv;
    const int32_t rows  = B * gq;
    const int32_t r0    = static_cast<int32_t>(blockIdx.z) * C::RPB;
    const int32_t r1    = min(rows, r0 + C::RPB) - 1;
    const int32_t pos0  = a.d_pos != nullptr ? *a.d_pos : a.host_pos;

    const int32_t r     = r0 + warp;
    const bool    valid = r < rows;
    const int32_t b     = valid ? r / gq : 0;
    const int32_t qh    = g * gq + (valid ? r % gq : 0);
    const int32_t hi    = pos0 + b; // causal: keys <= the row's position

    // the block's keys [0, the last row's position], cut into n_split chunks of whole tiles
    const int32_t n_keys = pos0 + r1 / gq + 1;
    int32_t       chunk  = (n_keys + n_split - 1) / n_split;
    chunk                = (chunk + C::TK - 1) / C::TK * C::TK;
    const int32_t s_lo   = split * chunk;
    const int32_t s_hi   = min(n_keys - 1, s_lo + chunk - 1);

    if (valid) {
        const float * q = a.q + static_cast<int64_t>(b) * a.ldq + static_cast<int64_t>(qh) * HD;
        for (int32_t d = lane; d < HD; d += 32) {
            s_q[warp * HD + d] = q[d] * a.scale;
        }
    }

    float o[C::DPL];
#pragma unroll
    for (int i = 0; i < C::DPL; ++i) {
        o[i] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;

    const int64_t head_off = static_cast<int64_t>(g) * a.cells;
    for (int32_t t0 = s_lo; t0 <= s_hi; t0 += C::TK) {
        __syncthreads(); // the previous tile is consumed
        for (int32_t i = tid; i < C::TK * C::G; i += nthr) {
            const int32_t kk = i / C::G, gi = i % C::G;
            const int32_t k  = t0 + kk;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
            if (k <= s_hi) {
                const int64_t off = (head_off + k) * (HD / 8) + gi;
                kv                = reinterpret_cast<const uint4 *>(a.kc)[off];
                vv                = reinterpret_cast<const uint4 *>(a.vc)[off];
            }
            s_k[kk * C::G + (gi ^ (kk & 7))] = kv;
            s_v[kk * C::G + gi]              = vv;
        }
        __syncthreads();
        if (!valid) {
            continue;
        }
        // scores: lane-per-key over all its granules
        float s = 0.0f;
        {
            const float * qw = s_q + warp * HD;
#pragma unroll 4
            for (int32_t gi = 0; gi < C::G; ++gi) {
                const uint4     kv = s_k[lane * C::G + (gi ^ (lane & 7))];
                const float *   qq = qw + gi * 8;
                const __half2 * h2 = reinterpret_cast<const __half2 *>(&kv);
                const float2    k0 = __half22float2(h2[0]);
                const float2    k1 = __half22float2(h2[1]);
                const float2    k2 = __half22float2(h2[2]);
                const float2    k3 = __half22float2(h2[3]);
                s = fmaf(qq[0], k0.x, s);
                s = fmaf(qq[1], k0.y, s);
                s = fmaf(qq[2], k1.x, s);
                s = fmaf(qq[3], k1.y, s);
                s = fmaf(qq[4], k2.x, s);
                s = fmaf(qq[5], k2.y, s);
                s = fmaf(qq[6], k3.x, s);
                s = fmaf(qq[7], k3.y, s);
            }
        }
        const int32_t key = t0 + lane;
        if (key > hi || key > s_hi) {
            s = -INFINITY;
        }
        const float mt = warp_max(s);
        if (mt == -INFINITY) {
            continue; // no key of this tile is the row's
        }
        const float mn   = fmaxf(m, mt);
        const float corr = __expf(m - mn);
        const float p    = __expf(s - mn);
        l                = l * corr + warp_sum(p);
        m                = mn;
#pragma unroll
        for (int i = 0; i < C::DPL; ++i) {
            o[i] *= corr;
        }
        for (int32_t kk = 0; kk < C::TK; ++kk) {
            const float pk = __shfl_sync(0xffffffffu, p, kk);
            if (pk == 0.0f) {
                continue;
            }
            const __half2 * vr = reinterpret_cast<const __half2 *>(s_v + kk * C::G) + lane * (C::DPL / 2);
#pragma unroll
            for (int e = 0; e < C::DPL / 2; ++e) {
                const float2 v2 = __half22float2(vr[e]);
                o[2 * e]        = fmaf(pk, v2.x, o[2 * e]);
                o[2 * e + 1]    = fmaf(pk, v2.y, o[2 * e + 1]);
            }
        }
    }
    if (!valid) {
        return;
    }
    if constexpr (PREFILL) {
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float *     dst = out + static_cast<int64_t>(b) * ldo + static_cast<int64_t>(qh) * HD + lane * C::DPL;
#pragma unroll
        for (int i = 0; i < C::DPL; ++i) {
            dst[i] = o[i] * inv;
        }
    } else {
        float * dst = part + ((static_cast<int64_t>(b) * a.n_q + qh) * n_split + split) * (HD + 2);
#pragma unroll
        for (int i = 0; i < C::DPL; ++i) {
            dst[lane * C::DPL + i] = o[i];
        }
        if (lane == 0) {
            dst[HD]     = m;
            dst[HD + 1] = l;
        }
    }
}

// the splits' partials of (b, h) combined; f32 and q8a rows of [B, n_q * hd]. hd threads
__global__ void attention_combine_kernel(const float * part, int32_t n_split, int32_t n_q, int32_t hd, float * out,
                                         q8a_blk * out_q8) {
    const int32_t bh   = static_cast<int32_t>(blockIdx.x);
    const int32_t d    = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = d & 31;
    const float * p    = part + static_cast<int64_t>(bh) * n_split * (hd + 2);
    float         M    = -INFINITY;
    for (int32_t s = 0; s < n_split; ++s) {
        M = fmaxf(M, p[s * (hd + 2) + hd]);
    }
    float acc = 0.0f, L = 0.0f;
    if (M != -INFINITY) {
        for (int32_t s = 0; s < n_split; ++s) {
            const float * ps = p + s * (hd + 2);
            const float   ms = ps[hd];
            if (ms == -INFINITY) {
                continue;
            }
            const float f = __expf(ms - M);
            acc           = fmaf(f, ps[d], acc);
            L             = fmaf(f, ps[hd + 1], L);
        }
    }
    const float   v   = L > 0.0f ? acc / L : 0.0f;
    const int32_t b   = bh / n_q;
    const int32_t h   = bh % n_q;
    const int64_t col = static_cast<int64_t>(h) * hd + d;
    out[static_cast<int64_t>(b) * n_q * hd + col] = v;
    if (out_q8 != nullptr) {
        const float   amax = warp_max(fabsf(v));
        const float   dd   = amax / 127.0f;
        const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int32_t q    = max(-127, min(127, __float2int_rn(v * inv)));
        const float   qs   = warp_sum(static_cast<float>(q));
        q8a_blk *     qb   = out_q8 + static_cast<int64_t>(b) * (n_q * hd / 32) + col / 32;
        qb->qs[lane]       = static_cast<int8_t>(q);
        if (lane == 0) {
            qb->d = dd;
            qb->s = dd * qs;
        }
    }
}

// ---- Head ----

__global__ void argmax_kernel(const float * logits, int32_t n, int32_t vocab_off, int32_t * d_id, float * d_val) {
    __shared__ float   s_v[32];
    __shared__ int32_t s_i[32];
    const int32_t      b    = static_cast<int32_t>(blockIdx.x);
    const int32_t      tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t      lane = tid & 31, warp = tid >> 5;
    const float *      row  = logits + static_cast<int64_t>(b) * n;
    float              bv   = -INFINITY;
    int32_t            bi   = 0x7fffffff;
    for (int32_t i = tid; i < n; i += static_cast<int32_t>(blockDim.x)) {
        const float v = row[i];
        if (v > bv) {
            bv = v;
            bi = i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        s_v[warp] = bv;
        s_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        const int32_t nw = static_cast<int32_t>(blockDim.x >> 5);
        bv               = lane < nw ? s_v[lane] : -INFINITY;
        bi               = lane < nw ? s_i[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            d_val[b] = bv;
            d_id[b]  = vocab_off + (bi == 0x7fffffff ? 0 : bi);
        }
    }
}

// one warp: the cards' argmaxes of B rows (greater value, then the lower ID) on both cards; a ping-pong slot of
// p2p.xbuf holds 16 words (value, ID) of 8 rows
static_assert(k_max_b <= 8, "argmax_exchange: a 16-word xbuf slot holds 8 rows");
__global__ void argmax_exchange_kernel(p2p_card p2p, int32_t use_p2p, const int32_t * d_id, const float * d_val,
                                       int32_t B, int32_t * dst) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    if (!use_p2p) {
        if (lane < B) {
            dst[lane] = d_id[lane];
        }
        return;
    }
    const int32_t ch  = k_ar_blocks;
    uint32_t      seq = 0;
    if (lane == 0) {
        seq             = p2p.seq_dev[ch] + 1u;
        p2p.seq_dev[ch] = seq;
        wait_flag(p2p.flag_rem + ch * k_flag_stride + 1, seq - 2u);
    }
    seq                     = __shfl_sync(0xffffffffu, seq, 0);
    const int32_t    slot   = static_cast<int32_t>(seq & 1u) * 16;
    uint32_t *       mine   = reinterpret_cast<uint32_t *>(p2p.xbuf + slot);
    const uint32_t * peer   = reinterpret_cast<const uint32_t *>(p2p.peer_xbuf + slot);
    if (lane < B) {
        p2p_store_u32(mine + 2 * lane, __float_as_uint(d_val[lane]));
        p2p_store_u32(mine + 2 * lane + 1, static_cast<uint32_t>(d_id[lane]));
    }
#ifdef FNFL_HIP
    fnfl_hip_store_fence();
#endif
    __threadfence_system();
    __syncthreads();
    if (lane == 0) {
        p2p_store_u32(p2p.flag_loc + ch * k_flag_stride, seq);
        wait_flag(p2p.flag_rem + ch * k_flag_stride, seq);
    }
    __syncthreads();
    if (lane < B) {
        const float   v0 = d_val[lane];
        const int32_t i0 = d_id[lane];
        const float   v1 = __uint_as_float(p2p_load_u32(peer + 2 * lane));
        const int32_t i1 = static_cast<int32_t>(p2p_load_u32(peer + 2 * lane + 1));
        dst[lane]        = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
    }
    __syncthreads();
    if (lane == 0) {
        p2p_store_u32(p2p.flag_loc + ch * k_flag_stride + 1, seq);
    }
}

// ---- MoE routing and tiles ----
// one block of 256 threads: a warp a token (gating, biased top-k, weights), then the local experts' tiles in token
// order (thread e scans the pairs for expert e0 + e: deterministic)

constexpr int32_t k_route_max_pairs = k_prefill_chunk * k_top_k_max;
constexpr int32_t k_tile_words      = 2 + 2 * k_moe_tb;
constexpr int32_t k_epl             = k_max_expert / 32; // experts a lane
static_assert(k_route_max_pairs * 4 + 2 * 257 * 4 <= 48 * 1024, "moe_route: LDS within 48 KiB (Pascal)");

template <bool GROUPED>
__global__ __launch_bounds__(256) void moe_route_kernel(const float * logits, int32_t T, route_args ra, int32_t tb,
                                                        int32_t max_tiles, int32_t blas_min, int32_t * sel_e,
                                                        float * sel_w, int32_t * tiles, int32_t * tiles_n,
                                                        int32_t * exp_cnt, int32_t * exp_off, int32_t * grp_tok,
                                                        int32_t * grp_slot) {
    __shared__ int32_t s_sel[k_route_max_pairs];
    __shared__ int32_t s_off[257];
    __shared__ int32_t s_goff[GROUPED ? 257 : 1];
    const int32_t      tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t      lane  = tid & 31, warp = tid >> 5;
    const int32_t      n_exp = ra.n_exp;
    const int32_t      top_k = ra.top_k;

    for (int32_t t = warp; t < T; t += 8) {
        const float * lg = logits + static_cast<int64_t>(t) * n_exp;
        float         p[k_epl];   // gating probability
        float         sel[k_epl]; // selection score (p + bias)
        if (ra.gating == 1) {     // softmax
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < k_epl; ++j) {
                const int32_t e = j * 32 + lane;
                p[j]            = e < n_exp ? lg[e] : -INFINITY;
                mx              = fmaxf(mx, p[j]);
            }
            mx        = warp_max(mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < k_epl; ++j) {
                p[j] = (j * 32 + lane) < n_exp ? expf(p[j] - mx) : 0.0f;
                sum += p[j];
            }
            const float inv = 1.0f / warp_sum(sum);
#pragma unroll
            for (int j = 0; j < k_epl; ++j) {
                p[j] *= inv;
            }
        } else { // sigmoid
#pragma unroll
            for (int j = 0; j < k_epl; ++j) {
                const int32_t e = j * 32 + lane;
                p[j]            = e < n_exp ? 1.0f / (1.0f + expf(-lg[e])) : 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < k_epl; ++j) {
            const int32_t e = j * 32 + lane;
            sel[j]          = e < n_exp ? p[j] + (ra.bias != nullptr ? ra.bias[e] : 0.0f) : -INFINITY;
        }
        float   wsum = 0.0f;
        float   wk   = 0.0f; // lane k keeps pick k
        int32_t ek   = 0;
        for (int32_t k = 0; k < top_k; ++k) {
            float   bv = -INFINITY;
            float   bp = 0.0f;
            int32_t bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < k_epl; ++j) {
                if (sel[j] > bv) {
                    bv = sel[j];
                    bp = p[j];
                    bi = j * 32 + lane;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const float   op = __shfl_xor_sync(0xffffffffu, bp, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bp = op;
                    bi = oi;
                }
            }
            if ((bi & 31) == lane) {
#pragma unroll
                for (int j = 0; j < k_epl; ++j) {
                    if (j == (bi >> 5)) {
                        sel[j] = -INFINITY;
                    }
                }
            }
            wsum += bp;
            if (lane == k) {
                wk = bp;
                ek = bi;
            }
        }
        if (lane < top_k) {
            float wv = wk;
            if (ra.norm) {
                wv /= fmaxf(wsum, 6.103515625e-5f); // ggml's renormalization clamp
            }
            if (ra.w_scale != 0.0f && ra.w_scale != 1.0f) {
                wv *= ra.w_scale;
            }
            const int32_t slot = t * top_k + lane;
            sel_e[slot]        = ek;
            sel_w[slot]        = wv;
            s_sel[slot]        = ek;
        }
    }
    __syncthreads();
    const int32_t n_pairs = T * top_k;
    int32_t       cnt     = 0;
    if (tid < ra.e_n) {
        for (int32_t i = 0; i < n_pairs; ++i) {
            cnt += s_sel[i] == ra.e0 + tid ? 1 : 0;
        }
    }
    const bool    hot = GROUPED && tid < ra.e_n && cnt >= blas_min;
    const int32_t nt  = (tid < ra.e_n && !hot) ? (cnt + tb - 1) / tb : 0;
    const int32_t hc  = hot ? cnt : 0;
    if (tid == 0) {
        s_off[0] = 0;
        if constexpr (GROUPED) {
            s_goff[0] = 0;
        }
    }
    __syncthreads();
    s_off[tid + 1] = nt;
    if constexpr (GROUPED) {
        s_goff[tid + 1] = hc;
    }
    __syncthreads();
    if (tid == 0) {
        for (int32_t e = 1; e <= 256; ++e) {
            s_off[e] += s_off[e - 1];
            if constexpr (GROUPED) {
                s_goff[e] += s_goff[e - 1];
            }
        }
        const int32_t nt_tot = min(s_off[256], max_tiles);
        *tiles_n             = nt_tot;
        if constexpr (GROUPED) {
            exp_cnt[ra.e_n] = nt_tot;
        }
    }
    __syncthreads();
    if constexpr (GROUPED) {
        if (tid < ra.e_n) {
            exp_cnt[tid] = cnt;
            exp_off[tid] = s_goff[tid];
            if (hot) {
                int32_t go = s_goff[tid];
                for (int32_t i = 0; i < n_pairs; ++i) {
                    if (s_sel[i] == ra.e0 + tid) {
                        grp_tok[go]  = i / top_k;
                        grp_slot[go] = i;
                        ++go;
                    }
                }
            }
        }
    }
    if (tid < ra.e_n && nt > 0) {
        int32_t   ti  = s_off[tid];
        int32_t   n   = 0;
        int32_t * rec = nullptr;
        for (int32_t i = 0; i < n_pairs && ti < max_tiles; ++i) {
            if (s_sel[i] != ra.e0 + tid) {
                continue;
            }
            if (n == 0) {
                rec    = tiles + static_cast<int64_t>(ti) * k_tile_words;
                rec[0] = tid;
                rec[1] = 0;
            }
            rec[2 + n]            = i / top_k;
            rec[2 + k_moe_tb + n] = i;
            rec[1]                = ++n;
            if (n == tb) {
                n = 0;
                ++ti;
            }
        }
    }
}

// h = silu(gate . x) * (up . x) of a tile's tokens for 32 intermediate rows a block; q8a rows [tile][k_moe_tb][n_ff/32]
template <qfmt F, int NB>
__global__ __launch_bounds__(128) void moe_gate_up_kernel(moe_gu g, const int32_t * tiles, const int32_t * tiles_n,
                                                          const q8a_blk * xq, int32_t q8_ld, q8a_blk * hq,
                                                          const uint32_t * grid) {
    __shared__ uint32_t s_grid[grid_lds_words<F>()];
    __shared__ float    s_h[NB][32];
    const int32_t       tile = static_cast<int32_t>(blockIdx.y);
    if (tile >= *tiles_n) {
        return; // uniform over the block
    }
    const uint32_t * gtab = load_grid<F>(grid, s_grid);
    const int32_t *  rec  = tiles + static_cast<int64_t>(tile) * k_tile_words;
    const int32_t    el   = rec[0];
    const int32_t    n    = rec[1];
    const int32_t    warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t    lane = static_cast<int32_t>(threadIdx.x & 31);
    const float *    xf[NB];
    const q8a_blk *  xr[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        xf[b] = nullptr;
        xr[b] = xq + static_cast<int64_t>(rec[2 + min(b, n - 1)]) * q8_ld;
    }
    const uint8_t * gbase = g.gate + static_cast<int64_t>(el) * g.exp_stride;
    const uint8_t * ubase = g.up + static_cast<int64_t>(el) * g.exp_stride;
    const int32_t   j0    = static_cast<int32_t>(blockIdx.x) * 32;
    constexpr int   P     = gu_pairs<F, NB, true>::value;
    for (int32_t jj = warp; jj < 32; jj += 4 * P) {
        const uint8_t * rows[2 * P];
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const int64_t j = j0 + jj + 4 * p;
            rows[2 * p]     = gbase + j * g.row_bytes;
            rows[2 * p + 1] = ubase + j * g.row_bytes;
        }
        float acc[2 * P][NB];
#pragma unroll
        for (int rr = 0; rr < 2 * P; ++rr) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                acc[rr][b] = 0.0f;
            }
        }
        dot_rows<F, NB, 2 * P, moe_xb<F, NB, k_moe_gu>>(rows, 2 * P, g.cols, xf, xr, tile_n<NB>(n), lane, gtab, acc);
#pragma unroll
        for (int p = 0; p < P; ++p) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (b >= tile_n<NB>(n)) {
                    break;
                }
                const float gv = warp_sum(acc[2 * p][b]);
                const float uv = warp_sum(acc[2 * p + 1][b]);
                if (lane == 0) {
                    s_h[b][jj + 4 * p] = silu(gv) * uv;
                }
            }
        }
    }
    __syncthreads();
    const int32_t nblk = g.n_ff >> 5;
    for (int32_t b = warp; b < n; b += 4) {
        const float   v    = s_h[b][lane];
        const float   amax = warp_max(fabsf(v));
        const float   d    = amax / 127.0f;
        const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int32_t q    = max(-127, min(127, __float2int_rn(v * inv)));
        const float   qs   = warp_sum(static_cast<float>(q));
        q8a_blk *     dst  = hq + (static_cast<int64_t>(tile) * k_moe_tb + b) * nblk + blockIdx.x;
        dst->qs[lane]      = static_cast<int8_t>(q);
        if (lane == 0) {
            dst->d = d;
            dst->s = d * qs;
        }
    }
}

// y[slot * D + r] = sel_w[slot] * (down_e[r] . h): 4 warps x R rows a block
template <qfmt F, int NB>
__global__ __launch_bounds__(128) void moe_down_kernel(moe_down dn, const int32_t * tiles, const int32_t * tiles_n,
                                                       const q8a_blk * hq, const float * sel_w, float * y,
                                                       const uint32_t * grid) {
    constexpr int R = k_warp_rows;
    __shared__ uint32_t s_grid[grid_lds_words<F>()];
    const int32_t       tile = static_cast<int32_t>(blockIdx.y);
    if (tile >= *tiles_n) {
        return;
    }
    const uint32_t * gtab = load_grid<F>(grid, s_grid);
    const int32_t *  rec  = tiles + static_cast<int64_t>(tile) * k_tile_words;
    const int32_t    el   = rec[0];
    const int32_t    n    = rec[1];
    const int32_t    warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t    lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t    r0   = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * R;
    if (r0 >= dn.rows) {
        return;
    }
    const int32_t   n_valid = min(R, dn.rows - r0);
    const int32_t   nblk    = dn.cols >> 5;
    const uint8_t * base    = dn.data + static_cast<int64_t>(el) * dn.exp_stride;
    const uint8_t * rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        rows[rr] = base + static_cast<int64_t>(min(r0 + rr, dn.rows - 1)) * dn.row_bytes;
    }
    const float *   xf[NB];
    const q8a_blk * xr[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        xf[b] = nullptr;
        xr[b] = hq + (static_cast<int64_t>(tile) * k_moe_tb + min(b, n - 1)) * nblk;
    }
    float acc[R][NB];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            acc[rr][b] = 0.0f;
        }
    }
    dot_rows<F, NB, R, moe_xb<F, NB, k_moe_down>>(rows, n_valid, dn.cols, xf, xr, tile_n<NB>(n), lane, gtab, acc);
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b >= tile_n<NB>(n)) {
                break;
            }
            const float s = warp_sum(acc[rr][b]);
            if (lane == 0 && rr < n_valid && b < n) {
                const int32_t slot = rec[2 + k_moe_tb + b];
                y[static_cast<int64_t>(slot) * dn.rows + r0 + rr] = sel_w[slot] * s;
            }
        }
    }
}

// ---- Prefill: dequantization to FP16 ----

__device__ __forceinline__ uint2 pack4_f16(float a, float b, float c, float d) {
    return make_uint2(static_cast<uint32_t>(f32_to_half(a)) | (static_cast<uint32_t>(f32_to_half(b)) << 16),
                      static_cast<uint32_t>(f32_to_half(c)) | (static_cast<uint32_t>(f32_to_half(d)) << 16));
}

__device__ __forceinline__ uint2 pack4_i8_f16(uint32_t w, float s) {
    return pack4_f16(s * static_cast<float>(static_cast<int8_t>(w & 0xFFu)),
                     s * static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)),
                     s * static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)),
                     s * static_cast<float>(static_cast<int8_t>(w >> 24)));
}

// one warp a 256-weight superblock (K-quants, IQ4_XS, the IQ grid formats); 4 warps a block
template <qfmt F>
__global__ __launch_bounds__(128) void dequant_sb_kernel(qmat w, uint16_t * __restrict__ dst, const uint32_t * grid) {
    __shared__ uint32_t s_grid[grid_lds_words<F>()];
    const uint32_t *    gtab  = load_grid<F>(grid, s_grid);
    const int32_t       warp  = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t       lane  = static_cast<int32_t>(threadIdx.x & 31);
    const int64_t       sb_id = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    const int32_t       nsb_r = w.cols >> 8;
    if (sb_id >= static_cast<int64_t>(w.rows) * nsb_r) {
        return;
    }
    const int32_t   r      = static_cast<int32_t>(sb_id / nsb_r);
    const int32_t   sb     = static_cast<int32_t>(sb_id - static_cast<int64_t>(r) * nsb_r);
    uint16_t *      out_sb = dst + static_cast<int64_t>(r) * w.cols + (static_cast<int64_t>(sb) << 8);
    const uint8_t * row    = w.data + static_cast<int64_t>(r) * w.row_bytes;
    if constexpr (F == qfmt::q4_k || F == qfmt::q5_k) {
        constexpr int32_t bb    = F == qfmt::q5_k ? 176 : 144;
        const uint8_t *   bp    = row + sb * bb;
        const int32_t     chunk = lane >> 3, i = lane & 7;
        const int32_t     sh0 = 2 * chunk, sh1 = 2 * chunk + 1;
        const uint4       hdr  = *reinterpret_cast<const uint4 *>(bp);
        const float       d    = half_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const float       dmin = half_to_f32(static_cast<uint16_t>(hdr.x >> 16));
        uint32_t          s0, m0, s1, m1;
        decode_k4_scales_pair(hdr.y, hdr.z, hdr.w, chunk, sh0, sh1, s0, m0, s1, m1);
        const float ds0 = d * static_cast<float>(s0), dm0 = dmin * static_cast<float>(m0);
        const float ds1 = d * static_cast<float>(s1), dm1 = dmin * static_cast<float>(m1);
        uint32_t    w0, w1;
        if constexpr (F == qfmt::q5_k) {
            const uint32_t h = *reinterpret_cast<const uint32_t *>(bp + 16 + 4 * i);
            const uint32_t u = *reinterpret_cast<const uint32_t *>(bp + 48 + 4 * lane);
            w0 = (u & 0x0f0f0f0fu) | (((h >> sh0) & 0x01010101u) << 4);
            w1 = ((u >> 4) & 0x0f0f0f0fu) | (((h >> sh1) & 0x01010101u) << 4);
        } else {
            const uint32_t u = *reinterpret_cast<const uint32_t *>(bp + 16 + 4 * lane);
            w0 = u & 0x0f0f0f0fu;
            w1 = (u >> 4) & 0x0f0f0f0fu;
        }
        *reinterpret_cast<uint2 *>(out_sb + 64 * chunk + 4 * i) =
            pack4_f16(fmaf(ds0, static_cast<float>(w0 & 0xFFu), -dm0), fmaf(ds0, static_cast<float>((w0 >> 8) & 0xFFu), -dm0),
                      fmaf(ds0, static_cast<float>((w0 >> 16) & 0xFFu), -dm0), fmaf(ds0, static_cast<float>(w0 >> 24), -dm0));
        *reinterpret_cast<uint2 *>(out_sb + 64 * chunk + 32 + 4 * i) =
            pack4_f16(fmaf(ds1, static_cast<float>(w1 & 0xFFu), -dm1), fmaf(ds1, static_cast<float>((w1 >> 8) & 0xFFu), -dm1),
                      fmaf(ds1, static_cast<float>((w1 >> 16) & 0xFFu), -dm1), fmaf(ds1, static_cast<float>(w1 >> 24), -dm1));
    } else if constexpr (F == qfmt::q6_k) {
        const uint8_t * bp = row + sb * 210;
        const int32_t   n = lane >> 4, p = (lane >> 3) & 1, i = lane & 7, is_half = i >> 2;
        const int32_t   shA = 2 * p, shB = 2 * (p + 2);
        const uint32_t  u   = ld_u32_2aligned(bp + 4 * lane);
        const uint32_t  h   = ld_u32_2aligned(bp + 128 + 32 * n + 4 * i);
        const int8_t *  sc  = reinterpret_cast<const int8_t *>(bp + 192 + 8 * n);
        const float     d   = half_to_f32(ld_u16(bp + 208));
        const uint32_t  wA  = static_cast<uint32_t>(q6_signed4((u & 0x0f0f0f0fu) | (((h >> shA) & 0x03030303u) << 4)));
        const uint32_t  wB  = static_cast<uint32_t>(q6_signed4(((u >> 4) & 0x0f0f0f0fu) | (((h >> shB) & 0x03030303u) << 4)));
        *reinterpret_cast<uint2 *>(out_sb + 128 * n + 32 * p + 4 * i) =
            pack4_i8_f16(wA, d * static_cast<float>(sc[2 * p + is_half]));
        *reinterpret_cast<uint2 *>(out_sb + 128 * n + 32 * (p + 2) + 4 * i) =
            pack4_i8_f16(wB, d * static_cast<float>(sc[2 * (p + 2) + is_half]));
    } else if constexpr (F == qfmt::iq4_xs) {
        const uint8_t * bp  = row + sb * 136;
        const int32_t   ib  = lane >> 2, i = lane & 3;
        const uint2     hdr = *reinterpret_cast<const uint2 *>(bp);
        const float     d   = half_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
        const uint32_t  sh  = hdr.x >> 16;
        const uint32_t  sl  = (hdr.y >> (4 * ib)) & 0xFu;
        const float     dl  = d * static_cast<float>(static_cast<int32_t>(sl | (((sh >> (2 * ib)) & 3u) << 4)) - 32);
        const uint32_t  u   = *reinterpret_cast<const uint32_t *>(bp + 8 + 4 * lane);
        *reinterpret_cast<uint2 *>(out_sb + 32 * ib + 4 * i)      = pack4_i8_f16(iq4_nibbles_lo(u), dl);
        *reinterpret_cast<uint2 *>(out_sb + 32 * ib + 16 + 4 * i) = pack4_i8_f16(iq4_nibbles_hi(u), dl);
    } else if constexpr (is_iq_grid<F>::value) {
        // lane: sub-block t = lane / 4, words 2 (lane % 4) and + 1 (8 weights)
        const int32_t t = lane >> 2, q = lane & 3;
        int32_t       wv[8];
        float         sc0, sc1;
        iq_sub<F>(row + static_cast<int64_t>(sb) * blk_bytes<F>(), t, gtab, wv, sc0, sc1);
        const float s = q < 2 ? sc0 : sc1;
        *reinterpret_cast<uint2 *>(out_sb + 32 * t + 8 * q)     = pack4_i8_f16(static_cast<uint32_t>(wv[2 * q]), s);
        *reinterpret_cast<uint2 *>(out_sb + 32 * t + 8 * q + 4) = pack4_i8_f16(static_cast<uint32_t>(wv[2 * q + 1]), s);
    }
}

// 32-weight blocks: Q8_0 8 threads a block (4 weights each), Q4_0 / IQ4_NL / Q5_0 4 threads a block (8 weights each);
// Q2_0 (64-weight blocks) 8 threads a block (8 weights each)
template <qfmt F>
__global__ void dequant_blk_kernel(qmat w, uint16_t * __restrict__ dst) {
    constexpr int32_t be     = F == qfmt::q2_0 ? 64 : 32;
    constexpr int32_t tpb    = (F == qfmt::q8_0 || F == qfmt::q2_0) ? 8 : 4;
    const int64_t     tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t     blk_id = tid / tpb;
    const int32_t     i      = static_cast<int32_t>(tid % tpb);
    const int32_t     nblk_r = w.cols / be;
    if (blk_id >= static_cast<int64_t>(w.rows) * nblk_r) {
        return;
    }
    const int32_t   r     = static_cast<int32_t>(blk_id / nblk_r);
    const int32_t   blk   = static_cast<int32_t>(blk_id - static_cast<int64_t>(r) * nblk_r);
    uint16_t *      out_b = dst + static_cast<int64_t>(r) * w.cols + static_cast<int64_t>(blk) * be;
    const uint8_t * bp    = w.data + static_cast<int64_t>(r) * w.row_bytes + static_cast<int64_t>(blk) * blk_bytes<F>();
    const float     d     = half_to_f32(ld_u16(bp));
    if constexpr (F == qfmt::q8_0) {
        *reinterpret_cast<uint2 *>(out_b + 4 * i) = pack4_i8_f16(ld_u32_2aligned(bp + 2 + 4 * i), d);
    } else if constexpr (F == qfmt::q2_0) {
        const uint32_t c  = ld_u16(bp + 2 + 2 * i);
        const uint32_t wa = spread2(c);
        const uint32_t wb = spread2(c >> 8);
        *reinterpret_cast<uint2 *>(out_b + 8 * i) =
            pack4_f16(d * static_cast<float>(static_cast<int32_t>(wa & 0xFFu) - 1),
                      d * static_cast<float>(static_cast<int32_t>((wa >> 8) & 0xFFu) - 1),
                      d * static_cast<float>(static_cast<int32_t>((wa >> 16) & 0xFFu) - 1),
                      d * static_cast<float>(static_cast<int32_t>(wa >> 24) - 1));
        *reinterpret_cast<uint2 *>(out_b + 8 * i + 4) =
            pack4_f16(d * static_cast<float>(static_cast<int32_t>(wb & 0xFFu) - 1),
                      d * static_cast<float>(static_cast<int32_t>((wb >> 8) & 0xFFu) - 1),
                      d * static_cast<float>(static_cast<int32_t>((wb >> 16) & 0xFFu) - 1),
                      d * static_cast<float>(static_cast<int32_t>(wb >> 24) - 1));
    } else {
        constexpr int32_t qoff = F == qfmt::q5_0 ? 6 : 2;
        const uint32_t    u    = ld_u32_2aligned(bp + qoff + 4 * i);
        uint32_t          lo, hi;
        if constexpr (F == qfmt::iq4_nl) {
            lo = iq4_nibbles_lo(u);
            hi = iq4_nibbles_hi(u);
        } else {
            uint32_t l4 = u & 0x0f0f0f0fu, h4 = (u >> 4) & 0x0f0f0f0fu;
            int32_t  zero = 8;
            if constexpr (F == qfmt::q5_0) {
                const uint32_t qh = ld_u32_2aligned(bp + 2);
                l4 |= spread4(qh >> (4 * i)) << 4;
                h4 |= spread4(qh >> (16 + 4 * i)) << 4;
                zero = 16;
            }
            lo = pack4_i8(static_cast<int32_t>(l4 & 0xFFu) - zero, static_cast<int32_t>((l4 >> 8) & 0xFFu) - zero,
                          static_cast<int32_t>((l4 >> 16) & 0xFFu) - zero, static_cast<int32_t>(l4 >> 24) - zero);
            hi = pack4_i8(static_cast<int32_t>(h4 & 0xFFu) - zero, static_cast<int32_t>((h4 >> 8) & 0xFFu) - zero,
                          static_cast<int32_t>((h4 >> 16) & 0xFFu) - zero, static_cast<int32_t>(h4 >> 24) - zero);
        }
        *reinterpret_cast<uint2 *>(out_b + 4 * i)      = pack4_i8_f16(lo, d);
        *reinterpret_cast<uint2 *>(out_b + 16 + 4 * i) = pack4_i8_f16(hi, d);
    }
}

template <qfmt F>
__global__ void dequant_dense4_kernel(qmat w, uint16_t * __restrict__ dst) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t c4   = w.cols >> 2;
    if (idx4 >= static_cast<int64_t>(w.rows) * c4) {
        return;
    }
    const int32_t   r = static_cast<int32_t>(idx4 / c4);
    const int32_t   c = static_cast<int32_t>(idx4 - static_cast<int64_t>(r) * c4);
    const uint8_t * p = w.data + static_cast<int64_t>(r) * w.row_bytes;
    uint2           out;
    if constexpr (F == qfmt::f32) {
        const float4 v = reinterpret_cast<const float4 *>(p)[c];
        out            = pack4_f16(v.x, v.y, v.z, v.w);
    } else if constexpr (F == qfmt::bf16) {
        const uint2 v = reinterpret_cast<const uint2 *>(p)[c];
        out = pack4_f16(bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)), bf16_to_f32(static_cast<uint16_t>(v.x >> 16)),
                        bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)), bf16_to_f32(static_cast<uint16_t>(v.y >> 16)));
    } else {
        out = reinterpret_cast<const uint2 *>(p)[c];
    }
    reinterpret_cast<uint2 *>(dst + static_cast<int64_t>(r) * w.cols)[c] = out;
}

void launch_dequant(const qmat & w, uint16_t * dst, const uint32_t * grid, cudaStream_t st) {
    const int64_t nsb   = static_cast<int64_t>(w.rows) * (w.cols >> 8);
    const auto    sb_gr = static_cast<uint32_t>((nsb + 3) / 4);
    const int64_t nb32  = static_cast<int64_t>(w.rows) * (w.cols >> 5);
    const int64_t nb64  = static_cast<int64_t>(w.rows) * (w.cols >> 6);
    const int64_t n4    = static_cast<int64_t>(w.rows) * (w.cols >> 2);
    const auto    g4    = static_cast<uint32_t>((nb32 * 4 + 255) / 256);
    const auto    g8    = static_cast<uint32_t>((nb32 * 8 + 255) / 256);
    const auto    gq2   = static_cast<uint32_t>((nb64 * 8 + 255) / 256);
    const auto    gd    = static_cast<uint32_t>((n4 + 255) / 256);
    switch (w.fmt) {
        case qfmt::q4_k:    dequant_sb_kernel<qfmt::q4_k><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::q5_k:    dequant_sb_kernel<qfmt::q5_k><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::q6_k:    dequant_sb_kernel<qfmt::q6_k><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::iq4_xs:  dequant_sb_kernel<qfmt::iq4_xs><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::iq3_s:   dequant_sb_kernel<qfmt::iq3_s><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::iq3_xxs: dequant_sb_kernel<qfmt::iq3_xxs><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::iq2_s:   dequant_sb_kernel<qfmt::iq2_s><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::iq2_xs:  dequant_sb_kernel<qfmt::iq2_xs><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::iq2_xxs: dequant_sb_kernel<qfmt::iq2_xxs><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::q8_0:    dequant_blk_kernel<qfmt::q8_0><<<g8, 256, 0, st>>>(w, dst); break;
        case qfmt::q4_0:    dequant_blk_kernel<qfmt::q4_0><<<g4, 256, 0, st>>>(w, dst); break;
        case qfmt::q5_0:    dequant_blk_kernel<qfmt::q5_0><<<g4, 256, 0, st>>>(w, dst); break;
        case qfmt::iq4_nl:  dequant_blk_kernel<qfmt::iq4_nl><<<g4, 256, 0, st>>>(w, dst); break;
        case qfmt::q2_0:    dequant_blk_kernel<qfmt::q2_0><<<gq2, 256, 0, st>>>(w, dst); break;
        case qfmt::f32:     dequant_dense4_kernel<qfmt::f32><<<gd, 256, 0, st>>>(w, dst); break;
        case qfmt::f16:     dequant_dense4_kernel<qfmt::f16><<<gd, 256, 0, st>>>(w, dst); break;
        case qfmt::bf16:    dequant_dense4_kernel<qfmt::bf16><<<gd, 256, 0, st>>>(w, dst); break;
        default:            break;
    }
}

// a row of x [T, K] to FP16 scaled by a power of two (a_scale[t]) so its magnitude stays inside the FP16 range
__global__ void act_to_f16_kernel(const float * x, int32_t ldx, int32_t K, uint16_t * a, float * a_scale) {
    __shared__ float s_red[32];
    const int32_t    t   = static_cast<int32_t>(blockIdx.x);
    const int32_t    tid = static_cast<int32_t>(threadIdx.x);
    const float *    row = x + static_cast<int64_t>(t) * ldx;
    float            mx  = 0.0f;
    for (int32_t i = tid; i < K; i += static_cast<int32_t>(blockDim.x)) {
        mx = fmaxf(mx, fabsf(row[i]));
    }
    mx = warp_max(mx);
    __syncthreads();
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = mx;
    }
    __syncthreads();
    float amax = 0.0f;
    for (int32_t w = 0; w < static_cast<int32_t>(blockDim.x >> 5); ++w) {
        amax = fmaxf(amax, s_red[w]);
    }
    // scale = 2^e with amax / scale <= 8192 (room for the products' growth inside the F32 accumulator is BLAS's)
    float scale = 1.0f;
    if (amax > 8192.0f) {
        scale = exp2f(ceilf(log2f(amax / 8192.0f)));
    }
    const float inv = 1.0f / scale;
    for (int32_t i = tid; i < K; i += static_cast<int32_t>(blockDim.x)) {
        a[static_cast<int64_t>(t) * K + i] = f32_to_half(row[i] * inv);
    }
    if (tid == 0) {
        a_scale[t] = scale;
    }
}

__global__ void swiglu_rows_kernel(const float * gu, int32_t n, float * out, int32_t T) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(T) * n) {
        return;
    }
    const int64_t t = i / n;
    const int64_t c = i - t * n;
    out[i]          = silu(gu[t * 2 * n + c]) * gu[t * 2 * n + n + c];
}

// Grouped MoE prefill helpers: gather x -> scaled FP16, fused SwiGLU -> scaled FP16, weighted scatter -> moe_y
__global__ __launch_bounds__(256) void moe_gather_act_f16_kernel(const float * __restrict__ x, int32_t D,
                                                                 const int32_t * __restrict__ grp_tok,
                                                                 uint16_t * __restrict__ a,
                                                                 float * __restrict__ a_scale) {
    __shared__ float s_red[8];
    const int32_t    b   = static_cast<int32_t>(blockIdx.x);
    const int32_t    tid = static_cast<int32_t>(threadIdx.x);
    const int32_t    tok = grp_tok[b];
    const int32_t    D4  = D >> 2;
    const float4 *   src = reinterpret_cast<const float4 *>(x + static_cast<int64_t>(tok) * D);
    uint2 *          dst = reinterpret_cast<uint2 *>(a + static_cast<int64_t>(b) * D);

    float4 r4[4];
    float  mx   = 0.0f;
    int    iter = 0;
    for (int32_t i4 = tid; i4 < D4; i4 += 256, ++iter) {
        const float4 v = src[i4];
        if (iter < 4) {
            r4[iter] = v;
        }
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    mx = warp_max(mx);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = mx;
    }
    __syncthreads();
    float amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        amax = fmaxf(amax, s_red[w]);
    }
    float scale = 1.0f;
    if (amax > 8192.0f) {
        scale = exp2f(ceilf(log2f(amax / 8192.0f)));
    }
    const float inv = 1.0f / scale;
    iter            = 0;
    for (int32_t i4 = tid; i4 < D4; i4 += 256, ++iter) {
        const float4 v = iter < 4 ? r4[iter] : src[i4];
        dst[i4]        = pack4_f16(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
    if (tid == 0) {
        a_scale[b] = scale;
    }
}

__global__ __launch_bounds__(256) void moe_swiglu_to_f16_kernel(float * __restrict__ gu, int32_t n_ff,
                                                                uint16_t * __restrict__ a,
                                                                float * __restrict__ a_scale) {
    __shared__ float s_red[8];
    const int32_t    b     = static_cast<int32_t>(blockIdx.x);
    const int32_t    tid   = static_cast<int32_t>(threadIdx.x);
    float *          g_row = gu + static_cast<int64_t>(b) * 2 * n_ff;
    const float *    u_row = g_row + n_ff;
    uint16_t *       dst   = a + static_cast<int64_t>(b) * n_ff;

    float reg[8];
    float mx   = 0.0f;
    int   iter = 0;
    for (int32_t i = tid; i < n_ff; i += 256, ++iter) {
        const float v = silu(g_row[i]) * u_row[i];
        if (iter < 8) {
            reg[iter] = v;
        } else {
            g_row[i] = v;
        }
        mx = fmaxf(mx, fabsf(v));
    }
    mx = warp_max(mx);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = mx;
    }
    __syncthreads();
    float amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        amax = fmaxf(amax, s_red[w]);
    }
    float scale = 1.0f;
    if (amax > 8192.0f) {
        scale = exp2f(ceilf(log2f(amax / 8192.0f)));
    }
    const float inv = 1.0f / scale;
    iter            = 0;
    for (int32_t i = tid; i < n_ff; i += 256, ++iter) {
        const float v = iter < 8 ? reg[iter] : g_row[i];
        dst[i]        = f32_to_half(v * inv);
    }
    if (tid == 0) {
        a_scale[b] = scale;
    }
}

__global__ __launch_bounds__(256) void moe_scatter_weighted_kernel(const float * __restrict__ y_tmp, int32_t D,
                                                                   const int32_t * __restrict__ grp_slot,
                                                                   const float * __restrict__ sel_w,
                                                                   float * __restrict__ moe_y) {
    const int32_t  b    = static_cast<int32_t>(blockIdx.x);
    const int32_t  tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t  slot = grp_slot[b];
    const float    w    = sel_w[slot];
    const int32_t  D4   = D >> 2;
    const float4 * src  = reinterpret_cast<const float4 *>(y_tmp + static_cast<int64_t>(b) * D);
    float4 *       dst  = reinterpret_cast<float4 *>(moe_y + static_cast<int64_t>(slot) * D);
    for (int32_t i4 = tid; i4 < D4; i4 += 256) {
        const float4 v = src[i4];
        dst[i4]        = make_float4(v.x * w, v.y * w, v.z * w, v.w * w);
    }
}

cudaStream_t to_stream(void * s) {
    return static_cast<cudaStream_t>(s);
}

// every format a kernel template is instantiated for (a switch over the runtime format)
#define GLM_FMT_CASES(M)                                                                                              \
    case qfmt::q8_0:    M(qfmt::q8_0); break;                                                                         \
    case qfmt::q5_0:    M(qfmt::q5_0); break;                                                                         \
    case qfmt::q4_0:    M(qfmt::q4_0); break;                                                                         \
    case qfmt::q2_0:    M(qfmt::q2_0); break;                                                                         \
    case qfmt::iq4_nl:  M(qfmt::iq4_nl); break;                                                                       \
    case qfmt::q4_k:    M(qfmt::q4_k); break;                                                                         \
    case qfmt::q5_k:    M(qfmt::q5_k); break;                                                                         \
    case qfmt::q6_k:    M(qfmt::q6_k); break;                                                                         \
    case qfmt::iq4_xs:  M(qfmt::iq4_xs); break;                                                                       \
    case qfmt::iq3_s:   M(qfmt::iq3_s); break;                                                                        \
    case qfmt::iq3_xxs: M(qfmt::iq3_xxs); break;                                                                      \
    case qfmt::iq2_s:   M(qfmt::iq2_s); break;                                                                        \
    case qfmt::iq2_xs:  M(qfmt::iq2_xs); break;                                                                       \
    case qfmt::iq2_xxs: M(qfmt::iq2_xxs); break;

#define GLM_FLOAT_CASES(M)                                                                                            \
    case qfmt::f32:  M(qfmt::f32); break;                                                                             \
    case qfmt::f16:  M(qfmt::f16); break;                                                                             \
    case qfmt::bf16: M(qfmt::bf16); break;

template <int NB>
void launch_gemv_nb(const qmat & w, const float * x, int32_t ldx, const q8a_blk * xq, int32_t q8_ld, float * y,
                    int32_t ldy, const uint32_t * grid, int32_t nb, cudaStream_t st) {
    constexpr int32_t rpb    = 4 * k_warp_rows;
    const auto        blocks = static_cast<uint32_t>((w.rows + rpb - 1) / rpb);
#define GLM_GEMV(FMT) gemv_kernel<FMT, NB><<<blocks, 128, 0, st>>>(w, x, ldx, xq, q8_ld, y, ldy, grid, nb)
    switch (w.fmt) {
        GLM_FMT_CASES(GLM_GEMV)
        GLM_FLOAT_CASES(GLM_GEMV)
        default: break;
    }
#undef GLM_GEMV
}

template <qfmt F, int NB>
uint32_t swiglu_blocks(const qmat & wg) {
    constexpr int32_t rpb = 4 * gu_pairs<F, NB, false>::value;
    return static_cast<uint32_t>((wg.rows + rpb - 1) / rpb);
}

template <int NB>
void launch_swiglu_nb(const qmat & wg, const qmat & wu, const float * x, int32_t ldx, const q8a_blk * xq,
                      int32_t q8_ld, float * out, int32_t ldo, const uint32_t * grid, int32_t nb, cudaStream_t st) {
#define GLM_SWIGLU(FMT)                                                                                               \
    swiglu_kernel<FMT, NB><<<swiglu_blocks<FMT, NB>(wg), 128, 0, st>>>(wg, wu, x, ldx, xq, q8_ld, out, ldo, grid, nb)
    switch (wg.fmt) {
        GLM_FMT_CASES(GLM_SWIGLU)
        GLM_FLOAT_CASES(GLM_SWIGLU)
        default: break;
    }
#undef GLM_SWIGLU
}

template <int NB>
void launch_moe_nb(const moe_gu & g, const moe_down & dn, bool up, const int32_t * tiles, const int32_t * tiles_n,
                   int32_t max_tiles, const q8a_blk * xq, int32_t q8_ld, q8a_blk * hq, const float * sel_w, float * y,
                   const uint32_t * grid, cudaStream_t st) {
    if (up) {
        const dim3 gr(static_cast<uint32_t>(g.n_ff / 32), static_cast<uint32_t>(max_tiles));
#define GLM_GU(FMT) moe_gate_up_kernel<FMT, NB><<<gr, 128, 0, st>>>(g, tiles, tiles_n, xq, q8_ld, hq, grid)
        switch (g.fmt) {
            GLM_FMT_CASES(GLM_GU)
            default: break;
        }
#undef GLM_GU
    } else {
        constexpr int32_t rpb = 4 * k_warp_rows;
        const dim3        gr(static_cast<uint32_t>((dn.rows + rpb - 1) / rpb), static_cast<uint32_t>(max_tiles));
#define GLM_DN(FMT) moe_down_kernel<FMT, NB><<<gr, 128, 0, st>>>(dn, tiles, tiles_n, xq, sel_w, y, grid)
        switch (dn.fmt) {
            GLM_FMT_CASES(GLM_DN)
            default: break;
        }
#undef GLM_DN
    }
}

template <int HD>
void launch_attention(const attn_args & a, int32_t B, int32_t n_split, float * part, float * out, int32_t ldo,
                      bool prefill, cudaStream_t st) {
    using C = attn_cfg<HD>;
    const int32_t rows = B * (a.n_q / a.n_kv);
    const dim3    gr(static_cast<uint32_t>(a.n_kv), static_cast<uint32_t>(n_split),
                     static_cast<uint32_t>((rows + C::RPB - 1) / C::RPB));
    if (prefill) {
        attention_kernel<HD, true><<<gr, C::RPB * 32, 0, st>>>(a, B, 1, nullptr, out, ldo);
    } else {
        attention_kernel<HD, false><<<gr, C::RPB * 32, 0, st>>>(a, B, n_split, part, nullptr, 0);
    }
}

void launch_attention_hd(const attn_args & a, int32_t B, int32_t n_split, float * part, float * out, int32_t ldo,
                         bool prefill, cudaStream_t st) {
    switch (a.hd) {
        case 64:  launch_attention<64>(a, B, n_split, part, out, ldo, prefill, st); break;
        case 128: launch_attention<128>(a, B, n_split, part, out, ldo, prefill, st); break;
        case 256: launch_attention<256>(a, B, n_split, part, out, ldo, prefill, st); break;
        default:  break;
    }
}

} // namespace

// ---- Host launchers ----

bool fmt_supported(qfmt f) {
    return f != qfmt::unknown;
}

bool attention_hd_ok(int32_t hd) {
    return hd == 64 || hd == 128 || hd == 256;
}

void gemv(const qmat & w, const float * x_f32, int32_t ldx, const uint8_t * x_q8, int32_t q8_ld, float * y,
          int32_t ldy, int32_t B, const uint32_t * grid, void * stream) {
    const cudaStream_t st = to_stream(stream);
    const auto *       xq = reinterpret_cast<const q8a_blk *>(x_q8);
    switch (B) {
        case 1: launch_gemv_nb<1>(w, x_f32, ldx, xq, q8_ld, y, ldy, grid, B, st); break;
        case 2: launch_gemv_nb<2>(w, x_f32, ldx, xq, q8_ld, y, ldy, grid, B, st); break;
        case 3: launch_gemv_nb<3>(w, x_f32, ldx, xq, q8_ld, y, ldy, grid, B, st); break;
        case 4: launch_gemv_nb<4>(w, x_f32, ldx, xq, q8_ld, y, ldy, grid, B, st); break;
        case 5: launch_gemv_nb<5>(w, x_f32, ldx, xq, q8_ld, y, ldy, grid, B, st); break;
        case 6:
        case 7:
        case 8: launch_gemv_nb<k_nb_pad>(w, x_f32, ldx, xq, q8_ld, y, ldy, grid, B, st); break;
        default: break;
    }
}

void gemv_swiglu(const qmat & wg, const qmat & wu, const float * x_f32, int32_t ldx, const uint8_t * x_q8,
                 int32_t q8_ld, float * out, int32_t ldo, float * tmp, int32_t B, const uint32_t * grid, void * stream) {
    const cudaStream_t st = to_stream(stream);
    const auto *       xq = reinterpret_cast<const q8a_blk *>(x_q8);
    if (wg.fmt == wu.fmt) {
        switch (B) {
            case 1: launch_swiglu_nb<1>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, st); break;
            case 2: launch_swiglu_nb<2>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, st); break;
            case 3: launch_swiglu_nb<3>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, st); break;
            case 4: launch_swiglu_nb<4>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, st); break;
            case 5: launch_swiglu_nb<5>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, st); break;
            case 6:
            case 7:
            case 8: launch_swiglu_nb<k_nb_pad>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, st); break;
            default: break;
        }
        return;
    }
    gemv(wg, x_f32, ldx, x_q8, q8_ld, tmp, wg.rows, B, grid, stream);
    gemv(wu, x_f32, ldx, x_q8, q8_ld, out, ldo, B, grid, stream);
    const dim3 gr(static_cast<uint32_t>((wg.rows + 255) / 256), static_cast<uint32_t>(B));
    swiglu_combine_kernel<<<gr, 256, 0, st>>>(tmp, wg.rows, out, ldo, wg.rows, B);
}

void quantize_q8(const float * x, int32_t ldx, uint8_t * q8, int32_t B, int32_t K, void * stream) {
    const dim3 blk(32, 8);
    const dim3 gr(static_cast<uint32_t>((K / 32 + 7) / 8), static_cast<uint32_t>(B));
    quantize_q8_kernel<<<gr, blk, 0, to_stream(stream)>>>(x, ldx, reinterpret_cast<q8a_blk *>(q8), B, K);
}

void embed_rows(const qmat & table, int32_t vocab_off, const int32_t * d_tok, int32_t B, float * out, int32_t ldo,
                const uint32_t * grid, void * stream) {
    const dim3 gr(static_cast<uint32_t>((table.cols + 255) / 256), static_cast<uint32_t>(B));
    embed_rows_kernel<<<gr, 256, 0, to_stream(stream)>>>(table, vocab_off, d_tok, out, ldo, grid);
}

void fused_reduce(const p2p_card * p2p, const reduce_args & a, int32_t B, void * stream) {
    const p2p_card none{};
    const int32_t  nblk = p2p != nullptr ? k_ar_blocks : (B < k_ar_blocks ? B : k_ar_blocks);
    const auto     gr   = static_cast<uint32_t>(nblk);
    if (a.D <= 4 * 4 * k_red_threads) {
        fused_reduce_kernel<4><<<gr, k_red_threads, 0, to_stream(stream)>>>(p2p != nullptr ? *p2p : none,
                                                                            p2p != nullptr ? 1 : 0, a, B);
    } else {
        fused_reduce_kernel<8><<<gr, k_red_threads, 0, to_stream(stream)>>>(p2p != nullptr ? *p2p : none,
                                                                            p2p != nullptr ? 1 : 0, a, B);
    }
}

void qkv_prep(const prep_args & a, int32_t B, void * stream) {
    const int32_t heads = a.n_q + 2 * a.n_kv;
    const dim3    gr(static_cast<uint32_t>(heads), static_cast<uint32_t>(B));
    qkv_prep_kernel<<<gr, static_cast<uint32_t>(a.hd / 2), 0, to_stream(stream)>>>(a);
}

void attention_decode(const attn_args & a, int32_t B, int32_t n_split, float * part, float * out, uint8_t * out_q8,
                      void * stream) {
    const cudaStream_t st = to_stream(stream);
    launch_attention_hd(a, B, n_split, part, nullptr, 0, false, st);
    attention_combine_kernel<<<static_cast<uint32_t>(B * a.n_q), static_cast<uint32_t>(a.hd), 0, st>>>(
        part, n_split, a.n_q, a.hd, out, reinterpret_cast<q8a_blk *>(out_q8));
}

void attention_prefill(const attn_args & a, int32_t T, float * out, int32_t ldo, void * stream) {
    const cudaStream_t st = to_stream(stream);
    if (fn::fattn::enabled() && a.d_pos == nullptr && (a.hd == 128 || a.hd == 256)) {
        fn::fattn::params fp;
        fp.q        = a.q;
        fp.ldq      = a.ldq;
        fp.k_cache  = a.kc;
        fp.v_cache  = a.vc;
        fp.out      = out;
        fp.ldo      = ldo;
        fp.cells    = a.cells;
        fp.n_q      = a.n_q;
        fp.n_kv     = a.n_kv;
        fp.host_pos = a.host_pos;
        fp.T        = T;
        fp.scale    = a.scale;
        if (a.hd == 256) {
            fn::fattn::launch_prefill<256, true, false>(fp, st);
        } else {
            fn::fattn::launch_prefill<128, true, false>(fp, st);
        }
        return;
    }
    launch_attention_hd(a, T, 1, nullptr, out, ldo, true, st);
}

void argmax_rows(const float * logits, int32_t B, int32_t n, int32_t vocab_off, int32_t * d_id, float * d_val,
                 void * stream) {
    argmax_kernel<<<static_cast<uint32_t>(B), 1024, 0, to_stream(stream)>>>(logits, n, vocab_off, d_id, d_val);
}

void argmax_exchange(const p2p_card * p2p, const int32_t * d_id, const float * d_val, int32_t B, int32_t * dst,
                     void * stream) {
    const p2p_card none{};
    argmax_exchange_kernel<<<1, 32, 0, to_stream(stream)>>>(p2p != nullptr ? *p2p : none, p2p != nullptr ? 1 : 0, d_id,
                                                            d_val, B, dst);
}

void moe_route(const float * logits, int32_t T, const route_args & r, int32_t tb, int32_t max_tiles, int32_t * sel_e,
               float * sel_w, int32_t * tiles, int32_t * tiles_n, void * stream) {
    moe_route_kernel<false><<<1, 256, 0, to_stream(stream)>>>(logits, T, r, tb, max_tiles, 0, sel_e, sel_w, tiles,
                                                              tiles_n, nullptr, nullptr, nullptr, nullptr);
}

void moe_route_grouped(const float * logits, int32_t T, const route_args & r, int32_t tb, int32_t max_tiles,
                       int32_t blas_min, int32_t * sel_e, float * sel_w, int32_t * tiles, int32_t * tiles_n,
                       int32_t * exp_cnt, int32_t * exp_off, int32_t * grp_tok, int32_t * grp_slot, void * stream) {
    moe_route_kernel<true><<<1, 256, 0, to_stream(stream)>>>(logits, T, r, tb, max_tiles, blas_min, sel_e, sel_w, tiles,
                                                             tiles_n, exp_cnt, exp_off, grp_tok, grp_slot);
}

void moe_prefill_expert_blas(void * blas, const moe_gu & g, const moe_down & dn, int32_t el, int32_t cnt,
                             const float * x, const int32_t * grp_tok, const int32_t * grp_slot, const float * sel_w,
                             float * moe_y, uint16_t * w_f16, uint16_t * a_f16, float * a_scale, float * gu_buf,
                             float * y_tmp, const uint32_t * grid, void * stream) {
    if (cnt <= 0) {
        return;
    }
    const cudaStream_t st = to_stream(stream);
    auto *             bh = static_cast<cublasHandle_t>(blas);

    moe_gather_act_f16_kernel<<<static_cast<uint32_t>(cnt), 256, 0, st>>>(x, g.cols, grp_tok, a_f16, a_scale);

    const uint8_t * g_ptr = g.gate + static_cast<size_t>(el) * g.exp_stride;
    const uint8_t * u_ptr = g.up + static_cast<size_t>(el) * g.exp_stride;
    if (u_ptr == g_ptr + static_cast<size_t>(g.n_ff) * g.row_bytes) {
        const qmat wgu{g_ptr, g.fmt, 2 * g.n_ff, g.cols, g.row_bytes};
        launch_dequant(wgu, w_f16, grid, st);
    } else {
        const qmat wg{g_ptr, g.fmt, g.n_ff, g.cols, g.row_bytes};
        const qmat wu{u_ptr, g.fmt, g.n_ff, g.cols, g.row_bytes};
        launch_dequant(wg, w_f16, grid, st);
        launch_dequant(wu, w_f16 + static_cast<size_t>(g.n_ff) * g.cols, grid, st);
    }
    fn::blas_prefill::gemm_f16_to_f32(bh, w_f16, a_f16, 2 * g.n_ff, cnt, g.cols, gu_buf, 2 * g.n_ff, a_scale, st);

    moe_swiglu_to_f16_kernel<<<static_cast<uint32_t>(cnt), 256, 0, st>>>(gu_buf, g.n_ff, a_f16, a_scale);

    const qmat wd{dn.data + static_cast<size_t>(el) * dn.exp_stride, dn.fmt, dn.rows, dn.cols, dn.row_bytes};
    launch_dequant(wd, w_f16, grid, st);
    fn::blas_prefill::gemm_f16_to_f32(bh, w_f16, a_f16, dn.rows, cnt, dn.cols, y_tmp, dn.rows, a_scale, st);

    moe_scatter_weighted_kernel<<<static_cast<uint32_t>(cnt), 256, 0, st>>>(y_tmp, dn.rows, grp_slot, sel_w, moe_y);
}

void moe_gate_up(const moe_gu & g, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
                 const uint8_t * xq, int32_t q8_ld, uint8_t * hq, const uint32_t * grid, void * stream) {
    const cudaStream_t st = to_stream(stream);
    const auto *       x  = reinterpret_cast<const q8a_blk *>(xq);
    auto *             h  = reinterpret_cast<q8a_blk *>(hq);
    const moe_down     none{};
    switch (nb) {
        case 1: launch_moe_nb<1>(g, none, true, tiles, tiles_n, max_tiles, x, q8_ld, h, nullptr, nullptr, grid, st); break;
        case 2: launch_moe_nb<2>(g, none, true, tiles, tiles_n, max_tiles, x, q8_ld, h, nullptr, nullptr, grid, st); break;
        case 4: launch_moe_nb<4>(g, none, true, tiles, tiles_n, max_tiles, x, q8_ld, h, nullptr, nullptr, grid, st); break;
        case 8: launch_moe_nb<8>(g, none, true, tiles, tiles_n, max_tiles, x, q8_ld, h, nullptr, nullptr, grid, st); break;
        default: break;
    }
}

void moe_down_run(const moe_down & dn, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
                  const uint8_t * hq, const float * sel_w, float * y, const uint32_t * grid, void * stream) {
    const cudaStream_t st = to_stream(stream);
    const auto *       h  = reinterpret_cast<const q8a_blk *>(hq);
    const moe_gu       none{};
    switch (nb) {
        case 1: launch_moe_nb<1>(none, dn, false, tiles, tiles_n, max_tiles, h, 0, nullptr, sel_w, y, grid, st); break;
        case 2: launch_moe_nb<2>(none, dn, false, tiles, tiles_n, max_tiles, h, 0, nullptr, sel_w, y, grid, st); break;
        case 4: launch_moe_nb<4>(none, dn, false, tiles, tiles_n, max_tiles, h, 0, nullptr, sel_w, y, grid, st); break;
        case 8: launch_moe_nb<8>(none, dn, false, tiles, tiles_n, max_tiles, h, 0, nullptr, sel_w, y, grid, st); break;
        default: break;
    }
}

void gemm_prefill(void * blas, const qmat & w, const float * x, int32_t ldx, float * y, int32_t ldy, int32_t T,
                  uint16_t * w_f16, uint16_t * a_f16, float * a_scale, const uint32_t * grid, void * stream) {
    const cudaStream_t st = to_stream(stream);
    launch_dequant(w, w_f16, grid, st);
    act_to_f16_kernel<<<static_cast<uint32_t>(T), 256, 0, st>>>(x, ldx, w.cols, a_f16, a_scale);
    fn::blas_prefill::gemm_f16_to_f32(static_cast<cublasHandle_t>(blas), w_f16, a_f16, w.rows, T, w.cols, y, ldy,
                                      a_scale, st);
}

void gemm_f32(void * blas, const qmat & w, const float * x, int32_t ldx, float * y, int32_t T, void * stream) {
    (void) stream; // the handle is bound to the card's stream
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    (void) cublasGemmEx(static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, T, w.cols, &alpha, w.data,
                        CUDA_R_32F, w.cols, x, CUDA_R_32F, ldx, &beta, y, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F,
#ifdef FNFL_HIP
                        HIPBLAS_GEMM_DEFAULT
#else
                        CUBLAS_GEMM_DEFAULT
#endif
    );
}

void swiglu_rows(const float * gu, int32_t n, float * out, int32_t T, void * stream) {
    const int64_t total = static_cast<int64_t>(T) * n;
    swiglu_rows_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, to_stream(stream)>>>(gu, n, out, T);
}

} // namespace fn::glm4moe::kern
