// HIP (RDNA2/3/4 Wave32, gfx1030+) and CUDA (sm_70+ Volta/Ampere/Ada & sm_61 Pascal) kernels for Muse Glimmer 1.5.
//
// Exact upstream numerics (src/models/muse-glimmer.cpp):
//   - Embedding: unweighted RMSNorm(tok_embd[tok], eps=rms_eps)
//   - Pre-norms: RMSNorm(x, w, eps=rms_eps) (weight+1 already folded in GGUF)
//   - QK-norm: per-head RMSNorm(Q, q_norm, rms_eps) & RMSNorm(K, k_norm, rms_eps); V is NOT normalized
//   - RoPE: interleaved (ggml NORM) pairs (2j, 2j+1) on SWA layers ONLY; NoPE on Global layers
//   - Attention gate: sigmoid(W_gate @ attn_inp) * attn_out before W_o
//   - Post-norms: RMSNorm(TP_sum, post_w, eps=1e-8f) BEFORE residual add
//   - FFN: SwiGLU (silu(W_gate @ x) * (W_up @ x)) -> W_down -> post_ffw_norm(1e-8f) + residual
//   - Output: logits = (W_out @ RMSNorm(x, output_norm, rms_eps)) * logit_scale; softcap * tanh(logits / softcap)

#include "fn/muse_glimmer/muse_glimmer_kernels.cuh"
#include "fn/kernels/common/blas_prefill.cuh"
#include "fn/kernels/common/fattn_prefill.cuh"
#include "fn/kernels/common/iq4nl.cuh"
#include "fn/kernels/common/load_2al.cuh"
#include "fn/kernels/common/p2p_batch.cuh"
#include "fn/kernels/dense/iq3s.cuh"
#include "fn/kv/fwht.cuh"
#include "fn/kv/kv_fwht_q4.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace fn::muse_glimmer::kern {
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

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float block_sum(float v, float * s) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t nw   = static_cast<int32_t>(blockDim.x >> 5);
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) s[warp] = v;
    __syncthreads();
    float t = lane < nw ? s[lane] : 0.0f;
    return warp_sum(t);
}

__device__ __forceinline__ uint32_t pack4_i8(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (static_cast<uint32_t>(a) & 0xffu) | ((static_cast<uint32_t>(b) & 0xffu) << 8) |
           ((static_cast<uint32_t>(c) & 0xffu) << 16) | ((static_cast<uint32_t>(d) & 0xffu) << 24);
}

__device__ __forceinline__ int32_t q6_signed4(uint32_t q) {
    const uint32_t neg = ~q & 0x20202020u;
    return static_cast<int32_t>((q & 0x1f1f1f1fu) | neg | (neg << 1) | (neg << 2));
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

__device__ __forceinline__ int32_t iq3s_word(const uint32_t * gtab, uint2 qs8, uint32_t qh, uint32_t sg, int32_t k) {
    const uint32_t qb  = ((k < 4 ? qs8.x : qs8.y) >> (8 * (k & 3))) & 0xffu;
    const uint32_t idx = qb | (((qh >> k) & 1u) << 8);
    const uint32_t g   = gtab[idx];
    const uint32_t sb  = (sg >> (8 * (k >> 1))) & 0xffu;
    const uint32_t m   = (k & 1) ? fn::dense::sign_hi(sb) : fn::dense::sign_lo(sb);
    return static_cast<int32_t>((g ^ m) + (m & 0x01010101u));
}

// ---- Coherent P2P helpers ----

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
                 "f"(val.w) : "memory");
#endif
}

__device__ __forceinline__ uint2 p2p_load_u2(const uint2 * p) {
#ifdef FNFL_HIP
    return fnfl_hip_load_u64_coherent(p);
#else
    uint2 v;
    asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
#endif
}

// ---- Generic 32-value sub-block decoder (supports all 21 GGUF quant formats) ----

__device__ __forceinline__ uint32_t ksigns_dev(uint32_t i) {
    return i | ((__popc(i) & 1u) << 7);
}

__device__ __forceinline__ int32_t q3k_scale_dev(const uint8_t * sc, int32_t is) {
    const int32_t lo = is < 8 ? (sc[is] & 0xF) : (sc[is - 8] >> 4);
    const int32_t hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

__device__ __forceinline__ void get_scale_min_k4(int32_t j, const uint8_t * q, uint32_t & d, uint32_t & m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ float decode_elem(const uint8_t * row, qfmt f, int32_t col, const uint8_t * aux) {
    switch (f) {
        case qfmt::f32:  return reinterpret_cast<const float *>(row)[col];
        case qfmt::f16:  return half_to_f32(reinterpret_cast<const uint16_t *>(row)[col]);
        case qfmt::bf16: return bf16_to_f32(reinterpret_cast<const uint16_t *>(row)[col]);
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
        case qfmt::q4_1: {
            const uint8_t * b    = row + (col >> 5) * 20;
            const int32_t   i    = col & 31;
            const uint8_t   byte = b[4 + (i & 15)];
            const int32_t   q    = (i < 16) ? (byte & 0xF) : (byte >> 4);
            return fmaf(half_to_f32(ld_u16(b)), static_cast<float>(q), half_to_f32(ld_u16(b + 2)));
        }
        case qfmt::q5_0: {
            const uint8_t * b  = row + (col >> 5) * 22;
            const int32_t   i  = col & 31;
            const uint32_t  qh = ld_u32_2aligned(b + 2);
            const uint8_t   by = b[6 + (i & 15)];
            const int32_t   q  = ((i < 16) ? (by & 0xF) : (by >> 4)) | (((qh >> i) & 1u) << 4);
            return half_to_f32(ld_u16(b)) * static_cast<float>(q - 16);
        }
        case qfmt::q5_1: {
            const uint8_t * b  = row + (col >> 5) * 24;
            const int32_t   i  = col & 31;
            const uint32_t  qh = ld_u32_2aligned(b + 4);
            const uint8_t   by = b[8 + (i & 15)];
            const int32_t   q  = ((i < 16) ? (by & 0xF) : (by >> 4)) | (((qh >> i) & 1u) << 4);
            return fmaf(half_to_f32(ld_u16(b)), static_cast<float>(q), half_to_f32(ld_u16(b + 2)));
        }
        case qfmt::q2_0: {
            const uint8_t * b  = row + (col >> 6) * 18;
            const int32_t   i  = col & 63;
            const uint8_t   by = b[2 + (i >> 2)];
            const int32_t   q  = ((by >> (2 * (i & 3))) & 3) - 1;
            return half_to_f32(ld_u16(b)) * static_cast<float>(q);
        }
        case qfmt::q2_k: {
            const uint8_t * b     = row + (col >> 8) * 84;
            const int32_t   i     = col & 255;
            const int32_t   is    = i >> 4;
            const uint8_t   sc    = b[is];
            const float     d     = half_to_f32(ld_u16(b + 80)) * static_cast<float>(sc & 0xF);
            const float     dm    = half_to_f32(ld_u16(b + 82)) * static_cast<float>(sc >> 4);
            const int32_t   n     = i >> 7, r = i & 127, sh = (r >> 5) * 2, l = r & 31;
            const int32_t   q     = (b[16 + 32 * n + l] >> sh) & 3;
            return fmaf(d, static_cast<float>(q), -dm);
        }
        case qfmt::q3_k: {
            const uint8_t * b   = row + (col >> 8) * 110;
            const int32_t   i   = col & 255;
            const int32_t   n   = i >> 7, r = i & 127, qi = r >> 5, l = r & 31;
            const int32_t   is  = i >> 4;
            const int32_t   sc  = q3k_scale_dev(b + 96, is);
            const int32_t   lo2 = (b[32 + 32 * n + l] >> (2 * qi)) & 3;
            const int32_t   hm  = (b[l] >> (4 * n + qi)) & 1;
            const int32_t   q   = lo2 - (hm ? 0 : 4);
            return half_to_f32(ld_u16(b + 108)) * static_cast<float>(sc) * static_cast<float>(q);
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
            if (q5) q |= ((b[16 + l] >> is) & 1) << 4;
            return fmaf(d * static_cast<float>(s), static_cast<float>(q), -(dmin * static_cast<float>(m)));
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
            const uint32_t * grid = reinterpret_cast<const uint32_t *>(aux + k_grid_iq3s);
            const uint8_t *  b    = row + (col >> 8) * 110;
            const int32_t    i    = col & 255;
            const int32_t    r    = i >> 5, t = (i & 31) >> 2, e = i & 3;
            const uint32_t   sc   = (b[106 + (r >> 1)] >> (4 * (r & 1))) & 0xFu;
            const float      db   = half_to_f32(ld_u16(b)) * static_cast<float>(1 + 2 * static_cast<int32_t>(sc));
            const uint32_t   idx  = b[2 + 8 * r + t] | (((static_cast<uint32_t>(b[66 + r]) >> t) & 1u) << 8);
            const int32_t    g    = static_cast<int32_t>((grid[idx] >> (8 * e)) & 0xffu);
            const bool       neg  = (b[74 + 4 * r + (t >> 1)] >> (4 * (t & 1) + e)) & 1;
            return db * static_cast<float>(neg ? -g : g);
        }
        case qfmt::iq3_xxs: {
            const uint32_t * grid = reinterpret_cast<const uint32_t *>(aux + k_grid_iq3xxs);
            const uint8_t *  b    = row + (col >> 8) * 98;
            const int32_t    i    = col & 255;
            const int32_t    ib   = i >> 5, sub = (i & 31) >> 3, g0 = (i >> 2) & 1, e = i & 3;
            const uint32_t   aux32 = ld_u32_2aligned(b + 66 + 4 * ib);
            const float      db    = half_to_f32(ld_u16(b)) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            const uint32_t   sbits = ksigns_dev((aux32 >> (7 * sub)) & 127u);
            const uint32_t   g     = grid[b[2 + 8 * ib + 2 * sub + g0]];
            const int32_t    val   = static_cast<int32_t>((g >> (8 * e)) & 0xffu);
            const bool       neg   = ((sbits >> (4 * g0 + e)) & 1u) != 0;
            return db * static_cast<float>(neg ? -val : val);
        }
        case qfmt::iq2_xxs: {
            const uint64_t * grid = reinterpret_cast<const uint64_t *>(aux + k_grid_iq2xxs);
            const uint8_t *  b    = row + (col >> 8) * 66;
            const int32_t    i    = col & 255;
            const int32_t    ib   = i >> 5, sub = (i & 31) >> 3, e = i & 7;
            const uint32_t   aux32 = ld_u32_2aligned(b + 2 + 8 * ib + 4);
            const float      db    = half_to_f32(ld_u16(b)) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.25f;
            const uint32_t   sbits = ksigns_dev((aux32 >> (7 * sub)) & 127u);
            const uint64_t   g     = grid[b[2 + 8 * ib + sub]];
            const int32_t    val   = static_cast<int32_t>((g >> (8 * e)) & 0xffu);
            const bool       neg   = ((sbits >> e) & 1u) != 0;
            return db * static_cast<float>(neg ? -val : val);
        }
        case qfmt::iq2_xs: {
            const uint64_t * grid = reinterpret_cast<const uint64_t *>(aux + k_grid_iq2xs);
            const uint8_t *  b    = row + (col >> 8) * 74;
            const int32_t    i    = col & 255;
            const int32_t    ib   = i >> 5, sub = (i & 31) >> 3, e = i & 7;
            const uint32_t   sc   = (b[66 + ib] >> (4 * (sub >> 1))) & 0xFu;
            const float      db   = half_to_f32(ld_u16(b)) * (0.5f + static_cast<float>(sc)) * 0.25f;
            const uint16_t   qs   = ld_u16(b + 2 + 8 * ib + 2 * sub);
            const uint32_t   sbits = ksigns_dev(qs >> 9);
            const uint64_t   g    = grid[qs & 511u];
            const int32_t    val  = static_cast<int32_t>((g >> (8 * e)) & 0xffu);
            const bool       neg  = ((sbits >> e) & 1u) != 0;
            return db * static_cast<float>(neg ? -val : val);
        }
        case qfmt::iq2_s: {
            const uint64_t * grid = reinterpret_cast<const uint64_t *>(aux + k_grid_iq2s);
            const uint8_t *  b    = row + (col >> 8) * 82;
            const int32_t    i    = col & 255;
            const int32_t    ib   = i >> 5, sub = (i & 31) >> 3, e = i & 7;
            const uint32_t   sc   = (b[74 + ib] >> (4 * (sub >> 1))) & 0xFu;
            const float      db   = half_to_f32(ld_u16(b)) * (0.5f + static_cast<float>(sc)) * 0.25f;
            const uint32_t   qh   = b[66 + ib];
            const uint32_t   idx  = b[2 + 4 * ib + sub] | (((qh >> (2 * sub)) & 3u) << 8);
            const uint32_t   sb   = b[34 + 4 * ib + sub];
            const uint64_t   g    = grid[idx];
            const int32_t    val  = static_cast<int32_t>((g >> (8 * e)) & 0xffu);
            const bool       neg  = ((sb >> e) & 1u) != 0;
            return db * static_cast<float>(neg ? -val : val);
        }
        default:
            return 0.0f;
    }
}

// ---- Multi-row dot product supporting single-weight-read B = 1..16 ----
// CHUNKS = 1 for B <= 8 (NB rows), CHUNKS = 2 for B = 9..16 (loads weights ONCE, scores 2x8 activation chunks!).

template <qfmt F> struct grid_lds {
    __device__ __forceinline__ static const uint32_t * load(const uint8_t *, uint32_t *) { return nullptr; }
};

template <> struct grid_lds<qfmt::iq3_s> {
    __device__ __forceinline__ static const uint32_t * load(const uint8_t * aux, uint32_t * s) {
        const uint32_t * g = reinterpret_cast<const uint32_t *>(aux + k_grid_iq3s);
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < 512; i += static_cast<int32_t>(blockDim.x)) {
            s[i] = g[i];
        }
        __syncthreads();
        return s;
    }
};

template <qfmt F, int NB, int R, int CHUNKS>
__device__ __forceinline__ void dot_rows(const uint8_t * const (&rows)[R], int32_t n_valid, int32_t K,
                                         const float * x_base, int32_t ldx,
                                         const q8a_blk * xq_base, int32_t q8_ld,
                                         int32_t nb_total, int32_t lane, const uint32_t * gtab,
                                         float (&acc)[R][CHUNKS * NB]) {
    const int32_t nblk = K >> 5;
    auto clamp_b = [&](int32_t idx) -> int32_t { return min(idx, nb_total - 1); };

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
            // Decode weights ONCE for all CHUNKS * NB activation rows!
            int32_t w0a[R], w0b[R], w1a[R], w1b[R];
            float   ds0[R], dm0[R], ds1[R], dm1[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const uint8_t * bp   = rows[rr] + sb * bb;
                const uint4     hdr  = *reinterpret_cast<const uint4 *>(bp);
                const float     d    = half_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
                const float     dmin = half_to_f32(static_cast<uint16_t>(hdr.x >> 16));
                uint32_t        s0, m0, s1, m1;
                decode_k4_scales_pair(hdr.y, hdr.z, hdr.w, chunk, sh0, sh1, s0, m0, s1, m1);
                ds0[rr] = d * static_cast<float>(s0);
                dm0[rr] = dmin * static_cast<float>(m0);
                ds1[rr] = d * static_cast<float>(s1);
                dm1[rr] = dmin * static_cast<float>(m1);
                if constexpr (F == qfmt::q5_k) {
                    const uint2 h = *reinterpret_cast<const uint2 *>(bp + 16 + 8 * i2);
                    const uint2 u = *reinterpret_cast<const uint2 *>(bp + 48 + 8 * sub);
                    w0a[rr] = static_cast<int32_t>((u.x & 0x0f0f0f0fu) | (((h.x >> sh0) & 0x01010101u) << 4));
                    w0b[rr] = static_cast<int32_t>((u.y & 0x0f0f0f0fu) | (((h.y >> sh0) & 0x01010101u) << 4));
                    w1a[rr] = static_cast<int32_t>(((u.x >> 4) & 0x0f0f0f0fu) | (((h.x >> sh1) & 0x01010101u) << 4));
                    w1b[rr] = static_cast<int32_t>(((u.y >> 4) & 0x0f0f0f0fu) | (((h.y >> sh1) & 0x01010101u) << 4));
                } else {
                    const uint2 u = *reinterpret_cast<const uint2 *>(bp + 16 + 8 * sub);
                    w0a[rr] = static_cast<int32_t>(u.x & 0x0f0f0f0fu);
                    w0b[rr] = static_cast<int32_t>(u.y & 0x0f0f0f0fu);
                    w1a[rr] = static_cast<int32_t>((u.x >> 4) & 0x0f0f0f0fu);
                    w1b[rr] = static_cast<int32_t>((u.y >> 4) & 0x0f0f0f0fu);
                }
            }
#pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
#ifdef FNFL_HIP
                if (CHUNKS > 1) __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const int64_t   bb_idx = clamp_b(ch * NB + b);
                    const q8a_blk & x0     = xq_base[bb_idx * q8_ld + blk0];
                    const q8a_blk & x1     = xq_base[bb_idx * q8_ld + blk0 + 1];
                    const uint2     xv0    = reinterpret_cast<const uint2 *>(x0.qs)[i2];
                    const uint2     xv1    = reinterpret_cast<const uint2 *>(x1.qs)[i2];
                    const float     xd0    = x0.d;
                    const float     xd1    = x1.d;
                    const float     xs0    = x0.s;
                    const float     xs1    = x1.s;
#pragma unroll
                    for (int rr = 0; rr < R; ++rr) {
                        if (rr >= n_valid) break;
                        const int32_t dp0 = __dp4a(w0a[rr], static_cast<int32_t>(xv0.x),
                                                   __dp4a(w0b[rr], static_cast<int32_t>(xv0.y), 0));
                        const int32_t dp1 = __dp4a(w1a[rr], static_cast<int32_t>(xv1.x),
                                                   __dp4a(w1b[rr], static_cast<int32_t>(xv1.y), 0));
                        float a = fmaf(ds0[rr] * xd0, static_cast<float>(dp0), acc[rr][ch * NB + b]);
                        a       = fmaf(ds1[rr] * xd1, static_cast<float>(dp1), a);
                        if (i2 == 0) {
                            a = fmaf(-dm0[rr], xs0, a);
                            a = fmaf(-dm1[rr], xs1, a);
                        }
                        acc[rr][ch * NB + b] = a;
                    }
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
            int32_t wAa[R], wAb[R], wBa[R], wBb[R];
            float   scA[R], scB[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const uint8_t * bp = rows[rr] + sb * 210;
                const uint2     u  = ld_u64_2aligned(bp + 8 * sub);
                const uint2     h  = ld_u64_2aligned(bp + 128 + 32 * n + 8 * i2);
                const int8_t *  sc = reinterpret_cast<const int8_t *>(bp + 192 + 8 * n);
                const float     d  = half_to_f32(ld_u16(bp + 208));
                scA[rr] = d * static_cast<float>(sc[2 * p + is_half]);
                scB[rr] = d * static_cast<float>(sc[2 * (p + 2) + is_half]);
                wAa[rr] = q6_signed4((u.x & 0x0f0f0f0fu) | (((h.x >> shA) & 0x03030303u) << 4));
                wAb[rr] = q6_signed4((u.y & 0x0f0f0f0fu) | (((h.y >> shA) & 0x03030303u) << 4));
                wBa[rr] = q6_signed4(((u.x >> 4) & 0x0f0f0f0fu) | (((h.x >> shB) & 0x03030303u) << 4));
                wBb[rr] = q6_signed4(((u.y >> 4) & 0x0f0f0f0fu) | (((h.y >> shB) & 0x03030303u) << 4));
            }
#pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                uint2 xvA[NB], xvB[NB];
                float xdA[NB], xdB[NB];
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const int64_t bb_idx = clamp_b(ch * NB + b);
                    xvA[b] = reinterpret_cast<const uint2 *>(xq_base[bb_idx * q8_ld + blkA].qs)[i2];
                    xvB[b] = reinterpret_cast<const uint2 *>(xq_base[bb_idx * q8_ld + blkB].qs)[i2];
                    xdA[b] = xq_base[bb_idx * q8_ld + blkA].d;
                    xdB[b] = xq_base[bb_idx * q8_ld + blkB].d;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        const int32_t dpA = __dp4a(wAa[rr], static_cast<int32_t>(xvA[b].x),
                                                   __dp4a(wAb[rr], static_cast<int32_t>(xvA[b].y), 0));
                        const int32_t dpB = __dp4a(wBa[rr], static_cast<int32_t>(xvB[b].x),
                                                   __dp4a(wBb[rr], static_cast<int32_t>(xvB[b].y), 0));
                        acc[rr][ch * NB + b] = fmaf(scA[rr] * xdA[b], static_cast<float>(dpA), acc[rr][ch * NB + b]);
                        acc[rr][ch * NB + b] = fmaf(scB[rr] * xdB[b], static_cast<float>(dpB), acc[rr][ch * NB + b]);
                    }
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
            int32_t w0a[R], w0b[R], w1a[R], w1b[R];
            float   dl[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const uint8_t * bp  = rows[rr] + sb * 136;
                const uint2     hdr = *reinterpret_cast<const uint2 *>(bp);
                const float     d   = half_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
                const uint32_t  sh  = hdr.x >> 16;
                const uint32_t  sl  = (hdr.y >> (4 * ib)) & 0xFu;
                dl[rr]  = d * static_cast<float>(static_cast<int32_t>(sl | (((sh >> (2 * ib)) & 3u) << 4)) - 32);
                const uint2 u = *reinterpret_cast<const uint2 *>(bp + 8 + 8 * sub);
                w0a[rr] = static_cast<int32_t>(fn::iq4nl::lut4_lo(u.x));
                w0b[rr] = static_cast<int32_t>(fn::iq4nl::lut4_lo(u.y));
                w1a[rr] = static_cast<int32_t>(fn::iq4nl::lut4_hi(u.x));
                w1b[rr] = static_cast<int32_t>(fn::iq4nl::lut4_hi(u.y));
            }
#pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                uint2 x0[NB], x1[NB];
                float xd[NB];
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const int64_t bb_idx = clamp_b(ch * NB + b);
                    const uint2 * xw     = reinterpret_cast<const uint2 *>(xq_base[bb_idx * q8_ld + blk].qs);
                    x0[b] = xw[i2]; x1[b] = xw[i2 + 2];
                    xd[b] = xq_base[bb_idx * q8_ld + blk].d;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        int32_t dp = __dp4a(w0a[rr], static_cast<int32_t>(x0[b].x),
                                            __dp4a(w0b[rr], static_cast<int32_t>(x0[b].y), 0));
                        dp         = __dp4a(w1a[rr], static_cast<int32_t>(x1[b].x),
                                            __dp4a(w1b[rr], static_cast<int32_t>(x1[b].y), dp));
                        acc[rr][ch * NB + b] = fmaf(dl[rr] * xd[b], static_cast<float>(dp), acc[rr][ch * NB + b]);
                    }
                }
            }
        }
    } else if constexpr (F == qfmt::iq3_s) {
        const int32_t nsb = nblk >> 3;
        const int32_t t   = lane & 7;
        for (int32_t sb = lane >> 3; sb < nsb; sb += 4) {
            const int32_t blk = sb * 8 + t;
            int32_t w[R][8];
            float   db[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const uint8_t * bp  = rows[rr] + sb * 110;
                const float     d   = half_to_f32(ld_u16(bp));
                const uint2     qs8 = ld_u64_2aligned(bp + 2 + 8 * t);
                const uint32_t  qh  = bp[66 + t];
                const uint32_t  sg  = ld_u32_2aligned(bp + 74 + 4 * t);
                const uint32_t  sc  = (bp[106 + (t >> 1)] >> (4 * (t & 1))) & 0xFu;
                db[rr]              = d * static_cast<float>(1 + 2 * static_cast<int32_t>(sc));
#pragma unroll
                for (int k = 0; k < 8; ++k) w[rr][k] = iq3s_word(gtab, qs8, qh, sg, k);
            }
#pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                uint4 xa[NB], xb[NB];
                float xd[NB];
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const int64_t bb_idx = clamp_b(ch * NB + b);
                    const uint2 * xw     = reinterpret_cast<const uint2 *>(xq_base[bb_idx * q8_ld + blk].qs);
                    xa[b] = make_uint4(xw[0].x, xw[0].y, xw[1].x, xw[1].y);
                    xb[b] = make_uint4(xw[2].x, xw[2].y, xw[3].x, xw[3].y);
                    xd[b] = xq_base[bb_idx * q8_ld + blk].d;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        int32_t dp = __dp4a(w[rr][0], static_cast<int32_t>(xa[b].x), 0);
                        dp = __dp4a(w[rr][1], static_cast<int32_t>(xa[b].y), dp);
                        dp = __dp4a(w[rr][2], static_cast<int32_t>(xa[b].z), dp);
                        dp = __dp4a(w[rr][3], static_cast<int32_t>(xa[b].w), dp);
                        dp = __dp4a(w[rr][4], static_cast<int32_t>(xb[b].x), dp);
                        dp = __dp4a(w[rr][5], static_cast<int32_t>(xb[b].y), dp);
                        dp = __dp4a(w[rr][6], static_cast<int32_t>(xb[b].z), dp);
                        dp = __dp4a(w[rr][7], static_cast<int32_t>(xb[b].w), dp);
                        acc[rr][ch * NB + b] = fmaf(db[rr] * xd[b], static_cast<float>(dp), acc[rr][ch * NB + b]);
                    }
                }
            }
        }
    } else if constexpr (F == qfmt::q8_0) {
        const int32_t i2 = lane & 3;
        for (int32_t blk = lane >> 2; blk < nblk; blk += 8) {
            uint2 w[R];
            float dw[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const uint8_t * bp = rows[rr] + blk * 34;
                dw[rr] = half_to_f32(ld_u16(bp));
                w[rr]  = ld_u64_2aligned(bp + 2 + 8 * i2);
            }
#pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                uint2 xv[NB];
                float xd[NB];
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const int64_t bb_idx = clamp_b(ch * NB + b);
                    xv[b] = reinterpret_cast<const uint2 *>(xq_base[bb_idx * q8_ld + blk].qs)[i2];
                    xd[b] = xq_base[bb_idx * q8_ld + blk].d;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        const int32_t dp = __dp4a(static_cast<int32_t>(w[rr].x), static_cast<int32_t>(xv[b].x),
                                                  __dp4a(static_cast<int32_t>(w[rr].y), static_cast<int32_t>(xv[b].y), 0));
                        acc[rr][ch * NB + b] = fmaf(dw[rr] * xd[b], static_cast<float>(dp), acc[rr][ch * NB + b]);
                    }
                }
            }
        }
    } else if constexpr (F == qfmt::q4_0 || F == qfmt::iq4_nl || F == qfmt::q4_1) {
        constexpr int32_t bsz = (F == qfmt::q4_1) ? 20 : 18;
        constexpr int32_t qoff = (F == qfmt::q4_1) ? 4 : 2;
        const int32_t     i2   = lane & 1;
        for (int32_t blk = lane >> 1; blk < nblk; blk += 16) {
            int32_t w0a[R], w0b[R], w1a[R], w1b[R];
            float   dw[R], dm[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const uint8_t * bp = rows[rr] + blk * bsz;
                dw[rr] = half_to_f32(ld_u16(bp));
                dm[rr] = (F == qfmt::q4_1) ? half_to_f32(ld_u16(bp + 2)) : -8.0f * dw[rr];
                const uint2 u = ld_u64_2aligned(bp + qoff + 8 * i2);
                if constexpr (F == qfmt::iq4_nl) {
                    w0a[rr] = static_cast<int32_t>(fn::iq4nl::lut4_lo(u.x));
                    w0b[rr] = static_cast<int32_t>(fn::iq4nl::lut4_lo(u.y));
                    w1a[rr] = static_cast<int32_t>(fn::iq4nl::lut4_hi(u.x));
                    w1b[rr] = static_cast<int32_t>(fn::iq4nl::lut4_hi(u.y));
                } else {
                    w0a[rr] = static_cast<int32_t>(u.x & 0x0f0f0f0fu);
                    w0b[rr] = static_cast<int32_t>(u.y & 0x0f0f0f0fu);
                    w1a[rr] = static_cast<int32_t>((u.x >> 4) & 0x0f0f0f0fu);
                    w1b[rr] = static_cast<int32_t>((u.y >> 4) & 0x0f0f0f0fu);
                }
            }
#pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                uint2 x0[NB], x1[NB];
                float xd[NB], xs[NB];
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const int64_t bb_idx = clamp_b(ch * NB + b);
                    const uint2 * xw     = reinterpret_cast<const uint2 *>(xq_base[bb_idx * q8_ld + blk].qs);
                    x0[b] = xw[i2]; x1[b] = xw[i2 + 2];
                    xd[b] = xq_base[bb_idx * q8_ld + blk].d;
                    xs[b] = xq_base[bb_idx * q8_ld + blk].s;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        int32_t dp = __dp4a(w0a[rr], static_cast<int32_t>(x0[b].x),
                                            __dp4a(w0b[rr], static_cast<int32_t>(x0[b].y), 0));
                        dp         = __dp4a(w1a[rr], static_cast<int32_t>(x1[b].x),
                                            __dp4a(w1b[rr], static_cast<int32_t>(x1[b].y), dp));
                        float a    = fmaf(dw[rr] * xd[b], static_cast<float>(dp), acc[rr][ch * NB + b]);
                        if constexpr (F == qfmt::q4_0 || F == qfmt::q4_1) {
                            if (i2 == 0) a = fmaf(dm[rr], xs[b], a);
                        }
                        acc[rr][ch * NB + b] = a;
                    }
                }
            }
        }
    } else {
        // F32 / F16 / BF16 over F32 activations
        const int32_t k4 = K >> 2;
        for (int32_t idx = lane; idx < k4; idx += 32) {
            float4 w[R];
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                if constexpr (F == qfmt::f32) {
                    w[rr] = reinterpret_cast<const float4 *>(rows[rr])[idx];
                } else {
                    const uint2 u = reinterpret_cast<const uint2 *>(rows[rr])[idx];
                    if constexpr (F == qfmt::f16) {
                        w[rr] = make_float4(half_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)),
                                            half_to_f32(static_cast<uint16_t>(u.x >> 16)),
                                            half_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)),
                                            half_to_f32(static_cast<uint16_t>(u.y >> 16)));
                    } else {
                        w[rr] = make_float4(bf16_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)),
                                            bf16_to_f32(static_cast<uint16_t>(u.x >> 16)),
                                            bf16_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)),
                                            bf16_to_f32(static_cast<uint16_t>(u.y >> 16)));
                    }
                }
            }
#pragma unroll
            for (int ch = 0; ch < CHUNKS; ++ch) {
                float4 xv[NB];
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    const int64_t bb_idx = clamp_b(ch * NB + b);
                    xv[b] = reinterpret_cast<const float4 *>(x_base + bb_idx * ldx)[idx];
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) break;
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        acc[rr][ch * NB + b] = fmaf(w[rr].x, xv[b].x,
                                               fmaf(w[rr].y, xv[b].y,
                                               fmaf(w[rr].z, xv[b].z,
                                               fmaf(w[rr].w, xv[b].w, acc[rr][ch * NB + b]))));
                    }
                }
            }
        }
    }
}

// ---- Dense GEMV kernel (4 warps x 2 rows per CTA, B = 1..16) ----

template <qfmt F, int NB, int CHUNKS, int R = 2>
__global__ __launch_bounds__(128) void gemv_kernel(qmat w, const float * __restrict__ x, int32_t ldx,
                                                   const q8a_blk * __restrict__ xq, int32_t q8_ld,
                                                   float * __restrict__ y, int32_t ldy, int32_t nb) {
    __shared__ uint32_t s_grid[F == qfmt::iq3_s ? 512 : 1];
    const uint32_t *    gtab = grid_lds<F>::load(w.aux, s_grid);

    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r0   = (static_cast<int32_t>(blockIdx.x) * 4 + warp) * R;
    if (r0 >= w.rows) return;

    const int32_t   n_valid = min(R, w.rows - r0);
    const uint8_t * rows[R];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        rows[rr] = w.data + static_cast<int64_t>(min(r0 + rr, w.rows - 1)) * w.row_bytes;
    }

    float acc[R][CHUNKS * NB];
#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
#pragma unroll
        for (int b = 0; b < CHUNKS * NB; ++b) acc[rr][b] = 0.0f;
    }

    dot_rows<F, NB, R, CHUNKS>(rows, n_valid, w.cols, x, ldx, xq, q8_ld, nb, lane, gtab, acc);

#pragma unroll
    for (int rr = 0; rr < R; ++rr) {
        if (rr >= n_valid) break;
#pragma unroll
        for (int b = 0; b < CHUNKS * NB; ++b) {
            const float v = warp_sum(acc[rr][b]);
            if (lane == 0 && b < nb) {
                y[static_cast<int64_t>(b) * ldy + (r0 + rr)] = v;
            }
        }
    }
}

// Generic fallback GEMV for rare quant formats (Q2_K, Q3_K, Q5_0, Q5_1, Q2_0, IQ2_*, IQ3_XXS)
__global__ __launch_bounds__(128) void gemv_generic_kernel(qmat w, const float * __restrict__ x, int32_t ldx,
                                                           float * __restrict__ y, int32_t ldy, int32_t nb) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r    = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    if (r >= w.rows) return;
    const uint8_t * row = w.data + static_cast<int64_t>(r) * w.row_bytes;
    float           acc[k_max_b];
#pragma unroll
    for (int b = 0; b < k_max_b; ++b) acc[b] = 0.0f;
    for (int32_t k = lane; k < w.cols; k += 32) {
        const float wv = decode_elem(row, w.fmt, k, w.aux);
        for (int32_t b = 0; b < nb; ++b) {
            acc[b] = fmaf(wv, x[static_cast<int64_t>(b) * ldx + k], acc[b]);
        }
    }
    for (int32_t b = 0; b < nb; ++b) {
        const float v = warp_sum(acc[b]);
        if (lane == 0) y[static_cast<int64_t>(b) * ldy + r] = v;
    }
}

// ---- Fused SwiGLU GEMV kernel (gate + up -> silu(g)*u -> optional q8a_blk) ----

template <qfmt F, int NB, int CHUNKS>
__global__ __launch_bounds__(128) void gemv_swiglu_kernel(qmat wg, qmat wu, const float * __restrict__ x, int32_t ldx,
                                                          const q8a_blk * __restrict__ xq, int32_t q8_ld,
                                                          float * __restrict__ out_f32, q8a_blk * __restrict__ out_q8,
                                                          int32_t nb) {
    __shared__ uint32_t s_grid[F == qfmt::iq3_s ? 512 : 1];
    const uint32_t *    gtab = grid_lds<F>::load(wg.aux, s_grid);

    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r    = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    if (r >= wg.rows) return;

    const uint8_t * rows[2] = {
        wg.data + static_cast<int64_t>(r) * wg.row_bytes,
        wu.data + static_cast<int64_t>(r) * wu.row_bytes,
    };
    float acc[2][CHUNKS * NB];
#pragma unroll
    for (int b = 0; b < CHUNKS * NB; ++b) {
        acc[0][b] = 0.0f;
        acc[1][b] = 0.0f;
    }

    dot_rows<F, NB, 2, CHUNKS>(rows, 2, wg.cols, x, ldx, xq, q8_ld, nb, lane, gtab, acc);

#pragma unroll
    for (int b = 0; b < CHUNKS * NB; ++b) {
        const float g = warp_sum(acc[0][b]);
        const float u = warp_sum(acc[1][b]);
        if (lane == 0 && b < nb) {
            out_f32[static_cast<int64_t>(b) * wg.rows + r] = silu_f(g) * u;
        }
    }
    (void) out_q8; // quantized in a clean coalesced pass right after (or fused per-32 rows)
}

// ---- Fast 8-warp x 2-row LDS-staged Q4_K GEMV & SwiGLU kernels for B = 5..16 ----
// Stages 2 superblocks (512 elems = 16 q8a_blk / token) into 10 KB LDS shared by 16 output rows (8 pairs).
// Cuts activation L1/L2 traffic 16x and LDS reads 2x vs R=1, with branchless min-term accumulation.

template <int MAXB>
__global__ __launch_bounds__(256) void gemv_q4k_lds_kernel(qmat w, const q8a_blk * __restrict__ xq_base,
                                                           int32_t q8_ld, float * __restrict__ y,
                                                           int32_t ldy, int32_t nb) {
    __shared__ uint2 s_qs[MAXB][16][4];
    __shared__ float s_d[MAXB][16];
    __shared__ float s_s[MAXB][16];

    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t r0    = (static_cast<int32_t>(blockIdx.x) * 8 + warp) * 2;
    const bool    v0    = (r0 < w.rows);
    const bool    v1    = (r0 + 1 < w.rows);
    const uint8_t * row0 = v0 ? (w.data + static_cast<int64_t>(r0) * w.row_bytes) : nullptr;
    const uint8_t * row1 = v1 ? (w.data + static_cast<int64_t>(r0 + 1) * w.row_bytes) : row0;

    const int32_t nsb   = w.cols >> 8;
    const int32_t sub   = lane & 15;
    const int32_t chunk = sub >> 2;
    const int32_t i2    = sub & 3;
    const int32_t sh0   = 2 * chunk;
    const int32_t sh1   = 2 * chunk + 1;
    const int32_t half  = lane >> 4;
    const int32_t kb0   = (half << 3) + sh0;
    const float   m_w   = (i2 == 0) ? -1.0f : 0.0f;

    float acc0[MAXB], acc1[MAXB];
#pragma unroll
    for (int b = 0; b < MAXB; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }

    for (int32_t sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int32_t nsb_t  = min(2, nsb - sb0);
        const int32_t nblk_t = nsb_t * 8;
        const int32_t total  = nb * nblk_t;
        if (tid < total) {
            const int32_t   b  = tid / nblk_t;
            const int32_t   kb = tid - b * nblk_t;
            const q8a_blk & q  = xq_base[static_cast<int64_t>(b) * q8_ld + sb0 * 8 + kb];
            const uint2 *   qp = reinterpret_cast<const uint2 *>(q.qs);
            s_qs[b][kb][0]     = qp[0];
            s_qs[b][kb][1]     = qp[1];
            s_qs[b][kb][2]     = qp[2];
            s_qs[b][kb][3]     = qp[3];
            s_d[b][kb]         = q.d;
            s_s[b][kb]         = q.s;
        }
        __syncthreads();

        const int32_t sb = sb0 + half;
        if (v0 && sb < nsb) {
            const uint8_t * bp0  = row0 + sb * 144;
            const uint4     h0   = *reinterpret_cast<const uint4 *>(bp0);
            const float     d0   = half_to_f32(static_cast<uint16_t>(h0.x & 0xFFFFu));
            const float     dm0r = half_to_f32(static_cast<uint16_t>(h0.x >> 16)) * m_w;
            uint32_t        s0a, m0a, s1a, m1a;
            decode_k4_scales_pair(h0.y, h0.z, h0.w, chunk, sh0, sh1, s0a, m0a, s1a, m1a);
            const float   ds0a = d0 * static_cast<float>(s0a), dm0a = dm0r * static_cast<float>(m0a);
            const float   ds1a = d0 * static_cast<float>(s1a), dm1a = dm0r * static_cast<float>(m1a);
            const uint2   u0   = *reinterpret_cast<const uint2 *>(bp0 + 16 + 8 * sub);
            const int32_t w0aa = static_cast<int32_t>(u0.x & 0x0f0f0f0fu);
            const int32_t w0ba = static_cast<int32_t>(u0.y & 0x0f0f0f0fu);
            const int32_t w1aa = static_cast<int32_t>((u0.x >> 4) & 0x0f0f0f0fu);
            const int32_t w1ba = static_cast<int32_t>((u0.y >> 4) & 0x0f0f0f0fu);

            const uint8_t * bp1  = row1 + sb * 144;
            const uint4     h1   = *reinterpret_cast<const uint4 *>(bp1);
            const float     d1   = half_to_f32(static_cast<uint16_t>(h1.x & 0xFFFFu));
            const float     dm1r = half_to_f32(static_cast<uint16_t>(h1.x >> 16)) * m_w;
            uint32_t        s0b, m0b, s1b, m1b;
            decode_k4_scales_pair(h1.y, h1.z, h1.w, chunk, sh0, sh1, s0b, m0b, s1b, m1b);
            const float   ds0b = d1 * static_cast<float>(s0b), dm0b = dm1r * static_cast<float>(m0b);
            const float   ds1b = d1 * static_cast<float>(s1b), dm1b = dm1r * static_cast<float>(m1b);
            const uint2   u1   = *reinterpret_cast<const uint2 *>(bp1 + 16 + 8 * sub);
            const int32_t w0ab = static_cast<int32_t>(u1.x & 0x0f0f0f0fu);
            const int32_t w0bb = static_cast<int32_t>(u1.y & 0x0f0f0f0fu);
            const int32_t w1ab = static_cast<int32_t>((u1.x >> 4) & 0x0f0f0f0fu);
            const int32_t w1bb = static_cast<int32_t>((u1.y >> 4) & 0x0f0f0f0fu);

#pragma unroll
            for (int b = 0; b < MAXB; ++b) {
                const int32_t bb  = b < nb ? b : (nb - 1);
                const uint2   xv0 = s_qs[bb][kb0][i2];
                const uint2   xv1 = s_qs[bb][kb0 + 1][i2];
                const float   xd0 = s_d[bb][kb0];
                const float   xd1 = s_d[bb][kb0 + 1];
                const float   xs0 = s_s[bb][kb0];
                const float   xs1 = s_s[bb][kb0 + 1];
                const int32_t d0a = __dp4a(w0aa, static_cast<int32_t>(xv0.x), __dp4a(w0ba, static_cast<int32_t>(xv0.y), 0));
                const int32_t d1a = __dp4a(w1aa, static_cast<int32_t>(xv1.x), __dp4a(w1ba, static_cast<int32_t>(xv1.y), 0));
                const int32_t d0b = __dp4a(w0ab, static_cast<int32_t>(xv0.x), __dp4a(w0bb, static_cast<int32_t>(xv0.y), 0));
                const int32_t d1b = __dp4a(w1ab, static_cast<int32_t>(xv1.x), __dp4a(w1bb, static_cast<int32_t>(xv1.y), 0));
                float         a0  = fmaf(ds0a * xd0, static_cast<float>(d0a), acc0[b]);
                a0                = fmaf(ds1a * xd1, static_cast<float>(d1a), a0);
                a0                = fmaf(dm1a, xs1, fmaf(dm0a, xs0, a0));
                acc0[b]           = a0;
                float         a1  = fmaf(ds0b * xd0, static_cast<float>(d0b), acc1[b]);
                a1                = fmaf(ds1b * xd1, static_cast<float>(d1b), a1);
                a1                = fmaf(dm1b, xs1, fmaf(dm0b, xs0, a1));
                acc1[b]           = a1;
            }
        }
        __syncthreads();
    }

    if (v0) {
#pragma unroll
        for (int b = 0; b < MAXB; ++b) {
            const float o0 = warp_sum(acc0[b]);
            const float o1 = warp_sum(acc1[b]);
            if (lane == 0 && b < nb) {
                y[static_cast<int64_t>(b) * ldy + r0] = o0;
                if (v1) y[static_cast<int64_t>(b) * ldy + r0 + 1] = o1;
            }
        }
    }
}

template <int MAXB>
__global__ __launch_bounds__(256) void gemv_swiglu_q4k_lds_kernel(qmat wg, qmat wu,
                                                                  const q8a_blk * __restrict__ xq_base,
                                                                  int32_t q8_ld, float * __restrict__ out_f32,
                                                                  int32_t nb) {
    __shared__ uint2 s_qs[MAXB][16][4];
    __shared__ float s_d[MAXB][16];
    __shared__ float s_s[MAXB][16];

    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t r     = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    const bool    valid = (r < wg.rows);
    const uint8_t * rg  = valid ? (wg.data + static_cast<int64_t>(r) * wg.row_bytes) : nullptr;
    const uint8_t * ru  = valid ? (wu.data + static_cast<int64_t>(r) * wu.row_bytes) : nullptr;

    const int32_t nsb   = wg.cols >> 8;
    const int32_t sub   = lane & 15;
    const int32_t chunk = sub >> 2;
    const int32_t i2    = sub & 3;
    const int32_t sh0   = 2 * chunk;
    const int32_t sh1   = 2 * chunk + 1;
    const int32_t half  = lane >> 4;
    const int32_t kb0   = (half << 3) + sh0;
    const float   m_w   = (i2 == 0) ? -1.0f : 0.0f;

    float acc_g[MAXB], acc_u[MAXB];
#pragma unroll
    for (int b = 0; b < MAXB; ++b) {
        acc_g[b] = 0.0f;
        acc_u[b] = 0.0f;
    }

    for (int32_t sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int32_t nsb_t  = min(2, nsb - sb0);
        const int32_t nblk_t = nsb_t * 8;
        const int32_t total  = nb * nblk_t;
        if (tid < total) {
            const int32_t   b  = tid / nblk_t;
            const int32_t   kb = tid - b * nblk_t;
            const q8a_blk & q  = xq_base[static_cast<int64_t>(b) * q8_ld + sb0 * 8 + kb];
            const uint2 *   qp = reinterpret_cast<const uint2 *>(q.qs);
            s_qs[b][kb][0]     = qp[0];
            s_qs[b][kb][1]     = qp[1];
            s_qs[b][kb][2]     = qp[2];
            s_qs[b][kb][3]     = qp[3];
            s_d[b][kb]         = q.d;
            s_s[b][kb]         = q.s;
        }
        __syncthreads();

        const int32_t sb = sb0 + half;
        if (valid && sb < nsb) {
            const uint8_t * bpg  = rg + sb * 144;
            const uint4     hg   = *reinterpret_cast<const uint4 *>(bpg);
            const float     dg   = half_to_f32(static_cast<uint16_t>(hg.x & 0xFFFFu));
            const float     dmg  = half_to_f32(static_cast<uint16_t>(hg.x >> 16)) * m_w;
            uint32_t        s0g, m0g, s1g, m1g;
            decode_k4_scales_pair(hg.y, hg.z, hg.w, chunk, sh0, sh1, s0g, m0g, s1g, m1g);
            const float   ds0g = dg * static_cast<float>(s0g), dm0g = dmg * static_cast<float>(m0g);
            const float   ds1g = dg * static_cast<float>(s1g), dm1g = dmg * static_cast<float>(m1g);
            const uint2   ug   = *reinterpret_cast<const uint2 *>(bpg + 16 + 8 * sub);
            const int32_t w0ag = static_cast<int32_t>(ug.x & 0x0f0f0f0fu);
            const int32_t w0bg = static_cast<int32_t>(ug.y & 0x0f0f0f0fu);
            const int32_t w1ag = static_cast<int32_t>((ug.x >> 4) & 0x0f0f0f0fu);
            const int32_t w1bg = static_cast<int32_t>((ug.y >> 4) & 0x0f0f0f0fu);

            const uint8_t * bpu  = ru + sb * 144;
            const uint4     hu   = *reinterpret_cast<const uint4 *>(bpu);
            const float     du   = half_to_f32(static_cast<uint16_t>(hu.x & 0xFFFFu));
            const float     dmu  = half_to_f32(static_cast<uint16_t>(hu.x >> 16)) * m_w;
            uint32_t        s0u, m0u, s1u, m1u;
            decode_k4_scales_pair(hu.y, hu.z, hu.w, chunk, sh0, sh1, s0u, m0u, s1u, m1u);
            const float   ds0u = du * static_cast<float>(s0u), dm0u = dmu * static_cast<float>(m0u);
            const float   ds1u = du * static_cast<float>(s1u), dm1u = dmu * static_cast<float>(m1u);
            const uint2   uu   = *reinterpret_cast<const uint2 *>(bpu + 16 + 8 * sub);
            const int32_t w0au = static_cast<int32_t>(uu.x & 0x0f0f0f0fu);
            const int32_t w0bu = static_cast<int32_t>(uu.y & 0x0f0f0f0fu);
            const int32_t w1au = static_cast<int32_t>((uu.x >> 4) & 0x0f0f0f0fu);
            const int32_t w1bu = static_cast<int32_t>((uu.y >> 4) & 0x0f0f0f0fu);

#pragma unroll
            for (int b = 0; b < MAXB; ++b) {
                const int32_t bb  = b < nb ? b : (nb - 1);
                const uint2   xv0 = s_qs[bb][kb0][i2];
                const uint2   xv1 = s_qs[bb][kb0 + 1][i2];
                const float   xd0 = s_d[bb][kb0];
                const float   xd1 = s_d[bb][kb0 + 1];
                const float   xs0 = s_s[bb][kb0];
                const float   xs1 = s_s[bb][kb0 + 1];
                const int32_t d0g = __dp4a(w0ag, static_cast<int32_t>(xv0.x), __dp4a(w0bg, static_cast<int32_t>(xv0.y), 0));
                const int32_t d1g = __dp4a(w1ag, static_cast<int32_t>(xv1.x), __dp4a(w1bg, static_cast<int32_t>(xv1.y), 0));
                const int32_t d0u = __dp4a(w0au, static_cast<int32_t>(xv0.x), __dp4a(w0bu, static_cast<int32_t>(xv0.y), 0));
                const int32_t d1u = __dp4a(w1au, static_cast<int32_t>(xv1.x), __dp4a(w1bu, static_cast<int32_t>(xv1.y), 0));
                float         ag  = fmaf(ds0g * xd0, static_cast<float>(d0g), acc_g[b]);
                ag                = fmaf(ds1g * xd1, static_cast<float>(d1g), ag);
                acc_g[b]          = fmaf(dm1g, xs1, fmaf(dm0g, xs0, ag));
                float         au  = fmaf(ds0u * xd0, static_cast<float>(d0u), acc_u[b]);
                au                = fmaf(ds1u * xd1, static_cast<float>(d1u), au);
                acc_u[b]          = fmaf(dm1u, xs1, fmaf(dm0u, xs0, au));
            }
        }
        __syncthreads();
    }

    if (valid) {
#pragma unroll
        for (int b = 0; b < MAXB; ++b) {
            const float g = warp_sum(acc_g[b]);
            const float u = warp_sum(acc_u[b]);
            if (lane == 0 && b < nb) {
                out_f32[static_cast<int64_t>(b) * wg.rows + r] = silu_f(g) * u;
            }
        }
    }
}

// ---- Q8_1 Activation Quantizer (one warp per 32-element block) ----

__global__ __launch_bounds__(256) void quantize_q8_kernel(const float * __restrict__ x, int32_t ldx,
                                                          q8a_blk * __restrict__ out, int32_t B, int32_t K) {
    const int32_t nblk_row = K >> 5;
    const int32_t gblk     = static_cast<int32_t>(blockIdx.x) * 8 + static_cast<int32_t>(threadIdx.x >> 5);
    if (gblk >= B * nblk_row) return;
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t b    = gblk / nblk_row;
    const int32_t blk  = gblk % nblk_row;
    const float   v    = x[static_cast<int64_t>(b) * ldx + blk * 32 + lane];
    const float   amax = warp_max(fabsf(v));
    const float   d    = amax / 127.0f;
    const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int32_t q    = max(-127, min(127, __float2int_rn(v * inv)));
    const float   qs   = warp_sum(static_cast<float>(q));
    q8a_blk *     dst  = out + static_cast<int64_t>(b) * nblk_row + blk;
    dst->qs[lane]      = static_cast<int8_t>(q);
    if (lane == 0) {
        dst->d = d;
        dst->s = d * qs;
    }
}

// ---- Sharded Embedding Gather ----

__global__ __launch_bounds__(256) void embed_rows_kernel(qmat table, int32_t vocab_off, const int32_t * d_tok,
                                                         int32_t B, float * out, int32_t ldo) {
    const int32_t b   = static_cast<int32_t>(blockIdx.y);
    const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (b >= B || col >= table.cols) return;
    const int32_t tok = d_tok[b] - vocab_off;
    float         v   = 0.0f;
    if (tok >= 0 && tok < table.rows) {
        v = decode_elem(table.data + static_cast<int64_t>(tok) * table.row_bytes, table.fmt, col, table.aux);
    }
    out[static_cast<int64_t>(b) * ldo + col] = v;
}

// ---- Standalone RMSNorm + optional Q8 quant ----

__global__ __launch_bounds__(256) void rms_norm_kernel(const float * __restrict__ x, const float * __restrict__ w,
                                                       float * __restrict__ out_f32, q8a_blk * __restrict__ out_q8,
                                                       int32_t D, float eps) {
    __shared__ float s_red[32];
    const int32_t    b    = static_cast<int32_t>(blockIdx.x);
    const int32_t    tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t    D4   = D >> 2;
    const float4 *   xr   = reinterpret_cast<const float4 *>(x + static_cast<int64_t>(b) * D);
    float            ss   = 0.0f;
    for (int32_t i4 = tid; i4 < D4; i4 += 256) {
        const float4 v = xr[i4];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float r = rsqrtf(block_sum(ss, s_red) / static_cast<float>(D) + eps);
    for (int32_t i4 = tid; i4 < D4; i4 += 256) {
        const float4 v = xr[i4];
        float4       o;
        if (w != nullptr) {
            const float4 ww = reinterpret_cast<const float4 *>(w)[i4];
            o = make_float4(v.x * r * ww.x, v.y * r * ww.y, v.z * r * ww.z, v.w * r * ww.w);
        } else {
            o = make_float4(v.x * r, v.y * r, v.z * r, v.w * r);
        }
        if (out_f32 != nullptr) {
            reinterpret_cast<float4 *>(out_f32 + static_cast<int64_t>(b) * D)[i4] = o;
        }
        if (out_q8 != nullptr) {
            const float   amax = group8_max(fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))));
            const float   d    = amax / 127.0f;
            const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
            const int32_t q0   = max(-127, min(127, __float2int_rn(o.x * inv)));
            const int32_t q1   = max(-127, min(127, __float2int_rn(o.y * inv)));
            const int32_t q2   = max(-127, min(127, __float2int_rn(o.z * inv)));
            const int32_t q3   = max(-127, min(127, __float2int_rn(o.w * inv)));
            const float   qs   = group8_sum(static_cast<float>(q0 + q1 + q2 + q3));
            q8a_blk *     qb   = out_q8 + static_cast<int64_t>(b) * (D >> 5) + (i4 >> 3);
            reinterpret_cast<uint32_t *>(qb->qs)[i4 & 7] = pack4_i8(q0, q1, q2, q3);
            if ((i4 & 7) == 0) {
                qb->d = d;
                qb->s = d * qs;
            }
        }
    }
}

// ---- Fused TP All-Reduce + Dual-Epsilon Sandwich Norm + Residual + Next Pre-Norm ----
// k_red_threads = 256, k_red_v4 = 7 covers D = 6656 (7 * 256 * 4 = 7168) in ONE batched P2P round trip!

constexpr int32_t k_red_threads = 256;

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float f4_sq(float4 a) {
    return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
}

__device__ __forceinline__ float4 f4_scale_w(float4 v, float r, const float * w, int32_t idx) {
    if (w == nullptr) return make_float4(v.x * r, v.y * r, v.z * r, v.w * r);
    const float4 ww = *reinterpret_cast<const float4 *>(w + idx);
    return make_float4(v.x * r * ww.x, v.y * r * ww.y, v.z * r * ww.z, v.w * r * ww.w);
}

template <int k_red_v4>
__global__ __launch_bounds__(k_red_threads) void fused_reduce_kernel(p2p_card p2p, int32_t use_p2p,
                                                                     reduce_args a, int32_t B) {
    __shared__ float    s_red[32];
    __shared__ uint32_t s_seq;
    const int32_t       tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t       blk  = static_cast<int32_t>(blockIdx.x);
    const int32_t       nblk = static_cast<int32_t>(gridDim.x);
    const int32_t       D    = a.D;
    const int32_t       D4   = D >> 2;
    if (blk >= B) return;

    // Hybrid P2P protocol (PUSH flags -> zero PCIe spin-poll traffic; batched PULL data):
    //   1. Poll LOCAL flag_loc[blk].ack >= seq - 2 (zero PCIe traffic)
    //   2. Write local_in -> LOCAL send_buf + slot (glc/slc/dlc coherent to local GDDR6)
    //   3. Fence + PUSH seq -> peer's flag_rem[blk].ready (single 4-byte posted PCIe write)
    //   4. Poll LOCAL flag_loc[blk].ready >= seq (zero PCIe traffic)
    //   5. Batched coherent read of peer's peer_buf + slot via load_f4_batch<k_red_v4>
    //   6. PUSH seq -> peer's flag_rem[blk].ack
    const float * peer_send = nullptr;
    if (use_p2p) {
        if (tid == 0) {
            const uint32_t seq = p2p.seq_dev[blk] + 1u;
            p2p.seq_dev[blk]   = seq;
            s_seq              = seq;
            if (seq >= 3u) {
                while (static_cast<int32_t>(p2p_load_u32(p2p.flag_loc + blk * k_flag_stride + 1) - (seq - 2u)) < 0) {
#ifdef FNFL_HIP
                    __builtin_amdgcn_s_sleep(1);
#endif
                }
#ifndef FNFL_HIP
                __threadfence_system();
#endif
            }
        }
        __syncthreads();
        const uint32_t seq     = s_seq;
        const int64_t  slot    = static_cast<int64_t>(seq & 1u) * p2p.slot_stride;
        float *        my_send = p2p.send_buf + slot;
        peer_send              = p2p.peer_buf + slot;
        for (int32_t b = blk; b < B; b += nblk) {
            const float4 * src = reinterpret_cast<const float4 *>(a.local_in + static_cast<int64_t>(b) * D);
            float4 *       dst = reinterpret_cast<float4 *>(my_send + static_cast<int64_t>(b) * D);
            for (int32_t i4 = tid; i4 < D4; i4 += k_red_threads) {
                p2p_store_f4(dst + i4, src[i4]);
            }
        }
#ifdef FNFL_HIP
        fnfl_hip_store_fence();
#endif
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            p2p_store_u32(p2p.flag_rem + blk * k_flag_stride, seq);
            while (static_cast<int32_t>(p2p_load_u32(p2p.flag_loc + blk * k_flag_stride) - seq) < 0) {
#ifdef FNFL_HIP
                __builtin_amdgcn_s_sleep(1);
#endif
            }
#ifndef FNFL_HIP
            __threadfence_system();
#endif
        }
        __syncthreads();
    }

    const float inv_d = 1.0f / static_cast<float>(D);
    for (int32_t b = blk; b < B; b += nblk) {
        const float4 * loc_r = reinterpret_cast<const float4 *>(a.local_in + static_cast<int64_t>(b) * D);
        float4         pv[k_red_v4];
        if (use_p2p) {
            const float4 * pbase = reinterpret_cast<const float4 *>(peer_send + static_cast<int64_t>(b) * D);
            const float4 * ptrs[k_red_v4];
#pragma unroll
            for (int j = 0; j < k_red_v4; ++j) {
                const int32_t i4 = j * k_red_threads + tid;
                ptrs[j]          = pbase + (i4 < D4 ? i4 : 0);
            }
            fn::p2p::load_f4_batch<k_red_v4>(ptrs, pv);
        }

        float4 y[k_red_v4];
        float  ss_post = 0.0f;
#pragma unroll
        for (int j = 0; j < k_red_v4; ++j) {
            const int32_t i4 = j * k_red_threads + tid;
            if (i4 < D4) {
                float4 v = loc_r[i4];
                if (use_p2p) v = f4_add(v, pv[j]);
                y[j] = v;
                ss_post += f4_sq(v);
            } else {
                y[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        if (a.do_post_norm) {
            const float r_post = rsqrtf(block_sum(ss_post, s_red) * inv_d + a.post_eps);
#pragma unroll
            for (int j = 0; j < k_red_v4; ++j) {
                const int32_t i4 = j * k_red_threads + tid;
                if (i4 < D4) {
                    y[j] = f4_scale_w(y[j], r_post, a.post_w, 4 * i4);
                }
            }
        }

        float    ss_pre = 0.0f;
        float4 * xr     = reinterpret_cast<float4 *>(a.x + static_cast<int64_t>(b) * D);
#pragma unroll
        for (int j = 0; j < k_red_v4; ++j) {
            const int32_t i4 = j * k_red_threads + tid;
            if (i4 < D4) {
                const float4 xv = a.residual ? f4_add(xr[i4], y[j]) : y[j];
                xr[i4]          = xv;
                y[j]            = xv;
                ss_pre += f4_sq(xv);
            }
        }

        if (a.out_f32 == nullptr && a.out_q8 == nullptr) continue;

        const float r_pre = rsqrtf(block_sum(ss_pre, s_red) * inv_d + a.pre_eps);
#pragma unroll
        for (int j = 0; j < k_red_v4; ++j) {
            const int32_t i4 = j * k_red_threads + tid;
            if (i4 >= D4) continue;
            const float4 o = f4_scale_w(y[j], r_pre, a.pre_w, 4 * i4);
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
                q8a_blk *     qb   = reinterpret_cast<q8a_blk *>(a.out_q8) + static_cast<int64_t>(b) * (D >> 5) + (i4 >> 3);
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
            p2p_store_u32(p2p.flag_rem + blk * k_flag_stride + 1, s_seq);
        }
    }
}

// ---- Q8_0 KV helpers (group=32, layout: [4 FP16 scales][128 int8] = 136 bytes/row) ----

__device__ __forceinline__ void kv_put_q8_128(float x, int32_t d, uint8_t * row) {
    const float    amax = warp_max(fabsf(x));
    const uint16_t sb   = f32_to_half(amax / 127.0f);
    const float    s    = half_to_f32(sb);
    const int32_t  q    = s > 0.0f ? max(-127, min(127, __float2int_rn(x / s))) : 0;
    if ((d & 31) == 0) reinterpret_cast<uint16_t *>(row)[d >> 5] = sb;
    reinterpret_cast<int8_t *>(row + 8)[d] = static_cast<int8_t>(q);
}

__device__ __forceinline__ float kv_get_q8_128(const uint8_t * row, int32_t d) {
    const float  s = half_to_f32(reinterpret_cast<const uint16_t *>(row)[d >> 5]);
    const int8_t q = reinterpret_cast<const int8_t *>(row + 8)[d];
    return static_cast<float>(q) * s;
}

// ---- Fused HD=128 QK-Norm + SWA-only Interleaved (NORM) RoPE + Hybrid KV Write ----
// Grid: (n_q + 2 * n_kv, B), Block: 128 threads (1 thread per head dim).

__device__ constexpr int32_t dev_kv_row_bytes(kv_fmt fmt, int32_t hd) {
    return fmt == kv_fmt::f16 ? hd * 2
         : fmt == kv_fmt::q8_0 ? (hd / 32) * 2 + hd
         : (hd / 32) * 2 + hd / 2;
}

template <kv_fmt FMT>
__global__ __launch_bounds__(128) void qkv_prep_kernel(prep_args a) {
    __shared__ float s_red[32];
    __shared__ float s_fwht[FMT == kv_fmt::fwht_q4 ? 128 : 1];

    const int32_t h   = static_cast<int32_t>(blockIdx.x);
    const int32_t b   = static_cast<int32_t>(blockIdx.y);
    const int32_t d   = static_cast<int32_t>(threadIdx.x); // 0..127
    const int32_t pos = (a.d_pos != nullptr ? *a.d_pos : a.host_pos) + b;
    const float * row = a.qkvg + static_cast<int64_t>(b) * a.ld;

    int32_t       kind = 0; // 0 = Q, 1 = K, 2 = V
    int32_t       hh   = h;
    const float * src;
    const float * nw = nullptr;
    if (h < a.n_q) {
        src = row + static_cast<int64_t>(h) * 128;
        nw  = a.q_norm;
    } else if (h < a.n_q + a.n_kv) {
        kind = 1;
        hh   = h - a.n_q;
        src  = row + a.k_off + static_cast<int64_t>(hh) * 128;
        nw   = a.k_norm;
    } else {
        kind = 2;
        hh   = h - a.n_q - a.n_kv;
        src  = row + a.v_off + static_cast<int64_t>(hh) * 128;
    }

    float v = src[d];

    // Q and K get per-head RMSNorm; V is NOT normalized in Muse Glimmer!
    if (kind < 2) {
        const float r = rsqrtf(block_sum(v * v, s_red) * (1.0f / 128.0f) + a.eps);
        v *= r * nw[d];

        // Interleaved (NORM) RoPE on SWA layers ONLY; Global layers are NoPE!
        if (a.has_rope) {
            const int32_t pair  = d >> 1;
            const float   theta = static_cast<float>(pos) * powf(a.freq_base, -2.0f * static_cast<float>(pair) / 128.0f);
            float         s, c;
            sincosf(theta, &s, &c);
            const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
            v = ((d & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
        }
    }

    if constexpr (FMT == kv_fmt::fwht_q4) {
        v = fn::kv::fwht_block<128>(v, d, s_fwht);
    }

    if (kind == 0) {
        a.q_out[static_cast<int64_t>(b) * a.n_q * 128 + static_cast<int64_t>(h) * 128 + d] = v;
    } else {
        const int32_t cell = a.ring ? (pos % a.cells) : pos;
        const int32_t rb   = dev_kv_row_bytes(FMT, 128);
        uint8_t *     dst  = (kind == 1 ? a.kc : a.vc) + (static_cast<int64_t>(hh) * a.cells + cell) * rb;
        if constexpr (FMT == kv_fmt::f16) {
            reinterpret_cast<uint16_t *>(dst)[d] = f32_to_half(v);
        } else if constexpr (FMT == kv_fmt::q8_0) {
            kv_put_q8_128(v, d, dst);
        } else {
            fn::kv::kv_put_elem<fn::kv::kv_q4>(v, d, dst, 128);
        }
    }
}

// ---- Grouped 16:1 GQA Split-KV Attention (HD=128, RPB=8 query rows share each 32-key KV tile!) ----
// Supports FP16 (SWA rings & Global), Q8_0 (Global), and FWHT-Q4 (Global) with cooperative tile dequant.
// Grid: (n_kv, n_split, ceil(B * gq / 8)), Block: 256 threads (8 warps = 8 query rows).

constexpr int32_t k_attn_tk  = 32; // keys per tile
constexpr int32_t k_attn_rpb = 8;  // query rows sharing one KV tile (8 warps = 256 threads)
constexpr int32_t k_attn_hd  = 128;

__device__ __forceinline__ void key_range(const attn_args & a, int32_t qp, int32_t & lo, int32_t & hi) {
    hi = qp;
    lo = a.n_swa > 0 ? max(0, qp - a.n_swa + 1) : 0;
}

#ifdef FNFL_HIP
using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
#endif

__device__ __forceinline__ float dot2_f16(uint32_t a, uint32_t b, float acc) {
#ifdef FNFL_HIP
    return __builtin_amdgcn_fdot2(*reinterpret_cast<const f16x2_t *>(&a),
                                  *reinterpret_cast<const f16x2_t *>(&b), acc, false);
#else
    const float2 fa = __half22float2(*reinterpret_cast<const __half2 *>(&a));
    const float2 fb = __half22float2(*reinterpret_cast<const __half2 *>(&b));
    return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
#endif
}

template <kv_fmt FMT, bool PREFILL>
__global__ __launch_bounds__(k_attn_rpb * 32) void attention_grouped_kernel(attn_args a, int32_t B, int32_t n_split,
                                                                            float * part, float * out) {
    // 32 keys x 128 FP16 = 8 KiB K (padded stride 65 u32 = zero LDS bank conflicts!) + 8 KiB V + 4 KiB Q
    __shared__ uint32_t s_k[k_attn_tk][k_attn_hd / 2 + 1];
    __shared__ uint16_t s_v[k_attn_tk][k_attn_hd];
    __shared__ uint32_t s_q[k_attn_rpb][k_attn_hd / 2]; // packed FP16x2 queries for fast fdot2 on HIP!

    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t warp  = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t g     = static_cast<int32_t>(blockIdx.x); // KV head
    const int32_t split = static_cast<int32_t>(blockIdx.y);
    const int32_t gq    = a.n_q / a.n_kv;
    const int32_t rows  = B * gq;
    const int32_t r0    = static_cast<int32_t>(blockIdx.z) * k_attn_rpb;
    const int32_t r1    = min(rows, r0 + k_attn_rpb) - 1;
    const int32_t pos0  = a.d_pos != nullptr ? *a.d_pos : a.host_pos;

    const int32_t r     = r0 + warp;
    const bool    valid = r < rows;
    const int32_t b     = valid ? r / gq : 0;
    const int32_t qh    = g * gq + (valid ? r % gq : 0);
    const int32_t qp    = pos0 + b;
    int32_t       lo, hi;
    key_range(a, qp, lo, hi);

    int32_t blo, bhi, tmp;
    key_range(a, pos0 + r0 / gq, blo, tmp);
    key_range(a, pos0 + r1 / gq, tmp, bhi);
    const int32_t n_keys = bhi - blo + 1;
    int32_t       s_lo = 0, s_hi = -1;
    if (n_keys > 0) {
        int32_t chunk = (n_keys + n_split - 1) / n_split;
        chunk         = (chunk + k_attn_tk - 1) / k_attn_tk * k_attn_tk;
        s_lo          = blo + split * chunk;
        s_hi          = min(bhi, s_lo + chunk - 1);
    }

    if (valid) {
        const float * q = a.q + (static_cast<int64_t>(b) * a.n_q + qh) * k_attn_hd;
        // Pack 2 FP16 pairs per lane (4 floats -> 2 uint32)
        const float4 qv = reinterpret_cast<const float4 *>(q)[lane];
        const __half2 h0 = __floats2half2_rn(qv.x * a.scale, qv.y * a.scale);
        const __half2 h1 = __floats2half2_rn(qv.z * a.scale, qv.w * a.scale);
        s_q[warp][2 * lane + 0] = *reinterpret_cast<const uint32_t *>(&h0);
        s_q[warp][2 * lane + 1] = *reinterpret_cast<const uint32_t *>(&h1);
    }

    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m = -INFINITY, l = 0.0f;

    const int64_t head_off = static_cast<int64_t>(g) * a.cells;
    const int32_t rb       = dev_kv_row_bytes(FMT, k_attn_hd);

    for (int32_t t0 = s_lo; t0 <= s_hi; t0 += k_attn_tk) {
        __syncthreads();
        // Cooperative load + single dequant of 32 keys x 128 dims across 256 threads
        if constexpr (FMT == kv_fmt::f16) {
            // 32 * 16 = 512 uint4 loads -> 2 per thread
            for (int32_t i = tid; i < k_attn_tk * 16; i += 256) {
                const int32_t kk = i >> 4;
                const int32_t gi = i & 15;
                const int32_t k  = t0 + kk;
                uint4 kv = make_uint4(0u, 0u, 0u, 0u), vv = make_uint4(0u, 0u, 0u, 0u);
                if (k <= s_hi) {
                    const int32_t cell = a.ring ? (k % a.cells) : k;
                    const int64_t off  = (head_off + cell) * 16 + gi;
                    kv = reinterpret_cast<const uint4 *>(a.kc)[off];
                    vv = reinterpret_cast<const uint4 *>(a.vc)[off];
                }
                s_k[kk][gi * 4 + 0] = kv.x;
                s_k[kk][gi * 4 + 1] = kv.y;
                s_k[kk][gi * 4 + 2] = kv.z;
                s_k[kk][gi * 4 + 3] = kv.w;
                reinterpret_cast<uint4 *>(s_v[kk])[gi] = vv;
            }
        } else {
            // 32 * 128 = 4096 elements -> 16 elements per thread (or 128 threads/row x 2 rows per step)
            for (int32_t kk = warp; kk < k_attn_tk; kk += 8) {
                const int32_t k = t0 + kk;
                if (k <= s_hi) {
                    const int32_t   cell = a.ring ? (k % a.cells) : k;
                    const uint8_t * kr   = a.kc + (head_off + cell) * rb;
                    const uint8_t * vr   = a.vc + (head_off + cell) * rb;
                    uint16_t kq[4];
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        const int32_t dd = lane * 4 + j;
                        float kv, vv;
                        if constexpr (FMT == kv_fmt::q8_0) {
                            kv = kv_get_q8_128(kr, dd);
                            vv = kv_get_q8_128(vr, dd);
                        } else {
                            kv = fn::kv::kv_get_elem<fn::kv::kv_q4>(kr, dd, k_attn_hd);
                            vv = fn::kv::kv_get_elem<fn::kv::kv_q4>(vr, dd, k_attn_hd);
                        }
                        kq[j]       = f32_to_half(kv);
                        s_v[kk][dd] = f32_to_half(vv);
                    }
                    s_k[kk][lane * 2 + 0] = static_cast<uint32_t>(kq[0]) | (static_cast<uint32_t>(kq[1]) << 16);
                    s_k[kk][lane * 2 + 1] = static_cast<uint32_t>(kq[2]) | (static_cast<uint32_t>(kq[3]) << 16);
                } else {
                    s_k[kk][lane * 2 + 0] = 0u;
                    s_k[kk][lane * 2 + 1] = 0u;
#pragma unroll
                    for (int32_t j = 0; j < 4; ++j) {
                        s_v[kk][lane * 4 + j] = 0;
                    }
                }
            }
        }
        __syncthreads();
        if (!valid) continue;

        // Each lane scores one key (lane = 0..31 = key offset kk in tile!) over all 64 FP16x2 pairs
        const int32_t key = t0 + lane;
        float         s   = -INFINITY;
        if (key >= lo && key <= hi && key <= s_hi) {
            s = 0.0f;
            const uint32_t * qw = s_q[warp];
            const uint32_t * kw = s_k[lane];
#pragma unroll 8
            for (int32_t p = 0; p < 64; ++p) {
                s = dot2_f16(qw[p], kw[p], s);
            }
        }

        const float mt = warp_max(s);
        if (mt == -INFINITY) continue;
        const float mn   = fmaxf(m, mt);
        const float corr = __expf(m - mn);
        const float p    = (s == -INFINITY) ? 0.0f : __expf(s - mn);
        l                = l * corr + warp_sum(p);
        m                = mn;
        o[0] *= corr; o[1] *= corr; o[2] *= corr; o[3] *= corr;

        // Accumulate P @ V: lane owns dims [4*lane .. 4*lane + 3] (one uint2 load per key)
        for (int32_t kk = 0; kk < k_attn_tk; ++kk) {
            const float pk = __shfl_sync(0xffffffffu, p, kk);
            if (pk == 0.0f) continue;
            const uint2   vv = reinterpret_cast<const uint2 *>(s_v[kk])[lane];
            const float2  v0 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.x));
            const float2  v1 = __half22float2(*reinterpret_cast<const __half2 *>(&vv.y));
            o[0] = fmaf(pk, v0.x, o[0]);
            o[1] = fmaf(pk, v0.y, o[1]);
            o[2] = fmaf(pk, v1.x, o[2]);
            o[3] = fmaf(pk, v1.y, o[3]);
        }
    }

    if (!valid) return;

    if constexpr (PREFILL) {
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float       v[4] = {o[0] * inv, o[1] * inv, o[2] * inv, o[3] * inv};
        if constexpr (FMT == kv_fmt::fwht_q4) {
            fn::kv::fwht_warp<4>(v, lane, true);
        }
        const float4 gv = reinterpret_cast<const float4 *>(
            a.gate + static_cast<int64_t>(b) * a.ld_gate + static_cast<int64_t>(qh) * k_attn_hd)[lane];
        v[0] *= sigmoid_f(gv.x);
        v[1] *= sigmoid_f(gv.y);
        v[2] *= sigmoid_f(gv.z);
        v[3] *= sigmoid_f(gv.w);
        reinterpret_cast<float4 *>(out + (static_cast<int64_t>(b) * a.n_q + qh) * k_attn_hd)[lane] =
            make_float4(v[0], v[1], v[2], v[3]);
    } else {
        float * dst = part + ((static_cast<int64_t>(b) * a.n_q + qh) * n_split + split) * (k_attn_hd + k_attn_part_pad);
        reinterpret_cast<float4 *>(dst)[lane] = make_float4(o[0], o[1], o[2], o[3]);
        if (lane == 0) {
            dst[k_attn_hd]     = m;
            dst[k_attn_hd + 1] = l;
        }
    }
}

// Combine split-KV partials + optional inverse FWHT-128 + fused sigmoid(gate) + Q8 quant.
// Grid: (B * n_q), Block: 128 threads (4 warps = 4 q8a_blk blocks per head).
template <bool IS_FWHT>
__global__ __launch_bounds__(128) void attention_combine_gate_kernel(const float * __restrict__ part,
                                                                     const float * __restrict__ gate, int32_t ld_gate,
                                                                     int32_t n_split, int32_t n_q,
                                                                     float * __restrict__ out_f32,
                                                                     q8a_blk * __restrict__ out_q8) {
    __shared__ float s_fwht[IS_FWHT ? 128 : 1];
    const int32_t    bh   = static_cast<int32_t>(blockIdx.x);
    const int32_t    d    = static_cast<int32_t>(threadIdx.x); // 0..127
    const int32_t    lane = d & 31;
    const int32_t    pstr = k_attn_hd + k_attn_part_pad;
    const float *    p    = part + static_cast<int64_t>(bh) * n_split * pstr;

    float M = -INFINITY;
    for (int32_t s = 0; s < n_split; ++s) {
        M = fmaxf(M, p[s * pstr + k_attn_hd]);
    }
    float acc = 0.0f, L = 0.0f;
    if (M != -INFINITY) {
        for (int32_t s = 0; s < n_split; ++s) {
            const float * ps = p + s * pstr;
            const float   ms = ps[k_attn_hd];
            if (ms == -INFINITY) continue;
            const float f = __expf(ms - M);
            acc = fmaf(f, ps[d], acc);
            L   = fmaf(f, ps[k_attn_hd + 1], L);
        }
    }
    float v = L > 0.0f ? acc / L : 0.0f;
    if constexpr (IS_FWHT) {
        v = fn::kv::fwht_block<128>(v, d, s_fwht);
    }
    const int32_t b   = bh / n_q;
    const int32_t h   = bh % n_q;
    const int64_t col = static_cast<int64_t>(h) * k_attn_hd + d;
    v *= sigmoid_f(gate[static_cast<int64_t>(b) * ld_gate + col]);

    if (out_f32 != nullptr) {
        out_f32[static_cast<int64_t>(b) * n_q * k_attn_hd + col] = v;
    }
    if (out_q8 != nullptr) {
        const float   amax = warp_max(fabsf(v));
        const float   dd   = amax / 127.0f;
        const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int32_t q    = max(-127, min(127, __float2int_rn(v * inv)));
        const float   qs   = warp_sum(static_cast<float>(q));
        q8a_blk *     qb   = out_q8 + static_cast<int64_t>(b) * (n_q * k_attn_hd / 32) + (col >> 5);
        qb->qs[lane]       = static_cast<int8_t>(q);
        if (lane == 0) {
            qb->d = dd;
            qb->s = dd * qs;
        }
    }
}

// ---- Output Head: logit_scale + tanh softcap + local argmax ----

__global__ __launch_bounds__(256) void logit_scale_softcap_argmax_kernel(float * logits, int32_t n, int32_t vocab_off,
                                                                         float logit_scale, float softcap,
                                                                         int32_t * d_id, float * d_val) {
    __shared__ float   s_v[32];
    __shared__ int32_t s_i[32];
    const int32_t      b    = static_cast<int32_t>(blockIdx.x);
    const int32_t      tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t      lane = tid & 31, warp = tid >> 5;
    float *            row  = logits + static_cast<int64_t>(b) * n;
    float              bv   = -INFINITY;
    int32_t            bi   = 0x7fffffff;
    const float        inv  = softcap > 0.0f ? 1.0f / softcap : 0.0f;
    for (int32_t i = tid; i < n; i += 256) {
        float v = row[i] * logit_scale;
        if (softcap > 0.0f) {
            v = softcap * tanhf(v * inv);
        }
        row[i] = v;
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
        bv = lane < 8 ? s_v[lane] : -INFINITY;
        bi = lane < 8 ? s_i[lane] : 0x7fffffff;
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

// 16-row TP=2 argmax exchange (32-word ping-pong slots in p2p.xbuf)
static_assert(k_max_b <= 16, "argmax_exchange: 32-word xbuf slot holds up to 16 rows");
__global__ __launch_bounds__(32) void argmax_exchange_kernel(p2p_card p2p, int32_t use_p2p, const int32_t * d_id,
                                                             const float * d_val, int32_t B, int32_t * dst) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    if (!use_p2p) {
        if (lane < B) dst[lane] = d_id[lane];
        return;
    }
    const int32_t ch  = k_ar_blocks;
    uint32_t      seq = 0;
    if (lane == 0) {
        seq             = p2p.seq_dev[ch] + 1u;
        p2p.seq_dev[ch] = seq;
        if (seq >= 3u) {
            while (static_cast<int32_t>(p2p_load_u32(p2p.flag_loc + ch * k_flag_stride + 1) - (seq - 2u)) < 0) {
#ifdef FNFL_HIP
                __builtin_amdgcn_s_sleep(1);
#endif
            }
#ifndef FNFL_HIP
            __threadfence_system();
#endif
        }
    }
    seq                   = __shfl_sync(0xffffffffu, seq, 0);
    const int32_t    slot = static_cast<int32_t>(seq & 1u) * 32;
    uint32_t *       mine = reinterpret_cast<uint32_t *>(p2p.xbuf + slot);
    const uint32_t * peer = reinterpret_cast<const uint32_t *>(p2p.peer_xbuf + slot);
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
        p2p_store_u32(p2p.flag_rem + ch * k_flag_stride, seq);
        while (static_cast<int32_t>(p2p_load_u32(p2p.flag_loc + ch * k_flag_stride) - seq) < 0) {
#ifdef FNFL_HIP
            __builtin_amdgcn_s_sleep(1);
#endif
        }
#ifndef FNFL_HIP
        __threadfence_system();
#endif
    }
    __syncthreads();
    if (lane < B) {
        const float   v0 = d_val[lane];
        const int32_t i0 = d_id[lane];
        const uint2   pw = p2p_load_u2(reinterpret_cast<const uint2 *>(peer + 2 * lane));
        const float   v1 = __uint_as_float(pw.x);
        const int32_t i1 = static_cast<int32_t>(pw.y);
        dst[lane]        = (v1 > v0 || (v1 == v0 && i1 < i0)) ? i1 : i0;
    }
    __syncthreads();
    if (lane == 0) {
        p2p_store_u32(p2p.flag_rem + ch * k_flag_stride + 1, seq);
    }
}

// ---- Prefill dequant-to-FP16 + activation FP16 cast + SwiGLU ----

__global__ __launch_bounds__(256) void dequant_to_f16_kernel(qmat w, uint16_t * __restrict__ dst) {
    const int32_t r = static_cast<int32_t>(blockIdx.y);
    const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (r >= w.rows || c >= w.cols) return;
    const float v = decode_elem(w.data + static_cast<int64_t>(r) * w.row_bytes, w.fmt, c, w.aux);
    dst[static_cast<int64_t>(r) * w.cols + c] = f32_to_half(v);
}

// Fast vectorized Q4_K -> FP16 dequant for prefill (one warp per 256-weight superblock = 8 weights/lane)
__global__ __launch_bounds__(256) void dequant_q4k_to_f16_kernel(qmat w, uint16_t * __restrict__ dst) {
    const int32_t nsb  = w.cols >> 8;
    const int32_t gsb  = static_cast<int32_t>(blockIdx.x) * 8 + static_cast<int32_t>(threadIdx.x >> 5);
    if (gsb >= w.rows * nsb) return;
    const int32_t   r     = gsb / nsb;
    const int32_t   sb    = gsb % nsb;
    const int32_t   lane  = static_cast<int32_t>(threadIdx.x & 31);
    const uint8_t * bp    = w.data + static_cast<int64_t>(r) * w.row_bytes + sb * 144;
    const uint4     hdr   = *reinterpret_cast<const uint4 *>(bp);
    const float     d     = half_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float     dmin  = half_to_f32(static_cast<uint16_t>(hdr.x >> 16));
    uint16_t *      out   = dst + static_cast<int64_t>(r) * w.cols + sb * 256;
#pragma unroll
    for (int32_t chunk = 0; chunk < 4; ++chunk) {
        const int32_t sh0 = 2 * chunk;
        const int32_t sh1 = 2 * chunk + 1;
        uint32_t      s0, m0, s1, m1;
        decode_k4_scales_pair(hdr.y, hdr.z, hdr.w, chunk, sh0, sh1, s0, m0, s1, m1);
        const float   ds0 = d * static_cast<float>(s0), dm0 = dmin * static_cast<float>(m0);
        const float   ds1 = d * static_cast<float>(s1), dm1 = dmin * static_cast<float>(m1);
        const uint8_t q   = bp[16 + 32 * chunk + lane];
        out[64 * chunk + lane]      = f32_to_half(fmaf(ds0, static_cast<float>(q & 0xF), -dm0));
        out[64 * chunk + 32 + lane] = f32_to_half(fmaf(ds1, static_cast<float>(q >> 4), -dm1));
    }
}

__global__ __launch_bounds__(256) void cast_act_to_f16_kernel(const float * __restrict__ x, int32_t ldx, int32_t K,
                                                              uint16_t * __restrict__ a_f16,
                                                              float * __restrict__ a_scale) {
    __shared__ float s_max[32];
    const int32_t    t    = static_cast<int32_t>(blockIdx.x);
    const int32_t    tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t    lane = tid & 31, warp = tid >> 5;
    const float *    row  = x + static_cast<int64_t>(t) * ldx;
    float            mx   = 0.0f;
    for (int32_t k = tid; k < K; k += 256) mx = fmaxf(mx, fabsf(row[k]));
    mx = warp_max(mx);
    if (lane == 0) s_max[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        mx = warp_max(lane < 8 ? s_max[lane] : 0.0f);
        if (lane == 0) s_max[0] = mx;
    }
    __syncthreads();
    const float row_max = s_max[0];
    const float sc      = row_max > 32768.0f ? (row_max / 32768.0f) : 1.0f;
    const float inv     = 1.0f / sc;
    if (tid == 0) a_scale[t] = sc;
    uint16_t * dst = a_f16 + static_cast<int64_t>(t) * K;
    for (int32_t k = tid; k < K; k += 256) dst[k] = f32_to_half(row[k] * inv);
}

__global__ __launch_bounds__(256) void swiglu_f32_kernel(const float * __restrict__ g, const float * __restrict__ u,
                                                         float * __restrict__ out, int32_t n) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (i < n) out[i] = silu_f(g[i]) * u[i];
}

__global__ __launch_bounds__(256) void copy_f32_kernel(float * __restrict__ dst, const float * __restrict__ src,
                                                       int32_t n) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (i < n) dst[i] = src[i];
}

// ---- Dispatch helpers ----

template <qfmt F>
void launch_gemv_fmt(const qmat & w, const float * x, int32_t ldx, const q8a_blk * xq, int32_t q8_ld,
                     float * y, int32_t ldy, int32_t B, cudaStream_t st) {
    const int32_t grid2 = (w.rows + 7) / 8; // R = 2 (8 rows / CTA)
    if constexpr (F == qfmt::q4_k) {
        if (B >= 5 && (w.cols & 255) == 0) {
            const int32_t grid16 = (w.rows + 15) / 16;
            if (B <= 8) {
                gemv_q4k_lds_kernel<8><<<grid16, 256, 0, st>>>(w, xq, q8_ld, y, ldy, B);
            } else {
                gemv_q4k_lds_kernel<16><<<grid16, 256, 0, st>>>(w, xq, q8_ld, y, ldy, B);
            }
            return;
        }
    }
    if (B == 1) {
        gemv_kernel<F, 1, 1><<<grid2, 128, 0, st>>>(w, x, ldx, xq, q8_ld, y, ldy, 1);
    } else if (B == 2) {
        gemv_kernel<F, 2, 1><<<grid2, 128, 0, st>>>(w, x, ldx, xq, q8_ld, y, ldy, 2);
    } else if (B == 3) {
        gemv_kernel<F, 3, 1><<<grid2, 128, 0, st>>>(w, x, ldx, xq, q8_ld, y, ldy, 3);
    } else if (B == 4) {
        gemv_kernel<F, 4, 1><<<grid2, 128, 0, st>>>(w, x, ldx, xq, q8_ld, y, ldy, 4);
    } else if (B <= 8) {
        gemv_kernel<F, 4, 2><<<grid2, 128, 0, st>>>(w, x, ldx, xq, q8_ld, y, ldy, B);
    } else {
        gemv_kernel<F, 4, 4><<<grid2, 128, 0, st>>>(w, x, ldx, xq, q8_ld, y, ldy, B);
    }
}

template <qfmt F>
void launch_swiglu_fmt(const qmat & wg, const qmat & wu, const float * x, int32_t ldx,
                       const q8a_blk * xq, int32_t q8_ld, float * out_f32, q8a_blk * out_q8,
                       int32_t B, cudaStream_t st) {
    if constexpr (F == qfmt::q4_k) {
        if (B >= 5 && (wg.cols & 255) == 0) {
            const int32_t grid8 = (wg.rows + 7) / 8;
            if (B <= 8) {
                gemv_swiglu_q4k_lds_kernel<8><<<grid8, 256, 0, st>>>(wg, wu, xq, q8_ld, out_f32, B);
            } else {
                gemv_swiglu_q4k_lds_kernel<16><<<grid8, 256, 0, st>>>(wg, wu, xq, q8_ld, out_f32, B);
            }
            return;
        }
    }
    const int32_t grid = (wg.rows + 3) / 4;
    if (B == 1) {
        gemv_swiglu_kernel<F, 1, 1><<<grid, 128, 0, st>>>(wg, wu, x, ldx, xq, q8_ld, out_f32, out_q8, 1);
    } else if (B == 2) {
        gemv_swiglu_kernel<F, 2, 1><<<grid, 128, 0, st>>>(wg, wu, x, ldx, xq, q8_ld, out_f32, out_q8, 2);
    } else if (B == 3) {
        gemv_swiglu_kernel<F, 3, 1><<<grid, 128, 0, st>>>(wg, wu, x, ldx, xq, q8_ld, out_f32, out_q8, 3);
    } else if (B == 4) {
        gemv_swiglu_kernel<F, 4, 1><<<grid, 128, 0, st>>>(wg, wu, x, ldx, xq, q8_ld, out_f32, out_q8, 4);
    } else if (B <= 8) {
        gemv_swiglu_kernel<F, 4, 2><<<grid, 128, 0, st>>>(wg, wu, x, ldx, xq, q8_ld, out_f32, out_q8, B);
    } else {
        gemv_swiglu_kernel<F, 4, 4><<<grid, 128, 0, st>>>(wg, wu, x, ldx, xq, q8_ld, out_f32, out_q8, B);
    }
}

} // namespace

// ---- Public launcher implementations ----

void quantize_q8(const float * x, int32_t ldx, uint8_t * q8, int32_t B, int32_t K, void * stream) {
    const int32_t nblk = B * (K >> 5);
    quantize_q8_kernel<<<(nblk + 7) / 8, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, ldx, reinterpret_cast<q8a_blk *>(q8), B, K);
}

void gemv(const qmat & w, const float * x_f32, int32_t ldx, const uint8_t * x_q8, int32_t q8_ld,
          float * y, int32_t ldy, int32_t B, void * stream) {
    const cudaStream_t    st = static_cast<cudaStream_t>(stream);
    const q8a_blk * const xq = reinterpret_cast<const q8a_blk *>(x_q8);
    switch (w.fmt) {
        case qfmt::q4_k:   launch_gemv_fmt<qfmt::q4_k>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::q5_k:   launch_gemv_fmt<qfmt::q5_k>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::q6_k:   launch_gemv_fmt<qfmt::q6_k>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::q8_0:   launch_gemv_fmt<qfmt::q8_0>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::q4_0:   launch_gemv_fmt<qfmt::q4_0>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::q4_1:   launch_gemv_fmt<qfmt::q4_1>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::iq4_nl: launch_gemv_fmt<qfmt::iq4_nl>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::iq4_xs: launch_gemv_fmt<qfmt::iq4_xs>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::iq3_s:  launch_gemv_fmt<qfmt::iq3_s>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::f32:    launch_gemv_fmt<qfmt::f32>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::f16:    launch_gemv_fmt<qfmt::f16>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        case qfmt::bf16:   launch_gemv_fmt<qfmt::bf16>(w, x_f32, ldx, xq, q8_ld, y, ldy, B, st); return;
        default:
            gemv_generic_kernel<<<(w.rows + 3) / 4, 128, 0, st>>>(w, x_f32, ldx, y, ldy, B);
            return;
    }
}

void gemv_swiglu(const qmat & wg, const qmat & wu, const float * x_f32, int32_t ldx,
                 const uint8_t * x_q8, int32_t q8_ld, float * out_f32, float * tmp_u,
                 uint8_t * out_q8, int32_t B, void * stream) {
    const cudaStream_t    st = static_cast<cudaStream_t>(stream);
    const q8a_blk * const xq = reinterpret_cast<const q8a_blk *>(x_q8);
    q8a_blk * const       oq = reinterpret_cast<q8a_blk *>(out_q8);
    bool                  fused = false;
    if (wg.fmt == wu.fmt) {
        switch (wg.fmt) {
            case qfmt::q4_k:   launch_swiglu_fmt<qfmt::q4_k>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::q5_k:   launch_swiglu_fmt<qfmt::q5_k>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::q6_k:   launch_swiglu_fmt<qfmt::q6_k>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::q8_0:   launch_swiglu_fmt<qfmt::q8_0>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::q4_0:   launch_swiglu_fmt<qfmt::q4_0>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::q4_1:   launch_swiglu_fmt<qfmt::q4_1>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::iq4_nl: launch_swiglu_fmt<qfmt::iq4_nl>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::iq4_xs: launch_swiglu_fmt<qfmt::iq4_xs>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::iq3_s:  launch_swiglu_fmt<qfmt::iq3_s>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::f32:    launch_swiglu_fmt<qfmt::f32>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::f16:    launch_swiglu_fmt<qfmt::f16>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            case qfmt::bf16:   launch_swiglu_fmt<qfmt::bf16>(wg, wu, x_f32, ldx, xq, q8_ld, out_f32, oq, B, st); fused = true; break;
            default: break;
        }
    }
    if (!fused) {
        gemv(wg, x_f32, ldx, x_q8, q8_ld, out_f32, wg.rows, B, stream);
        gemv(wu, x_f32, ldx, x_q8, q8_ld, tmp_u, wu.rows, B, stream);
        swiglu_f32(out_f32, tmp_u, out_f32, B * wg.rows, stream);
    }
    if (out_q8 != nullptr) {
        quantize_q8(out_f32, wg.rows, out_q8, B, wg.rows, stream);
    }
}

void embed_rows(const qmat & table, int32_t vocab_off, const int32_t * d_tok, int32_t B,
                float * out, int32_t ldo, void * stream) {
    const dim3 grid((table.cols + 255) / 256, B);
    embed_rows_kernel<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(table, vocab_off, d_tok, B, out, ldo);
}

void rms_norm(const float * x, const float * w, float * out_f32, uint8_t * out_q8,
              int32_t B, int32_t D, float eps, void * stream) {
    rms_norm_kernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, w, out_f32, reinterpret_cast<q8a_blk *>(out_q8), D, eps);
}

void fused_reduce(const p2p_card * p2p, const reduce_args & a, int32_t B, void * stream) {
    const cudaStream_t st   = static_cast<cudaStream_t>(stream);
    const p2p_card     card = p2p != nullptr ? *p2p : p2p_card{};
    const int32_t      use  = p2p != nullptr ? 1 : 0;
    const int32_t      nblk = use ? k_ar_blocks : std::min(B, k_ar_blocks);
    const int32_t      v4   = ((a.D >> 2) + k_red_threads - 1) / k_red_threads;
    if (v4 <= 4) {
        fused_reduce_kernel<4><<<nblk, k_red_threads, 0, st>>>(card, use, a, B);
    } else if (v4 <= 7) {
        fused_reduce_kernel<7><<<nblk, k_red_threads, 0, st>>>(card, use, a, B);
    } else {
        fused_reduce_kernel<8><<<nblk, k_red_threads, 0, st>>>(card, use, a, B);
    }
}

void qkv_prep(const prep_args & a, int32_t B, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const dim3         grid(a.n_q + 2 * a.n_kv, B);
    switch (a.fmt) {
        case kv_fmt::f16:     qkv_prep_kernel<kv_fmt::f16><<<grid, 128, 0, st>>>(a); return;
        case kv_fmt::q8_0:    qkv_prep_kernel<kv_fmt::q8_0><<<grid, 128, 0, st>>>(a); return;
        case kv_fmt::fwht_q4: qkv_prep_kernel<kv_fmt::fwht_q4><<<grid, 128, 0, st>>>(a); return;
    }
}

void attention_decode(const attn_args & a, int32_t B, int32_t n_split,
                      float * part, float * out_f32, uint8_t * out_q8, void * stream) {
    const cudaStream_t st   = static_cast<cudaStream_t>(stream);
    const int32_t      gq   = a.n_q / a.n_kv;
    const int32_t      rows = B * gq;
    const dim3         grid(a.n_kv, n_split, (rows + k_attn_rpb - 1) / k_attn_rpb);
    switch (a.fmt) {
        case kv_fmt::f16:
            attention_grouped_kernel<kv_fmt::f16, false><<<grid, k_attn_rpb * 32, 0, st>>>(a, B, n_split, part, nullptr);
            attention_combine_gate_kernel<false><<<B * a.n_q, 128, 0, st>>>(
                part, a.gate, a.ld_gate, n_split, a.n_q, out_f32, reinterpret_cast<q8a_blk *>(out_q8));
            return;
        case kv_fmt::q8_0:
            attention_grouped_kernel<kv_fmt::q8_0, false><<<grid, k_attn_rpb * 32, 0, st>>>(a, B, n_split, part, nullptr);
            attention_combine_gate_kernel<false><<<B * a.n_q, 128, 0, st>>>(
                part, a.gate, a.ld_gate, n_split, a.n_q, out_f32, reinterpret_cast<q8a_blk *>(out_q8));
            return;
        case kv_fmt::fwht_q4:
            attention_grouped_kernel<kv_fmt::fwht_q4, false><<<grid, k_attn_rpb * 32, 0, st>>>(a, B, n_split, part, nullptr);
            attention_combine_gate_kernel<true><<<B * a.n_q, 128, 0, st>>>(
                part, a.gate, a.ld_gate, n_split, a.n_q, out_f32, reinterpret_cast<q8a_blk *>(out_q8));
            return;
    }
}

void attention_prefill(const attn_args & a, int32_t T, float * out_f32, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (a.fmt == kv_fmt::f16 && fn::fattn::enabled()) {
        fn::fattn::params p{};
        p.q        = a.q;
        p.ldq      = a.n_q * k_attn_hd;
        p.gate     = a.gate;
        p.ldg      = a.ld_gate;
        p.k_cache  = reinterpret_cast<const uint16_t *>(a.kc);
        p.v_cache  = reinterpret_cast<const uint16_t *>(a.vc);
        p.out      = out_f32;
        p.ldo      = a.n_q * k_attn_hd;
        p.cells    = a.cells;
        p.n_q      = a.n_q;
        p.n_kv     = a.n_kv;
        p.host_pos = a.host_pos;
        p.T        = T;
        p.n_swa    = a.n_swa;
        p.excl     = 0;
        p.scale    = a.scale;
        p.ring     = a.ring;
        fn::fattn::launch_prefill<128, true, true>(p, st);
        return;
    }
    const int32_t gq   = a.n_q / a.n_kv;
    const int32_t rows = T * gq;
    const dim3    grid(a.n_kv, 1, (rows + k_attn_rpb - 1) / k_attn_rpb);
    switch (a.fmt) {
        case kv_fmt::f16:
            attention_grouped_kernel<kv_fmt::f16, true><<<grid, k_attn_rpb * 32, 0, st>>>(a, T, 1, nullptr, out_f32);
            return;
        case kv_fmt::q8_0:
            attention_grouped_kernel<kv_fmt::q8_0, true><<<grid, k_attn_rpb * 32, 0, st>>>(a, T, 1, nullptr, out_f32);
            return;
        case kv_fmt::fwht_q4:
            attention_grouped_kernel<kv_fmt::fwht_q4, true><<<grid, k_attn_rpb * 32, 0, st>>>(a, T, 1, nullptr, out_f32);
            return;
    }
}

void logit_scale_softcap_argmax(float * logits, int32_t B, int32_t n, int32_t vocab_off,
                                float logit_scale, float softcap,
                                int32_t * d_id, float * d_val, void * stream) {
    logit_scale_softcap_argmax_kernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, n, vocab_off, logit_scale, softcap, d_id, d_val);
}

void argmax_exchange(const p2p_card * p2p, const int32_t * d_id, const float * d_val,
                     int32_t B, int32_t * dst, void * stream) {
    const p2p_card card = p2p != nullptr ? *p2p : p2p_card{};
    argmax_exchange_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        card, p2p != nullptr ? 1 : 0, d_id, d_val, B, dst);
}

void gemm_prefill(void * blas, const qmat & w, const float * x, int32_t ldx,
                  float * y, int32_t ldy, int32_t T,
                  uint16_t * w_f16, uint16_t * a_f16, float * a_scale, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (w.fmt == qfmt::q4_k && (w.cols & 255) == 0) {
        const int32_t nsb = w.rows * (w.cols >> 8);
        dequant_q4k_to_f16_kernel<<<(nsb + 7) / 8, 256, 0, st>>>(w, w_f16);
    } else {
        const dim3 gd((w.cols + 255) / 256, w.rows);
        dequant_to_f16_kernel<<<gd, 256, 0, st>>>(w, w_f16);
    }
    cast_act_to_f16_kernel<<<T, 256, 0, st>>>(x, ldx, w.cols, a_f16, a_scale);
    fn::blas_prefill::gemm_f16_to_f32(static_cast<cublasHandle_t>(blas),
                                      w_f16, a_f16,
                                      w.rows, T, w.cols,
                                      y, ldy,
                                      a_scale, st);
}

void swiglu_f32(const float * g, const float * u, float * out, int32_t n_elems, void * stream) {
    swiglu_f32_kernel<<<(n_elems + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(g, u, out, n_elems);
}

void copy_f32(float * dst, const float * src, int32_t n_elems, void * stream) {
    copy_f32_kernel<<<(n_elems + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, n_elems);
}

} // namespace fn::muse_glimmer::kern
