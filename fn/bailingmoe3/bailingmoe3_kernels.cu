// AMD ROCm HIP (RDNA2 Wave32, gfx1030), NVIDIA CUDA (Volta sm_70+) and Pascal (sm_61, FNFL_PASCAL: no kernel takes
// more than 48 KiB of shared memory, no sm_70-only intrinsic) kernels of the BailingMoE3 engine (fn/bailingmoe3/).
// The GEMV / MoE tile / all-reduce / prefill GEMM machinery started from fn/gemma4's kernels.
//
// Numerics (llama.cpp src/models/bailingmoe3.cpp and the ggml ops it builds):
//   RMSNorm        x / sqrt(mean(x^2) + eps) * w
//   KDA            q, k, v = SiLU(causal conv1d_4(W x)) per channel; q, k L2-normalized per head
//                  (x / sqrt(sum x^2 + eps), build_gdn_l2_norm); g = gate_lb * sigmoid((W_f x + dt_bias) * ssm_a[h]),
//                  beta = sigmoid(W_beta x); per head, M[j][i] (j: value dim, i: key dim):
//                    M[j][i] *= exp(g[i]); delta[j] = (v[j] - sum_i M[j][i] k[i]) beta; M[j][i] += k[i] delta[j];
//                    o[j] = sum_i M[j][i] q[i] / sqrt(hd)      (ggml_gated_delta_net, the KDA per-channel gate)
//                  out = RMSNorm(o, ssm_norm) * sigmoid(W_g x)
//   MLA            kv = RMSNorm(kv_a[:512], kv_a_norm), k_pe = RoPE(kv_a[512:576]) (ggml NORM mode: pairs 2i, 2i + 1,
//                  theta = pos * freq_scale * base^(-2i / 64)), q_abs[h] = W_kb[h] q_nope[h], q = [q_abs | RoPE(q_pe)],
//                  softmax(q . [kv | k_pe] / sqrt(192)) over the keys <= pos, latent = sum p kv, out[h] = W_vb[h]
//                  latent, times sigmoid(W_gate x)[h]
//   SwiGLU         silu(g) * u; with the layer's clamp L > 1e-6: min(silu(g), L) * clamp(u, -L, L)
//   router         sigmoid (or softmax) probs; selection = probs + exp_probs_b; groups ranked by the sum of their two
//                  best selections, the n_group_used best kept; the top_k of the kept experts; weights = probs of the
//                  picks, / max(sum, 6.1035e-5) when normalized, x expert_weights_scale

#include "fn/bailingmoe3/bailingmoe3_kernels.cuh"
#include "fn/kernels/common/blas_prefill.cuh"
#include "fn/kernels/common/fattn_prefill.cuh"
#include "fn/kernels/common/iq4nl.cuh"
#include "fn/kernels/common/load_2al.cuh"
#include "fn/kernels/common/p2p_batch.cuh"
#include "fn/kernels/dense/iq3s.cuh"
#include "fn/kernels/sm61_compat.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace fn::bailingmoe3::kern {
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

// sum over the lane's group of 8 (lanes 8g .. 8g + 7)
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

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

// ggml's SwiGLU, with the layer's clamp (ggml_clamp of up to [-L, L], of silu(gate) to (-inf, L]) when L > 1e-6
__device__ __forceinline__ float swiglu_f(float g, float u, float limit) {
    float a = silu_f(g);
    if (limit > 1e-6f) {
        a = fminf(a, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return a * u;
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
    t = warp_sum(t);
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
// byte k / 2, nibble k % 2 (fn/quant decode_iq3_s)
__device__ __forceinline__ int32_t iq3s_word(const uint32_t * gtab, uint2 qs8, uint32_t qh, uint32_t sg, int32_t k) {
    const uint32_t qb  = ((k < 4 ? qs8.x : qs8.y) >> (8 * (k & 3))) & 0xffu;
    const uint32_t idx = qb | (((qh >> k) & 1u) << 8);
    const uint32_t g   = gtab[idx];
    const uint32_t sb  = (sg >> (8 * (k >> 1))) & 0xffu;
    const uint32_t m   = (k & 1) ? fn::dense::sign_hi(sb) : fn::dense::sign_lo(sb);
    return static_cast<int32_t>((g ^ m) + (m & 0x01010101u));
}

// the IQ2 / IQ3_XXS sign byte of a 7-bit index: the index, and its parity as bit 7 (ggml's ksigns_iq2xs)
__device__ __forceinline__ uint32_t ksign7(uint32_t idx7) {
    return idx7 | ((static_cast<uint32_t>(__popc(idx7)) & 1u) << 7);
}

// 4 unsigned grid bytes with the signs of nibble (lo: bits 0..3, hi: bits 4..7) of a sign byte, as int8 words
__device__ __forceinline__ int32_t signed_lo(uint32_t g, uint32_t sb) {
    const uint32_t m = fn::dense::sign_lo(sb);
    return static_cast<int32_t>((g ^ m) + (m & 0x01010101u));
}

__device__ __forceinline__ int32_t signed_hi(uint32_t g, uint32_t sb) {
    const uint32_t m = fn::dense::sign_hi(sb);
    return static_cast<int32_t>((g ^ m) + (m & 0x01010101u));
}

template <qfmt F> __host__ __device__ constexpr bool is_iq_run_fmt() {
    return F == qfmt::iq2_xxs || F == qfmt::iq2_xs || F == qfmt::iq2_s || F == qfmt::iq3_xxs;
}

// quarter q (0..3) of 32-weight run t (0..7) of an IQ3_S / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S superblock bp: weights
// 8q .. 8q + 7 as 2 int8 words (the words 2q, 2q + 1 of iq_run / iq3s_word) and their scale. 4 lanes share a run, so
// the lanes of a warp read adjacent bytes (the coalesced decode GEMV / MoE layout)
template <qfmt F>
__device__ __forceinline__ void iq_quarter(const uint8_t * bp, int32_t t, int32_t q, const uint32_t * gtab,
                                           int32_t & w0, int32_t & w1, float & sc) {
    const float d = half_to_f32(ld_u16(bp));
    if constexpr (F == qfmt::iq3_s) {
        const uint32_t qs2 = ld_u16(bp + 2 + 8 * t + 2 * q); // qs bytes 2q, 2q + 1
        const uint32_t qh  = static_cast<uint32_t>(bp[66 + t]) >> (2 * q);
        const uint32_t sb  = bp[74 + 4 * t + q]; // sign byte (2q) / 2
        const uint32_t nib = (bp[106 + (t >> 1)] >> (4 * (t & 1))) & 0xFu;
        w0 = signed_lo(gtab[(qs2 & 0xffu) | ((qh & 1u) << 8)], sb);
        w1 = signed_hi(gtab[(qs2 >> 8) | (((qh >> 1) & 1u) << 8)], sb);
        sc = d * static_cast<float>(1 + 2 * static_cast<int32_t>(nib));
    } else if constexpr (F == qfmt::iq3_xxs) {
        const uint32_t qs2 = ld_u16(bp + 2 + 8 * t + 2 * q);
        const uint32_t aux = static_cast<uint32_t>(ld_u16(bp + 66 + 4 * t)) |
                             (static_cast<uint32_t>(ld_u16(bp + 68 + 4 * t)) << 16);
        const uint32_t sb  = ksign7((aux >> (7 * q)) & 127u);
        w0 = signed_lo(gtab[qs2 & 0xffu], sb);
        w1 = signed_hi(gtab[qs2 >> 8], sb);
        sc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    } else if constexpr (F == qfmt::iq2_xxs) {
        const uint32_t gi  = bp[2 + 8 * t + q];
        const uint32_t aux = static_cast<uint32_t>(ld_u16(bp + 6 + 8 * t)) |
                             (static_cast<uint32_t>(ld_u16(bp + 8 + 8 * t)) << 16);
        const uint32_t sb  = ksign7((aux >> (7 * q)) & 127u);
        w0 = signed_lo(gtab[2 * gi], sb);
        w1 = signed_hi(gtab[2 * gi + 1], sb);
        sc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
    } else if constexpr (F == qfmt::iq2_xs) {
        const uint32_t qv = ld_u16(bp + 2 + 8 * t + 2 * q);
        const uint32_t gi = qv & 511u;
        const uint32_t sb = ksign7(qv >> 9);
        const uint32_t s4 = q < 2 ? (bp[66 + t] & 0xfu) : (bp[66 + t] >> 4);
        w0 = signed_lo(gtab[2 * gi], sb);
        w1 = signed_hi(gtab[2 * gi + 1], sb);
        sc = d * (0.5f + static_cast<float>(s4)) * 0.25f;
    } else { // iq2_s
        const uint32_t qh = bp[66 + t];
        const uint32_t gi = bp[2 + 4 * t + q] | ((qh << (8 - 2 * q)) & 0x300u);
        const uint32_t sb = bp[34 + 4 * t + q];
        const uint32_t s4 = q < 2 ? (bp[74 + t] & 0xfu) : (bp[74 + t] >> 4);
        w0 = signed_lo(gtab[2 * gi], sb);
        w1 = signed_hi(gtab[2 * gi + 1], sb);
        sc = d * (0.5f + static_cast<float>(s4)) * 0.25f;
    }
}

// 2-bit fields 0..3 of byte x to bytes 0..3
__device__ __forceinline__ uint32_t spread2(uint32_t x) {
    x &= 0xFFu;
    return (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u;
}

// ---- Coherent P2P access (RDNA2/3/4 bypasses local caches; CUDA volatile) ----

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
            const uint8_t * b  = row + (col >> 8) * 110;
            const int32_t   i  = col & 255;
            const int32_t   r  = i >> 5, t = (i & 31) >> 2, e = i & 3;
            const uint32_t  sc = (b[106 + (r >> 1)] >> (4 * (r & 1))) & 0xFu;
            const float     db = half_to_f32(ld_u16(b)) * static_cast<float>(1 + 2 * static_cast<int32_t>(sc));
            const uint32_t  idx = b[2 + 8 * r + t] | (((static_cast<uint32_t>(b[66 + r]) >> t) & 1u) << 8);
            const int32_t   g   = static_cast<int32_t>((grid[idx] >> (8 * e)) & 0xffu);
            const bool      neg = (b[74 + 4 * r + (t >> 1)] >> (4 * (t & 1) + e)) & 1;
            return db * static_cast<float>(neg ? -g : g);
        }
        case qfmt::iq2_xxs:
        case qfmt::iq2_xs:
        case qfmt::iq2_s:
        case qfmt::iq3_xxs: {
            const int32_t   bb  = f == qfmt::iq2_xxs ? 66 : f == qfmt::iq2_xs ? 74 : f == qfmt::iq2_s ? 82 : 98;
            const uint8_t * b   = row + (col >> 8) * bb;
            const int32_t   i   = col & 255;
            const int32_t   r   = i >> 5, l = (i & 31) >> 3, j = i & 7;
            const float     d   = half_to_f32(ld_u16(b));
            float           db  = 0.0f;
            uint32_t        mag = 0, sb = 0;
            if (f == qfmt::iq2_xxs) {
                const uint8_t * q   = b + 2 + 8 * r;
                const uint32_t  aux = static_cast<uint32_t>(ld_u16(q + 4)) | (static_cast<uint32_t>(ld_u16(q + 6)) << 16);
                db  = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
                mag = (grid[k_grid_iq2xxs + 2 * q[l] + (j >> 2)] >> (8 * (j & 3))) & 0xffu;
                sb  = ksign7((aux >> (7 * l)) & 127u);
            } else if (f == qfmt::iq2_xs) {
                const uint32_t qv = ld_u16(b + 2 + 8 * r + 2 * l);
                const uint32_t sc = b[66 + r];
                db  = d * (0.5f + static_cast<float>(l < 2 ? (sc & 0xfu) : (sc >> 4))) * 0.25f;
                mag = (grid[k_grid_iq2xs + 2 * (qv & 511u) + (j >> 2)] >> (8 * (j & 3))) & 0xffu;
                sb  = ksign7(qv >> 9);
            } else if (f == qfmt::iq2_s) {
                const uint32_t qh = b[66 + r];
                const uint32_t sc = b[74 + r];
                const uint32_t gi = b[2 + 4 * r + l] | ((qh << (8 - 2 * l)) & 0x300u);
                db  = d * (0.5f + static_cast<float>(l < 2 ? (sc & 0xfu) : (sc >> 4))) * 0.25f;
                mag = (grid[k_grid_iq2s + 2 * gi + (j >> 2)] >> (8 * (j & 3))) & 0xffu;
                sb  = b[34 + 4 * r + l];
            } else {
                const uint8_t * a   = b + 66 + 4 * r;
                const uint32_t  aux = static_cast<uint32_t>(ld_u16(a)) | (static_cast<uint32_t>(ld_u16(a + 2)) << 16);
                db  = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                mag = (grid[k_grid_iq3xxs + b[2 + 8 * r + 2 * l + (j >> 2)]] >> (8 * (j & 3))) & 0xffu;
                sb  = ksign7((aux >> (7 * l)) & 127u);
            }
            const bool neg = (sb >> j) & 1u;
            return db * static_cast<float>(neg ? -static_cast<int32_t>(mag) : static_cast<int32_t>(mag));
        }
        case qfmt::q2_0: {
            const uint8_t * b = row + (col >> 6) * 18;
            const int32_t   i = col & 63;
            const int32_t   q = (b[2 + (i >> 2)] >> (2 * (i & 3))) & 3;
            return half_to_f32(ld_u16(b)) * static_cast<float>(q - 1);
        }
        default:
            return 0.0f;
    }
}

// ---- Shared-activation multi-row dot products (decode GEMV, MoE tiles) ----
// rows[R] weight rows of K columns, NB activation rows: xq[b] (q8a, quantized formats) or xf[b] (F32 / F16 / BF16).
// gtab: the IQ3_S grid (in LDS). acc[r][b] holds the lane's partial sum (warp_sum completes it).

// XB (a divisor of NB, default NB): the quantized layouts stage the activation rows in groups of XB a K step (the
// weights are decoded once a group, L1 hits after the first), so the 8-token MoE prefill tiles of the wide layouts
// need not hold 8 rows of x registers (moe_xb). Every acc[r][b] sees the same FMAs in the same order for any XB, so
// the sums are bitwise identical to XB == NB. HIP: a scheduling fence between the groups keeps the scheduler from
// overlapping them (which would bring the NB-row live range back).
#ifdef FNFL_HIP
#define BM3_XB_FENCE() __builtin_amdgcn_sched_barrier(0)
#else
#define BM3_XB_FENCE() ((void) 0)
#endif

template <qfmt F, int NB, int R, int XB = NB>
__device__ __forceinline__ void dot_rows(const uint8_t * const (&rows)[R], int32_t n_valid, int32_t K,
                                         const float * const (&xf)[NB], const q8a_blk * const (&xq)[NB],
                                         int32_t nact, int32_t lane, const uint32_t * gtab, float (&acc)[R][NB]) {
    static_assert(XB >= 1 && XB <= NB && NB % XB == 0, "dot_rows: XB divides NB");
    const int32_t nblk = K >> 5;
    if constexpr (F == qfmt::q4_k || F == qfmt::q5_k) {
        constexpr int32_t bb      = F == qfmt::q5_k ? 176 : 144;
        const int32_t     nsb     = nblk >> 3;
        const int32_t     sub     = lane & 15;
        const int32_t     chunk   = sub >> 2;
        const int32_t     i2      = sub & 3;
        const int32_t     sh0     = 2 * chunk;
        const int32_t     sh1     = 2 * chunk + 1;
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
                    BM3_XB_FENCE();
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
                    BM3_XB_FENCE();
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
                    BM3_XB_FENCE();
                }
            }
        }
    } else if constexpr (F == qfmt::iq3_s || is_iq_run_fmt<F>()) {
        // 4 lanes a 32-weight run (8 weights = 2 grid words and 8 B of the q8a block a lane), one 256-weight
        // superblock a warp step: a step's weight bytes and x blocks are contiguous across the warp (the old
        // lane-a-run layout strided every load by the block size: 4-5x L1 sector amplification on Volta)
        constexpr int32_t bb  = F == qfmt::iq3_s ? 110 : F == qfmt::iq2_xxs ? 66 : F == qfmt::iq2_xs ? 74
                              : F == qfmt::iq2_s ? 82 : 98;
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
                    BM3_XB_FENCE();
                }
            }
        }
    } else if constexpr (F == qfmt::q2_0) {
        // 8 lanes a 64-weight block (4 blocks a warp step), 8 weights (2 code bytes) a lane, codes 0..3 = -1..2:
        // sum (q - 1) x = sum q x - sum x over the lane's 8 int8 activations (exact in int32)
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
                    BM3_XB_FENCE();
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
                    BM3_XB_FENCE();
                }
            }
        }
    } else if constexpr (F == qfmt::q4_0 || F == qfmt::iq4_nl) {
        // 2 lanes a 32-weight block (16 blocks a warp step), 8 B each
        const int32_t i2 = lane & 1;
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
                    xs[b]            = 8.0f * xq[g + b][blk].s;
                }
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                    if (rr >= n_valid) {
                        break;
                    }
                    const uint8_t * bp = rows[rr] + blk * 18;
                    const float     dw = half_to_f32(ld_u16(bp));
                    const uint2     u  = ld_u64_2aligned(bp + 2 + 8 * i2);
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
                    }
#pragma unroll
                    for (int b = 0; b < XB; ++b) {
                        if (g + b >= nact) {
                            break;
                        }
                        int32_t dp = __dp4a(w0a, static_cast<int32_t>(x0[b].x), __dp4a(w0b, static_cast<int32_t>(x0[b].y), 0));
                        dp         = __dp4a(w1a, static_cast<int32_t>(x1[b].x), __dp4a(w1b, static_cast<int32_t>(x1[b].y), dp));
                        acc[rr][g + b] = fmaf(dw * xd[b], static_cast<float>(dp), acc[rr][g + b]);
                        if constexpr (F == qfmt::q4_0) {
                            if (i2 == 0) {
                                acc[rr][g + b] = fmaf(-dw, xs[b], acc[rr][g + b]);
                            }
                        }
                    }
                }
                if constexpr (XB < NB) {
                    BM3_XB_FENCE();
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

// an IQ format's grid in the device grid buffer (words, offset) and into LDS (every thread of the block takes part;
// the other formats skip it). The largest, IQ2_S's 1024 u64, is 8 KiB.
template <qfmt F> struct grid_of {
    static constexpr int32_t off   = F == qfmt::iq3_s ? k_grid_iq3s : F == qfmt::iq2_xxs ? k_grid_iq2xxs
                                   : F == qfmt::iq2_xs ? k_grid_iq2xs : F == qfmt::iq2_s ? k_grid_iq2s
                                   : F == qfmt::iq3_xxs ? k_grid_iq3xxs : 0;
    static constexpr int32_t words = F == qfmt::iq3_s ? 512 : F == qfmt::iq2_xxs ? 512 : F == qfmt::iq2_xs ? 1024
                                   : F == qfmt::iq2_s ? 2048 : F == qfmt::iq3_xxs ? 256 : 1;
    static constexpr bool    lds   = words > 1;
};

template <qfmt F> struct grid_lds {
    __device__ __forceinline__ static const uint32_t * load(const uint32_t * g, uint32_t * s) {
        if constexpr (!grid_of<F>::lds) {
            (void) grid_of<F>::off;
            (void) g;
            (void) s;
            return nullptr;
        } else {
            for (int32_t i = static_cast<int32_t>(threadIdx.x); i < grid_of<F>::words;
                 i += static_cast<int32_t>(blockDim.x)) {
                s[i] = g[grid_of<F>::off + i];
            }
            __syncthreads();
            return s;
        }
    }
};

// Output rows a warp of the dense GEMV and the MoE down projection. CUDA verify (NB >= 2): 4 rows reuse each
// activation load (PXA's 4x4 verify tiling / MMVQ rows 4 on Volta); decode (NB == 1) and HIP stay at 2 (the RDNA2
// VGPR budget: wave occupancy, not spills, is what 4 rows would cost there). The per-row sums do not depend on R.
#ifdef FNFL_HIP
constexpr bool k_is_hip = true;
#else
constexpr bool k_is_hip = false;
#endif

template <int NB> struct warp_rows {
    // R=4 at NB>=2 raises Volta register pressure enough to cut occupancy (~7% slower on V100 IQ3_S/IQ4_XS);
    // keep R=2 on both CUDA and HIP for full warp occupancy.
    static constexpr int value = 2;
};

// (gate, up) row pairs a warp step of the GEGLU (MOE false) and MoE gate/up kernels: 2 pairs share each activation
// load (half the x loads a row). Enable only where measured register usage preserves wave occupancy (16 waves/SIMD on
// gfx1030; Volta sm_70 stays at 1 pair to avoid occupancy drop on IQ3_S/IQ4_NL verify batches).
template <qfmt F, int NB, bool MOE> struct gu_pairs {
    static constexpr bool flt    = F == qfmt::f32 || F == qfmt::f16 || F == qfmt::bf16;
    static constexpr bool hip_ok = MOE ? ((F == qfmt::q4_0 || F == qfmt::iq4_nl || F == qfmt::iq4_xs) && NB == 1) ||
                                             (F == qfmt::q8_0 && NB <= 2)
                                       : (flt && NB <= 5) || (F == qfmt::q8_0 && NB <= 3) || (F == qfmt::q4_0 && NB <= 2);
    static constexpr int value = (k_is_hip && hip_ok) ? 2 : 1;
};

// the verify launches of 6..8 rows share NB = k_nb_pad: rows nb.. repeat row nb - 1 and are not stored (NB 1..5 are
// exact: nb == NB, no clamp)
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
enum : int { k_moe_gu = 0, k_moe_proj = 1, k_moe_down = 2 };
template <qfmt F, int KIND> __host__ __device__ constexpr bool moe_xb4() {
    return KIND == k_moe_down ? (F == qfmt::q4_0 || F == qfmt::q2_0 || F == qfmt::q4_k || F == qfmt::q6_k ||
                                 F == qfmt::iq3_xxs || F == qfmt::iq2_s || F == qfmt::iq2_xxs)
         : KIND == k_moe_proj ? (F == qfmt::q4_0 || F == qfmt::q6_k || F == qfmt::iq4_nl || F == qfmt::iq4_xs ||
                                 F == qfmt::iq2_xs || F == qfmt::q2_0)
         : (F == qfmt::q2_0 || F == qfmt::iq4_nl || F == qfmt::iq3_xxs || F == qfmt::iq2_s || F == qfmt::iq2_xs ||
            F == qfmt::iq2_xxs);
}
template <qfmt F, int NB, int KIND> constexpr int moe_xb =
    (k_is_hip && NB == k_moe_tb && NB > k_moe_tb_decode && moe_xb4<F, KIND>()) ? k_moe_tb_decode : NB;

template <int NB> __device__ __forceinline__ int32_t tile_n(int32_t n) {
    return NB == 1 ? 1 : (NB <= k_moe_tb_decode ? n : NB);
}

// ---- Dense GEMV: 4 warps x R rows a block; blockIdx.y a head of gemv_heads (strides 0 for one matrix) ----

struct head_strides {
    int64_t w_hs = 0; // bytes
    int32_t x_hs = 0; // floats
    int32_t q_hs = 0; // q8a blocks
    int32_t y_hs = 0; // floats
};

template <qfmt F, int NB>
__global__ __launch_bounds__(128) void gemv_kernel(qmat w, const float * __restrict__ x, int32_t ldx,
                                                   const q8a_blk * __restrict__ xq, int32_t q8_ld,
                                                   float * __restrict__ y, int32_t ldy, const uint32_t * grid,
                                                   int32_t nb, head_strides hs) {
    constexpr int R = warp_rows<NB>::value;
    __shared__ uint32_t s_grid[grid_of<F>::words];
    const uint32_t *    gtab = grid_lds<F>::load(grid, s_grid);
    {
        const int32_t h = static_cast<int32_t>(blockIdx.y);
        w.data += h * hs.w_hs;
        x  = x != nullptr ? x + static_cast<int64_t>(h) * hs.x_hs : nullptr;
        xq = xq != nullptr ? xq + static_cast<int64_t>(h) * hs.q_hs : nullptr;
        y += static_cast<int64_t>(h) * hs.y_hs;
    }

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

// out[b * ldo + r] = swiglu(G[r] . x, U[r] . x): P row pairs a warp (rows r and r + 4), the activations read once
// for all of them
template <qfmt F, int NB>
__global__ __launch_bounds__(128) void swiglu_kernel(qmat wg, qmat wu, const float * __restrict__ x, int32_t ldx,
                                                     const q8a_blk * __restrict__ xq, int32_t q8_ld,
                                                     float * __restrict__ out, int32_t ldo, const uint32_t * grid,
                                                     int32_t nb, float limit) {
    constexpr int P = gu_pairs<F, NB, false>::value;
    __shared__ uint32_t s_grid[grid_of<F>::words];
    const uint32_t *    gtab = grid_lds<F>::load(grid, s_grid);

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
                out[static_cast<int64_t>(b) * ldo + r + 4 * p] = swiglu_f(g, u, limit);
            }
        }
    }
}

__global__ void swiglu_combine_kernel(const float * g, int32_t ldg, float * out, int32_t ldo, int32_t n, int32_t B,
                                      float limit) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (i >= n || b >= B) {
        return;
    }
    float * o = out + static_cast<int64_t>(b) * ldo + i;
    *o        = swiglu_f(g[static_cast<int64_t>(b) * ldg + i], *o, limit);
}

// ---- Activation quantization: one warp a 32-value block ----

// rows bh = b * n_heads + h: x[b * ldx + h * x_hs + i], i < K, to q8a blocks bh * K / 32 .. (n_heads 1: plain rows)
__global__ void quantize_q8_kernel(const float * x, int32_t ldx, int32_t x_hs, int32_t n_heads, q8a_blk * out,
                                   int32_t rows, int32_t K) {
    const int32_t nblk = K >> 5;
    const int32_t blk  = static_cast<int32_t>(blockIdx.x * blockDim.y + threadIdx.y);
    const int32_t bh   = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    if (bh >= rows || blk >= nblk) {
        return;
    }
    const int32_t b    = bh / n_heads;
    const int32_t h    = bh - b * n_heads;
    const float   v    = x[static_cast<int64_t>(b) * ldx + static_cast<int64_t>(h) * x_hs + (blk << 5) + lane];
    const float   amax = warp_max(fabsf(v));
    const float   d    = amax / 127.0f;
    const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int32_t q    = max(-127, min(127, __float2int_rn(v * inv)));
    const float   qs   = warp_sum(static_cast<float>(q));
    q8a_blk *     dst  = out + static_cast<int64_t>(bh) * nblk + blk;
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

// ---- Fused all-reduce + RMSNorm epilogue ----
// k_ar_blocks blocks of 256 threads; block i takes rows i, i + k_ar_blocks, ... and exchanges them with the peer's
// block i (its own seq counter and flag pair). A thread holds float4 j * 256 + tid of a row, j < V4: V4 = 4 for
// D <= 4096 (Ling-3.2-Air: 2560), 8 for D <= 8192.

constexpr int32_t k_red_threads = 256;
static_assert(k_max_embd <= 8 * 4 * k_red_threads, "fused_reduce: V4 <= 8");

__device__ __forceinline__ float4 f4_add(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ float f4_sq(float4 a) {
    return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
}

__device__ __forceinline__ float4 f4_scale_w(float4 a, float r, const float * w, int32_t e) {
    if (w != nullptr) {
        const float4 wv = *reinterpret_cast<const float4 *>(w + e);
        return make_float4(a.x * r * wv.x, a.y * r * wv.y, a.z * r * wv.z, a.w * r * wv.w);
    }
    return make_float4(a.x * r, a.y * r, a.z * r, a.w * r);
}

// segment seg's local value of row b, float4 i4
__device__ __forceinline__ float4 reduce_local(const reduce_args & a, int32_t seg, int32_t b, int32_t i4) {
    const int64_t D = a.D;
    if (seg == 0) {
        return a.in0 != nullptr ? reinterpret_cast<const float4 *>(a.in0 + b * D)[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (a.moe_y == nullptr) {
        return reinterpret_cast<const float4 *>(a.in1 + b * D)[i4];
    }
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int32_t k = 0; k < a.top_k; ++k) {
        const int32_t slot = b * a.top_k + k;
        const int32_t e    = a.sel_e[slot];
        if (e >= a.e0 && e < a.e0 + a.e_n) {
            s = f4_add(s, reinterpret_cast<const float4 *>(a.moe_y + slot * D)[i4]);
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
    const int64_t       slot_rows = static_cast<int64_t>(a.nseg) * D;

    float *       my_send   = nullptr;
    const float * peer_send = nullptr;
    if (use_p2p) {
        if (tid == 0) {
            const uint32_t seq = p2p.seq_dev[blk] + 1u;
            p2p.seq_dev[blk]   = seq;
            s_seq              = seq;
            // the peer is done reading this slot's previous round (seq - 2). Wrap-safe compares (here and below): the
            // 32-bit round counters wrap after 2^32 exchanges, where a plain `<` passes on stale flags
            while (static_cast<int32_t>(p2p_load_u32(p2p.flag_rem + blk * k_flag_stride + 1) - (seq - 2u)) < 0) {
            }
        }
        __syncthreads();
        const uint32_t seq  = s_seq;
        const int64_t  slot = static_cast<int64_t>(seq & 1u) * p2p.slot_stride;
        my_send             = p2p.send_buf + slot;
        peer_send           = p2p.peer_buf + slot;
        for (int32_t b = blk; b < B; b += nblk) {
            for (int32_t seg = 0; seg < a.nseg; ++seg) {
                float4 * dst = reinterpret_cast<float4 *>(my_send + b * slot_rows + seg * static_cast<int64_t>(D));
                for (int32_t i4 = tid; i4 < D4; i4 += k_red_threads) {
                    p2p_store_f4(dst + i4, reduce_local(a, seg, b, i4));
                }
            }
        }
#ifdef FNFL_HIP
        fnfl_hip_store_fence();
#endif
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            p2p_store_u32(p2p.flag_loc + blk * k_flag_stride, seq);
            while (static_cast<int32_t>(p2p_load_u32(p2p.flag_rem + blk * k_flag_stride) - seq) < 0) {
            }
#ifndef FNFL_HIP
            __threadfence_system();
#endif
        }
        __syncthreads();
    }

    const float inv_d = 1.0f / static_cast<float>(D);
    for (int32_t b = blk; b < B; b += nblk) {
        float4 y[k_red_v4];
#pragma unroll
        for (int j = 0; j < k_red_v4; ++j) {
            y[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        // the segments in a fixed order, each the same sum (local + peer) on both cards: the residual streams stay
        // bitwise equal across the cards
        for (int32_t seg = 0; seg < a.nseg; ++seg) {
            float4 pv[k_red_v4];
            if (use_p2p) {
                const float4 * p_seg =
                    reinterpret_cast<const float4 *>(peer_send + b * slot_rows + seg * static_cast<int64_t>(D));
                const float4 * ptrs[k_red_v4];
#pragma unroll
                for (int j = 0; j < k_red_v4; ++j) {
                    const int32_t i4 = j * k_red_threads + tid;
                    ptrs[j]          = p_seg + (i4 < D4 ? i4 : 0);
                }
                fn::p2p::load_f4_batch<k_red_v4>(ptrs, pv);
            }
#pragma unroll
            for (int j = 0; j < k_red_v4; ++j) {
                const int32_t i4 = j * k_red_threads + tid;
                if (i4 < D4) {
                    float4 v = reduce_local(a, seg, b, i4);
                    if (use_p2p) {
                        v = f4_add(v, pv[j]); // a + b == b + a: both cards get the same bits
                    }
                    y[j] = f4_add(y[j], v);
                }
            }
        }
        float    ss = 0.0f;
        float4 * xr = reinterpret_cast<float4 *>(a.x + static_cast<int64_t>(b) * D);
#pragma unroll
        for (int j = 0; j < k_red_v4; ++j) {
            const int32_t i4 = j * k_red_threads + tid;
            if (i4 < D4) {
                const float4 xv = a.residual ? f4_add(xr[i4], y[j]) : y[j];
                xr[i4]          = xv;
                y[j]            = xv;
                ss += f4_sq(xv);
            }
        }
        if (a.n_out == 0) {
            continue;
        }
        const float r = rsqrtf(block_sum(ss, s_red) * inv_d + a.eps);
        for (int32_t k = 0; k < a.n_out; ++k) {
#pragma unroll
            for (int j = 0; j < k_red_v4; ++j) {
                const int32_t i4 = j * k_red_threads + tid;
                if (i4 >= D4) {
                    continue; // D % 32 == 0: a q8 group of 8 lanes is wholly in or out
                }
                const float4 o = f4_scale_w(y[j], r, a.out_w[k], 4 * i4);
                if (a.out_f32[k] != nullptr) {
                    reinterpret_cast<float4 *>(a.out_f32[k] + static_cast<int64_t>(b) * D)[i4] = o;
                }
                if (a.out_q8[k] != nullptr) {
                    const float amax = group8_max(fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w))));
                    const float d    = amax / 127.0f;
                    const float inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
                    const int32_t q0 = max(-127, min(127, __float2int_rn(o.x * inv)));
                    const int32_t q1 = max(-127, min(127, __float2int_rn(o.y * inv)));
                    const int32_t q2 = max(-127, min(127, __float2int_rn(o.z * inv)));
                    const int32_t q3 = max(-127, min(127, __float2int_rn(o.w * inv)));
                    const float   qs = group8_sum(static_cast<float>(q0 + q1 + q2 + q3));
                    q8a_blk * qb = reinterpret_cast<q8a_blk *>(a.out_q8[k]) + static_cast<int64_t>(b) * (D >> 5) + (i4 >> 3);
                    reinterpret_cast<uint32_t *>(qb->qs)[i4 & 7] = pack4_i8(q0, q1, q2, q3);
                    if ((i4 & 7) == 0) {
                        qb->d = d;
                        qb->s = d * qs;
                    }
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

// ---- KDA: causal conv1d (4 taps) + SiLU over the q | k | v channels ----
// one thread a channel c of 3 ch, the rows in order with the window in registers (d_conv == 4). Not speculative: the
// window is written back; speculative: the raw inputs go to rec_x and the window stays. snap >= -1: the window after
// row snap (-1: before row 0) also to ckpt_conv.

__global__ void kda_conv_kernel(kda_args a, int32_t T) {
    const int32_t ch3 = 3 * a.n_h * a.hd;
    const int32_t c   = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= ch3) {
        return;
    }
    const float * cw = a.conv_w + static_cast<int64_t>(c) * 4;
    const float   w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    float         h0 = a.conv[c], h1 = a.conv[ch3 + c], h2 = a.conv[2 * ch3 + c];
    if (a.snap == -1 && a.ckpt_conv != nullptr) {
        a.ckpt_conv[c]           = h0;
        a.ckpt_conv[ch3 + c]     = h1;
        a.ckpt_conv[2 * ch3 + c] = h2;
    }
    for (int32_t t = 0; t < T; ++t) {
        const float x = a.proj[static_cast<int64_t>(t) * a.ld + c];
        if (a.speculative) {
            a.rec_x[static_cast<int64_t>(t) * ch3 + c] = x;
        }
        // ggml_ssm_conv: sum over the taps, oldest first
        float s = h0 * w0;
        s += h1 * w1;
        s += h2 * w2;
        s += x * w3;
        a.conv_o[static_cast<int64_t>(t) * ch3 + c] = silu_f(s);
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (t == a.snap && a.ckpt_conv != nullptr) {
            a.ckpt_conv[c]           = h0;
            a.ckpt_conv[ch3 + c]     = h1;
            a.ckpt_conv[2 * ch3 + c] = h2;
        }
    }
    if (!a.speculative) {
        a.conv[c]           = h0;
        a.conv[ch3 + c]     = h1;
        a.conv[2 * ch3 + c] = h2;
    }
}

// ---- KDA: L2 norms of q and k heads (in place in conv_o), the decay gate g and beta ----
// grid (3 n_h, T), hd threads: blocks [0, n_h) q heads, [n_h, 2 n_h) k heads, [2 n_h, 3 n_h) gate heads
__global__ void kda_gates_kernel(kda_args a) {
    __shared__ float s_red[32];
    const int32_t    blk = static_cast<int32_t>(blockIdx.x);
    const int32_t    t   = static_cast<int32_t>(blockIdx.y);
    const int32_t    d   = static_cast<int32_t>(threadIdx.x);
    const int32_t    ch  = a.n_h * a.hd;
    if (blk < 2 * a.n_h) {
        // build_gdn_l2_norm: rms_norm(x, eps / n) / sqrt(n) = x / sqrt(sum x^2 + eps)
        float *     vec = a.conv_o + static_cast<int64_t>(t) * 3 * ch + static_cast<int64_t>(blk) * a.hd;
        const float v   = vec[d];
        const float n   = static_cast<float>(a.hd);
        const float ss  = block_sum(v * v, s_red);
        const float sc  = rsqrtf(ss / n + a.eps / n);
        vec[d]          = v * sc * (1.0f / sqrtf(n));
        return;
    }
    const int32_t h   = blk - 2 * a.n_h;
    const int32_t col = h * a.hd + d;
    const float * row = a.proj + static_cast<int64_t>(t) * a.ld;
    const float   f   = row[3 * ch + col] + a.dt_bias[col];
    a.g[static_cast<int64_t>(t) * ch + col] = a.gate_lb * sigmoid_f(f * a.ssm_a[h]);
    if (d == 0) {
        a.beta[static_cast<int64_t>(t) * a.n_h + h] = sigmoid_f(row[5 * ch + h]);
    }
}

// ---- KDA: the recurrence ----
// a warp a value row j of head h (8 warps a block, hd / 8 blocks a head), lane l holding M[j][4l .. 4l + 3] in
// registers over all T rows (hd == 128). Writes the raw o rows into out.
__global__ __launch_bounds__(256) void kda_recur_kernel(kda_args a, int32_t T) {
    const int32_t bph  = a.hd >> 3;
    const int32_t h    = static_cast<int32_t>(blockIdx.x) / bph;
    const int32_t jb   = static_cast<int32_t>(blockIdx.x) - h * bph;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t j    = jb * 8 + warp;
    const int32_t ch   = a.n_h * a.hd;
    const int32_t qo   = h * a.hd;
    const float   osc  = rsqrtf(static_cast<float>(a.hd));

    float *  s_row = a.state + (static_cast<int64_t>(h) * a.hd + j) * a.hd;
    float4   s4    = reinterpret_cast<const float4 *>(s_row)[lane];
    float *  c_row = a.ckpt_state != nullptr ? a.ckpt_state + (static_cast<int64_t>(h) * a.hd + j) * a.hd : nullptr;
    if (a.snap == -1 && c_row != nullptr) {
        reinterpret_cast<float4 *>(c_row)[lane] = s4;
    }
    for (int32_t t = 0; t < T; ++t) {
        const float * cr = a.conv_o + static_cast<int64_t>(t) * 3 * ch;
        const float4  q4 = reinterpret_cast<const float4 *>(cr + qo)[lane];
        const float4  k4 = reinterpret_cast<const float4 *>(cr + ch + qo)[lane];
        const float   vj = cr[2 * ch + qo + j];
        const float4  g4 = reinterpret_cast<const float4 *>(a.g + static_cast<int64_t>(t) * ch + qo)[lane];
        const float   bt = a.beta[static_cast<int64_t>(t) * a.n_h + h];
        if (a.speculative) {
            if (j == 0) {
                reinterpret_cast<float4 *>(a.rec_k + static_cast<int64_t>(t) * ch + qo)[lane] = k4;
                reinterpret_cast<float4 *>(a.rec_g + static_cast<int64_t>(t) * ch + qo)[lane] = g4;
                if (lane == 0) {
                    a.rec_b[static_cast<int64_t>(t) * a.n_h + h] = bt;
                }
            }
            if (lane == 0) {
                a.rec_v[static_cast<int64_t>(t) * ch + qo + j] = vj;
            }
        }
        s4.x *= expf(g4.x);
        s4.y *= expf(g4.y);
        s4.z *= expf(g4.z);
        s4.w *= expf(g4.w);
        const float sk    = warp_sum(s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w);
        const float delta = (vj - sk) * bt;
        s4.x              = fmaf(k4.x, delta, s4.x);
        s4.y              = fmaf(k4.y, delta, s4.y);
        s4.z              = fmaf(k4.z, delta, s4.z);
        s4.w              = fmaf(k4.w, delta, s4.w);
        const float oj    = warp_sum(s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w);
        if (lane == 0) {
            a.out[static_cast<int64_t>(t) * ch + qo + j] = oj * osc;
        }
        if (t == a.snap && c_row != nullptr) {
            reinterpret_cast<float4 *>(c_row)[lane] = s4;
        }
    }
    if (!a.speculative) {
        reinterpret_cast<float4 *>(s_row)[lane] = s4;
    }
}

// ---- KDA Prefill: 2D vectorized conv1d + Chunk-32 WY Recurrence (hd == 128, d_conv == 4) ----

constexpr int32_t k_kda_wy_bt   = 32;
constexpr int32_t k_kda_wy_d    = 128;
constexpr int32_t k_kda_wy_item = 4 * k_kda_wy_bt * k_kda_wy_d + k_kda_wy_bt * k_kda_wy_bt + k_kda_wy_d; // 17536

inline bool kda_wy_enabled() {
    static const bool en = [] {
        const char * e = std::getenv("FNFL_BM3_KDA_WY");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return en;
}

__global__ void kda_conv_prefill_kernel(kda_args a, int32_t T) {
    const int32_t ch3 = 3 * a.n_h * a.hd;
    const int32_t c   = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t t0  = static_cast<int32_t>(blockIdx.y) * 32;
    if (c >= ch3 || t0 >= T) {
        return;
    }
    const float * cw = a.conv_w + static_cast<int64_t>(c) * 4;
    const float   w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    auto          fetch = [&](int32_t idx) -> float {
        return idx < 0 ? a.conv[static_cast<int64_t>(idx + 3) * ch3 + c] : a.proj[static_cast<int64_t>(idx) * a.ld + c];
    };
    float         h0   = fetch(t0 - 3);
    float         h1   = fetch(t0 - 2);
    float         h2   = fetch(t0 - 1);
    const int32_t tend = min(T, t0 + 32);
    for (int32_t t = t0; t < tend; ++t) {
        const float x = a.proj[static_cast<int64_t>(t) * a.ld + c];
        float       s = h0 * w0;
        s += h1 * w1;
        s += h2 * w2;
        s += x * w3;
        a.conv_o[static_cast<int64_t>(t) * ch3 + c] = silu_f(s);
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

__global__ void kda_conv_state_update_kernel(kda_args a, int32_t T) {
    const int32_t ch3 = 3 * a.n_h * a.hd;
    const int32_t c   = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= ch3) {
        return;
    }
    const float old0 = a.conv[c];
    const float old1 = a.conv[ch3 + c];
    const float old2 = a.conv[2 * ch3 + c];
    auto        val  = [&](int32_t idx) -> float {
        if (idx == -3) return old0;
        if (idx == -2) return old1;
        if (idx == -1) return old2;
        return a.proj[static_cast<int64_t>(idx) * a.ld + c];
    };
    if (a.snap >= -1 && a.snap < T && a.ckpt_conv != nullptr) {
        a.ckpt_conv[c]           = val(a.snap - 2);
        a.ckpt_conv[ch3 + c]     = val(a.snap - 1);
        a.ckpt_conv[2 * ch3 + c] = val(a.snap);
    }
    a.conv[c]           = val(T - 3);
    a.conv[ch3 + c]     = val(T - 2);
    a.conv[2 * ch3 + c] = val(T - 1);
}

// Parallel per-(chunk, head) WY prep for KDA with per-channel vector log-decay g[t, d] <= 0.
// Grid: (n_chunks, n_h), Block: 256 threads. SMEM: 36.4 KiB.
__global__ __launch_bounds__(256) void kda_wy_prep_kernel(kda_args a, int32_t T_wy) {
    constexpr int32_t C = k_kda_wy_bt;
    constexpr int32_t D = k_kda_wy_d;

    const int32_t chunk    = static_cast<int32_t>(blockIdx.x);
    const int32_t h        = static_cast<int32_t>(blockIdx.y);
    const int32_t tid      = static_cast<int32_t>(threadIdx.x);
    const int32_t warp     = tid >> 5;
    const int32_t lane     = tid & 31;
    const int32_t t0       = chunk * C;
    const int32_t nt       = min(C, T_wy - t0);
    const int32_t ch       = a.n_h * D;
    const int32_t qo       = h * D;
    const int32_t n_chunks = (T_wy + C - 1) / C;

    float * item      = a.prefill_ws + (static_cast<int64_t>(chunk) * a.n_h + h) * k_kda_wy_item;
    float * item_w    = item;
    float * item_u    = item + C * D;
    float * item_qsc  = item + 2 * C * D;
    float * item_kend = item + 3 * C * D;
    float * item_p    = item + 4 * C * D;
    float * item_eg   = item + 4 * C * D + C * C;
    (void) n_chunks;

    __shared__ float s_G[C][D];
    __shared__ float s_K[C][D];
    __shared__ float s_A[C][C + 1];
    __shared__ float s_beta[C];

    if (tid < C) {
        s_beta[tid] = (tid < nt) ? a.beta[static_cast<int64_t>(t0 + tid) * a.n_h + h] : 0.0f;
    }
    for (int32_t idx = tid; idx < C * D; idx += 256) {
        const int32_t t = idx >> 7;
        const int32_t d = idx & 127;
        if (t < nt) {
            s_G[t][d] = a.g[static_cast<int64_t>(t0 + t) * ch + qo + d];
            s_K[t][d] = a.conv_o[static_cast<int64_t>(t0 + t) * 3 * ch + ch + qo + d];
        } else {
            s_G[t][d] = 0.0f;
            s_K[t][d] = 0.0f;
        }
    }
    __syncthreads();

    // Inclusive prefix sum of log-decay G[t, d] along t = 0..nt-1
    if (tid < D) {
        float acc = 0.0f;
        for (int32_t t = 0; t < nt; ++t) {
            acc += s_G[t][tid];
            s_G[t][tid] = acc;
        }
        item_eg[tid] = expf(acc);
    }
    __syncthreads();

    // Precompute K_end[s, d] = exp(G[nt-1, d] - G[s, d]) * k[s, d] and Q_sc[t, d] = exp(G[t, d]) * q[t, d]
    for (int32_t idx = tid; idx < C * D; idx += 256) {
        const int32_t t = idx >> 7;
        const int32_t d = idx & 127;
        if (t < nt) {
            const float qt  = a.conv_o[static_cast<int64_t>(t0 + t) * 3 * ch + qo + d];
            item_qsc[idx]   = expf(s_G[t][d]) * qt;
            item_kend[idx]  = expf(s_G[nt - 1][d] - s_G[t][d]) * s_K[t][d];
        } else {
            item_qsc[idx]  = 0.0f;
            item_kend[idx] = 0.0f;
        }
    }

    // Compute strictly lower-triangular A[t, s] (s < t) and lower-triangular P[t, s] (s <= t)
    for (int32_t pair = warp; pair < C * C; pair += 8) {
        const int32_t t = pair >> 5;
        const int32_t s = pair & 31;
        if (t >= nt || s > t) {
            if (lane == 0) {
                s_A[t][s]      = (t == s) ? 1.0f : 0.0f;
                item_p[pair]   = 0.0f;
            }
            continue;
        }
        const float4 qt = reinterpret_cast<const float4 *>(a.conv_o + static_cast<int64_t>(t0 + t) * 3 * ch + qo)[lane];
        const int32_t d0 = lane * 4;
        const float   dec0 = expf(s_G[t][d0 + 0] - s_G[s][d0 + 0]);
        const float   dec1 = expf(s_G[t][d0 + 1] - s_G[s][d0 + 1]);
        const float   dec2 = expf(s_G[t][d0 + 2] - s_G[s][d0 + 2]);
        const float   dec3 = expf(s_G[t][d0 + 3] - s_G[s][d0 + 3]);
        const float   ks0 = s_K[s][d0 + 0], ks1 = s_K[s][d0 + 1], ks2 = s_K[s][d0 + 2], ks3 = s_K[s][d0 + 3];
        float         dp = fmaf(dec0 * qt.x, ks0, fmaf(dec1 * qt.y, ks1, fmaf(dec2 * qt.z, ks2, dec3 * qt.w * ks3)));
        dp               = warp_sum(dp);
        float da         = 0.0f;
        if (s < t) {
            da = fmaf(dec0 * s_K[t][d0 + 0], ks0,
                      fmaf(dec1 * s_K[t][d0 + 1], ks1,
                           fmaf(dec2 * s_K[t][d0 + 2], ks2, dec3 * s_K[t][d0 + 3] * ks3)));
            da = warp_sum(da);
        }
        if (lane == 0) {
            s_A[t][s]    = (s < t) ? (s_beta[t] * da) : 1.0f;
            item_p[pair] = dp;
        }
    }
    __syncthreads();

    // Unit lower triangular inversion T = (I + A_strict)^(-1) in-place in s_A
    for (int32_t r = 1; r < nt; ++r) {
        float val = 0.0f;
        if (tid < r) {
            val = -s_A[r][tid];
            for (int32_t m = tid + 1; m < r; ++m) {
                val = fmaf(-s_A[r][m], s_A[m][tid], val);
            }
        }
        __syncthreads();
        if (tid < r) {
            s_A[r][tid] = val;
        }
        __syncthreads();
    }

    // W[t, d] = sum_{s <= t} T[t, s] * (beta[s] * exp(G[s, d]) * k[s, d])
    for (int32_t idx = tid; idx < C * D; idx += 256) {
        const int32_t s = idx >> 7;
        const int32_t d = idx & 127;
        s_K[s][d]       = (s < nt) ? (s_beta[s] * expf(s_G[s][d]) * s_K[s][d]) : 0.0f;
    }
    __syncthreads();
    for (int32_t idx = tid; idx < C * D; idx += 256) {
        const int32_t t = idx >> 7;
        const int32_t d = idx & 127;
        if (t < nt) {
            float sum = 0.0f;
            for (int32_t s = 0; s <= t; ++s) {
                sum = fmaf(s_A[t][s], s_K[s][d], sum);
            }
            item_w[idx] = sum;
        } else {
            item_w[idx] = 0.0f;
        }
    }
    __syncthreads();

    // U[t, j] = sum_{s <= t} T[t, s] * (beta[s] * v[s, j])
    for (int32_t idx = tid; idx < C * D; idx += 256) {
        const int32_t s = idx >> 7;
        const int32_t j = idx & 127;
        s_K[s][j]       = (s < nt) ? (s_beta[s] * a.conv_o[static_cast<int64_t>(t0 + s) * 3 * ch + 2 * ch + qo + j]) : 0.0f;
    }
    __syncthreads();
    for (int32_t idx = tid; idx < C * D; idx += 256) {
        const int32_t t = idx >> 7;
        const int32_t j = idx & 127;
        if (t < nt) {
            float sum = 0.0f;
            for (int32_t s = 0; s <= t; ++s) {
                sum = fmaf(s_A[t][s], s_K[s][j], sum);
            }
            item_u[idx] = sum;
        } else {
            item_u[idx] = 0.0f;
        }
    }
}

// SMEM-tiled chunk-32 state scan for KDA. Grid: n_h * 4 (32 value rows/CTA), Block: 256 (16x16 x 2x2 micro-tile).
__global__ __launch_bounds__(256, 2) void kda_wy_scan_kernel(kda_args a, int32_t T_wy) {
    constexpr int32_t C   = k_kda_wy_bt;
    constexpr int32_t D   = k_kda_wy_d;
    constexpr int32_t DLD = D + 4;
    constexpr int32_t CLD = C + 1;

    const int32_t h        = static_cast<int32_t>(blockIdx.x) >> 2;
    const int32_t j0       = (static_cast<int32_t>(blockIdx.x) & 3) * 32;
    const int32_t tid      = static_cast<int32_t>(threadIdx.x);
    const int32_t tx       = tid & 15;
    const int32_t ty       = tid >> 4;
    const int32_t ch       = a.n_h * D;
    const int32_t qo       = h * D;
    const int32_t n_chunks = (T_wy + C - 1) / C;
    const float   osc      = rsqrtf(static_cast<float>(D));

    __shared__ float S_s[32 * DLD];
    __shared__ float Buf0[C * CLD];
    __shared__ float Buf1[C * CLD];
    __shared__ float eg_s[D];

    float * s_base = a.state + (static_cast<int64_t>(h) * D + j0) * D;
#pragma unroll 4
    for (int32_t i = 0; i < 16; ++i) {
        const int32_t idx      = tid + i * 256;
        const int32_t r        = idx >> 7;
        const int32_t c        = idx & 127;
        S_s[r * DLD + c]       = s_base[r * D + c];
    }
    __syncthreads();

    for (int32_t chunk = 0; chunk < n_chunks; ++chunk) {
        const int32_t t0 = chunk * C;
        const int32_t nt = min(C, T_wy - t0);

        const float * item      = a.prefill_ws + (static_cast<int64_t>(chunk) * a.n_h + h) * k_kda_wy_item;
        const float * item_w    = item;
        const float * item_u    = item + C * D;
        const float * item_qsc  = item + 2 * C * D;
        const float * item_kend = item + 3 * C * D;
        const float * item_p    = item + 4 * C * D;
        const float * item_eg   = item + 4 * C * D + C * C;

        if (tid < D) {
            eg_s[tid] = item_eg[tid];
        }

        // Phase A: W @ S^T and Q_sc @ S^T simultaneously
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
                Buf1[r * CLD + c] = item_qsc[r * D + k0 + c];
            }
            __syncthreads();
#pragma unroll 4
            for (int32_t kk = 0; kk < 32; ++kk) {
                const float s0 = S_s[tx * DLD + k0 + kk];
                const float s1 = S_s[(tx + 16) * DLD + k0 + kk];
                const float w0 = Buf0[ty * CLD + kk],        w1 = Buf0[(ty + 16) * CLD + kk];
                const float q0 = Buf1[ty * CLD + kk],        q1 = Buf1[(ty + 16) * CLD + kk];
                aw00 = fmaf(w0, s0, aw00); aw01 = fmaf(w0, s1, aw01);
                aw10 = fmaf(w1, s0, aw10); aw11 = fmaf(w1, s1, aw11);
                aq00 = fmaf(q0, s0, aq00); aq01 = fmaf(q0, s1, aq01);
                aq10 = fmaf(q1, s0, aq10); aq11 = fmaf(q1, s1, aq11);
            }
            __syncthreads();
        }

        // Delta = U - W @ S^T into Buf0; load P into Buf1
        Buf0[ty * CLD + tx]             = (ty < nt)      ? (item_u[ty * D + j0 + tx]             - aw00) : 0.0f;
        Buf0[ty * CLD + tx + 16]        = (ty < nt)      ? (item_u[ty * D + j0 + tx + 16]        - aw01) : 0.0f;
        Buf0[(ty + 16) * CLD + tx]      = (ty + 16 < nt) ? (item_u[(ty + 16) * D + j0 + tx]      - aw10) : 0.0f;
        Buf0[(ty + 16) * CLD + tx + 16] = (ty + 16 < nt) ? (item_u[(ty + 16) * D + j0 + tx + 16] - aw11) : 0.0f;
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t idx = tid + i * 256;
            const int32_t r   = idx >> 5;
            const int32_t c   = idx & 31;
            Buf1[r * CLD + c] = item_p[r * C + c];
        }
        __syncthreads();

        // Phase B: O = (Q_sc @ S^T + P @ Delta) * osc
#pragma unroll 4
        for (int32_t s = 0; s < C; ++s) {
            const float p0 = Buf1[ty * CLD + s],        p1 = Buf1[(ty + 16) * CLD + s];
            const float d0 = Buf0[s * CLD + tx],        d1 = Buf0[s * CLD + tx + 16];
            aq00 = fmaf(p0, d0, aq00); aq01 = fmaf(p0, d1, aq01);
            aq10 = fmaf(p1, d0, aq10); aq11 = fmaf(p1, d1, aq11);
        }
        if (ty < nt) {
            float * o0 = a.out + static_cast<int64_t>(t0 + ty) * ch + qo + j0;
            o0[tx]      = aq00 * osc;
            o0[tx + 16] = aq01 * osc;
        }
        if (ty + 16 < nt) {
            float * o1 = a.out + static_cast<int64_t>(t0 + ty + 16) * ch + qo + j0;
            o1[tx]      = aq10 * osc;
            o1[tx + 16] = aq11 * osc;
        }
        __syncthreads();

        // Phase C: S_end[j, d] = eg_end[d] * S[j, d] + Delta^T @ K_end
#pragma unroll 1
        for (int32_t k0 = 0; k0 < D; k0 += 32) {
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                const int32_t idx = tid + i * 256;
                const int32_t r   = idx >> 5;
                const int32_t c   = idx & 31;
                Buf1[r * CLD + c] = item_kend[r * D + k0 + c];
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
            const float eg0 = eg_s[k0 + tx];
            const float eg1 = eg_s[k0 + tx + 16];
            S_s[ty * DLD + k0 + tx]             = fmaf(eg0, S_s[ty * DLD + k0 + tx],             ds00);
            S_s[ty * DLD + k0 + tx + 16]        = fmaf(eg1, S_s[ty * DLD + k0 + tx + 16],        ds01);
            S_s[(ty + 16) * DLD + k0 + tx]      = fmaf(eg0, S_s[(ty + 16) * DLD + k0 + tx],      ds10);
            S_s[(ty + 16) * DLD + k0 + tx + 16] = fmaf(eg1, S_s[(ty + 16) * DLD + k0 + tx + 16], ds11);
            __syncthreads();
        }
    }

#pragma unroll 4
    for (int32_t i = 0; i < 16; ++i) {
        const int32_t idx  = tid + i * 256;
        const int32_t r    = idx >> 7;
        const int32_t c    = idx & 127;
        s_base[r * D + c]  = S_s[r * DLD + c];
    }
}

__global__ __launch_bounds__(256) void kda_recur_tail_kernel(kda_args a, int32_t t_start, int32_t T) {
    const int32_t bph  = a.hd >> 3;
    const int32_t h    = static_cast<int32_t>(blockIdx.x) / bph;
    const int32_t jb   = static_cast<int32_t>(blockIdx.x) - h * bph;
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t j    = jb * 8 + warp;
    const int32_t ch   = a.n_h * a.hd;
    const int32_t qo   = h * a.hd;
    const float   osc  = rsqrtf(static_cast<float>(a.hd));

    float * s_row = a.state + (static_cast<int64_t>(h) * a.hd + j) * a.hd;
    float4  s4    = reinterpret_cast<const float4 *>(s_row)[lane];
    for (int32_t t = t_start; t < T; ++t) {
        const float * cr = a.conv_o + static_cast<int64_t>(t) * 3 * ch;
        const float4  q4 = reinterpret_cast<const float4 *>(cr + qo)[lane];
        const float4  k4 = reinterpret_cast<const float4 *>(cr + ch + qo)[lane];
        const float   vj = cr[2 * ch + qo + j];
        const float4  g4 = reinterpret_cast<const float4 *>(a.g + static_cast<int64_t>(t) * ch + qo)[lane];
        const float   bt = a.beta[static_cast<int64_t>(t) * a.n_h + h];
        s4.x *= expf(g4.x);
        s4.y *= expf(g4.y);
        s4.z *= expf(g4.z);
        s4.w *= expf(g4.w);
        const float sk    = warp_sum(s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w);
        const float delta = (vj - sk) * bt;
        s4.x              = fmaf(k4.x, delta, s4.x);
        s4.y              = fmaf(k4.y, delta, s4.y);
        s4.z              = fmaf(k4.z, delta, s4.z);
        s4.w              = fmaf(k4.w, delta, s4.w);
        const float oj    = warp_sum(s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w);
        if (lane == 0) {
            a.out[static_cast<int64_t>(t) * ch + qo + j] = oj * osc;
        }
    }
    reinterpret_cast<float4 *>(s_row)[lane] = s4;
}

// ---- KDA: out = RMSNorm(o, ssm_norm) * sigmoid(W_g x), f32 rows and their q8 rows ----
// grid (n_h, T), hd threads (a warp a q8 block)
__global__ void kda_out_kernel(kda_args a) {
    __shared__ float s_red[32];
    const int32_t    h    = static_cast<int32_t>(blockIdx.x);
    const int32_t    t    = static_cast<int32_t>(blockIdx.y);
    const int32_t    d    = static_cast<int32_t>(threadIdx.x);
    const int32_t    lane = d & 31;
    const int32_t    ch   = a.n_h * a.hd;
    const int64_t    off  = static_cast<int64_t>(t) * ch + h * a.hd + d;
    const float      v    = a.out[off];
    const float      r    = rsqrtf(block_sum(v * v, s_red) / static_cast<float>(a.hd) + a.eps);
    const float      gz   = a.proj[static_cast<int64_t>(t) * a.ld + 4 * ch + h * a.hd + d];
    const float      o    = v * r * a.ssm_norm[d] * sigmoid_f(gz);
    a.out[off]            = o;
    if (a.out_q8 != nullptr) {
        const float   amax = warp_max(fabsf(o));
        const float   dd   = amax / 127.0f;
        const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int32_t q    = max(-127, min(127, __float2int_rn(o * inv)));
        const float   qs   = warp_sum(static_cast<float>(q));
        q8a_blk *     qb   = reinterpret_cast<q8a_blk *>(a.out_q8) + (off >> 5);
        qb->qs[lane]       = static_cast<int8_t>(q);
        if (lane == 0) {
            qb->d = dd;
            qb->s = dd * qs;
        }
    }
}

// ---- KDA: commit *d_n_acc recorded rows of every layer (blockIdx.y the layer) ----
__global__ __launch_bounds__(256) void kda_commit_state_kernel(float * state, const float * rec_k, const float * rec_v,
                                                               const float * rec_g, const float * rec_b,
                                                               const int32_t * d_n_acc, int32_t n_h, int32_t hd) {
    const int32_t n_acc = *d_n_acc;
    if (n_acc <= 0) {
        return;
    }
    const int32_t layer = static_cast<int32_t>(blockIdx.y);
    const int32_t bph   = hd >> 3;
    const int32_t h     = static_cast<int32_t>(blockIdx.x) / bph;
    const int32_t jb    = static_cast<int32_t>(blockIdx.x) - h * bph;
    const int32_t warp  = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane  = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t j     = jb * 8 + warp;
    const int32_t ch    = n_h * hd;
    const int32_t qo    = h * hd;
    const int64_t rs    = static_cast<int64_t>(k_max_b) * ch; // a layer's records

    float *       s_row = state + static_cast<int64_t>(layer) * n_h * hd * hd + (static_cast<int64_t>(h) * hd + j) * hd;
    const float * lk    = rec_k + layer * rs;
    const float * lv    = rec_v + layer * rs;
    const float * lg    = rec_g + layer * rs;
    const float * lb    = rec_b + static_cast<int64_t>(layer) * k_max_b * n_h;
    float4        s4    = reinterpret_cast<const float4 *>(s_row)[lane];
    for (int32_t t = 0; t < n_acc; ++t) {
        const float4 k4 = reinterpret_cast<const float4 *>(lk + static_cast<int64_t>(t) * ch + qo)[lane];
        const float4 g4 = reinterpret_cast<const float4 *>(lg + static_cast<int64_t>(t) * ch + qo)[lane];
        const float  vj = lv[static_cast<int64_t>(t) * ch + qo + j];
        const float  bt = lb[static_cast<int64_t>(t) * n_h + h];
        s4.x *= expf(g4.x);
        s4.y *= expf(g4.y);
        s4.z *= expf(g4.z);
        s4.w *= expf(g4.w);
        const float sk    = warp_sum(s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w);
        const float delta = (vj - sk) * bt;
        s4.x              = fmaf(k4.x, delta, s4.x);
        s4.y              = fmaf(k4.y, delta, s4.y);
        s4.z              = fmaf(k4.z, delta, s4.z);
        s4.w              = fmaf(k4.w, delta, s4.w);
    }
    reinterpret_cast<float4 *>(s_row)[lane] = s4;
}

__global__ void kda_commit_conv_kernel(float * conv, const float * rec_x, const int32_t * d_n_acc, int32_t ch3) {
    const int32_t n_acc = *d_n_acc;
    const int32_t c     = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t layer = static_cast<int32_t>(blockIdx.y);
    if (n_acc <= 0 || c >= ch3) {
        return;
    }
    float *       lc = conv + static_cast<int64_t>(layer) * 3 * ch3;
    const float * rx = rec_x + static_cast<int64_t>(layer) * k_max_b * ch3;
    float         h0 = lc[c], h1 = lc[ch3 + c], h2 = lc[2 * ch3 + c];
    for (int32_t t = 0; t < n_acc; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = rx[static_cast<int64_t>(t) * ch3 + c];
    }
    lc[c]           = h0;
    lc[ch3 + c]     = h1;
    lc[2 * ch3 + c] = h2;
}

// ---- MLA: the compressed KV row and the q_pe RoPE ----
// ggml rope, NORM mode: pairs (2i, 2i + 1), theta = pos * freq_scale * base^(-2i / n_rot)
__device__ __forceinline__ void rope_pair(float x0, float x1, int32_t i, int32_t pos, float base, float fscale,
                                          float & o0, float & o1) {
    const float theta_scale = powf(base, -2.0f / static_cast<float>(k_mla_rot));
    const float theta       = fscale * static_cast<float>(pos) * powf(theta_scale, static_cast<float>(i));
    const float c = cosf(theta), s = sinf(theta);
    o0 = x0 * c - x1 * s;
    o1 = x0 * s + x1 * c;
}

// grid (1 + n_h, B), 256 threads: block 0 the KV row, block 1 + h head h's q_pe
__global__ __launch_bounds__(256) void mla_prep_kernel(mla_prep_args a) {
    __shared__ float s_red[32];
    const int32_t    blk = static_cast<int32_t>(blockIdx.x);
    const int32_t    b   = static_cast<int32_t>(blockIdx.y);
    const int32_t    tid = static_cast<int32_t>(threadIdx.x);
    const int32_t    pos = (a.d_pos != nullptr ? *a.d_pos : a.host_pos) + b;
    if (blk == 0) {
        const float * kv  = a.kv_a + static_cast<int64_t>(b) * a.ld_kv;
        uint16_t *    dst = a.cache + static_cast<int64_t>(pos) * k_mla_row;
        const float   v0  = kv[tid];
        const float   v1  = kv[tid + 256];
        const float   r   = rsqrtf(block_sum(v0 * v0 + v1 * v1, s_red) / static_cast<float>(k_mla_lat) + a.eps);
        dst[tid]          = f32_to_half(v0 * r * a.kv_norm[tid]);
        dst[tid + 256]    = f32_to_half(v1 * r * a.kv_norm[tid + 256]);
        if (tid < k_mla_rot / 2) {
            float o0, o1;
            rope_pair(kv[k_mla_lat + 2 * tid], kv[k_mla_lat + 2 * tid + 1], tid, pos, a.freq_base, a.freq_scale, o0,
                      o1);
            dst[k_mla_lat + 2 * tid]     = f32_to_half(o0);
            dst[k_mla_lat + 2 * tid + 1] = f32_to_half(o1);
        }
        return;
    }
    const int32_t h = blk - 1;
    if (tid < k_mla_rot / 2) {
        const float * qp = a.q + static_cast<int64_t>(b) * a.ld_q + static_cast<int64_t>(h) * a.qk_head + a.qk_nope;
        float *       qa = a.q_att + static_cast<int64_t>(b) * a.ld_qa + static_cast<int64_t>(h) * k_mla_row + k_mla_lat;
        float         o0, o1;
        rope_pair(qp[2 * tid], qp[2 * tid + 1], tid, pos, a.freq_base, a.freq_scale, o0, o1);
        qa[2 * tid]     = o0;
        qa[2 * tid + 1] = o1;
    }
}

// ---- MLA attention (FP16 compressed KV, F32 math, online softmax) ----
// grid (n_split, ceil(B * n_h / k_mla_rpb)); a warp a query row r = b * n_h + h, the block's rows share each key tile
// (k_mla_tk rows of 576 FP16 in LDS, 18 KiB). A lane holds the query dims of granules lane, lane + 32, lane + 64 (8
// dims a granule, 72 granules) and the latent output dims of granules lane, lane + 32.

constexpr int32_t k_mla_tk  = 16;
constexpr int32_t k_mla_rpb = 16;
constexpr int32_t k_mla_gr  = k_mla_row / 8; // 72

template <bool PREFILL>
__global__ __launch_bounds__(k_mla_rpb * 32) void mla_attn_kernel(mla_attn_args a, int32_t B, int32_t n_split,
                                                                  float * part, float * out) {
    __shared__ uint4 s_k[k_mla_tk * k_mla_gr];
    const int32_t    warp  = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t    lane  = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t    tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t    nthr  = k_mla_rpb * 32;
    const int32_t    split = static_cast<int32_t>(blockIdx.x);
    const int32_t    rows  = B * a.n_h;
    const int32_t    r0    = static_cast<int32_t>(blockIdx.y) * k_mla_rpb;
    const int32_t    r     = r0 + warp;
    const bool       valid = r < rows;
    const int32_t    pos0  = a.d_pos != nullptr ? *a.d_pos : a.host_pos;
    const int32_t    b     = valid ? r / a.n_h : 0;
    const int32_t    h     = valid ? r - b * a.n_h : 0;
    const int32_t    qp    = pos0 + b;

    // the block's keys [0, the last row's position], cut into n_split chunks of whole tiles
    const int32_t bhi    = pos0 + (min(rows, r0 + k_mla_rpb) - 1) / a.n_h;
    const int32_t n_keys = bhi + 1;
    int32_t       chunk  = (n_keys + n_split - 1) / n_split;
    chunk                = (chunk + k_mla_tk - 1) / k_mla_tk * k_mla_tk;
    const int32_t s_lo   = split * chunk;
    const int32_t s_hi   = min(bhi, s_lo + chunk - 1);

    float qv[24];
    {
        const float * q = a.q + static_cast<int64_t>(b) * a.ldq + static_cast<int64_t>(h) * k_mla_row;
#pragma unroll
        for (int g3 = 0; g3 < 3; ++g3) {
            const int32_t gi = lane + 32 * g3;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                qv[g3 * 8 + e] = (valid && gi < k_mla_gr) ? q[gi * 8 + e] * a.scale : 0.0f;
            }
        }
    }
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        o[i] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    const uint4 * kc = reinterpret_cast<const uint4 *>(a.cache);
    for (int32_t t0 = s_lo; t0 <= s_hi; t0 += k_mla_tk) {
        __syncthreads(); // the previous tile is consumed
        for (int32_t i = tid; i < k_mla_tk * k_mla_gr; i += nthr) {
            const int32_t kk  = i / k_mla_gr;
            const int32_t gi  = i - kk * k_mla_gr;
            const int32_t key = t0 + kk;
            s_k[i]            = key <= s_hi ? kc[static_cast<int64_t>(key) * k_mla_gr + gi] : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        if (!valid || t0 > qp) {
            continue;
        }
        float sc[k_mla_tk];
#pragma unroll
        for (int kk = 0; kk < k_mla_tk; ++kk) {
            float s = 0.0f;
#pragma unroll
            for (int g3 = 0; g3 < 3; ++g3) {
                const int32_t gi = lane + 32 * g3;
                if (g3 < 2 || gi < k_mla_gr) {
                    const uint4     kv = s_k[kk * k_mla_gr + gi];
                    const __half2 * h2 = reinterpret_cast<const __half2 *>(&kv);
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 k2 = __half22float2(h2[e]);
                        s = fmaf(qv[g3 * 8 + 2 * e], k2.x, s);
                        s = fmaf(qv[g3 * 8 + 2 * e + 1], k2.y, s);
                    }
                }
            }
            s             = warp_sum(s);
            const int32_t key = t0 + kk;
            sc[kk]        = (key > qp || key > s_hi) ? -INFINITY : s;
        }
        float mt = -INFINITY;
#pragma unroll
        for (int kk = 0; kk < k_mla_tk; ++kk) {
            mt = fmaxf(mt, sc[kk]);
        }
        if (mt == -INFINITY) {
            continue;
        }
        const float mn   = fmaxf(m, mt);
        const float corr = __expf(m - mn);
        l *= corr;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o[i] *= corr;
        }
#pragma unroll
        for (int kk = 0; kk < k_mla_tk; ++kk) {
            const float p = __expf(sc[kk] - mn);
            l += p;
#pragma unroll
            for (int g2 = 0; g2 < 2; ++g2) {
                const uint4     vv = s_k[kk * k_mla_gr + lane + 32 * g2];
                const __half2 * h2 = reinterpret_cast<const __half2 *>(&vv);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 v2      = __half22float2(h2[e]);
                    o[g2 * 8 + 2 * e]     = fmaf(p, v2.x, o[g2 * 8 + 2 * e]);
                    o[g2 * 8 + 2 * e + 1] = fmaf(p, v2.y, o[g2 * 8 + 2 * e + 1]);
                }
            }
        }
        m = mn;
    }
    if (!valid) {
        return;
    }
    if constexpr (PREFILL) {
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        float *     dst = out + static_cast<int64_t>(r) * k_mla_lat;
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                dst[(lane + 32 * g2) * 8 + e] = o[g2 * 8 + e] * inv;
            }
        }
    } else {
        float * dst = part + (static_cast<int64_t>(r) * n_split + split) * (k_mla_lat + 2);
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                dst[(lane + 32 * g2) * 8 + e] = o[g2 * 8 + e];
            }
        }
        if (lane == 0) {
            dst[k_mla_lat]     = m;
            dst[k_mla_lat + 1] = l;
        }
    }
}

// Dot2 MLA prefill kernel (16 warps/CTA, 16 keys/tile, 18 KiB LDS, same occupancy as scalar):
// Uses FP16-register Q (12 VGPRs vs 24) and v_dot2_f32_f16 for both Q@K^T (576 dim) and
// paired-key P@V (512 dim) directly from s_k in F32 accumulation with zero extra LDS.
__global__ __launch_bounds__(k_mla_rpb * 32) void mla_attn_prefill_dot2_kernel(mla_attn_args a, int32_t B,
                                                                               float * out) {
    __shared__ uint4 s_k[k_mla_tk * k_mla_gr]; // 16 * 72 * 16 B = 18 KiB

    const int32_t warp  = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane  = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t nthr  = k_mla_rpb * 32;
    const int32_t rows  = B * a.n_h;
    const int32_t r0    = static_cast<int32_t>(blockIdx.y) * k_mla_rpb;
    const int32_t r     = r0 + warp;
    const bool    valid = r < rows;
    const int32_t pos0  = a.host_pos;
    const int32_t b     = valid ? r / a.n_h : 0;
    const int32_t h     = valid ? r - b * a.n_h : 0;
    const int32_t qp    = pos0 + b;
    const int32_t bhi   = pos0 + (min(rows, r0 + k_mla_rpb) - 1) / a.n_h;

    uint32_t qh[12];
    {
        const float * q = a.q + static_cast<int64_t>(b) * a.ldq + static_cast<int64_t>(h) * k_mla_row;
#pragma unroll
        for (int g3 = 0; g3 < 3; ++g3) {
            const int32_t gi = lane + 32 * g3;
            if (valid && gi < k_mla_gr) {
                const float4 v0 = *reinterpret_cast<const float4 *>(q + gi * 8 + 0);
                const float4 v1 = *reinterpret_cast<const float4 *>(q + gi * 8 + 4);
                qh[g3 * 4 + 0]  = fn::fattn::detail::pack_f16x2(v0.x * a.scale, v0.y * a.scale);
                qh[g3 * 4 + 1]  = fn::fattn::detail::pack_f16x2(v0.z * a.scale, v0.w * a.scale);
                qh[g3 * 4 + 2]  = fn::fattn::detail::pack_f16x2(v1.x * a.scale, v1.y * a.scale);
                qh[g3 * 4 + 3]  = fn::fattn::detail::pack_f16x2(v1.z * a.scale, v1.w * a.scale);
            } else {
                qh[g3 * 4 + 0] = 0u; qh[g3 * 4 + 1] = 0u; qh[g3 * 4 + 2] = 0u; qh[g3 * 4 + 3] = 0u;
            }
        }
    }

    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        o[i] = 0.0f;
    }
    float         m  = -INFINITY;
    float         l  = 0.0f;
    const uint4 * kc = reinterpret_cast<const uint4 *>(a.cache);

    for (int32_t t0 = 0; t0 <= bhi; t0 += k_mla_tk) {
        __syncthreads();
        for (int32_t i = tid; i < k_mla_tk * k_mla_gr; i += nthr) {
            const int32_t kk  = i / k_mla_gr;
            const int32_t gi  = i - kk * k_mla_gr;
            const int32_t key = t0 + kk;
            s_k[i]            = key <= bhi ? kc[static_cast<int64_t>(key) * k_mla_gr + gi] : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        if (!valid || t0 > qp) {
            continue;
        }

        const bool full_tile = (t0 + k_mla_tk - 1 <= qp) && (t0 + k_mla_tk - 1 <= bhi);
        float      sc[k_mla_tk];
#pragma unroll
        for (int kk = 0; kk < k_mla_tk; ++kk) {
            float s = 0.0f;
            {
                const uint4 kv0 = s_k[kk * k_mla_gr + lane];
                s               = fn::fattn::detail::fdot2_u32(qh[0], kv0.x, s);
                s               = fn::fattn::detail::fdot2_u32(qh[1], kv0.y, s);
                s               = fn::fattn::detail::fdot2_u32(qh[2], kv0.z, s);
                s               = fn::fattn::detail::fdot2_u32(qh[3], kv0.w, s);
            }
            {
                const uint4 kv1 = s_k[kk * k_mla_gr + lane + 32];
                s               = fn::fattn::detail::fdot2_u32(qh[4], kv1.x, s);
                s               = fn::fattn::detail::fdot2_u32(qh[5], kv1.y, s);
                s               = fn::fattn::detail::fdot2_u32(qh[6], kv1.z, s);
                s               = fn::fattn::detail::fdot2_u32(qh[7], kv1.w, s);
            }
            if (lane < k_mla_gr - 64) {
                const uint4 kv2 = s_k[kk * k_mla_gr + lane + 64];
                s               = fn::fattn::detail::fdot2_u32(qh[8], kv2.x, s);
                s               = fn::fattn::detail::fdot2_u32(qh[9], kv2.y, s);
                s               = fn::fattn::detail::fdot2_u32(qh[10], kv2.z, s);
                s               = fn::fattn::detail::fdot2_u32(qh[11], kv2.w, s);
            }
            s = warp_sum(s);
            if (full_tile) {
                sc[kk] = s;
            } else {
                const int32_t key = t0 + kk;
                sc[kk]            = (key > qp || key > bhi) ? -INFINITY : s;
            }
        }

        float mt = -INFINITY;
#pragma unroll
        for (int kk = 0; kk < k_mla_tk; ++kk) {
            mt = fmaxf(mt, sc[kk]);
        }
        if (mt == -INFINITY) {
            continue;
        }
        const float mn   = fmaxf(m, mt);
        const float corr = __expf(m - mn);
        l *= corr;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            o[i] *= corr;
        }

#pragma unroll
        for (int kp = 0; kp < k_mla_tk / 2; ++kp) {
            const float    p0 = __expf(sc[kp * 2 + 0] - mn);
            const float    p1 = __expf(sc[kp * 2 + 1] - mn);
            l += p0 + p1;
            const uint32_t pp = fn::fattn::detail::pack_f16x2(p0, p1);
#pragma unroll
            for (int g2 = 0; g2 < 2; ++g2) {
                const uint4 a4 = s_k[(kp * 2 + 0) * k_mla_gr + lane + 32 * g2];
                const uint4 b4 = s_k[(kp * 2 + 1) * k_mla_gr + lane + 32 * g2];
                o[g2 * 8 + 0]  = fn::fattn::detail::fdot2_u32(pp, fn::fattn::detail::pack_lo16(a4.x, b4.x), o[g2 * 8 + 0]);
                o[g2 * 8 + 1]  = fn::fattn::detail::fdot2_u32(pp, fn::fattn::detail::pack_hi16(a4.x, b4.x), o[g2 * 8 + 1]);
                o[g2 * 8 + 2]  = fn::fattn::detail::fdot2_u32(pp, fn::fattn::detail::pack_lo16(a4.y, b4.y), o[g2 * 8 + 2]);
                o[g2 * 8 + 3]  = fn::fattn::detail::fdot2_u32(pp, fn::fattn::detail::pack_hi16(a4.y, b4.y), o[g2 * 8 + 3]);
                o[g2 * 8 + 4]  = fn::fattn::detail::fdot2_u32(pp, fn::fattn::detail::pack_lo16(a4.z, b4.z), o[g2 * 8 + 4]);
                o[g2 * 8 + 5]  = fn::fattn::detail::fdot2_u32(pp, fn::fattn::detail::pack_hi16(a4.z, b4.z), o[g2 * 8 + 5]);
                o[g2 * 8 + 6]  = fn::fattn::detail::fdot2_u32(pp, fn::fattn::detail::pack_lo16(a4.w, b4.w), o[g2 * 8 + 6]);
                o[g2 * 8 + 7]  = fn::fattn::detail::fdot2_u32(pp, fn::fattn::detail::pack_hi16(a4.w, b4.w), o[g2 * 8 + 7]);
            }
        }
        m = mn;
    }

    if (!valid) {
        return;
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float *     dst = out + static_cast<int64_t>(r) * k_mla_lat;
#pragma unroll
    for (int g2 = 0; g2 < 2; ++g2) {
        reinterpret_cast<float4 *>(dst + (lane + 32 * g2) * 8 + 0)[0] =
            make_float4(o[g2 * 8 + 0] * inv, o[g2 * 8 + 1] * inv, o[g2 * 8 + 2] * inv, o[g2 * 8 + 3] * inv);
        reinterpret_cast<float4 *>(dst + (lane + 32 * g2) * 8 + 4)[0] =
            make_float4(o[g2 * 8 + 4] * inv, o[g2 * 8 + 5] * inv, o[g2 * 8 + 6] * inv, o[g2 * 8 + 7] * inv);
    }
}

// the splits' partials of row r combined: f32 latent rows [B * n_h][512] and their q8 rows. 512 threads
__global__ __launch_bounds__(k_mla_lat) void mla_combine_kernel(const float * part, int32_t n_split, float * out,
                                                                q8a_blk * out_q8) {
    const int32_t r    = static_cast<int32_t>(blockIdx.x);
    const int32_t d    = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = d & 31;
    const float * p    = part + static_cast<int64_t>(r) * n_split * (k_mla_lat + 2);
    float         M    = -INFINITY;
    for (int32_t s = 0; s < n_split; ++s) {
        M = fmaxf(M, p[s * (k_mla_lat + 2) + k_mla_lat]);
    }
    float acc = 0.0f, L = 0.0f;
    if (M != -INFINITY) {
        for (int32_t s = 0; s < n_split; ++s) {
            const float * ps = p + s * (k_mla_lat + 2);
            const float   ms = ps[k_mla_lat];
            if (ms == -INFINITY) {
                continue;
            }
            const float f = __expf(ms - M);
            acc           = fmaf(f, ps[d], acc);
            L             = fmaf(f, ps[k_mla_lat + 1], L);
        }
    }
    const float   v   = L > 0.0f ? acc / L : 0.0f;
    const int64_t off = static_cast<int64_t>(r) * k_mla_lat + d;
    out[off]          = v;
    if (out_q8 != nullptr) {
        const float   amax = warp_max(fabsf(v));
        const float   dd   = amax / 127.0f;
        const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int32_t q    = max(-127, min(127, __float2int_rn(v * inv)));
        const float   qs   = warp_sum(static_cast<float>(q));
        q8a_blk *     qb   = out_q8 + (off >> 5);
        qb->qs[lane]       = static_cast<int8_t>(q);
        if (lane == 0) {
            qb->d = dd;
            qb->s = dd * qs;
        }
    }
}

// v[b][h][d] *= sigmoid(gate[b * ld_gate + h]); q8 rows. grid (n_h, B), hd threads (hd % 32 == 0)
__global__ void head_gate_kernel(float * v, int32_t hd, int32_t n_h, const float * gate, int32_t ld_gate,
                                 q8a_blk * q8) {
    const int32_t h    = static_cast<int32_t>(blockIdx.x);
    const int32_t b    = static_cast<int32_t>(blockIdx.y);
    const int32_t d    = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = d & 31;
    const int64_t off  = (static_cast<int64_t>(b) * n_h + h) * hd + d;
    const float   o    = v[off] * sigmoid_f(gate[static_cast<int64_t>(b) * ld_gate + h]);
    v[off]             = o;
    if (q8 != nullptr) {
        const float   amax = warp_max(fabsf(o));
        const float   dd   = amax / 127.0f;
        const float   inv  = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int32_t q    = max(-127, min(127, __float2int_rn(o * inv)));
        const float   qs   = warp_sum(static_cast<float>(q));
        q8a_blk *     qb   = q8 + (off >> 5);
        qb->qs[lane]       = static_cast<int8_t>(q);
        if (lane == 0) {
            qb->d = dd;
            qb->s = dd * qs;
        }
    }
}


// ---- Head ----

// ---- Head: the local argmax of each logits row (greater value, then the lower index) ----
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
        while (static_cast<int32_t>(p2p_load_u32(p2p.flag_rem + ch * k_flag_stride + 1) - (seq - 2u)) < 0) {
        }
#ifndef FNFL_HIP
        __threadfence_system();
#endif
    }
    seq                 = __shfl_sync(0xffffffffu, seq, 0);
    const int32_t  slot = static_cast<int32_t>(seq & 1u) * 16;
    uint32_t *     mine = reinterpret_cast<uint32_t *>(p2p.xbuf + slot);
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
        p2p_store_u32(p2p.flag_loc + ch * k_flag_stride, seq);
        while (static_cast<int32_t>(p2p_load_u32(p2p.flag_rem + ch * k_flag_stride) - seq) < 0) {
        }
#ifndef FNFL_HIP
        __threadfence_system();
#endif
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
// one block of 512 threads: a warp a token (gating, grouped top-k, weights), then the local experts' tiles in token
// order (thread e scans the pairs for expert e0 + e: deterministic). Expert e lives in lane e % 32, register e / 32.

constexpr int32_t k_route_max_pairs = k_prefill_chunk * k_top_k_max;
constexpr int32_t k_tile_words      = 2 + 2 * k_moe_tb;
constexpr int32_t k_route_threads   = 512;
constexpr int32_t k_route_epl       = k_max_experts / 32; // 16

// the two greatest of a multiset kept as (a1 >= a2), merged with another such pair
__device__ __forceinline__ void top2_merge(float & a1, float & a2, float b1, float b2) {
    if (a1 >= b1) {
        a2 = fmaxf(a2, b1);
    } else {
        a2 = fmaxf(a1, b2);
        a1 = b1;
    }
}

template <bool GROUPED>
__global__ __launch_bounds__(k_route_threads) void moe_route_kernel(const float * logits, int32_t T, route_args r,
                                                                    int32_t tb, int32_t max_tiles, int32_t blas_min,
                                                                    int32_t * sel_e, float * sel_w, int32_t * tiles,
                                                                    int32_t * tiles_n, int32_t * exp_cnt,
                                                                    int32_t * exp_off, int32_t * grp_tok,
                                                                    int32_t * grp_slot) {
    __shared__ int32_t s_sel[k_route_max_pairs];
    __shared__ int32_t s_off[k_max_experts + 1];
    __shared__ int32_t s_goff[GROUPED ? (k_max_experts + 1) : 1];
    const int32_t      tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t      lane  = tid & 31, warp = tid >> 5;
    constexpr int32_t  nwarp = k_route_threads / 32;
    const int32_t      n_exp = r.n_exp;

    for (int32_t t = warp; t < T; t += nwarp) {
        const float * lg = logits + static_cast<int64_t>(t) * n_exp;
        float         p[k_route_epl];   // the gating probabilities
        float         sel[k_route_epl]; // the selection scores (probs + bias; -inf: masked or picked)
        if (r.gating == 1) {
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < k_route_epl; ++j) {
                const int32_t e = j * 32 + lane;
                p[j]            = e < n_exp ? lg[e] : -INFINITY;
                mx              = fmaxf(mx, p[j]);
            }
            mx        = warp_max(mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < k_route_epl; ++j) {
                p[j] = (j * 32 + lane) < n_exp ? __expf(p[j] - mx) : 0.0f;
                sum += p[j];
            }
            const float inv = 1.0f / warp_sum(sum);
#pragma unroll
            for (int j = 0; j < k_route_epl; ++j) {
                p[j] *= inv;
            }
        } else {
#pragma unroll
            for (int j = 0; j < k_route_epl; ++j) {
                const int32_t e = j * 32 + lane;
                p[j]            = e < n_exp ? sigmoid_f(lg[e]) : 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < k_route_epl; ++j) {
            const int32_t e = j * 32 + lane;
            sel[j]          = e < n_exp ? p[j] + (r.probs_b != nullptr ? r.probs_b[e] : 0.0f) : -INFINITY;
        }
        if (r.n_group > 1 && r.n_group_used < r.n_group) {
            // group g = experts [g * gs, (g + 1) * gs), gs a multiple of 32: registers [g * jpg, (g + 1) * jpg)
            const int32_t jpg    = n_exp / r.n_group / 32;
            float         gscore = -INFINITY; // lane g holds group g's score
            for (int32_t g = 0; g < r.n_group; ++g) {
                float a1 = -INFINITY, a2 = -INFINITY;
#pragma unroll
                for (int j = 0; j < k_route_epl; ++j) {
                    if (j / jpg == g) {
                        top2_merge(a1, a2, sel[j], -INFINITY);
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float b1 = __shfl_xor_sync(0xffffffffu, a1, off);
                    const float b2 = __shfl_xor_sync(0xffffffffu, a2, off);
                    top2_merge(a1, a2, b1, b2);
                }
                if (lane == g) {
                    gscore = a1 + a2;
                }
            }
            uint32_t keep = 0;
            for (int32_t k = 0; k < r.n_group_used; ++k) {
                float   bv = lane < r.n_group && !((keep >> lane) & 1u) ? gscore : -INFINITY;
                int32_t bi = lane < r.n_group && !((keep >> lane) & 1u) ? lane : 0x7fffffff;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (bi < 32) {
                    keep |= 1u << bi;
                }
            }
#pragma unroll
            for (int j = 0; j < k_route_epl; ++j) {
                if (!((keep >> (j / jpg)) & 1u)) {
                    sel[j] = -INFINITY;
                }
            }
        }
        float   wsum = 0.0f;
        float   wk   = 0.0f; // lane k keeps pick k
        int32_t ek   = 0;
        for (int32_t k = 0; k < r.top_k; ++k) {
            float   bv = -INFINITY;
            float   bp = 0.0f;
            int32_t bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < k_route_epl; ++j) {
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
            if (bi == 0x7fffffff) { // fewer candidates than top_k (not for valid hparams): a zero-weight pick
                bi = k;
                bp = 0.0f;
            } else if ((bi & 31) == lane) {
#pragma unroll
                for (int j = 0; j < k_route_epl; ++j) {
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
        if (r.norm) {
            wk = wk / fmaxf(wsum, 6.103515625e-5f); // ggml's renormalization clamp
        }
        if (lane < r.top_k) {
            const int32_t slot = t * r.top_k + lane;
            sel_e[slot]        = ek;
            sel_w[slot]        = wk * r.w_scale;
            s_sel[slot]        = ek;
        }
    }
    __syncthreads();
    const int32_t n_pairs = T * r.top_k;
    const int32_t e0 = r.e0, e_n = r.e_n;
    int32_t       cnt     = 0;
    if (tid < e_n) {
        for (int32_t i = 0; i < n_pairs; ++i) {
            cnt += s_sel[i] == e0 + tid ? 1 : 0;
        }
    }
    const bool    hot = GROUPED && tid < e_n && cnt >= blas_min;
    const int32_t nt  = (tid < e_n && !hot) ? (cnt + tb - 1) / tb : 0;
    const int32_t hc  = hot ? cnt : 0;
    s_off[tid + 1]    = nt;
    if constexpr (GROUPED) {
        s_goff[tid + 1] = hc;
    }
    if (tid == 0) {
        s_off[0] = 0;
        if constexpr (GROUPED) {
            s_goff[0] = 0;
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int32_t e = 1; e <= k_max_experts; ++e) {
            s_off[e] += s_off[e - 1];
            if constexpr (GROUPED) {
                s_goff[e] += s_goff[e - 1];
            }
        }
        const int32_t nt_tot = min(s_off[k_max_experts], max_tiles);
        *tiles_n             = nt_tot;
        if constexpr (GROUPED) {
            exp_cnt[e_n] = nt_tot;
        }
    }
    __syncthreads();
    if constexpr (GROUPED) {
        if (tid < e_n) {
            exp_cnt[tid] = cnt;
            exp_off[tid] = s_goff[tid];
            if (hot) {
                int32_t go = s_goff[tid];
                for (int32_t i = 0; i < n_pairs; ++i) {
                    if (s_sel[i] == e0 + tid) {
                        grp_tok[go]  = i / r.top_k;
                        grp_slot[go] = i;
                        ++go;
                    }
                }
            }
        }
    }
    if (tid < e_n && nt > 0) {
        int32_t   ti  = s_off[tid];
        int32_t   n   = 0;
        int32_t * rec = nullptr;
        for (int32_t i = 0; i < n_pairs && ti < max_tiles; ++i) {
            if (s_sel[i] != e0 + tid) {
                continue;
            }
            if (n == 0) {
                rec    = tiles + static_cast<int64_t>(ti) * k_tile_words;
                rec[0] = tid;
                rec[1] = 0;
            }
            rec[2 + n]            = i / r.top_k;
            rec[2 + k_moe_tb + n] = i;
            rec[1]                = ++n;
            if (n == tb) {
                n = 0;
                ++ti;
            }
        }
    }
}

// a tile's q8a rows of h (32 values a block), from s_h[b][32]
template <int NB>
__device__ __forceinline__ void store_h_q8(const float (&s_h)[NB][32], int32_t n, int32_t nblk, int32_t tile,
                                           q8a_blk * hq) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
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

// h = swiglu_clamp(gate . x, up . x) of a tile's tokens for 32 intermediate rows a block (gate and up in one format F)
template <qfmt F, int NB>
__global__ __launch_bounds__(128) void moe_gate_up_kernel(moe_gu g, const int32_t * tiles, const int32_t * tiles_n,
                                                          const q8a_blk * xq, int32_t q8_ld, q8a_blk * hq,
                                                          const uint32_t * grid, float limit) {
    __shared__ uint32_t s_grid[grid_of<F>::words];
    __shared__ float    s_h[NB][32];
    const int32_t       tile = static_cast<int32_t>(blockIdx.y);
    if (tile >= *tiles_n) {
        return; // uniform over the block
    }
    const uint32_t * gtab = grid_lds<F>::load(grid, s_grid);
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
    const uint8_t * gbase = g.gate + static_cast<int64_t>(el) * g.gate_stride;
    const uint8_t * ubase = g.up + static_cast<int64_t>(el) * g.up_stride;
    const int32_t   j0    = static_cast<int32_t>(blockIdx.x) * 32;
    // P (gate, up) row pairs a warp step (rows jj, jj + 4): each xq load feeds 2 P rows
    constexpr int P = gu_pairs<F, NB, true>::value;
    for (int32_t jj = warp; jj < 32; jj += 4 * P) {
        const uint8_t * rows[2 * P];
#pragma unroll
        for (int p = 0; p < P; ++p) {
            const int64_t j = j0 + jj + 4 * p;
            rows[2 * p]     = gbase + j * g.gate_rb;
            rows[2 * p + 1] = ubase + j * g.up_rb;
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
                    s_h[b][jj + 4 * p] = swiglu_f(gv, uv, limit);
                }
            }
        }
    }
    __syncthreads();
    store_h_q8<NB>(s_h, n, g.n_ff >> 5, tile, hq);
}

// the gate and up formats differ: UP false writes gate . x (f32) into gf[tile][b][n_ff]; UP true computes up . x,
// combines it with gf and writes the q8a rows of h
template <qfmt F, int NB, bool UP>
__global__ __launch_bounds__(128) void moe_proj_kernel(moe_gu g, const int32_t * tiles, const int32_t * tiles_n,
                                                       const q8a_blk * xq, int32_t q8_ld, q8a_blk * hq, float * gf,
                                                       const uint32_t * grid, float limit) {
    __shared__ uint32_t s_grid[grid_of<F>::words];
    __shared__ float    s_h[NB][32];
    const int32_t       tile = static_cast<int32_t>(blockIdx.y);
    if (tile >= *tiles_n) {
        return;
    }
    const uint32_t * gtab = grid_lds<F>::load(grid, s_grid);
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
    const uint8_t * base = UP ? g.up + static_cast<int64_t>(el) * g.up_stride
                              : g.gate + static_cast<int64_t>(el) * g.gate_stride;
    const int64_t   rb   = UP ? g.up_rb : g.gate_rb;
    const int32_t   j0   = static_cast<int32_t>(blockIdx.x) * 32;
    float *         gt   = gf + static_cast<int64_t>(tile) * k_moe_tb * g.n_ff;
    for (int32_t jj = warp; jj < 32; jj += 8) {
        const uint8_t * rows[2] = {base + (j0 + jj) * rb, base + (j0 + jj + 4) * rb};
        float           acc[2][NB];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                acc[rr][b] = 0.0f;
            }
        }
        dot_rows<F, NB, 2, moe_xb<F, NB, k_moe_proj>>(rows, 2, g.cols, xf, xr, tile_n<NB>(n), lane, gtab, acc);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (b >= tile_n<NB>(n)) {
                    break;
                }
                const float   v = warp_sum(acc[rr][b]);
                const int32_t j = jj + 4 * rr;
                if (lane == 0 && b < n) {
                    if constexpr (UP) {
                        s_h[b][j] = swiglu_f(gt[static_cast<int64_t>(b) * g.n_ff + j0 + j], v, limit);
                    } else {
                        gt[static_cast<int64_t>(b) * g.n_ff + j0 + j] = v;
                    }
                }
            }
        }
    }
    if constexpr (UP) {
        __syncthreads();
        store_h_q8<NB>(s_h, n, g.n_ff >> 5, tile, hq);
    } else {
        (void) hq;
    }
}

// y[slot * D + r] = sel_w[slot] * (down_e[r] . h): 4 warps x R rows a block
template <qfmt F, int NB>
__global__ __launch_bounds__(128) void moe_down_kernel(moe_down dn, const int32_t * tiles, const int32_t * tiles_n,
                                                       const q8a_blk * hq, const float * sel_w, float * y,
                                                       const uint32_t * grid) {
    constexpr int R = warp_rows<NB>::value;
    __shared__ uint32_t s_grid[grid_of<F>::words];
    const int32_t       tile = static_cast<int32_t>(blockIdx.y);
    if (tile >= *tiles_n) {
        return;
    }
    const uint32_t * gtab = grid_lds<F>::load(grid, s_grid);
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

// one warp a 256-weight superblock (K-quants, IQ4_XS, IQ3_S); 4 warps a block
template <qfmt F>
__global__ __launch_bounds__(128) void dequant_sb_kernel(qmat w, uint16_t * __restrict__ dst, const uint32_t * grid) {
    __shared__ uint32_t s_grid[grid_of<F>::words];
    const uint32_t *    gtab  = grid_lds<F>::load(grid, s_grid);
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
    } else if constexpr (F == qfmt::iq3_s) {
        // lane: sub-block t = lane / 4, qs bytes 2 (lane % 4) and + 1 (8 weights)
        const uint8_t * bp  = row + sb * 110;
        const int32_t   t   = lane >> 2, q = lane & 3;
        const float     d   = half_to_f32(ld_u16(bp));
        const uint2     qs8 = ld_u64_2aligned(bp + 2 + 8 * t);
        const uint32_t  qh  = bp[66 + t];
        const uint32_t  sg  = ld_u32_2aligned(bp + 74 + 4 * t);
        const uint32_t  sc  = (bp[106 + (t >> 1)] >> (4 * (t & 1))) & 0xFu;
        const float     db  = d * static_cast<float>(1 + 2 * static_cast<int32_t>(sc));
        const uint32_t  w0  = static_cast<uint32_t>(iq3s_word(gtab, qs8, qh, sg, 2 * q));
        const uint32_t  w1  = static_cast<uint32_t>(iq3s_word(gtab, qs8, qh, sg, 2 * q + 1));
        *reinterpret_cast<uint2 *>(out_sb + 32 * t + 8 * q)     = pack4_i8_f16(w0, db);
        *reinterpret_cast<uint2 *>(out_sb + 32 * t + 8 * q + 4) = pack4_i8_f16(w1, db);
    }
}

// 32-weight blocks: Q8_0 8 threads a block (4 weights each), Q4_0 / IQ4_NL 4 threads a block (8 weights each)
template <qfmt F>
__global__ void dequant_blk32_kernel(qmat w, uint16_t * __restrict__ dst) {
    constexpr int32_t tpb    = F == qfmt::q8_0 ? 8 : 4;
    const int64_t     tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t     blk_id = tid / tpb;
    const int32_t     i      = static_cast<int32_t>(tid % tpb);
    const int32_t     nblk_r = w.cols >> 5;
    if (blk_id >= static_cast<int64_t>(w.rows) * nblk_r) {
        return;
    }
    const int32_t r     = static_cast<int32_t>(blk_id / nblk_r);
    const int32_t blk   = static_cast<int32_t>(blk_id - static_cast<int64_t>(r) * nblk_r);
    uint16_t *    out_b = dst + static_cast<int64_t>(r) * w.cols + (static_cast<int64_t>(blk) << 5);
    if constexpr (F == qfmt::q8_0) {
        const uint8_t * bp = w.data + static_cast<int64_t>(r) * w.row_bytes + blk * 34;
        *reinterpret_cast<uint2 *>(out_b + 4 * i) = pack4_i8_f16(ld_u32_2aligned(bp + 2 + 4 * i), half_to_f32(ld_u16(bp)));
    } else {
        const uint8_t * bp = w.data + static_cast<int64_t>(r) * w.row_bytes + blk * 18;
        const float     d  = half_to_f32(ld_u16(bp));
        const uint32_t  u  = ld_u32_2aligned(bp + 2 + 4 * i);
        uint32_t        lo, hi;
        if constexpr (F == qfmt::iq4_nl) {
            lo = iq4_nibbles_lo(u);
            hi = iq4_nibbles_hi(u);
        } else {
            lo = pack4_i8(static_cast<int32_t>(u & 0xFu) - 8, static_cast<int32_t>((u >> 8) & 0xFu) - 8,
                          static_cast<int32_t>((u >> 16) & 0xFu) - 8, static_cast<int32_t>((u >> 24) & 0xFu) - 8);
            hi = pack4_i8(static_cast<int32_t>((u >> 4) & 0xFu) - 8, static_cast<int32_t>((u >> 12) & 0xFu) - 8,
                          static_cast<int32_t>((u >> 20) & 0xFu) - 8, static_cast<int32_t>((u >> 28) & 0xFu) - 8);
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
    const int32_t r   = static_cast<int32_t>(idx4 / c4);
    const int32_t c   = static_cast<int32_t>(idx4 - static_cast<int64_t>(r) * c4);
    const uint8_t * p = w.data + static_cast<int64_t>(r) * w.row_bytes;
    uint2 out;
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

// any format, a thread an element (the 2-bit IQ / IQ3_XXS / Q2_0 dense weights: rare outside the experts)
__global__ void dequant_generic_kernel(qmat w, uint16_t * __restrict__ dst, const uint32_t * grid) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(w.rows) * w.cols) {
        return;
    }
    const int64_t r = i / w.cols;
    const int32_t c = static_cast<int32_t>(i - r * w.cols);
    dst[i]          = f32_to_half(decode_elem(w.data + r * w.row_bytes, w.fmt, c, grid));
}

void launch_dequant(const qmat & w, uint16_t * dst, const uint32_t * grid, cudaStream_t st) {
    const int64_t nsb   = static_cast<int64_t>(w.rows) * (w.cols >> 8);
    const auto    sb_gr = static_cast<uint32_t>((nsb + 3) / 4);
    const int64_t nb32  = static_cast<int64_t>(w.rows) * (w.cols >> 5);
    const int64_t n4    = static_cast<int64_t>(w.rows) * (w.cols >> 2);
    switch (w.fmt) {
        case qfmt::q4_k:   dequant_sb_kernel<qfmt::q4_k><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::q5_k:   dequant_sb_kernel<qfmt::q5_k><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::q6_k:   dequant_sb_kernel<qfmt::q6_k><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::iq4_xs: dequant_sb_kernel<qfmt::iq4_xs><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::iq3_s:  dequant_sb_kernel<qfmt::iq3_s><<<sb_gr, 128, 0, st>>>(w, dst, grid); break;
        case qfmt::q8_0:
            dequant_blk32_kernel<qfmt::q8_0><<<static_cast<uint32_t>((nb32 * 8 + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        case qfmt::q4_0:
            dequant_blk32_kernel<qfmt::q4_0><<<static_cast<uint32_t>((nb32 * 4 + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        case qfmt::iq4_nl:
            dequant_blk32_kernel<qfmt::iq4_nl><<<static_cast<uint32_t>((nb32 * 4 + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        case qfmt::f32:
            dequant_dense4_kernel<qfmt::f32><<<static_cast<uint32_t>((n4 + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        case qfmt::f16:
            dequant_dense4_kernel<qfmt::f16><<<static_cast<uint32_t>((n4 + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        case qfmt::bf16:
            dequant_dense4_kernel<qfmt::bf16><<<static_cast<uint32_t>((n4 + 255) / 256), 256, 0, st>>>(w, dst);
            break;
        default: {
            const int64_t n = static_cast<int64_t>(w.rows) * w.cols;
            dequant_generic_kernel<<<static_cast<uint32_t>((n + 255) / 256), 256, 0, st>>>(w, dst, grid);
            break;
        }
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

__global__ void swiglu_rows_kernel(const float * gu, int32_t n, float * out, int32_t T, float limit) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(T) * n) {
        return;
    }
    const int64_t t = i / n;
    const int64_t c = i - t * n;
    out[i]          = swiglu_f(gu[t * 2 * n + c], gu[t * 2 * n + n + c], limit);
}

// Grouped MoE prefill helpers: gather x -> scaled FP16, fused clamped SwiGLU -> scaled FP16, weighted scatter -> moe_y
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

__global__ __launch_bounds__(256) void moe_swiglu_to_f16_kernel(float * __restrict__ gu, int32_t n_ff, float limit,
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
        const float v = swiglu_f(g_row[i], u_row[i], limit);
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

// the MLA absorptions' activations: row t of every head (x[t * ldx + h * x_hs + k], k < K) to FP16 a[h][t][K], one
// power-of-two scale a row t over all heads
__global__ void act_heads_to_f16_kernel(const float * x, int32_t ldx, int32_t x_hs, int32_t n_heads, int32_t K,
                                        int32_t T, uint16_t * a, float * a_scale) {
    __shared__ float s_red[32];
    const int32_t    t   = static_cast<int32_t>(blockIdx.x);
    const int32_t    tid = static_cast<int32_t>(threadIdx.x);
    const int32_t    n   = n_heads * K;
    const float *    row = x + static_cast<int64_t>(t) * ldx;
    float            mx  = 0.0f;
    for (int32_t i = tid; i < n; i += static_cast<int32_t>(blockDim.x)) {
        const int32_t h = i / K;
        mx              = fmaxf(mx, fabsf(row[static_cast<int64_t>(h) * x_hs + (i - h * K)]));
    }
    mx = warp_max(mx);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = mx;
    }
    __syncthreads();
    float amax = 0.0f;
    for (int32_t w = 0; w < static_cast<int32_t>(blockDim.x >> 5); ++w) {
        amax = fmaxf(amax, s_red[w]);
    }
    float scale = 1.0f;
    if (amax > 8192.0f) {
        scale = exp2f(ceilf(log2f(amax / 8192.0f)));
    }
    const float inv = 1.0f / scale;
    for (int32_t i = tid; i < n; i += static_cast<int32_t>(blockDim.x)) {
        const int32_t h = i / K;
        const int32_t k = i - h * K;
        a[(static_cast<int64_t>(h) * T + t) * K + k] = f32_to_half(row[static_cast<int64_t>(h) * x_hs + k] * inv);
    }
    if (tid == 0) {
        a_scale[t] = scale;
    }
}

cudaStream_t to_stream(void * s) {
    return static_cast<cudaStream_t>(s);
}

#define BM3_DENSE_FORMATS(X)                                                                                        \
    X(qfmt::q8_0) X(qfmt::q4_0) X(qfmt::iq4_nl) X(qfmt::q4_k) X(qfmt::q5_k) X(qfmt::q6_k) X(qfmt::iq4_xs)          \
    X(qfmt::iq3_s) X(qfmt::iq2_xxs) X(qfmt::iq2_xs) X(qfmt::iq2_s) X(qfmt::iq3_xxs) X(qfmt::q2_0) X(qfmt::f32)      \
    X(qfmt::f16) X(qfmt::bf16)
#define BM3_QUANT_FORMATS(X)                                                                                        \
    X(qfmt::q8_0) X(qfmt::q4_0) X(qfmt::iq4_nl) X(qfmt::q4_k) X(qfmt::q5_k) X(qfmt::q6_k) X(qfmt::iq4_xs)          \
    X(qfmt::iq3_s) X(qfmt::iq2_xxs) X(qfmt::iq2_xs) X(qfmt::iq2_s) X(qfmt::iq3_xxs) X(qfmt::q2_0)

template <int NB>
void launch_gemv_nb(const qmat & w, const float * x, int32_t ldx, const q8a_blk * xq, int32_t q8_ld, float * y,
                    int32_t ldy, const uint32_t * grid, int32_t nb, const head_strides & hs, int32_t n_heads,
                    cudaStream_t st) {
    constexpr int32_t rpb = 4 * warp_rows<NB>::value;
    const dim3        gr(static_cast<uint32_t>((w.rows + rpb - 1) / rpb), static_cast<uint32_t>(n_heads));
#define BM3_GEMV(FMT)                                                                                               \
    case FMT: gemv_kernel<FMT, NB><<<gr, 128, 0, st>>>(w, x, ldx, xq, q8_ld, y, ldy, grid, nb, hs); break;
    switch (w.fmt) {
        BM3_DENSE_FORMATS(BM3_GEMV)
        default: break;
    }
#undef BM3_GEMV
}

void gemv_any(const qmat & w, const float * x, int32_t ldx, const q8a_blk * xq, int32_t q8_ld, float * y, int32_t ldy,
              int32_t B, const uint32_t * grid, const head_strides & hs, int32_t n_heads, cudaStream_t st) {
    switch (B) {
        case 1: launch_gemv_nb<1>(w, x, ldx, xq, q8_ld, y, ldy, grid, B, hs, n_heads, st); break;
        case 2: launch_gemv_nb<2>(w, x, ldx, xq, q8_ld, y, ldy, grid, B, hs, n_heads, st); break;
        case 3: launch_gemv_nb<3>(w, x, ldx, xq, q8_ld, y, ldy, grid, B, hs, n_heads, st); break;
        case 4: launch_gemv_nb<4>(w, x, ldx, xq, q8_ld, y, ldy, grid, B, hs, n_heads, st); break;
        case 5: launch_gemv_nb<5>(w, x, ldx, xq, q8_ld, y, ldy, grid, B, hs, n_heads, st); break;
        case 6:
        case 7:
        case 8: launch_gemv_nb<k_nb_pad>(w, x, ldx, xq, q8_ld, y, ldy, grid, B, hs, n_heads, st); break;
        default: break;
    }
}

template <qfmt F, int NB>
uint32_t swiglu_blocks(const qmat & wg) {
    constexpr int32_t rpb = 4 * gu_pairs<F, NB, false>::value;
    return static_cast<uint32_t>((wg.rows + rpb - 1) / rpb);
}

template <int NB>
void launch_swiglu_nb(const qmat & wg, const qmat & wu, const float * x, int32_t ldx, const q8a_blk * xq,
                      int32_t q8_ld, float * out, int32_t ldo, const uint32_t * grid, int32_t nb, float limit,
                      cudaStream_t st) {
#define BM3_SWIGLU(FMT)                                                                                             \
    case FMT:                                                                                                       \
        swiglu_kernel<FMT, NB><<<swiglu_blocks<FMT, NB>(wg), 128, 0, st>>>(wg, wu, x, ldx, xq, q8_ld, out, ldo,     \
                                                                            grid, nb, limit);                       \
        break;
    switch (wg.fmt) {
        BM3_DENSE_FORMATS(BM3_SWIGLU)
        default: break;
    }
#undef BM3_SWIGLU
}

template <int NB>
void launch_moe_gu_nb(const moe_gu & g, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles,
                      const q8a_blk * xq, int32_t q8_ld, q8a_blk * hq, float * gf, float limit, const uint32_t * grid,
                      cudaStream_t st) {
    const dim3 gr(static_cast<uint32_t>(g.n_ff / 32), static_cast<uint32_t>(max_tiles));
    if (g.gate_fmt == g.up_fmt) {
#define BM3_GU(FMT)                                                                                                 \
    case FMT:                                                                                                       \
        moe_gate_up_kernel<FMT, NB><<<gr, 128, 0, st>>>(g, tiles, tiles_n, xq, q8_ld, hq, grid, limit);             \
        break;
        switch (g.gate_fmt) {
            BM3_QUANT_FORMATS(BM3_GU)
            default: break;
        }
#undef BM3_GU
        return;
    }
#define BM3_GP(FMT)                                                                                                 \
    case FMT:                                                                                                       \
        moe_proj_kernel<FMT, NB, false><<<gr, 128, 0, st>>>(g, tiles, tiles_n, xq, q8_ld, hq, gf, grid, limit);     \
        break;
    switch (g.gate_fmt) {
        BM3_QUANT_FORMATS(BM3_GP)
        default: break;
    }
#undef BM3_GP
#define BM3_UP(FMT)                                                                                                 \
    case FMT:                                                                                                       \
        moe_proj_kernel<FMT, NB, true><<<gr, 128, 0, st>>>(g, tiles, tiles_n, xq, q8_ld, hq, gf, grid, limit);      \
        break;
    switch (g.up_fmt) {
        BM3_QUANT_FORMATS(BM3_UP)
        default: break;
    }
#undef BM3_UP
}

template <int NB>
void launch_moe_down_nb(const moe_down & dn, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles,
                        const q8a_blk * hq, const float * sel_w, float * y, const uint32_t * grid, cudaStream_t st) {
    constexpr int32_t rpb = 4 * warp_rows<NB>::value;
    const dim3        gr(static_cast<uint32_t>((dn.rows + rpb - 1) / rpb), static_cast<uint32_t>(max_tiles));
#define BM3_DN(FMT)                                                                                                 \
    case FMT: moe_down_kernel<FMT, NB><<<gr, 128, 0, st>>>(dn, tiles, tiles_n, hq, sel_w, y, grid); break;
    switch (dn.fmt) {
        BM3_QUANT_FORMATS(BM3_DN)
        default: break;
    }
#undef BM3_DN
}

#ifdef FNFL_HIP
#define BM3_GEMM_ALGO HIPBLAS_GEMM_DEFAULT
#else
#define BM3_GEMM_ALGO CUBLAS_GEMM_DEFAULT
#endif

} // namespace

// ---- Host launchers ----

void gemv(const qmat & w, const float * x_f32, int32_t ldx, const uint8_t * x_q8, int32_t q8_ld, float * y,
          int32_t ldy, int32_t B, const uint32_t * grid, void * stream) {
    gemv_any(w, x_f32, ldx, reinterpret_cast<const q8a_blk *>(x_q8), q8_ld, y, ldy, B, grid, head_strides{}, 1,
             to_stream(stream));
}

void gemv_heads(const qmat & w, size_t w_hs, int32_t n_heads, const float * x_f32, int32_t ldx, int32_t x_hs,
                const uint8_t * x_q8, int32_t q8_ld, int32_t q8_hs, float * y, int32_t ldy, int32_t y_hs, int32_t B,
                const uint32_t * grid, void * stream) {
    head_strides hs;
    hs.w_hs = static_cast<int64_t>(w_hs);
    hs.x_hs = x_hs;
    hs.q_hs = q8_hs;
    hs.y_hs = y_hs;
    gemv_any(w, x_f32, ldx, reinterpret_cast<const q8a_blk *>(x_q8), q8_ld, y, ldy, B, grid, hs, n_heads,
             to_stream(stream));
}

void gemv_swiglu(const qmat & wg, const qmat & wu, const float * x_f32, int32_t ldx, const uint8_t * x_q8,
                 int32_t q8_ld, float * out, int32_t ldo, float * tmp, int32_t B, float limit, const uint32_t * grid,
                 void * stream) {
    const cudaStream_t st = to_stream(stream);
    const auto *       xq = reinterpret_cast<const q8a_blk *>(x_q8);
    if (wg.fmt == wu.fmt) {
        switch (B) {
            case 1: launch_swiglu_nb<1>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, limit, st); break;
            case 2: launch_swiglu_nb<2>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, limit, st); break;
            case 3: launch_swiglu_nb<3>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, limit, st); break;
            case 4: launch_swiglu_nb<4>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, limit, st); break;
            case 5: launch_swiglu_nb<5>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, limit, st); break;
            case 6:
            case 7:
            case 8: launch_swiglu_nb<k_nb_pad>(wg, wu, x_f32, ldx, xq, q8_ld, out, ldo, grid, B, limit, st); break;
            default: break;
        }
        return;
    }
    gemv(wg, x_f32, ldx, x_q8, q8_ld, tmp, wg.rows, B, grid, stream);
    gemv(wu, x_f32, ldx, x_q8, q8_ld, out, ldo, B, grid, stream);
    const dim3 gr(static_cast<uint32_t>((wg.rows + 255) / 256), static_cast<uint32_t>(B));
    swiglu_combine_kernel<<<gr, 256, 0, st>>>(tmp, wg.rows, out, ldo, wg.rows, B, limit);
}

void quantize_q8(const float * x, int32_t ldx, uint8_t * q8, int32_t B, int32_t K, void * stream) {
    const dim3 blk(32, 8);
    const dim3 gr(static_cast<uint32_t>((K / 32 + 7) / 8), static_cast<uint32_t>(B));
    quantize_q8_kernel<<<gr, blk, 0, to_stream(stream)>>>(x, ldx, 0, 1, reinterpret_cast<q8a_blk *>(q8), B, K);
}

void quantize_q8_heads(const float * x, int32_t ldx, int32_t x_hs, int32_t n_heads, int32_t K, uint8_t * q8,
                       int32_t B, void * stream) {
    const dim3 blk(32, 8);
    const dim3 gr(static_cast<uint32_t>((K / 32 + 7) / 8), static_cast<uint32_t>(B * n_heads));
    quantize_q8_kernel<<<gr, blk, 0, to_stream(stream)>>>(x, ldx, x_hs, n_heads, reinterpret_cast<q8a_blk *>(q8),
                                                          B * n_heads, K);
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

void kda_forward(const kda_args & a, int32_t B, void * stream) {
    const cudaStream_t st  = to_stream(stream);
    const int32_t      ch3 = 3 * a.n_h * a.hd;
    if (!a.speculative && B >= k_kda_wy_bt && a.hd == k_kda_wy_d && a.d_conv == 4 && a.prefill_ws != nullptr &&
        kda_wy_enabled()) {
        const size_t state_bytes = static_cast<size_t>(a.n_h) * a.hd * a.hd * sizeof(float);
        if (a.snap == -1 && a.ckpt_state != nullptr) {
            (void) cudaMemcpyAsync(a.ckpt_state, a.state, state_bytes, cudaMemcpyDeviceToDevice, st);
        }
        const dim3 g_conv(static_cast<uint32_t>((ch3 + 63) / 64), static_cast<uint32_t>((B + 31) / 32));
        kda_conv_prefill_kernel<<<g_conv, 64, 0, st>>>(a, B);
        kda_conv_state_update_kernel<<<static_cast<uint32_t>((ch3 + 255) / 256), 256, 0, st>>>(a, B);
        kda_gates_kernel<<<dim3(static_cast<uint32_t>(3 * a.n_h), static_cast<uint32_t>(B)),
                           static_cast<uint32_t>(a.hd), 0, st>>>(a);

        const int32_t T_wy     = (a.snap >= 0 && a.snap < B - 1) ? (a.snap + 1) : B;
        const int32_t n_chunks = (T_wy + k_kda_wy_bt - 1) / k_kda_wy_bt;
        const dim3    g_prep(static_cast<uint32_t>(n_chunks), static_cast<uint32_t>(a.n_h));
        kda_wy_prep_kernel<<<g_prep, 256, 0, st>>>(a, T_wy);
        kda_wy_scan_kernel<<<static_cast<uint32_t>(a.n_h * 4), 256, 0, st>>>(a, T_wy);

        if (a.snap >= 0 && a.snap < B && a.ckpt_state != nullptr) {
            (void) cudaMemcpyAsync(a.ckpt_state, a.state, state_bytes, cudaMemcpyDeviceToDevice, st);
        }
        if (T_wy < B) {
            kda_recur_tail_kernel<<<static_cast<uint32_t>(a.n_h * (a.hd >> 3)), 256, 0, st>>>(a, T_wy, B);
        }
        kda_out_kernel<<<dim3(static_cast<uint32_t>(a.n_h), static_cast<uint32_t>(B)), static_cast<uint32_t>(a.hd), 0,
                         st>>>(a);
        return;
    }
    kda_conv_kernel<<<static_cast<uint32_t>((ch3 + 127) / 128), 128, 0, st>>>(a, B);
    kda_gates_kernel<<<dim3(static_cast<uint32_t>(3 * a.n_h), static_cast<uint32_t>(B)),
                       static_cast<uint32_t>(a.hd), 0, st>>>(a);
    kda_recur_kernel<<<static_cast<uint32_t>(a.n_h * (a.hd >> 3)), 256, 0, st>>>(a, B);
    kda_out_kernel<<<dim3(static_cast<uint32_t>(a.n_h), static_cast<uint32_t>(B)), static_cast<uint32_t>(a.hd), 0,
                     st>>>(a);
}

void kda_commit(float * state, float * conv, const float * rec_x, const float * rec_k, const float * rec_v,
                const float * rec_g, const float * rec_b, const int32_t * d_n_acc, int32_t n_kda, int32_t n_h,
                int32_t hd, int32_t d_conv, void * stream) {
    (void) d_conv; // 4 (the loader refuses others)
    if (n_kda <= 0) {
        return;
    }
    const cudaStream_t st  = to_stream(stream);
    const int32_t      ch3 = 3 * n_h * hd;
    kda_commit_state_kernel<<<dim3(static_cast<uint32_t>(n_h * (hd >> 3)), static_cast<uint32_t>(n_kda)), 256, 0,
                              st>>>(state, rec_k, rec_v, rec_g, rec_b, d_n_acc, n_h, hd);
    kda_commit_conv_kernel<<<dim3(static_cast<uint32_t>((ch3 + 255) / 256), static_cast<uint32_t>(n_kda)), 256, 0,
                             st>>>(conv, rec_x, d_n_acc, ch3);
}

void mla_prep(const mla_prep_args & a, int32_t B, void * stream) {
    mla_prep_kernel<<<dim3(static_cast<uint32_t>(1 + a.n_h), static_cast<uint32_t>(B)), 256, 0, to_stream(stream)>>>(
        a);
}

void mla_attention_decode(const mla_attn_args & a, int32_t B, float * part, float * out, uint8_t * out_q8,
                          void * stream) {
    const cudaStream_t st   = to_stream(stream);
    const int32_t      rows = B * a.n_h;
    const dim3         gr(static_cast<uint32_t>(k_mla_splits), static_cast<uint32_t>((rows + k_mla_rpb - 1) / k_mla_rpb));
    mla_attn_kernel<false><<<gr, k_mla_rpb * 32, 0, st>>>(a, B, k_mla_splits, part, nullptr);
    mla_combine_kernel<<<static_cast<uint32_t>(rows), k_mla_lat, 0, st>>>(part, k_mla_splits, out,
                                                                          reinterpret_cast<q8a_blk *>(out_q8));
}

void mla_attention_prefill(const mla_attn_args & a, int32_t T, float * out, void * stream) {
    const int32_t rows = T * a.n_h;
    const dim3    gr(1u, static_cast<uint32_t>((rows + k_mla_rpb - 1) / k_mla_rpb));
    if (fn::fattn::enabled() && a.d_pos == nullptr) {
        mla_attn_prefill_dot2_kernel<<<gr, k_mla_rpb * 32, 0, to_stream(stream)>>>(a, T, out);
        return;
    }
    mla_attn_kernel<true><<<gr, k_mla_rpb * 32, 0, to_stream(stream)>>>(a, T, 1, nullptr, out);
}

void head_gate(float * v, int32_t hd, int32_t n_h, const float * gate, int32_t ld_gate, uint8_t * q8, int32_t B,
               void * stream) {
    head_gate_kernel<<<dim3(static_cast<uint32_t>(n_h), static_cast<uint32_t>(B)), static_cast<uint32_t>(hd), 0,
                       to_stream(stream)>>>(v, hd, n_h, gate, ld_gate, reinterpret_cast<q8a_blk *>(q8));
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
    moe_route_kernel<false><<<1, k_route_threads, 0, to_stream(stream)>>>(
        logits, T, r, tb, max_tiles, 0, sel_e, sel_w, tiles, tiles_n, nullptr, nullptr, nullptr, nullptr);
}

void moe_route_grouped(const float * logits, int32_t T, const route_args & r, int32_t tb, int32_t max_tiles,
                       int32_t blas_min, int32_t * sel_e, float * sel_w, int32_t * tiles, int32_t * tiles_n,
                       int32_t * exp_cnt, int32_t * exp_off, int32_t * grp_tok, int32_t * grp_slot, void * stream) {
    moe_route_kernel<true><<<1, k_route_threads, 0, to_stream(stream)>>>(
        logits, T, r, tb, max_tiles, blas_min, sel_e, sel_w, tiles, tiles_n, exp_cnt, exp_off, grp_tok, grp_slot);
}

void moe_prefill_expert_blas(void * blas, const moe_gu & g, const moe_down & dn, int32_t el, int32_t cnt,
                             const float * x, const int32_t * grp_tok, const int32_t * grp_slot, const float * sel_w,
                             float limit, float * moe_y, uint16_t * w_f16, uint16_t * a_f16, float * a_scale,
                             float * gu_buf, float * y_tmp, const uint32_t * grid, void * stream) {
    if (cnt <= 0) {
        return;
    }
    const cudaStream_t st = to_stream(stream);
    auto *             bh = static_cast<cublasHandle_t>(blas);

    moe_gather_act_f16_kernel<<<static_cast<uint32_t>(cnt), 256, 0, st>>>(x, g.cols, grp_tok, a_f16, a_scale);

    const uint8_t * g_ptr = g.gate + static_cast<size_t>(el) * g.gate_stride;
    const uint8_t * u_ptr = g.up + static_cast<size_t>(el) * g.up_stride;
    if (g.gate_fmt == g.up_fmt && u_ptr == g_ptr + static_cast<size_t>(g.n_ff) * g.gate_rb) {
        const qmat wgu{g_ptr, g.gate_fmt, 2 * g.n_ff, g.cols, g.gate_rb};
        launch_dequant(wgu, w_f16, grid, st);
    } else {
        const qmat wg{g_ptr, g.gate_fmt, g.n_ff, g.cols, g.gate_rb};
        const qmat wu{u_ptr, g.up_fmt, g.n_ff, g.cols, g.up_rb};
        launch_dequant(wg, w_f16, grid, st);
        launch_dequant(wu, w_f16 + static_cast<size_t>(g.n_ff) * g.cols, grid, st);
    }
    fn::blas_prefill::gemm_f16_to_f32(bh, w_f16, a_f16, 2 * g.n_ff, cnt, g.cols, gu_buf, 2 * g.n_ff, a_scale, st);

    moe_swiglu_to_f16_kernel<<<static_cast<uint32_t>(cnt), 256, 0, st>>>(gu_buf, g.n_ff, limit, a_f16, a_scale);

    const qmat wd{dn.data + static_cast<size_t>(el) * dn.exp_stride, dn.fmt, dn.rows, dn.cols, dn.row_bytes};
    launch_dequant(wd, w_f16, grid, st);
    fn::blas_prefill::gemm_f16_to_f32(bh, w_f16, a_f16, dn.rows, cnt, dn.cols, y_tmp, dn.rows, a_scale, st);

    moe_scatter_weighted_kernel<<<static_cast<uint32_t>(cnt), 256, 0, st>>>(y_tmp, dn.rows, grp_slot, sel_w, moe_y);
}

void moe_gate_up(const moe_gu & g, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
                 const uint8_t * xq, int32_t q8_ld, uint8_t * hq, float * gf, float limit, const uint32_t * grid,
                 void * stream) {
    const cudaStream_t st = to_stream(stream);
    const auto *       x  = reinterpret_cast<const q8a_blk *>(xq);
    auto *             h  = reinterpret_cast<q8a_blk *>(hq);
    switch (nb) {
        case 1: launch_moe_gu_nb<1>(g, tiles, tiles_n, max_tiles, x, q8_ld, h, gf, limit, grid, st); break;
        case 2: launch_moe_gu_nb<2>(g, tiles, tiles_n, max_tiles, x, q8_ld, h, gf, limit, grid, st); break;
        case 4: launch_moe_gu_nb<4>(g, tiles, tiles_n, max_tiles, x, q8_ld, h, gf, limit, grid, st); break;
        case 8: launch_moe_gu_nb<8>(g, tiles, tiles_n, max_tiles, x, q8_ld, h, gf, limit, grid, st); break;
        default: break;
    }
}

void moe_down_run(const moe_down & dn, const int32_t * tiles, const int32_t * tiles_n, int32_t max_tiles, int32_t nb,
                  const uint8_t * hq, const float * sel_w, float * y, const uint32_t * grid, void * stream) {
    const cudaStream_t st = to_stream(stream);
    const auto *       h  = reinterpret_cast<const q8a_blk *>(hq);
    switch (nb) {
        case 1: launch_moe_down_nb<1>(dn, tiles, tiles_n, max_tiles, h, sel_w, y, grid, st); break;
        case 2: launch_moe_down_nb<2>(dn, tiles, tiles_n, max_tiles, h, sel_w, y, grid, st); break;
        case 4: launch_moe_down_nb<4>(dn, tiles, tiles_n, max_tiles, h, sel_w, y, grid, st); break;
        case 8: launch_moe_down_nb<8>(dn, tiles, tiles_n, max_tiles, h, sel_w, y, grid, st); break;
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

void gemm_prefill_heads(void * blas, const qmat & w, size_t w_hs, int32_t n_heads, const float * x, int32_t ldx,
                        int32_t x_hs, float * y, int32_t ldy, int32_t y_hs, int32_t T, uint16_t * w_f16,
                        uint16_t * a_f16, float * a_scale, const uint32_t * grid, void * stream) {
    const cudaStream_t st  = to_stream(stream);
    const int64_t      per = static_cast<int64_t>(w.rows) * w.cols; // FP16 weights a head
    if (w_hs == static_cast<size_t>(w.rows) * w.row_bytes) {
        qmat all = w;
        all.rows = w.rows * n_heads;
        launch_dequant(all, w_f16, grid, st);
    } else {
        for (int32_t h = 0; h < n_heads; ++h) {
            qmat wh = w;
            wh.data = w.data + static_cast<size_t>(h) * w_hs;
            launch_dequant(wh, w_f16 + h * per, grid, st);
        }
    }
    act_heads_to_f16_kernel<<<static_cast<uint32_t>(T), 256, 0, st>>>(x, ldx, x_hs, n_heads, w.cols, T, a_f16,
                                                                       a_scale);
    fn::blas_prefill::gemm_f16_to_f32_strided_batched(static_cast<cublasHandle_t>(blas), w_f16,
                                                      static_cast<long long>(per), a_f16,
                                                      static_cast<long long>(T) * w.cols, w.rows, T, w.cols, y, ldy,
                                                      y_hs, n_heads, a_scale, st);
}

void gemm_f32(void * blas, const qmat & w, const float * x, int32_t ldx, float * y, int32_t T, void * stream) {
    (void) stream; // the handle is bound to the card's stream
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    (void) cublasGemmEx(static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, T, w.cols, &alpha, w.data,
                        CUDA_R_32F, w.cols, x, CUDA_R_32F, ldx, &beta, y, CUDA_R_32F, w.rows, CUBLAS_COMPUTE_32F,
                        BM3_GEMM_ALGO);
}

void swiglu_rows(const float * gu, int32_t n, float * out, int32_t T, float limit, void * stream) {
    const int64_t total = static_cast<int64_t>(T) * n;
    swiglu_rows_kernel<<<static_cast<uint32_t>((total + 255) / 256), 256, 0, to_stream(stream)>>>(gu, n, out, T,
                                                                                                 limit);
}

} // namespace fn::bailingmoe3::kern
