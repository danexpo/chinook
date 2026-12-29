// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Endless Entropy / Chinook contributors
// soft_relu_sqr_iq and BlockQ8_1 activation conventions follow fn/nemochonk/nemochonk_kernels.cu
// (Copyright (c) 2026 Chris / KD0CQ - TheMadCatter, MIT).
// IQ2/IQ3/IQ4_XS/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K LatentMoE GPU kernels (CUDA sm_70 + ROCm HIP Wave32).
#include "fn/nemochonk/nemochonk_iq_moe.cuh"
#include "fn/kernels/experts/grids.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace fn::nemochonk {
namespace {

__device__ __forceinline__ uint16_t u16_le(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t u32_le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float f16_u16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float e8m0_to_fp32_half_iq(uint8_t e) {
    if (e < 2) return (e == 0) ? ldexpf(1.0f, -128) : ldexpf(1.0f, -127);
    const uint32_t bits = static_cast<uint32_t>(e - 1) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float soft_relu_sqr_iq(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    float t = (clamp > 0.0f) ? (clamp * tanhf(x * (1.0f / clamp))) : x;
    return t * t;
}

// 4 sign bits in s4 -> 0xFF in negative bytes, 0x00 in positive bytes (branchless, exact for 0..15).
__device__ __forceinline__ uint32_t sign_mask4(uint32_t s4) {
    return (((s4 & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
}

// Apply 4 sign bits to 4 strictly positive bytes in [1..127] (exact two's complement, zero carry between bytes).
__device__ __forceinline__ int32_t apply_sign4_pos(uint32_t w, uint32_t s4) {
    const uint32_t m = sign_mask4(s4);
    return static_cast<int32_t>((w ^ m) + ((m >> 7) & 0x01010101u));
}

__device__ __forceinline__ uint32_t sign8_of7_iq(uint32_t s7) {
    return s7 | (static_cast<uint32_t>(__popc(s7) & 1) << 7);
}

__device__ __forceinline__ void scale_min_k4_dev(int r, const uint8_t * q, uint32_t & sc, uint32_t & m) {
    if (r < 4) {
        sc = q[r] & 63u;
        m  = q[r + 4] & 63u;
    } else {
        sc = (q[r + 4] & 0xFu) | ((q[r - 4] >> 6) << 4);
        m  = (q[r + 4] >> 4)   | ((q[r]     >> 6) << 4);
    }
}

__device__ __forceinline__ int32_t pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(a))
                     | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8)
                     | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16)
                     | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
    return static_cast<int32_t>(u);
}

__device__ __forceinline__ int32_t q3k_scale_dev(const uint8_t * sc, int is) {
    const int lo = (is < 8) ? (sc[is] & 0xF) : (sc[is - 8] >> 4);
    const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

struct DecodedSub32 {
    int32_t w[8];   // 32 signed int8 weights packed 4 per word, consecutive 0..31
    float   scale0; // scale for weights 0..15 (w[0..3])
    float   scale1; // scale for weights 16..31 (w[4..7])
    float   min0;   // Q2_K/Q4_K/Q5_K: -dmin * m for weights 0..15 (0 for other formats)
    float   min1;   // Q2_K: -dmin * m for weights 16..31
};

// Decode sub-block r (0..7) of superblock sb (256 weights) from row_ptr into 32 signed int8 weights + scales.
// Exact match to fn/quant/decode.cpp and fn/qwen35/qwen35_host_embd.h for all supported GGUF formats.
template <ExpertFmt F>
__device__ __forceinline__ DecodedSub32 decode_sub32(
        const uint8_t * __restrict__ row_ptr, int sb, int r, const NemochonkIqGrids & grids) {
    DecodedSub32 ds;
    ds.min0 = 0.0f;
    ds.min1 = 0.0f;

    if constexpr (F == ExpertFmt::IQ2_XXS) {
        const uint8_t * b = row_ptr + (size_t) sb * 66u;
        const float d = f16_u16_to_f32(u16_le(b));
        const uint8_t * p = b + 2 + 8 * r;
        const uint32_t idx_w = u32_le(p);
        const uint32_t aux1  = u32_le(p + 4);
        const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
        ds.scale0 = db;
        ds.scale1 = db;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = __ldg(grids.iq2xxs + ((idx_w >> (8 * l)) & 0xFFu));
            const uint32_t s8 = sign8_of7_iq((aux1 >> (7 * l)) & 0x7Fu);
            ds.w[2 * l + 0] = apply_sign4_pos(static_cast<uint32_t>(g), s8 & 0xFu);
            ds.w[2 * l + 1] = apply_sign4_pos(static_cast<uint32_t>(g >> 32), s8 >> 4);
        }
    } else if constexpr (F == ExpertFmt::IQ2_XS) {
        const uint8_t * b = row_ptr + (size_t) sb * 74u;
        const float d = f16_u16_to_f32(u16_le(b));
        const uint32_t sc = b[66 + r];
        ds.scale0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        ds.scale1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const uint8_t * p = b + 2 + 8 * r;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qv = u16_le(p + 2 * l);
            const uint64_t g  = __ldg(grids.iq2xs + (qv & 511u));
            const uint32_t s8 = sign8_of7_iq(qv >> 9);
            ds.w[2 * l + 0] = apply_sign4_pos(static_cast<uint32_t>(g), s8 & 0xFu);
            ds.w[2 * l + 1] = apply_sign4_pos(static_cast<uint32_t>(g >> 32), s8 >> 4);
        }
    } else if constexpr (F == ExpertFmt::IQ2_S) {
        const uint8_t * b = row_ptr + (size_t) sb * 82u;
        const float d = f16_u16_to_f32(u16_le(b));
        const uint8_t * qs = b + 2 + 4 * r;
        const uint8_t * sg = b + 34 + 4 * r;
        const uint32_t qh = b[66 + r];
        const uint32_t sc = b[74 + r];
        ds.scale0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        ds.scale1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = static_cast<uint32_t>(qs[l]) | ((qh << (8 - 2 * l)) & 0x300u);
            const uint64_t g = __ldg(grids.iq2s + idx);
            const uint32_t s8 = sg[l];
            ds.w[2 * l + 0] = apply_sign4_pos(static_cast<uint32_t>(g), s8 & 0xFu);
            ds.w[2 * l + 1] = apply_sign4_pos(static_cast<uint32_t>(g >> 32), s8 >> 4);
        }
    } else if constexpr (F == ExpertFmt::IQ3_XXS) {
        const uint8_t * b = row_ptr + (size_t) sb * 98u;
        const float d = f16_u16_to_f32(u16_le(b));
        const uint8_t * qs = b + 2 + 8 * r;
        const uint32_t aux = u32_le(b + 66 + 4 * r);
        const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        ds.scale0 = db;
        ds.scale1 = db;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t s8 = sign8_of7_iq((aux >> (7 * l)) & 0x7Fu);
            const uint32_t g1 = __ldg(grids.iq3xxs + qs[2 * l + 0]);
            const uint32_t g2 = __ldg(grids.iq3xxs + qs[2 * l + 1]);
            ds.w[2 * l + 0] = apply_sign4_pos(g1, s8 & 0xFu);
            ds.w[2 * l + 1] = apply_sign4_pos(g2, s8 >> 4);
        }
    } else if constexpr (F == ExpertFmt::IQ3_S) {
        const uint8_t * b = row_ptr + (size_t) sb * 110u;
        const float d = f16_u16_to_f32(u16_le(b));
        const uint8_t * qs = b + 2 + 8 * r;
        const uint32_t qh  = b[66 + r];
        const uint8_t * sg = b + 74 + 4 * r;
        const uint32_t scb = b[106 + (r >> 1)];
        const uint32_t sc  = (r & 1) ? (scb >> 4) : (scb & 0xFu);
        const float db = d * static_cast<float>(1 + 2 * static_cast<int>(sc));
        ds.scale0 = db;
        ds.scale1 = db;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = __ldg(grids.iq3s + (static_cast<uint32_t>(qs[2 * l + 0]) | ((qh << (8 - 2 * l)) & 256u)));
            const uint32_t g2 = __ldg(grids.iq3s + (static_cast<uint32_t>(qs[2 * l + 1]) | ((qh << (7 - 2 * l)) & 256u)));
            const uint32_t s8 = sg[l];
            ds.w[2 * l + 0] = apply_sign4_pos(g1, s8 & 0xFu);
            ds.w[2 * l + 1] = apply_sign4_pos(g2, s8 >> 4);
        }
    } else if constexpr (F == ExpertFmt::IQ4_XS) {
        const uint8_t * b = row_ptr + (size_t) sb * 136u;
        const float d = f16_u16_to_f32(u16_le(b));
        const uint32_t sh = u16_le(b + 2);
        const uint32_t ls = ((b[4 + (r >> 1)] >> (4 * (r & 1))) & 0xFu) | (((sh >> (2 * r)) & 3u) << 4);
        const float dl = d * static_cast<float>(static_cast<int>(ls) - 32);
        ds.scale0 = dl;
        ds.scale1 = dl;
        const uint8_t * qs = b + 8 + 16 * r;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t q0 = qs[4 * i + 0], q1 = qs[4 * i + 1], q2 = qs[4 * i + 2], q3 = qs[4 * i + 3];
            ds.w[i] = pack_i8x4(__ldg(grids.kvalues_iq4nl + (q0 & 0xF)),
                                __ldg(grids.kvalues_iq4nl + (q1 & 0xF)),
                                __ldg(grids.kvalues_iq4nl + (q2 & 0xF)),
                                __ldg(grids.kvalues_iq4nl + (q3 & 0xF)));
            ds.w[4 + i] = pack_i8x4(__ldg(grids.kvalues_iq4nl + (q0 >> 4)),
                                    __ldg(grids.kvalues_iq4nl + (q1 >> 4)),
                                    __ldg(grids.kvalues_iq4nl + (q2 >> 4)),
                                    __ldg(grids.kvalues_iq4nl + (q3 >> 4)));
        }
    } else if constexpr (F == ExpertFmt::Q2_K) {
        const uint8_t * b = row_ptr + (size_t) sb * 84u;
        const float d    = f16_u16_to_f32(u16_le(b + 80));
        const float dmin = f16_u16_to_f32(u16_le(b + 82));
        const int n = r >> 2, j = r & 3;
        const uint8_t sc0 = b[8 * n + 2 * j + 0];
        const uint8_t sc1 = b[8 * n + 2 * j + 1];
        ds.scale0 = d * static_cast<float>(sc0 & 0xFu);
        ds.scale1 = d * static_cast<float>(sc1 & 0xFu);
        ds.min0   = -(dmin * static_cast<float>(sc0 >> 4));
        ds.min1   = -(dmin * static_cast<float>(sc1 >> 4));
        const uint8_t * qs = b + 16 + 32 * n;
        const int sh = 2 * j;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t x = u32_le(qs + 4 * i);
            ds.w[i] = static_cast<int32_t>((x >> sh) & 0x03030303u);
        }
    } else if constexpr (F == ExpertFmt::Q3_K) {
        const uint8_t * b = row_ptr + (size_t) sb * 110u;
        const float d = f16_u16_to_f32(u16_le(b + 108));
        const int n = r >> 2, j = r & 3;
        ds.scale0 = d * static_cast<float>(q3k_scale_dev(b + 96, 8 * n + 2 * j + 0));
        ds.scale1 = d * static_cast<float>(q3k_scale_dev(b + 96, 8 * n + 2 * j + 1));
        const uint8_t * hm = b;
        const uint8_t * qs = b + 32 + 32 * n;
        const int qsh = 2 * j;
        const int hsh = 4 * n + j;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int8_t c0 = static_cast<int8_t>(((qs[4 * i + 0] >> qsh) & 3) + (((hm[4 * i + 0] >> hsh) & 1) << 2) - 4);
            const int8_t c1 = static_cast<int8_t>(((qs[4 * i + 1] >> qsh) & 3) + (((hm[4 * i + 1] >> hsh) & 1) << 2) - 4);
            const int8_t c2 = static_cast<int8_t>(((qs[4 * i + 2] >> qsh) & 3) + (((hm[4 * i + 2] >> hsh) & 1) << 2) - 4);
            const int8_t c3 = static_cast<int8_t>(((qs[4 * i + 3] >> qsh) & 3) + (((hm[4 * i + 3] >> hsh) & 1) << 2) - 4);
            ds.w[i] = pack_i8x4(c0, c1, c2, c3);
        }
    } else if constexpr (F == ExpertFmt::Q4_K) {
        const uint8_t * b = row_ptr + (size_t) sb * 144u;
        const float d    = f16_u16_to_f32(u16_le(b));
        const float dmin = f16_u16_to_f32(u16_le(b + 2));
        uint32_t sc = 0, m = 0;
        scale_min_k4_dev(r, b + 4, sc, m);
        ds.scale0 = d * static_cast<float>(sc);
        ds.scale1 = ds.scale0;
        ds.min0   = -dmin * static_cast<float>(m);
        const uint8_t * qs = b + 16 + 32 * (r >> 1);
        const int shift = (r & 1) ? 4 : 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t x = u32_le(qs + 4 * i);
            ds.w[i] = static_cast<int32_t>((x >> shift) & 0x0F0F0F0Fu);
        }
    } else if constexpr (F == ExpertFmt::Q5_K) {
        const uint8_t * b = row_ptr + (size_t) sb * 176u;
        const float d    = f16_u16_to_f32(u16_le(b));
        const float dmin = f16_u16_to_f32(u16_le(b + 2));
        uint32_t sc = 0, m = 0;
        scale_min_k4_dev(r, b + 4, sc, m);
        ds.scale0 = d * static_cast<float>(sc);
        ds.scale1 = ds.scale0;
        ds.min0   = -dmin * static_cast<float>(m);
        const uint8_t * qh = b + 16;
        const uint8_t * ql = b + 48 + 32 * (r >> 1);
        const int qsh = (r & 1) ? 4 : 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t x = u32_le(ql + 4 * i);
            const uint32_t h = u32_le(qh + 4 * i);
            ds.w[i] = static_cast<int32_t>(((x >> qsh) & 0x0F0F0F0Fu) | (((h >> r) & 0x01010101u) << 4));
        }
    } else if constexpr (F == ExpertFmt::Q6_K) {
        const uint8_t * b = row_ptr + (size_t) sb * 210u;
        const float d = f16_u16_to_f32(u16_le(b + 208));
        const int half_idx = r >> 2;
        const int q_idx    = r & 3;
        const uint8_t * ql = b + half_idx * 64 + ((q_idx & 1) ? 32 : 0);
        const uint8_t * qh = b + 128 + half_idx * 32;
        const int8_t * scp = reinterpret_cast<const int8_t *>(b + 192) + half_idx * 8 + 2 * q_idx;
        ds.scale0 = d * static_cast<float>(scp[0]);
        ds.scale1 = d * static_cast<float>(scp[1]);
        const int ql_shift = (q_idx >= 2) ? 4 : 0;
        const int qh_shift = 2 * q_idx;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t x  = u32_le(ql + 4 * i);
            const uint32_t h  = u32_le(qh + 4 * i);
            const uint32_t u6 = ((x >> ql_shift) & 0x0F0F0F0Fu) | (((h >> qh_shift) & 0x03030303u) << 4);
            // Convert 6-bit unsigned [0..63] to signed int8 [-32..31]: (u6 & 0x1F) | ((~u6 & 0x20) * 7)
            ds.w[i] = static_cast<int32_t>((u6 & 0x1F1F1F1Fu) | ((~u6 & 0x20202020u) * 7u));
        }
    } else {
        // Raw BlockMxfp4 fallback for hybrid layers (e.g. MXFP4 up + IQ3_S down)
        static constexpr int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        const uint8_t * b = row_ptr + (size_t)(sb * 8 + r) * 17u;
        const float sc = e8m0_to_fp32_half_iq(b[0]);
        ds.scale0 = sc;
        ds.scale1 = sc;
        const uint8_t * qs = b + 1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t q0 = qs[4 * i + 0], q1 = qs[4 * i + 1], q2 = qs[4 * i + 2], q3 = qs[4 * i + 3];
            ds.w[i]     = pack_i8x4(kv[q0 & 0xF], kv[q1 & 0xF], kv[q2 & 0xF], kv[q3 & 0xF]);
            ds.w[4 + i] = pack_i8x4(kv[q0 >> 4],  kv[q1 >> 4],  kv[q2 >> 4],  kv[q3 >> 4]);
        }
    }
    return ds;
}

template <ExpertFmt F>
__device__ __forceinline__ float dot_sub32(const DecodedSub32 & ds, const BlockQ8_1 & act) {
    int32_t s0 = 0, s1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s0 = __dp4a(ds.w[i],     act.q_lo[i], s0);
        s1 = __dp4a(ds.w[4 + i], act.q_hi[i], s1);
    }
    if constexpr (F == ExpertFmt::IQ2_XS || F == ExpertFmt::IQ2_S || F == ExpertFmt::Q3_K || F == ExpertFmt::Q6_K) {
        return __fmul_rn(act.d, __fmaf_rn(ds.scale0, static_cast<float>(s0), __fmul_rn(ds.scale1, static_cast<float>(s1))));
    } else if constexpr (F == ExpertFmt::Q2_K) {
        int32_t sq0 = 0, sq1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sq0 = __dp4a(0x01010101, act.q_lo[i], sq0);
            sq1 = __dp4a(0x01010101, act.q_hi[i], sq1);
        }
        const float p0 = __fmaf_rn(ds.scale0, static_cast<float>(s0), __fmul_rn(ds.min0, static_cast<float>(sq0)));
        const float p1 = __fmaf_rn(ds.scale1, static_cast<float>(s1), __fmul_rn(ds.min1, static_cast<float>(sq1)));
        return __fmul_rn(act.d, __fadd_rn(p0, p1));
    } else if constexpr (F == ExpertFmt::Q4_K || F == ExpertFmt::Q5_K) {
        int32_t sq = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sq = __dp4a(0x01010101, act.q_lo[i], sq);
            sq = __dp4a(0x01010101, act.q_hi[i], sq);
        }
        return __fmul_rn(act.d, __fmaf_rn(ds.scale0, static_cast<float>(s0 + s1), __fmul_rn(ds.min0, static_cast<float>(sq))));
    } else {
        return __fmul_rn(__fmul_rn(ds.scale0, act.d), static_cast<float>(s0 + s1));
    }
}

// Quantize 32 consecutive floats across 32 lanes of a warp into one BlockQ8_1 (split-half matches MXFP4 & consecutive!).
__device__ __forceinline__ void quantize_32_to_q8_1_warp(float val, int lane, BlockQ8_1 * dst) {
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = min(max(__float2int_rn(val * inv), -127), 127);
    const uint32_t b = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b, 1);
    const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b, 2);
    const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b, 3);
    if ((lane & 3) == 0) {
        const int32_t packed = static_cast<int32_t>(b | (b1 << 8) | (b2 << 16) | (b3 << 24));
        const int wi = lane >> 2;
        if (wi < 4) dst->q_lo[wi] = packed;
        else        dst->q_hi[wi - 4] = packed;
    }
    if (lane == 0) dst->d = d;
}

__global__ void k_iq_quantize_latent_batch(const float * __restrict__ latent, BlockQ8_1 * __restrict__ qx, int B, int D_lat) {
    const int blk = blockIdx.x;
    const int t   = blockIdx.y;
    const int lane = threadIdx.x;
    const int nb = D_lat >> 5;
    if (t >= B || blk >= nb) return;
    const float v = latent[(size_t) t * D_lat + blk * 32 + lane];
    quantize_32_to_q8_1_warp(v, lane, &qx[(size_t) t * nb + blk]);
}

__global__ void k_iq_reduce_det(const float * __restrict__ partials, float * __restrict__ out, int B, int top_k, int D_lat) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= B || d >= D_lat) return;
    float s = 0.0f;
    const float * p = partials + (size_t) t * top_k * D_lat + d;
    for (int k = 0; k < top_k; ++k) s += p[(size_t) k * D_lat];
    out[(size_t) t * D_lat + d] = s;
}

__device__ __forceinline__ size_t row_bytes_fmt(ExpertFmt f, int K) {
    return static_cast<size_t>(K / expert_fmt_block_values(f)) * static_cast<size_t>(expert_fmt_block_bytes(f));
}

// ---- B=1 Decode Kernels ---------------------------------------------------------------------------
// 256 threads = 8 warps = 32 output rows per block (8 lanes per row, 4 rows per warp).
// Lane r = tid & 7 handles sub-block r of every 256-weight superblock (100% coalesced cache line reads!).
template <ExpertFmt F>
__global__ void __launch_bounds__(256, 2) k_iq_moe_up_b1(
        const uint8_t * __restrict__ w_up,
        const uint8_t * const * __restrict__ exp_ptrs,
        const float * __restrict__ latent_in,
        const int32_t * __restrict__ exp_ids,
        BlockQ8_1 * __restrict__ qh_out,
        NemochonkIqGrids grids,
        int D_lat, int F_loc, float relu_clamp) {
    const int k = blockIdx.y;
    const int row_base = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Quantize latent_in[D_lat] into shared BlockQ8_1[D_lat/32] (for D_lat=768, 24 blocks = 864 B!)
    __shared__ BlockQ8_1 s_qx[24];
    const int nb_in = D_lat >> 5;
    for (int b = warp; b < nb_in; b += 8) {
        quantize_32_to_q8_1_warp(latent_in[b * 32 + lane], lane, &s_qx[b]);
    }
    __syncthreads();

    const int e = exp_ids[k];
    const size_t rb = row_bytes_fmt(F, D_lat);
    const uint8_t * e_base = exp_ptrs ? exp_ptrs[e] : (w_up + (size_t) e * (size_t) F_loc * rb);

    const int local_row = tid >> 3; // 0..31
    const int r = tid & 7;          // 0..7
    const int row = row_base + local_row;
    const uint8_t * row_ptr = e_base + (size_t) row * rb;

    const int n_sb = D_lat >> 8;
    float sum = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const DecodedSub32 ds = decode_sub32<F>(row_ptr, sb, r, grids);
        sum = __fadd_rn(sum, dot_sub32<F>(ds, s_qx[sb * 8 + r]));
    }
    // 8-lane butterfly reduction within the 8-lane row group
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);

    __shared__ float s_h[32];
    if (r == 0) s_h[local_row] = soft_relu_sqr_iq(sum, relu_clamp);
    __syncthreads();

    if (warp == 0) {
        quantize_32_to_q8_1_warp(s_h[lane], lane, &qh_out[(size_t) k * (F_loc >> 5) + blockIdx.x]);
    }
}

template <ExpertFmt F>
__global__ void __launch_bounds__(256, 2) k_iq_moe_down_b1(
        const uint8_t * __restrict__ w_dn,
        const uint8_t * const * __restrict__ exp_ptrs,
        const BlockQ8_1 * __restrict__ qh_in,
        const int32_t * __restrict__ exp_ids,
        const float * __restrict__ exp_w,
        float * __restrict__ partials,
        NemochonkIqGrids grids,
        int D_lat, int F_loc, size_t dn_byte_off) {
    const int k = blockIdx.y;
    const int row_base = blockIdx.x * 32;
    const int tid = threadIdx.x;

    // Cache entire expert k activation BlockQ8_1[F_loc/32] (max 128 blocks = 4,608 B for TP=1 F_loc=4096)
    __shared__ BlockQ8_1 s_qh[128];
    const int nb_in = F_loc >> 5;
    const BlockQ8_1 * qh_src = qh_in + (size_t) k * nb_in;
    for (int i = tid; i < nb_in; i += 256) s_qh[i] = qh_src[i];
    __syncthreads();

    const int e = exp_ids[k];
    const float w = exp_w[k];
    const size_t rb = row_bytes_fmt(F, F_loc);
    const uint8_t * e_base = exp_ptrs ? (exp_ptrs[e] + dn_byte_off) : (w_dn + (size_t) e * (size_t) D_lat * rb);

    const int local_row = tid >> 3; // 0..31
    const int r = tid & 7;          // 0..7
    const int row = row_base + local_row;
    const uint8_t * row_ptr = e_base + (size_t) row * rb;

    const int n_sb = F_loc >> 8;
    float sum = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const DecodedSub32 ds = decode_sub32<F>(row_ptr, sb, r, grids);
        sum = __fadd_rn(sum, dot_sub32<F>(ds, s_qh[sb * 8 + r]));
    }
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);

    if (r == 0) partials[(size_t) k * D_lat + row] = w * sum;
}

// ---- Grouped Multi-Token Kernels (Verify4 & Prefill, BIT-EXACT vs B=1!) ---------------------------
// Process tokens assigned to expert e in tiles of TM (4 for down, 8 for up):
// Decode each weight sub-block ONCE per tile and dot against TM tokens in registers!
template <ExpertFmt F, int TM>
__global__ void __launch_bounds__(256, 2) k_iq_moe_grouped_up(
        const uint8_t * __restrict__ w_up,
        const uint8_t * const * __restrict__ exp_ptrs,
        const BlockQ8_1 * __restrict__ qx_batch,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ sorted_tok,
        BlockQ8_1 * __restrict__ qh_sorted,
        NemochonkIqGrids grids,
        int D_lat, int F_loc, float relu_clamp) {
    const int e = blockIdx.y;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return;

    const int row_base  = blockIdx.x * 32;
    const int tid       = threadIdx.x;
    const int local_row = tid >> 3;
    const int r         = tid & 7;
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    const int nb_in  = D_lat >> 5;
    const int nb_out = F_loc >> 5;
    const int n_sb   = D_lat >> 8;
    const size_t rb  = row_bytes_fmt(F, D_lat);
    const uint8_t * e_base = exp_ptrs ? exp_ptrs[e] : (w_up + (size_t) e * (size_t) F_loc * rb);
    const uint8_t * row_ptr = e_base + (size_t)(row_base + local_row) * rb;

    __shared__ BlockQ8_1 s_qx[TM][24];
    __shared__ float s_h[TM][32];

    for (int p0 = start; p0 < end; p0 += TM) {
        const int m_cnt = min(TM, end - p0);
        // Load TM tokens' BlockQ8_1[nb_in] into shared memory
        for (int idx = tid; idx < m_cnt * nb_in; idx += 256) {
            const int m = idx / nb_in;
            const int b = idx - m * nb_in;
            const int tok = sorted_tok[p0 + m];
            s_qx[m][b] = qx_batch[(size_t) tok * nb_in + b];
        }
        __syncthreads();

        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

        for (int sb = 0; sb < n_sb; ++sb) {
            const DecodedSub32 ds = decode_sub32<F>(row_ptr, sb, r, grids);
            const int b = sb * 8 + r;
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (m < m_cnt) acc[m] = __fadd_rn(acc[m], dot_sub32<F>(ds, s_qx[m][b]));
            }
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < m_cnt) {
                float s = acc[m];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (r == 0) s_h[m][local_row] = soft_relu_sqr_iq(s, relu_clamp);
            }
        }
        __syncthreads();

        if (warp < m_cnt) {
            quantize_32_to_q8_1_warp(s_h[warp][lane], lane, &qh_sorted[(size_t)(p0 + warp) * nb_out + blockIdx.x]);
        }
        __syncthreads();
    }
}

template <ExpertFmt F, int TM>
__global__ void __launch_bounds__(256, 2) k_iq_moe_grouped_down(
        const uint8_t * __restrict__ w_dn,
        const uint8_t * const * __restrict__ exp_ptrs,
        const BlockQ8_1 * __restrict__ qh_sorted,
        const int32_t * __restrict__ exp_offsets,
        const int32_t * __restrict__ sorted_tok,
        const int32_t * __restrict__ sorted_slot,
        const float * __restrict__ sorted_w,
        float * __restrict__ partials_batch,
        NemochonkIqGrids grids,
        int top_k, int D_lat, int F_loc, size_t dn_byte_off) {
    const int e = blockIdx.y;
    const int start = exp_offsets[e];
    const int end   = exp_offsets[e + 1];
    if (start >= end) return;

    const int row_base  = blockIdx.x * 32;
    const int tid       = threadIdx.x;
    const int local_row = tid >> 3;
    const int r         = tid & 7;
    const int row       = row_base + local_row;

    const int nb_in = F_loc >> 5;
    const int n_sb  = F_loc >> 8;
    const size_t rb = row_bytes_fmt(F, F_loc);
    const uint8_t * e_base = exp_ptrs ? (exp_ptrs[e] + dn_byte_off) : (w_dn + (size_t) e * (size_t) D_lat * rb);
    const uint8_t * row_ptr = e_base + (size_t) row * rb;

    // TM=4, max nb_in=128 (TP=1 F_loc=4096) -> 4 * 128 * 36 = 18,432 B shared memory (fits 48 KiB V100 & 64 KiB RDNA2).
    __shared__ BlockQ8_1 s_qh[TM][128];

    for (int p0 = start; p0 < end; p0 += TM) {
        const int m_cnt = min(TM, end - p0);
        for (int idx = tid; idx < m_cnt * nb_in; idx += 256) {
            const int m = idx / nb_in;
            const int b = idx - m * nb_in;
            s_qh[m][b] = qh_sorted[(size_t)(p0 + m) * nb_in + b];
        }
        __syncthreads();

        float acc[TM];
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

        for (int sb = 0; sb < n_sb; ++sb) {
            const DecodedSub32 ds = decode_sub32<F>(row_ptr, sb, r, grids);
            const int b = sb * 8 + r;
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (m < m_cnt) acc[m] = __fadd_rn(acc[m], dot_sub32<F>(ds, s_qh[m][b]));
            }
        }
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m < m_cnt) {
                float s = acc[m];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (r == 0) {
                    const int tok  = sorted_tok[p0 + m];
                    const int slot = sorted_slot[p0 + m];
                    const float w  = sorted_w[p0 + m];
                    partials_batch[((size_t) tok * top_k + slot) * D_lat + row] = w * s;
                }
            }
        }
        __syncthreads();
    }
}

template <typename Fn>
void dispatch_fmt(ExpertFmt fmt, Fn && fn) {
    switch (fmt) {
        case ExpertFmt::IQ2_XXS: fn.template operator()<ExpertFmt::IQ2_XXS>(); break;
        case ExpertFmt::IQ2_XS:  fn.template operator()<ExpertFmt::IQ2_XS>();  break;
        case ExpertFmt::IQ2_S:   fn.template operator()<ExpertFmt::IQ2_S>();   break;
        case ExpertFmt::IQ3_XXS: fn.template operator()<ExpertFmt::IQ3_XXS>(); break;
        case ExpertFmt::IQ3_S:   fn.template operator()<ExpertFmt::IQ3_S>();   break;
        case ExpertFmt::IQ4_XS:  fn.template operator()<ExpertFmt::IQ4_XS>();  break;
        case ExpertFmt::Q2_K:    fn.template operator()<ExpertFmt::Q2_K>();    break;
        case ExpertFmt::Q3_K:    fn.template operator()<ExpertFmt::Q3_K>();    break;
        case ExpertFmt::Q4_K:    fn.template operator()<ExpertFmt::Q4_K>();    break;
        case ExpertFmt::Q5_K:    fn.template operator()<ExpertFmt::Q5_K>();    break;
        case ExpertFmt::Q6_K:    fn.template operator()<ExpertFmt::Q6_K>();    break;
        case ExpertFmt::MXFP4:   fn.template operator()<ExpertFmt::MXFP4>();   break;
    }
}

struct UpB1Launcher {
    const uint8_t * w_up; const uint8_t * const * exp_ptrs;
    const float * latent_in; const int32_t * exp_ids; BlockQ8_1 * qh_out;
    NemochonkIqGrids grids; int top_k, D_lat, F_loc; float relu_clamp; cudaStream_t stream;
    template <ExpertFmt F> void operator()() const {
        k_iq_moe_up_b1<F><<<dim3(F_loc / 32, top_k), 256, 0, stream>>>(
            w_up, exp_ptrs, latent_in, exp_ids, qh_out, grids, D_lat, F_loc, relu_clamp);
    }
};

struct DownB1Launcher {
    const uint8_t * w_dn; const uint8_t * const * exp_ptrs;
    const BlockQ8_1 * qh_in; const int32_t * exp_ids; const float * exp_w; float * partials;
    NemochonkIqGrids grids; int top_k, D_lat, F_loc; size_t dn_byte_off; cudaStream_t stream;
    template <ExpertFmt F> void operator()() const {
        k_iq_moe_down_b1<F><<<dim3(D_lat / 32, top_k), 256, 0, stream>>>(
            w_dn, exp_ptrs, qh_in, exp_ids, exp_w, partials, grids, D_lat, F_loc, dn_byte_off);
    }
};

template <int TM_UP>
struct GroupedUpLauncher {
    const uint8_t * w_up; const uint8_t * const * exp_ptrs;
    const BlockQ8_1 * qx_batch; const int32_t * exp_offsets; const int32_t * sorted_tok; BlockQ8_1 * qh_sorted;
    NemochonkIqGrids grids; int n_expert, D_lat, F_loc; float relu_clamp; cudaStream_t stream;
    template <ExpertFmt F> void operator()() const {
        k_iq_moe_grouped_up<F, TM_UP><<<dim3(F_loc / 32, n_expert), 256, 0, stream>>>(
            w_up, exp_ptrs, qx_batch, exp_offsets, sorted_tok, qh_sorted, grids, D_lat, F_loc, relu_clamp);
    }
};

struct GroupedDownLauncher {
    const uint8_t * w_dn; const uint8_t * const * exp_ptrs;
    const BlockQ8_1 * qh_sorted; const int32_t * exp_offsets; const int32_t * sorted_tok;
    const int32_t * sorted_slot; const float * sorted_w; float * partials_batch;
    NemochonkIqGrids grids; int top_k, n_expert, D_lat, F_loc; size_t dn_byte_off; cudaStream_t stream;
    template <ExpertFmt F> void operator()() const {
        k_iq_moe_grouped_down<F, 4><<<dim3(D_lat / 32, n_expert), 256, 0, stream>>>(
            w_dn, exp_ptrs, qh_sorted, exp_offsets, sorted_tok, sorted_slot, sorted_w, partials_batch,
            grids, top_k, D_lat, F_loc, dn_byte_off);
    }
};

} // namespace

bool upload_iq_grids(NemochonkIqGrids & out, std::vector<void *> & allocs) {
    if (out.iq2xxs != nullptr) return true;
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    const size_t off0 = 0;
    const size_t off1 = align256(off0 + sizeof(fn::experts::iq2xxs_grid));
    const size_t off2 = align256(off1 + sizeof(fn::experts::iq2xs_grid));
    const size_t off3 = align256(off2 + sizeof(fn::experts::iq2s_grid));
    const size_t off4 = align256(off3 + sizeof(fn::experts::iq3xxs_grid));
    const size_t off5 = align256(off4 + sizeof(fn::experts::iq3s_grid));
    const size_t total = align256(off5 + sizeof(fn::experts::kvalues_iq4nl));

    std::vector<uint8_t> host_buf(total, 0);
    std::memcpy(host_buf.data() + off0, fn::experts::iq2xxs_grid, sizeof(fn::experts::iq2xxs_grid));
    std::memcpy(host_buf.data() + off1, fn::experts::iq2xs_grid,  sizeof(fn::experts::iq2xs_grid));
    std::memcpy(host_buf.data() + off2, fn::experts::iq2s_grid,   sizeof(fn::experts::iq2s_grid));
    std::memcpy(host_buf.data() + off3, fn::experts::iq3xxs_grid, sizeof(fn::experts::iq3xxs_grid));
    std::memcpy(host_buf.data() + off4, fn::experts::iq3s_grid,   sizeof(fn::experts::iq3s_grid));
    std::memcpy(host_buf.data() + off5, fn::experts::kvalues_iq4nl, sizeof(fn::experts::kvalues_iq4nl));

    uint8_t * d_buf = nullptr;
    if (cudaMalloc(&d_buf, total) != cudaSuccess || !d_buf) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaMemcpy(d_buf, host_buf.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(d_buf);
        return false;
    }
    allocs.push_back(d_buf);
    out.iq2xxs        = reinterpret_cast<const uint64_t *>(d_buf + off0);
    out.iq2xs         = reinterpret_cast<const uint64_t *>(d_buf + off1);
    out.iq2s          = reinterpret_cast<const uint64_t *>(d_buf + off2);
    out.iq3xxs        = reinterpret_cast<const uint32_t *>(d_buf + off3);
    out.iq3s          = reinterpret_cast<const uint32_t *>(d_buf + off4);
    out.kvalues_iq4nl = reinterpret_cast<const int8_t *>(d_buf + off5);
    return true;
}

void launch_iq_moe_up(
        ExpertFmt up_fmt,
        const uint8_t * w_up,
        const float * latent_in,
        const int32_t * exp_ids,
        BlockQ8_1 * qh_out,
        const NemochonkIqGrids & grids,
        int top_k, int D_lat, int F_loc, float relu_clamp,
        cudaStream_t stream,
        const uint8_t * const * exp_ptrs) {
    assert(D_lat > 0 && D_lat <= 768 && (D_lat % 256) == 0);
    assert(F_loc > 0 && F_loc <= 4096 && (F_loc % 256) == 0);
    dispatch_fmt(up_fmt, UpB1Launcher{w_up, exp_ptrs, latent_in, exp_ids, qh_out, grids, top_k, D_lat, F_loc, relu_clamp, stream});
}

void launch_iq_moe_down_accum(
        ExpertFmt dn_fmt,
        const uint8_t * w_dn,
        const BlockQ8_1 * qh_in,
        const int32_t * exp_ids,
        const float * exp_w,
        float * partials,
        float * out,
        const NemochonkIqGrids & grids,
        int top_k, int D_lat, int F_loc, size_t dn_byte_off,
        cudaStream_t stream,
        const uint8_t * const * exp_ptrs) {
    assert(D_lat > 0 && D_lat <= 768 && (D_lat % 256) == 0);
    assert(F_loc > 0 && F_loc <= 4096 && (F_loc % 256) == 0);
    dispatch_fmt(dn_fmt, DownB1Launcher{w_dn, exp_ptrs, qh_in, exp_ids, exp_w, partials, grids, top_k, D_lat, F_loc, dn_byte_off, stream});
    k_iq_reduce_det<<<dim3((D_lat + 255) / 256, 1), 256, 0, stream>>>(partials, out, 1, top_k, D_lat);
}

void launch_iq_grouped_moe_verify4(
        ExpertFmt up_fmt, ExpertFmt dn_fmt,
        const uint8_t * w_up, const uint8_t * w_dn,
        const float * latent4,
        const int32_t * exp_offsets, const int32_t * sorted_tok, const int32_t * sorted_slot,
        const float * sorted_w,
        BlockQ8_1 * qx4, BlockQ8_1 * qh_sorted, float * partials4, float * out4,
        const NemochonkIqGrids & grids,
        int top_k, int n_expert, int D_lat, int F_loc, size_t dn_byte_off, float relu_clamp,
        cudaStream_t stream,
        const uint8_t * const * exp_ptrs) {
    assert(D_lat > 0 && D_lat <= 768 && (D_lat % 256) == 0);
    assert(F_loc > 0 && F_loc <= 4096 && (F_loc % 256) == 0);
    k_iq_quantize_latent_batch<<<dim3(D_lat >> 5, 4), 32, 0, stream>>>(latent4, qx4, 4, D_lat);
    dispatch_fmt(up_fmt, GroupedUpLauncher<4>{w_up, exp_ptrs, qx4, exp_offsets, sorted_tok, qh_sorted, grids, n_expert, D_lat, F_loc, relu_clamp, stream});
    dispatch_fmt(dn_fmt, GroupedDownLauncher{w_dn, exp_ptrs, qh_sorted, exp_offsets, sorted_tok, sorted_slot, sorted_w, partials4, grids, top_k, n_expert, D_lat, F_loc, dn_byte_off, stream});
    k_iq_reduce_det<<<dim3((D_lat + 255) / 256, 4), 256, 0, stream>>>(partials4, out4, 4, top_k, D_lat);
}

void launch_iq_grouped_moe_prefill(
        ExpertFmt up_fmt, ExpertFmt dn_fmt,
        const uint8_t * w_up, const uint8_t * w_dn,
        const float * latent_batch,
        const int32_t * exp_offsets, const int32_t * sorted_tok, const int32_t * sorted_slot,
        const float * sorted_w,
        const int32_t * active_exps,
        BlockQ8_1 * qx_batch, BlockQ8_1 * qh_sorted, float * partials_batch, float * out_batch,
        const NemochonkIqGrids & grids,
        int B, int top_k, int n_expert, int D_lat, int F_loc, size_t dn_byte_off, float relu_clamp,
        cudaStream_t stream,
        const uint8_t * const * exp_ptrs) {
    (void) active_exps;
    assert(D_lat > 0 && D_lat <= 768 && (D_lat % 256) == 0);
    assert(F_loc > 0 && F_loc <= 4096 && (F_loc % 256) == 0);
    k_iq_quantize_latent_batch<<<dim3(D_lat >> 5, B), 32, 0, stream>>>(latent_batch, qx_batch, B, D_lat);
    dispatch_fmt(up_fmt, GroupedUpLauncher<8>{w_up, exp_ptrs, qx_batch, exp_offsets, sorted_tok, qh_sorted, grids, n_expert, D_lat, F_loc, relu_clamp, stream});
    dispatch_fmt(dn_fmt, GroupedDownLauncher{w_dn, exp_ptrs, qh_sorted, exp_offsets, sorted_tok, sorted_slot, sorted_w, partials_batch, grids, top_k, n_expert, D_lat, F_loc, dn_byte_off, stream});
    k_iq_reduce_det<<<dim3((D_lat + 255) / 256, B), 256, 0, stream>>>(partials_batch, out_batch, B, top_k, D_lat);
}

} // namespace fn::nemochonk
