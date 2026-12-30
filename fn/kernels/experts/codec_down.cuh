#pragma once

// TTTS3 item 2: the experts' routed and shared down formats, one codec a format (Amendment 1: plain structs of static
// constexpr constants and static __forceinline__ device functions, one explicit specialization a format, written out
// in full). The gate/up codecs are codec.cuh's; this file is the down kernels' (experts.cu) alone: in codec.cuh, read by
// every gate/up translation unit, it changed one IQ3 gate/up instance's SASS (TTTS3 sass/c1).

#include "fn/kernels/experts/experts_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace fn::experts {
namespace {

// ---- down codecs ------------------------------------------------------------------------------------------------
// dn_codec<F>, a routed (or shared) down format: an item's chunks and d (dn_slot: chunks 16-byte loads and the d
// entry), the expert's packed bytes, load (an item's codes at pc, chunk c at pc + c x D x 16, an immediate offset, and
// its d at pd), item (one output row n's dot with columns 64 j5 .. 64 j5 + 63 of one expert, for each row b in mask,
// their slots consecutive from slot, into part[slot][j5][n]; ALL: mask is every row's, the shared expert) and the walk
// down_kernel runs it on: strided (71b92a9's thread-strided walk at threads = 512) or the fixed walk at 544, with
// depth items in flight a thread. transposed: the staged codes are read transposed (Q2_0's 2-bit fields); kvalues: the
// item reads kvalues_iq4nl.
constexpr int32_t act_stride = n_ff_card + 16;  // bytes per staged slot: 256 + 16 = 272 (17 x 16 B, odd)

                                     // bank group in one 16-byte read

// kvalues_iq4nl of the 8 nibbles of q (ggml's get_int_from_table_16): lo = the low nibbles' values, hi = the high
__device__ __forceinline__ void table16(uint32_t q, const uint32_t (&t)[4], uint32_t & lo, uint32_t & hi) {
    const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    const uint32_t l0 = __byte_perm(t[0], t[1], q), h0 = __byte_perm(t[2], t[3], q);
    const uint32_t l1 = __byte_perm(t[0], t[1], q >> 16), h1 = __byte_perm(t[2], t[3], q >> 16);
    const uint32_t x0 = __byte_perm(l0, h0, sel), x1 = __byte_perm(l1, h1, sel >> 16);
    lo = __byte_perm(x0, x1, 0x6420);
    hi = __byte_perm(x0, x1, 0x7531);
}

struct dn_d_q5k {
    uint32_t qh0, qh1;
    float    f0, m0, f1, m1;
};
static_assert(sizeof(dn_d_q5k) == 24, "Q5_K down d entry is 24 bytes");

template <fmt F> struct dn_slot {
    uint4 c[down_chunks(F)];
    // FP16 d (Q2_0: low half; IQ4_NL, Q8_0, IQ4_XS: 4 B); Q5_1/IQ3_S: uint4; Q5_K: dn_d_q5k (24 B); Q6_K/Q4_K/NVFP4: uint2
    std::conditional_t<
        F == fmt::q5_1 || F == fmt::iq3_s, uint4,
        std::conditional_t<F == fmt::q5_k, dn_d_q5k,
                           std::conditional_t<F == fmt::q6_k || F == fmt::q4_k || F == fmt::nvfp4, uint2, uint32_t>>>
        d;
};

// FMS4 item 3 (the ticket's fallback form): an item's rows, in mask order (their slots consecutive from slot; the row
// body reads only the slot): the first unguarded, since a routed unit always has a row, then rows 1..B-1 each guarded
// by the row count. B - 1 guards instead of B, and no guard at B = 1. ALL: the shared expert's call, every row (a
// constant mask), unrolled as before.
template <int B, bool ALL, typename R> __device__ __forceinline__ void dn_rows(uint32_t mask, int32_t slot, R && row) {
    if constexpr (ALL) {
#pragma unroll
        for (int32_t b = 0; b < B; ++b) {
            row(slot + b);
        }
    } else {
        const int32_t nr = __popc(mask);
        row(slot);
#pragma unroll
        for (int32_t k = 1; k < B; ++k) {
            if (k < nr) {
                row(slot + k);
            }
        }
    }
}

constexpr int32_t dn_fixed_threads = ((3 * n_item_k * ((D + 71) / 72) + 31) / 32) * 32; // 544 FN, 352 Qwen4

template <fmt F> struct dn_codec;

// IQ4_NL (the deployed file's down): block j10's 16 nibble bytes a chunk, two blocks an item, FP16 d of both
template <> struct dn_codec<fmt::iq4_nl> {
    static constexpr fmt     f      = fmt::iq4_nl;
    static constexpr int32_t chunks = 2, d_bytes = 4, threads = dn_fixed_threads, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = false, kvalues = true;
    static constexpr bool    lanes = true;  // down_kernel_lanes takes it (down_lanes, down_lanes_send)
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint32_t *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                const uint32_t (&kv)[4],
                                                [[maybe_unused]] const uint32_t * iq3s_g) {
        const int32_t kb = 2 * j5;  // the 32-value runs of this item
        // block kb + c's weights 0..15 (lo) and 16..31 (hi): the table values of its nibbles
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                table16(word_of(v.c[c], wi), kv, lo[4 * c + wi], hi[4 * c + wi]);
            }
        }
        const float d0 = half_lo(v.d), d1 = half_hi(v.d);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];  // elements 0..15, 16..31 of block kb + c
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float dot =
                d0 * s.da[slot][kb] * static_cast<float>(is[0]) + d1 * s.da[slot][kb + 1] * static_cast<float>(is[1]);
            s.part[slot][j5][n] = dot;
        });
    }
};

// Q2_0 (the deployed file's and the Q2 draft's): one chunk, the block's 2-bit codes; FP16 d (the low half of the
// loaded word)
template <> struct dn_codec<fmt::q2_0> {
    static constexpr fmt     f      = fmt::q2_0;
    static constexpr int32_t chunks = 1, d_bytes = 2, threads = dn_fixed_threads, depth = 3;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = true, kvalues = false;
    static constexpr bool    lanes = true;  // down_kernel_lanes takes it (down_lanes, down_lanes_send)
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const unsigned short *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4],
                                                [[maybe_unused]] const uint32_t * iq3s_g) {
        const int32_t kb = 2 * j5;  // the 32-value runs of this item
        uint32_t      x[16];        // x[4 i + s] = 2-bit field s of each byte of word i
#pragma unroll
        for (int32_t wi = 0; wi < 4; ++wi) {
            const uint32_t wv = word_of(v.c[0], wi);
#pragma unroll
            for (int32_t sh = 0; sh < 4; ++sh) {
                x[4 * wi + sh] = (wv >> (2 * sh)) & 0x03030303u;
            }
        }
        const float dw = half_lo(v.d);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       i0 = 0, i1 = 0;
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint4 av  = ap[wi];
                int32_t &   acc = wi < 2 ? i0 : i1;
                acc             = __dp4a(static_cast<int32_t>(x[4 * wi + 0]), static_cast<int32_t>(av.x), acc);
                acc             = __dp4a(static_cast<int32_t>(x[4 * wi + 1]), static_cast<int32_t>(av.y), acc);
                acc             = __dp4a(static_cast<int32_t>(x[4 * wi + 2]), static_cast<int32_t>(av.z), acc);
                acc             = __dp4a(static_cast<int32_t>(x[4 * wi + 3]), static_cast<int32_t>(av.w), acc);
            }
            const float dot     = dw * (s.da[slot][kb] * static_cast<float>(i0 - s.asum[slot][kb]) +
                                        s.da[slot][kb + 1] * static_cast<float>(i1 - s.asum[slot][kb + 1]));
            s.part[slot][j5][n] = dot;
        });
    }
};

// Q8_0 (DR1, the draft's; ME1, the Q4 file's layers 2, 4, 30, 46, 47): four chunks, block 2 j5 + c / 2's int8
// weights 16 (c & 1) ..; FP16 d of both blocks. 71b92a9's thread-strided walk at 512 threads: at 544 the cap is 96
// registers (5 warps on one of the SM's four 16K-register partitions), and K5 spills 48 bytes there (XB4)
template <> struct dn_codec<fmt::q8_0> {
    static constexpr fmt     f      = fmt::q8_0;
    static constexpr int32_t chunks = 4, d_bytes = 4, threads = 512, depth = 2;  // 512 x 2 x 68 B = 68 KB an SM
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = true, transposed = false, kvalues = false;
    static constexpr bool    lanes = true;  // down_kernel_lanes takes it (down_lanes, down_lanes_send; TTTS3 item 4)
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint32_t *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4],
                                                [[maybe_unused]] const uint32_t * iq3s_g) {
        const int32_t kb = 2 * j5;  // the 32-value runs of this item
        // block kb + c's weights 0..15 (lo) and 16..31 (hi): its own int8
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                lo[4 * c + wi] = word_of(v.c[2 * c], wi);
                hi[4 * c + wi] = word_of(v.c[2 * c + 1], wi);
            }
        }
        const float d0 = half_lo(v.d), d1 = half_hi(v.d);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];  // elements 0..15, 16..31 of block kb + c
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float dot =
                d0 * s.da[slot][kb] * static_cast<float>(is[0]) + d1 * s.da[slot][kb + 1] * static_cast<float>(is[1]);
            s.part[slot][j5][n] = dot;
        });
    }
};

// Q5_1 (ME1, the Q4 file's down in 43 layers): chunks as IQ4_NL's (byte t = weight t low and t + 16 high), then 16 B
// a row: the two blocks' qh words, FP16 d0, m0, d1, m1
template <> struct dn_codec<fmt::q5_1> {
    static constexpr fmt     f      = fmt::q5_1;
    static constexpr int32_t chunks = 2, d_bytes = 16, threads = dn_fixed_threads, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = false, kvalues = false;
    static constexpr bool    lanes = true;  // down_kernel_lanes takes it (down_lanes, down_lanes_send; TTTS3 item 4)
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint4 *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4],
                                                [[maybe_unused]] const uint32_t * iq3s_g) {
        const int32_t kb = 2 * j5;  // the 32-value runs of this item
        // ME1: block kb + c's weights 0..15 (lo) and 16..31 (hi), 0..31 with bit 4 from the block's qh word; row b's
        // partial is (d_c da_c) is_c + (m_c da_c) asum_c a block (asum: the run's exact code sum), one fused rounding
        // each, then the two blocks' sum
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qh = c == 0 ? v.d.x : v.d.y;
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint32_t x = word_of(v.c[c], wi);
                lo[4 * c + wi]   = (x & 0x0f0f0f0fu) | (spread4(qh >> (4 * wi)) << 4);
                hi[4 * c + wi]   = ((x >> 4) & 0x0f0f0f0fu) | (spread4(qh >> (16 + 4 * wi)) << 4);
            }
        }
        const float d0 = half_lo(v.d.z), m0 = half_hi(v.d.z), d1 = half_lo(v.d.w), m1 = half_hi(v.d.w);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];  // elements 0..15, 16..31 of block kb + c
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float da0 = s.da[slot][kb], da1 = s.da[slot][kb + 1];
            const float t0      = __fmaf_rn(__fmul_rn(d0, da0), static_cast<float>(is[0]),
                                            __fmul_rn(__fmul_rn(m0, da0), static_cast<float>(s.asum[slot][kb])));
            const float t1      = __fmaf_rn(__fmul_rn(d1, da1), static_cast<float>(is[1]),
                                            __fmul_rn(__fmul_rn(m1, da1), static_cast<float>(s.asum[slot][kb + 1])));
            s.part[slot][j5][n] = __fadd_rn(t0, t1);
        });
    }
};

// Q5_K (Qwen4 UD-Q4_K_XL down): 2 nibble chunks (same order as Q5_1) + 24 B d entry (qh0, qh1, F32 f0, m0, f1, m1)
template <> struct dn_codec<fmt::q5_k> {
    static constexpr fmt     f      = fmt::q5_k;
    static constexpr int32_t chunks = 2, d_bytes = 24, threads = dn_fixed_threads, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = false, kvalues = false;
    static constexpr bool    lanes = true;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        const uint2 * p2 = reinterpret_cast<const uint2 *>(pd + z);
        const uint2   d0 = __ldcs(p2 + 0);
        const uint2   d1 = __ldcs(p2 + 1);
        const uint2   d2 = __ldcs(p2 + 2);
        v.d.qh0          = d0.x;
        v.d.qh1          = d0.y;
        v.d.f0           = __uint_as_float(d1.x);
        v.d.m0           = __uint_as_float(d1.y);
        v.d.f1           = __uint_as_float(d2.x);
        v.d.m1           = __uint_as_float(d2.y);
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4],
                                                [[maybe_unused]] const uint32_t * iq3s_g) {
        const int32_t kb = 2 * j5;
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qh = c == 0 ? v.d.qh0 : v.d.qh1;
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint32_t x = word_of(v.c[c], wi);
                lo[4 * c + wi]   = (x & 0x0f0f0f0fu) | (spread4(qh >> (4 * wi)) << 4);
                hi[4 * c + wi]   = ((x >> 4) & 0x0f0f0f0fu) | (spread4(qh >> (16 + 4 * wi)) << 4);
            }
        }
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float da0     = s.da[slot][kb], da1 = s.da[slot][kb + 1];
            const float t0      = __fmaf_rn(__fmul_rn(v.d.f0, da0), static_cast<float>(is[0]),
                                            __fmul_rn(__fmul_rn(v.d.m0, da0), static_cast<float>(s.asum[slot][kb])));
            const float t1      = __fmaf_rn(__fmul_rn(v.d.f1, da1), static_cast<float>(is[1]),
                                            __fmul_rn(__fmul_rn(v.d.m1, da1), static_cast<float>(s.asum[slot][kb + 1])));
            s.part[slot][j5][n] = __fadd_rn(t0, t1);
        });
    }
};

// Q6_K (Qwen4 UD-Q4_K_XL down): 3 chunks (c[0], c[1] low 4-bit nibbles; c[2] packed 2-bit high parts) + 8 B d entry
// (4 signed int8 scales for the four 16-weight groups + FP16 superblock scale d)
template <> struct dn_codec<fmt::q6_k> {
    static constexpr fmt     f      = fmt::q6_k;
    static constexpr int32_t chunks = 3, d_bytes = 8, threads = dn_fixed_threads, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = false, kvalues = false;
    static constexpr bool    lanes = true;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint2 *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4],
                                                [[maybe_unused]] const uint32_t * iq3s_g) {
        const int32_t kb = 2 * j5;
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t qhl = c == 0 ? v.c[2].x : v.c[2].z;
            const uint32_t qhh = c == 0 ? v.c[2].y : v.c[2].w;
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint32_t x    = word_of(v.c[c], wi);
                const uint32_t u_lo = (x & 0x0f0f0f0fu) | (((qhl >> (2 * wi)) & 0x03030303u) << 4);
                const uint32_t u_hi = ((x >> 4) & 0x0f0f0f0fu) | (((qhh >> (2 * wi)) & 0x03030303u) << 4);
                lo[4 * c + wi]      = (u_lo & 0x1f1f1f1fu) | ((~u_lo & 0x20202020u) * 7u);
                hi[4 * c + wi]      = (u_hi & 0x1f1f1f1fu) | ((~u_hi & 0x20202020u) * 7u);
            }
        }
        const int32_t sc0 = static_cast<int32_t>(static_cast<int8_t>(v.d.x & 0xffu));
        const int32_t sc1 = static_cast<int32_t>(static_cast<int8_t>((v.d.x >> 8) & 0xffu));
        const int32_t sc2 = static_cast<int32_t>(static_cast<int8_t>((v.d.x >> 16) & 0xffu));
        const int32_t sc3 = static_cast<int32_t>(static_cast<int8_t>(v.d.x >> 24));
        const float   dw  = half_lo(v.d.y);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       il0 = 0, ih0 = 0, il1 = 0, ih1 = 0;
            const uint4   a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                il0 = __dp4a(static_cast<int32_t>(lo[wi]), static_cast<int32_t>(word_of(a0, wi)), il0);
                ih0 = __dp4a(static_cast<int32_t>(hi[wi]), static_cast<int32_t>(word_of(a1, wi)), ih0);
                il1 = __dp4a(static_cast<int32_t>(lo[4 + wi]), static_cast<int32_t>(word_of(a2, wi)), il1);
                ih1 = __dp4a(static_cast<int32_t>(hi[4 + wi]), static_cast<int32_t>(word_of(a3, wi)), ih1);
            }
            const float t0 = __fmul_rn(__fmul_rn(dw, s.da[slot][kb]), static_cast<float>(sc0 * il0 + sc1 * ih0));
            const float t1 = __fmul_rn(__fmul_rn(dw, s.da[slot][kb + 1]), static_cast<float>(sc2 * il1 + sc3 * ih1));
            s.part[slot][j5][n] = __fadd_rn(t0, t1);
        });
    }
};

// IQ3_S (n_ff_card % 256 == 0): 1 chunk (qs[16]) + 16 B d entry (signs[8], qh[2], scales[1], pad, FP16 d, pad)
template <> struct dn_codec<fmt::iq3_s> {
    static constexpr fmt     f      = fmt::iq3_s;
    static constexpr int32_t chunks = 1, d_bytes = 16, threads = dn_fixed_threads, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = false, kvalues = false;
    static constexpr bool    lanes = true;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
        v.c[0] = __ldcs(reinterpret_cast<const uint4 *>(pc + z));
        v.d    = __ldcs(reinterpret_cast<const uint4 *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4],
                                                const uint32_t * iq3s_g) {
        const int32_t kb   = 2 * j5;
        const float   d_sb = half_lo(v.d.w);
        const float   dw0  = d_sb * static_cast<float>(1 + 2 * static_cast<int32_t>((v.d.z >> 16) & 0xfu));
        const float   dw1  = d_sb * static_cast<float>(1 + 2 * static_cast<int32_t>((v.d.z >> 20) & 0xfu));
        uint32_t      gw[16];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
            const uint32_t q0 = c == 0 ? v.c[0].x : v.c[0].z;
            const uint32_t q1 = c == 0 ? v.c[0].y : v.c[0].w;
            const uint32_t sg = c == 0 ? v.d.x : v.d.y;
            const uint32_t qh = c == 0 ? (v.d.z & 0xffu) : ((v.d.z >> 8) & 0xffu);
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                const uint32_t lo = __byte_perm(i < 4 ? q0 : q1, 0, 0x4440 + (i & 3));
                gw[8 * c + i]     = __ldg(iq3s_g + (lo | ((qh << (8 - i)) & 0x100u)));
            }
#pragma unroll
            for (int32_t l = 0; l < 4; ++l) {
                const uint32_t sb = (sg >> (8 * l)) & 0xffu;
                gw[8 * c + 2 * l]     ^= sign_lo(sb) & 0xfefefefeu;
                gw[8 * c + 2 * l + 1] ^= sign_hi(sb) & 0xfefefefeu;
            }
        }
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(gw[8 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] =
                        __dp4a(static_cast<int32_t>(gw[8 * c + 4 + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float dot = (dw0 * s.da[slot][kb]) * static_cast<float>(is[0]) +
                              (dw1 * s.da[slot][kb + 1]) * static_cast<float>(is[1]);
            s.part[slot][j5][n] = dot;
        });
    }
};

// Q4_K (n_ff_card % 256 == 0): 2 nibble chunks (same order as Q5_K) + 8 B d entry (FP16 d, FP16 dmin, sc0, m0, sc1, m1)
template <> struct dn_codec<fmt::q4_k> {
    static constexpr fmt     f      = fmt::q4_k;
    static constexpr int32_t chunks = 2, d_bytes = 8, threads = dn_fixed_threads, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = false, kvalues = false;
    static constexpr bool    lanes = true;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint2 *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4],
                                                [[maybe_unused]] const uint32_t * iq3s_g) {
        const int32_t kb = 2 * j5;
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                const uint32_t x = word_of(v.c[c], wi);
                lo[4 * c + wi]   = x & 0x0f0f0f0fu;
                hi[4 * c + wi]   = (x >> 4) & 0x0f0f0f0fu;
            }
        }
        const float d    = half_lo(v.d.x);
        const float dmin = half_hi(v.d.x);
        const float f0   = d * static_cast<float>(v.d.y & 0xffu);
        const float m0   = -dmin * static_cast<float>((v.d.y >> 8) & 0xffu);
        const float f1   = d * static_cast<float>((v.d.y >> 16) & 0xffu);
        const float m1   = -dmin * static_cast<float>(v.d.y >> 24);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float da0     = s.da[slot][kb], da1 = s.da[slot][kb + 1];
            const float t0      = __fmaf_rn(__fmul_rn(f0, da0), static_cast<float>(is[0]),
                                            __fmul_rn(__fmul_rn(m0, da0), static_cast<float>(s.asum[slot][kb])));
            const float t1      = __fmaf_rn(__fmul_rn(f1, da1), static_cast<float>(is[1]),
                                            __fmul_rn(__fmul_rn(m1, da1), static_cast<float>(s.asum[slot][kb + 1])));
            s.part[slot][j5][n] = __fadd_rn(t0, t1);
        });
    }
};

// IQ4_XS (n_ff_card % 256 == 0): 2 nibble chunks (as IQ4_NL) + 4 B d entry (FP16 d, u8 ls0, u8 ls1)
template <> struct dn_codec<fmt::iq4_xs> {
    static constexpr fmt     f      = fmt::iq4_xs;
    static constexpr int32_t chunks = 2, d_bytes = 4, threads = dn_fixed_threads, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = false, kvalues = true;
    static constexpr bool    lanes = true;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint32_t *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                const uint32_t (&kv)[4],
                                                [[maybe_unused]] const uint32_t * iq3s_g) {
        const int32_t kb = 2 * j5;
        uint32_t      lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                table16(word_of(v.c[c], wi), kv, lo[4 * c + wi], hi[4 * c + wi]);
            }
        }
        const float d_sb = half_lo(v.d);
        const float d0   = d_sb * static_cast<float>(static_cast<int32_t>((v.d >> 16) & 0xffu) - 32);
        const float d1   = d_sb * static_cast<float>(static_cast<int32_t>(v.d >> 24) - 32);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap    = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is[2] = { 0, 0 };
#pragma unroll
            for (int32_t c = 0; c < 2; ++c) {
                const uint4 a0 = ap[2 * c], a1 = ap[2 * c + 1];
#pragma unroll
                for (int32_t wi = 0; wi < 4; ++wi) {
                    is[c] = __dp4a(static_cast<int32_t>(lo[4 * c + wi]), static_cast<int32_t>(word_of(a0, wi)), is[c]);
                    is[c] = __dp4a(static_cast<int32_t>(hi[4 * c + wi]), static_cast<int32_t>(word_of(a1, wi)), is[c]);
                }
            }
            const float dot =
                d0 * s.da[slot][kb] * static_cast<float>(is[0]) + d1 * s.da[slot][kb + 1] * static_cast<float>(is[1]);
            s.part[slot][j5][n] = dot;
        });
    }
};

__device__ __forceinline__ uint32_t prmt_dn_nvfp4(uint32_t a, uint32_t b, uint32_t s) {
#ifdef FNFL_HIP
    return __byte_perm(a, b, s);
#else
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(s));
    return out;
#endif
}

__device__ __forceinline__ void table16_nvfp4(uint32_t q, const uint32_t (&t)[4], uint32_t & lo, uint32_t & hi) {
    const uint32_t q7  = q & 0x77777777u;
    const uint32_t sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    const uint32_t l0  = prmt_dn_nvfp4(t[0], t[1], q7),       h0 = prmt_dn_nvfp4(t[2], t[3], q7);
    const uint32_t l1  = prmt_dn_nvfp4(t[0], t[1], q7 >> 16), h1 = prmt_dn_nvfp4(t[2], t[3], q7 >> 16);
    const uint32_t x0  = prmt_dn_nvfp4(l0, h0, sel),          x1 = prmt_dn_nvfp4(l1, h1, sel >> 16);
    lo = __byte_perm(x0, x1, 0x6420);
    hi = __byte_perm(x0, x1, 0x7531);
}

// NVFP4: 2 split-16 nibble chunks (weights 0..31 and 32..63) + 8 B d entry (uint2: d.x = 4 UE4M3 scales, d.y = F32 global scale)
template <> struct dn_codec<fmt::nvfp4> {
    static constexpr fmt     f      = fmt::nvfp4;
    static constexpr int32_t chunks = 2, d_bytes = 8, threads = dn_fixed_threads, depth = 2;
    static constexpr int64_t expert_bytes = int64_t(n_item_k) * (chunks * 16 + d_bytes) * D;
    static constexpr bool    strided = false, transposed = false, kvalues = false;
    static constexpr bool    lanes = true;
    using slot_t                   = dn_slot<f>;

    static __device__ __forceinline__ slot_t load(const uint8_t * pc, const uint8_t * pd, uint32_t z) {
        slot_t v;
#pragma unroll
        for (int32_t c = 0; c < chunks; ++c) {
            v.c[c] = __ldcs(reinterpret_cast<const uint4 *>(pc + c * D * 16 + z));
        }
        v.d = __ldcs(reinterpret_cast<const uint2 *>(pd + z));
        return v;
    }

    template <int B, bool ALL, typename S>
    static __device__ __forceinline__ void item(S &            s,
                                                const slot_t & v,
                                                int32_t        j5,
                                                int32_t        n,
                                                uint32_t       mask,
                                                int32_t        slot,
                                                [[maybe_unused]] const uint32_t (&kv)[4],
                                                [[maybe_unused]] const uint32_t * iq3s_g) {
        const int32_t      kb      = 2 * j5;
        constexpr uint32_t kfp4[4] = { 0x03020100u, 0x0c080604u, 0xfdfeff00u, 0xf4f8fafcu };
        uint32_t           lo[8], hi[8];
#pragma unroll
        for (int32_t c = 0; c < 2; ++c) {
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                table16_nvfp4(word_of(v.c[c], wi), kfp4, lo[4 * c + wi], hi[4 * c + wi]);
            }
        }
        const float exp_s = __uint_as_float(v.d.y);
        const float d0    = exp_s * nvfp4_ue4m3_to_f32(v.d.x & 0xffu);
        const float d1    = exp_s * nvfp4_ue4m3_to_f32((v.d.x >> 8) & 0xffu);
        const float d2    = exp_s * nvfp4_ue4m3_to_f32((v.d.x >> 16) & 0xffu);
        const float d3    = exp_s * nvfp4_ue4m3_to_f32(v.d.x >> 24);
        dn_rows<B, ALL>(mask, slot, [&](int32_t slot) {
            const uint4 * ap = reinterpret_cast<const uint4 *>(s.act + slot * act_stride + j5 * 64);
            int32_t       is0 = 0, is1 = 0, is2 = 0, is3 = 0;
            const uint4   a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
#pragma unroll
            for (int32_t wi = 0; wi < 4; ++wi) {
                is0 = __dp4a(static_cast<int32_t>(lo[wi]), static_cast<int32_t>(word_of(a0, wi)), is0);
                is1 = __dp4a(static_cast<int32_t>(hi[wi]), static_cast<int32_t>(word_of(a1, wi)), is1);
                is2 = __dp4a(static_cast<int32_t>(lo[4 + wi]), static_cast<int32_t>(word_of(a2, wi)), is2);
                is3 = __dp4a(static_cast<int32_t>(hi[4 + wi]), static_cast<int32_t>(word_of(a3, wi)), is3);
            }
            const float p0      = s.da[slot][kb] * (d0 * static_cast<float>(is0) + d1 * static_cast<float>(is1));
            const float p1      = s.da[slot][kb + 1] * (d2 * static_cast<float>(is2) + d3 * static_cast<float>(is3));
            s.part[slot][j5][n] = p0 + p1;
        });
    }
};

template <fmt F> constexpr bool dn_codec_ok() {
    using C = dn_codec<F>;
    return C::chunks == down_chunks(F) && C::d_bytes == down_d_bytes(F) &&
           C::expert_bytes == int64_t(n_item_k) * (C::chunks * 16 + C::d_bytes) * D;
}

static_assert(dn_codec_ok<fmt::iq4_nl>() && dn_codec_ok<fmt::q2_0>() && dn_codec_ok<fmt::q8_0>() &&
                  dn_codec_ok<fmt::q5_1>() && dn_codec_ok<fmt::q4_k>() && dn_codec_ok<fmt::q5_k>() &&
                  dn_codec_ok<fmt::q6_k>() && dn_codec_ok<fmt::iq3_s>() && dn_codec_ok<fmt::iq4_xs>() &&
                  dn_codec_ok<fmt::nvfp4>(),
              "the down codecs' bytes are the packed layout's");

// routed down format f has a lanes form (its codec's lanes), for the host's checks: one switch over the codecs
constexpr bool dn_lanes(fmt f) {
    switch (f) {
        case fmt::iq4_nl:
            return dn_codec<fmt::iq4_nl>::lanes;
        case fmt::q2_0:
            return dn_codec<fmt::q2_0>::lanes;
        case fmt::q8_0:
            return dn_codec<fmt::q8_0>::lanes;
        case fmt::q5_1:
            return dn_codec<fmt::q5_1>::lanes;
        case fmt::q4_k:
            return dn_codec<fmt::q4_k>::lanes;
        case fmt::q5_k:
            return dn_codec<fmt::q5_k>::lanes;
        case fmt::q6_k:
            return dn_codec<fmt::q6_k>::lanes;
        case fmt::iq3_s:
            return dn_codec<fmt::iq3_s>::lanes;
        case fmt::iq4_xs:
            return dn_codec<fmt::iq4_xs>::lanes;
        case fmt::nvfp4:
            return dn_codec<fmt::nvfp4>::lanes;
        default:
            return false;
    }
}

}  // namespace
}  // namespace fn::experts
