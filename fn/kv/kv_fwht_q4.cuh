#pragma once

// FWHT-rotated 4-bit / 3-bit KV cache format: device quantize / dequantize and a split-KV decode attention core.
//
// Format (one row = one KV head of one position, head_dim D values, group G = 32 or 64 values):
//   [ D / G FP16 scales ][ codes ]
//   q4: signed 4-bit codes, value i in nibble (i & 1) of byte i / 2 (low nibble first), D / 2 bytes
//   q3: signed 3-bit codes, value i at bits [3 i, 3 i + 3) of the little-endian code stream, 3 D / 8 bytes
// Rule (the CPU reference fn/kv/kv_fwht_ref.cpp matches it bit for bit): per group amax, scale = fp16_rn(amax / QMAX)
// with QMAX = 7 (q4) or 3 (q3), code = clamp(rint(x / s), -QMAX, QMAX) (0 when s is 0), value = float(code) * s.
// D = 256, G = 32: 144 bytes a row (q4) or 112 (q3) against 512 for FP16, 3.56x / 4.57x smaller.
//
// FWHT placement (zero work in the attention inner loop): the writer rotates K (after RoPE) and V once with the
// normalized Hadamard transform (fn/kv/fwht.cuh) before quantizing; the query is rotated once with the same transform
// before attention, so q.k is unchanged; the attention output is then a rotated vector, and one inverse transform of the
// final reduced output (the transform is its own inverse) restores it. The rotation spreads a channel outlier over all D
// values of the row, so a group's scale no longer has to cover a 30x spike and the other values keep their resolution.

#include "fn/kv/fwht.cuh"
#include "fn/kv/rope_scaling.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace fn::kv {

enum kv_format : int32_t {
    kv_f16  = 0,
    kv_q4   = 1, // FWHT-rotated signed int4 + FP16 group scales
    kv_q3   = 2, // FWHT-rotated packed signed int3 + FP16 group scales
    kv_nq4  = 3, // the same int4 rule without the rotation (test baseline only)
};

constexpr int32_t kv_group = 32; // the engine's group size (thread-per-value writer needs G == 32 == warp)

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int32_t kv_code_bits(int32_t fmt) {
    return fmt == kv_q3 ? 3 : 4;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int32_t kv_qmax(int32_t fmt) {
    return fmt == kv_q3 ? 3 : 7;
}

// bytes of one row of d values (group g)
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int32_t kv_row_bytes(int32_t fmt, int32_t d, int32_t g = kv_group) {
    return fmt == kv_f16 ? 2 * d : (d / g) * 2 + d * kv_code_bits(fmt) / 8;
}

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ float kv_h2f(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t kv_f2h(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ int32_t kv_sext(uint32_t c, int32_t bits) {
    return static_cast<int32_t>(c << (32 - bits)) >> (32 - bits);
}

// the FP16 scale (bits) and the codes of one group, from the group's amax (shared by both writers)
template <int FMT>
__device__ __forceinline__ uint16_t kv_scale_bits(float amax) {
    return kv_f2h(amax / static_cast<float>(kv_qmax(FMT)));
}

template <int FMT>
__device__ __forceinline__ uint32_t kv_code(float x, float s) {
    constexpr int32_t qm = kv_qmax(FMT);
    int32_t q = 0;
    if (s > 0.0f) q = min(max(__float2int_rn(x / s), -qm), qm);
    return static_cast<uint32_t>(q) & ((1u << kv_code_bits(FMT)) - 1u);
}

// ---- Thread-per-value writer / reader (thread d holds value d; G == 32, so a warp is a group) ----

// All 32 lanes of every warp covering the row must call it. Writes value d's code and (lane 0) the group scale.
template <int FMT>
__device__ __forceinline__ void kv_put_elem(float x, int32_t d, uint8_t * row, int32_t d_len) {
    static_assert(FMT == kv_q4 || FMT == kv_q3 || FMT == kv_nq4, "kv_put_elem: packed formats only");
    float a = fabsf(x);
#pragma unroll
    for (int32_t o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const uint16_t sb = kv_scale_bits<FMT>(a);
    const float    s  = kv_h2f(sb);
    constexpr int32_t bits = kv_code_bits(FMT);
    uint32_t w = kv_code<FMT>(x, s) << (bits * (d & 7));
#pragma unroll
    for (int32_t o = 1; o < 8; o <<= 1) w |= __shfl_xor_sync(0xffffffffu, w, o);
    uint16_t * scales = reinterpret_cast<uint16_t *>(row);
    uint8_t *  codes  = row + (d_len / kv_group) * 2;
    if ((d & 31) == 0) scales[d >> 5] = sb;
    if ((d & 7) == 0) {
        if constexpr (bits == 4) {
            *reinterpret_cast<uint32_t *>(codes + (d >> 3) * 4) = w;
        } else {
            uint8_t * p = codes + (d >> 3) * 3;
            p[0] = static_cast<uint8_t>(w);
            p[1] = static_cast<uint8_t>(w >> 8);
            p[2] = static_cast<uint8_t>(w >> 16);
        }
    }
}

// value d of a packed row (any group size g)
template <int FMT>
__device__ __forceinline__ float kv_get_elem(const uint8_t * row, int32_t d, int32_t d_len, int32_t g = kv_group) {
    constexpr int32_t bits = kv_code_bits(FMT);
    const float     s     = kv_h2f(reinterpret_cast<const uint16_t *>(row)[d / g]);
    const uint8_t * codes = row + (d_len / g) * 2;
    const int32_t   bp    = d * bits;
    uint32_t        w     = codes[bp >> 3];
    if ((bp & 7) + bits > 8) w |= static_cast<uint32_t>(codes[(bp >> 3) + 1]) << 8;
    const uint32_t c = (w >> (bp & 7)) & ((1u << bits) - 1u);
    return static_cast<float>(kv_sext(c, bits)) * s;
}

// ---- Warp-register writer / reader (lane l holds values [l E, l E + E), D = 32 E) ----

// Every lane of the warp calls it. G / E lanes form a group (G >= E).
template <int FMT, int E, int G>
__device__ __forceinline__ void kv_store_lane(const float (&x)[E], uint8_t * row, int32_t lane) {
    static_assert(FMT == kv_q4 || FMT == kv_q3 || FMT == kv_nq4, "kv_store_lane: packed formats only");
    static_assert(G % E == 0 && G / E <= 32, "kv_store_lane: a group must be whole lanes");
    constexpr int32_t D    = 32 * E;
    constexpr int32_t bits = kv_code_bits(FMT);
    float a = 0.0f;
#pragma unroll
    for (int32_t e = 0; e < E; ++e) a = fmaxf(a, fabsf(x[e]));
#pragma unroll
    for (int32_t o = (G / E) >> 1; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const uint16_t sb = kv_scale_bits<FMT>(a);
    const float    s  = kv_h2f(sb);
    uint8_t * codes = row + (D / G) * 2;
    if ((lane * E) % G == 0) reinterpret_cast<uint16_t *>(row)[(lane * E) / G] = sb;
    // E * bits bits, at bit lane * E * bits (byte aligned when E * bits % 8 == 0, i.e. q4 E >= 2, q3 E >= 8)
    uint64_t w = 0;
#pragma unroll
    for (int32_t e = 0; e < E; ++e) w |= static_cast<uint64_t>(kv_code<FMT>(x[e], s)) << (bits * e);
    if constexpr ((E * bits) % 8 == 0) {
        uint8_t * p = codes + lane * (E * bits / 8);
#pragma unroll
        for (int32_t i = 0; i < E * bits / 8; ++i) p[i] = static_cast<uint8_t>(w >> (8 * i));
    } else {
        // q3 with E = 4: 12 bits a lane, an even lane and the next odd lane share byte 1 of the pair's 3 bytes
        const uint64_t o = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(w), 1);
        if ((lane & 1) == 0) {
            const uint32_t pw = static_cast<uint32_t>(w | (o << (E * bits)));
            uint8_t * p = codes + (lane >> 1) * 3;
            p[0] = static_cast<uint8_t>(pw);
            p[1] = static_cast<uint8_t>(pw >> 8);
            p[2] = static_cast<uint8_t>(pw >> 16);
        }
    }
}

// The lane's E values of a row in format FMT (f16 rows are plain FP16; g is the group size of packed rows)
template <int FMT, int E, int G>
__device__ __forceinline__ void kv_load_lane(const uint8_t * row, int32_t lane, float (&x)[E]) {
    constexpr int32_t D = 32 * E;
    if constexpr (FMT == kv_f16) {
        const uint16_t * r = reinterpret_cast<const uint16_t *>(row) + lane * E;
        if constexpr (E == 8) {
            const uint4 v = *reinterpret_cast<const uint4 *>(r);
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
                x[2 * i]     = kv_h2f(static_cast<uint16_t>(w[i] & 0xffffu));
                x[2 * i + 1] = kv_h2f(static_cast<uint16_t>(w[i] >> 16));
            }
        } else if constexpr (E == 4) {
            const uint2 v = *reinterpret_cast<const uint2 *>(r);
            x[0] = kv_h2f(static_cast<uint16_t>(v.x & 0xffffu));
            x[1] = kv_h2f(static_cast<uint16_t>(v.x >> 16));
            x[2] = kv_h2f(static_cast<uint16_t>(v.y & 0xffffu));
            x[3] = kv_h2f(static_cast<uint16_t>(v.y >> 16));
        } else {
#pragma unroll
            for (int32_t e = 0; e < E; ++e) x[e] = kv_h2f(r[e]);
        }
    } else {
        constexpr int32_t bits = kv_code_bits(FMT);
        const float     s     = kv_h2f(reinterpret_cast<const uint16_t *>(row)[(lane * E) / G]);
        const uint8_t * codes = row + (D / G) * 2;
        uint64_t w = 0;
        if constexpr (bits == 4 && E == 8) {
            w = *reinterpret_cast<const uint32_t *>(codes + lane * 4);
        } else if constexpr (bits == 4 && E == 4) {
            w = *reinterpret_cast<const uint16_t *>(codes + lane * 2);
        } else if constexpr (bits == 4 && E == 16) {
            const uint2 v = *reinterpret_cast<const uint2 *>(codes + lane * 8);
            w = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32);
        } else if constexpr ((E * bits) % 8 == 0) {
            const uint8_t * p = codes + lane * (E * bits / 8);
#pragma unroll
            for (int32_t i = 0; i < E * bits / 8; ++i) w |= static_cast<uint64_t>(p[i]) << (8 * i);
        } else {
            // q3, E = 4: the lane's 12 bits start at bit 12 lane
            const int32_t   bp = lane * E * bits;
            const uint8_t * p  = codes + (bp >> 3);
            w = (static_cast<uint64_t>(p[0]) | (static_cast<uint64_t>(p[1]) << 8)) >> (bp & 7);
        }
#pragma unroll
        for (int32_t e = 0; e < E; ++e) {
            const uint32_t c = static_cast<uint32_t>(w >> (bits * e)) & ((1u << bits) - 1u);
            x[e] = static_cast<float>(kv_sext(c, bits)) * s;
        }
    }
}

// The lane's E values as biased unsigned codes u (value = (u - kv_bias(FMT)) * scale), returning the group scale.
// FP16 rows: the values themselves, bias 0, scale 1. The decode core folds the scale and the bias out of its inner
// products (one multiply a row instead of one a value); nibbles convert through byte lanes (v_cvt_f32_ubyte on AMD).
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int32_t kv_bias(int32_t fmt) {
    return fmt == kv_f16 ? 0 : (1 << (kv_code_bits(fmt) - 1));
}

template <int FMT, int E, int G>
__device__ __forceinline__ float kv_load_lane_raw(const uint8_t * row, int32_t lane, float (&u)[E]) {
    if constexpr (FMT == kv_f16) {
        kv_load_lane<FMT, E, G>(row, lane, u);
        return 1.0f;
    } else {
        constexpr int32_t D    = 32 * E;
        constexpr int32_t bits = kv_code_bits(FMT);
        const float     s     = kv_h2f(reinterpret_cast<const uint16_t *>(row)[(lane * E) / G]);
        const uint8_t * codes = row + (D / G) * 2;
        if constexpr (bits == 4 && (E == 4 || E == 8 || E == 16)) {
            // two's complement nibbles -> biased (xor 8), then even / odd nibbles into byte lanes
            constexpr int32_t NW = E == 16 ? 2 : 1;
            uint32_t w[NW];
            if constexpr (E == 4) {
                w[0] = *reinterpret_cast<const uint16_t *>(codes + lane * 2);
            } else if constexpr (E == 8) {
                w[0] = *reinterpret_cast<const uint32_t *>(codes + lane * 4);
            } else {
                const uint2 v = *reinterpret_cast<const uint2 *>(codes + lane * 8);
                w[0] = v.x;
                w[1] = v.y;
            }
#pragma unroll
            for (int32_t i = 0; i < NW; ++i) {
                const uint32_t b  = w[i] ^ 0x88888888u;
                const uint32_t lo = b & 0x0f0f0f0fu;
                const uint32_t hi = (b >> 4) & 0x0f0f0f0fu;
                constexpr int32_t NB = E == 4 ? 2 : 4; // bytes of this word in use
#pragma unroll
                for (int32_t n = 0; n < NB; ++n) {
                    u[i * 8 + 2 * n]     = static_cast<float>((lo >> (8 * n)) & 0xffu);
                    u[i * 8 + 2 * n + 1] = static_cast<float>((hi >> (8 * n)) & 0xffu);
                }
            }
        } else {
            // q3: 8 codes a 24-bit word (E = 4: half a word, 12 bits at bit 12 lane), biased by xor 4 per field
            static_assert(bits == 3 && (E == 4 || E == 8 || E == 16), "kv_load_lane_raw: unsupported layout");
            constexpr int32_t NW = E == 16 ? 2 : 1;
            constexpr int32_t PW = E == 4 ? 4 : 8; // codes a word
#pragma unroll
            for (int32_t i = 0; i < NW; ++i) {
                uint32_t w;
                if constexpr (E == 4) {
                    const int32_t   bp = lane * 12;
                    const uint8_t * p  = codes + (bp >> 3);
                    w = ((static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)) >> (bp & 7)) & 0xfffu;
                } else {
                    const uint8_t * p = codes + lane * (E * 3 / 8) + 3 * i;
                    w = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                        (static_cast<uint32_t>(p[2]) << 16);
                }
                w ^= 0x924924u;
#pragma unroll
                for (int32_t e = 0; e < PW; ++e) u[i * 8 + e] = static_cast<float>((w >> (3 * e)) & 7u);
            }
        }
        return s;
    }
}

// ---- Split-KV decode attention core (one block of 8 warps = one (split, q head, query row)) ----
//
// Cache layout: [position][n_kv][row_bytes] in format FMT. Query q [rows][n_head][HD] F32: FWHT-rotated (packed
// formats) and RoPE'd, or, with DCA, RMS-normed but not yet RoPE'd or rotated (the kernel builds the three DCA query
// rotations itself). Keys k0 .. k1 - 1 of query row b (causal limit pos0 + b) are spread over the 8 warps, each warp
// running its own online softmax with no barrier in the loop; the warps merge through shared memory at the end.
// Partial output part[((b n_head + h) n_splits + sp)][HD + 2] = {o[HD] unnormalized, m, l} (the reduce kernel's
// input; o is still rotated for packed formats).
struct decode_args {
    const float *   q;
    const uint8_t * k_cache;
    const uint8_t * v_cache;
    float *         part;
    const int32_t * d_pos;     // query row 0 position (device) or nullptr: host_pos
    int32_t         host_pos;
    int32_t         n_head;
    int32_t         n_kv;
    int32_t         n_splits;
    int32_t         row_bytes; // bytes of one [n_kv] head row
    rope_cfg        rope;      // DCA only
    int32_t         n_rot;     // DCA only
    float           freq_base; // DCA only
};

constexpr int32_t decode_warps = 8;

template <int HD>
struct decode_smem {
    float o[decode_warps][HD];
    float m[decode_warps];
    float l[decode_warps];
    float q[HD];
};

template <int FMT, int HD, bool DCA>
__device__ __forceinline__ void decode_split_core(const decode_args & a, decode_smem<HD> & sm,
                                                  int32_t sp, int32_t h, int32_t b) {
    constexpr int32_t E  = HD / 32;
    constexpr int32_t NW = decode_warps;
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    const int32_t qpos   = (a.d_pos != nullptr ? *a.d_pos : a.host_pos) + b;
    const int32_t kv_len = qpos + 1;
    const int32_t chunk  = (kv_len + a.n_splits - 1) / a.n_splits;
    const int32_t k0     = sp * chunk;
    const int32_t k1     = min(kv_len, k0 + chunk);
    float * pout = a.part + ((static_cast<int64_t>(b) * a.n_head + h) * a.n_splits + sp) * (HD + 2);
    if (k0 >= k1) {
        for (int32_t d = tid; d < HD; d += NW * 32) pout[d] = 0.0f;
        if (tid == 0) {
            pout[HD]     = -1e30f;
            pout[HD + 1] = 0.0f;
        }
        return;
    }

    const int32_t kh    = h / (a.n_head / a.n_kv);
    const float   scale = rsqrtf(static_cast<float>(HD));
    const float * qrow  = a.q + (static_cast<int64_t>(b) * a.n_head + h) * HD;

    // query registers: [0] the plain query; with DCA [0] intra, [1] successive, [2] inter chunk rotations
    constexpr int32_t NQ = DCA ? 3 : 1;
    float qv[NQ][E];
    if constexpr (!DCA) {
#pragma unroll
        for (int32_t e = 0; e < E; ++e) qv[0][e] = qrow[lane * E + e] * scale;
    } else {
        for (int32_t d = tid; d < HD; d += NW * 32) sm.q[d] = qrow[d];
        __syncthreads();
        const int32_t half = a.n_rot >> 1;
#pragma unroll
        for (int32_t c = 0; c < NQ; ++c) {
            const float p = static_cast<float>(dca_q_pos(a.rope, qpos, c));
#pragma unroll
            for (int32_t e = 0; e < E; ++e) {
                const int32_t i = lane * E + e;
                float v = sm.q[i];
                if (i < a.n_rot) {
                    const int32_t pair = i < half ? i : i - half;
                    const float   ang  = p * rope_base_theta(a.freq_base, pair, a.n_rot);
                    const float   cs = cosf(ang), sn = sinf(ang);
                    const float   x0 = sm.q[pair], x1 = sm.q[pair + half];
                    v = i < half ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
                }
                qv[c][e] = v;
            }
            if constexpr (FMT == kv_q4 || FMT == kv_q3) fwht_warp<E>(qv[c], lane);
#pragma unroll
            for (int32_t e = 0; e < E; ++e) qv[c][e] *= scale;
        }
    }

    float m_i = -1e30f, l_i = 0.0f;
    float o[E];
#pragma unroll
    for (int32_t e = 0; e < E; ++e) o[e] = 0.0f;

    const int64_t   hs = static_cast<int64_t>(a.row_bytes);
    const uint8_t * kb = a.k_cache + static_cast<int64_t>(kh) * hs;
    const uint8_t * vb = a.v_cache + static_cast<int64_t>(kh) * hs;
    const int64_t   ps = static_cast<int64_t>(a.n_kv) * hs; // bytes between positions

    // biased codes: value = (u - B) * s, so q . k = s (q . u - B sum(q)) and sum p v = sum (p s) u - B sum (p s)
    constexpr float B = static_cast<float>(kv_bias(FMT));
    float qsum[NQ];
#pragma unroll
    for (int32_t c = 0; c < NQ; ++c) {
        qsum[c] = 0.0f;
#pragma unroll
        for (int32_t e = 0; e < E; ++e) qsum[c] += qv[c][e];
    }
    float vs = 0.0f; // sum of p s (the V bias term)

    auto score = [&](int32_t k) {
        float ku[E];
        const float ks = kv_load_lane_raw<FMT, E, kv_group>(kb + k * ps, lane, ku);
        int32_t c = 0;
        if constexpr (DCA) c = dca_class(a.rope, qpos, k);
        float dot = 0.0f;
#pragma unroll
        for (int32_t e = 0; e < E; ++e) {
            float qe = qv[0][e];
            if constexpr (DCA) qe = c == 0 ? qv[0][e] : (c == 1 ? qv[1][e] : qv[2][e]);
            dot = fmaf(qe, ku[e], dot);
        }
        if constexpr (FMT != kv_f16) {
            float qs = qsum[0];
            if constexpr (DCA) qs = c == 0 ? qsum[0] : (c == 1 ? qsum[1] : qsum[2]);
            dot = (dot - B * qs) * ks;
        }
#pragma unroll
        for (int32_t off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        return dot;
    };

    int32_t k = k0 + warp;
    // U keys a step (U independent loads and shuffle chains in flight), then single-key tail steps
    constexpr int32_t U = 4;
    for (; k + (U - 1) * NW < k1; k += U * NW) {
        float sc[U], vsc[U];
        float vx[U][E];
#pragma unroll
        for (int32_t j = 0; j < U; ++j) sc[j] = score(k + j * NW);
#pragma unroll
        for (int32_t j = 0; j < U; ++j) vsc[j] = kv_load_lane_raw<FMT, E, kv_group>(vb + (k + j * NW) * ps, lane, vx[j]);
        float mx = m_i;
#pragma unroll
        for (int32_t j = 0; j < U; ++j) mx = fmaxf(mx, sc[j]);
        const float alpha = expf(m_i - mx);
#pragma unroll
        for (int32_t e = 0; e < E; ++e) o[e] *= alpha;
        if constexpr (FMT != kv_f16) vs *= alpha;
        l_i *= alpha;
#pragma unroll
        for (int32_t j = 0; j < U; ++j) {
            const float p = expf(sc[j] - mx);
            const float w = p * vsc[j];
#pragma unroll
            for (int32_t e = 0; e < E; ++e) o[e] = fmaf(w, vx[j][e], o[e]);
            if constexpr (FMT != kv_f16) vs += w;
            l_i += p;
        }
        m_i = mx;
    }
    for (; k < k1; k += NW) {
        const float s0 = score(k);
        float v0[E];
        const float vs0   = kv_load_lane_raw<FMT, E, kv_group>(vb + k * ps, lane, v0);
        const float mx    = fmaxf(m_i, s0);
        const float alpha = expf(m_i - mx);
        const float p0    = expf(s0 - mx);
        const float w0    = p0 * vs0;
#pragma unroll
        for (int32_t e = 0; e < E; ++e) o[e] = fmaf(w0, v0[e], o[e] * alpha);
        if constexpr (FMT != kv_f16) vs = vs * alpha + w0;
        l_i = l_i * alpha + p0;
        m_i = mx;
    }
    if constexpr (FMT != kv_f16) {
#pragma unroll
        for (int32_t e = 0; e < E; ++e) o[e] -= B * vs;
    }

#pragma unroll
    for (int32_t e = 0; e < E; ++e) sm.o[warp][lane * E + e] = o[e];
    if (lane == 0) {
        sm.m[warp] = m_i;
        sm.l[warp] = l_i;
    }
    __syncthreads();
    float m_max = -1e30f;
#pragma unroll
    for (int32_t w = 0; w < NW; ++w) m_max = fmaxf(m_max, sm.m[w]);
    for (int32_t d = tid; d < HD; d += NW * 32) {
        float acc = 0.0f;
#pragma unroll
        for (int32_t w = 0; w < NW; ++w) acc += sm.l[w] > 0.0f ? expf(sm.m[w] - m_max) * sm.o[w][d] : 0.0f;
        pout[d] = acc;
    }
    if (tid == 0) {
        float l = 0.0f;
#pragma unroll
        for (int32_t w = 0; w < NW; ++w) l += sm.l[w] > 0.0f ? expf(sm.m[w] - m_max) * sm.l[w] : 0.0f;
        pout[HD]     = m_max;
        pout[HD + 1] = l;
    }
}

#endif // __CUDACC__ || __HIPCC__

} // namespace fn::kv
