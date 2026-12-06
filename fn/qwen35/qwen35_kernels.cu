// HIP (RDNA2 Wave32) and CUDA (Volta sm_70+) kernels for Qwen3.5 / Qwen3.8 dense-hybrid models.

#include "fn/qwen35/qwen35_kernels.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdint>

namespace fn::qwen35::kern {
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

// IQ4_NL lookup table (signed int8 values)
__device__ __constant__ int8_t c_iq4_nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Q8_1 activation block: 36 bytes per 32 elements
struct __align__(4) q8_1_blk {
    uint16_t d;       // FP16 scale
    uint16_t s;       // FP16 d * sum(qs[0..31])
    int8_t   qs[32];  // 32 int8 codes
};
static_assert(sizeof(q8_1_blk) == 36, "q8_1_blk size");

__device__ __forceinline__ uint32_t pack4_i8(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(a))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

// Coherent P2P loads/stores (RDNA2 glc/slc/dlc bypasses stale L1/L2)
__device__ __forceinline__ uint32_t p2p_load_u32(const uint32_t * p) {
#ifdef FNFL_HIP
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off glc slc dlc\n\ts_waitcnt vmcnt(0)"
                 : "=v"(v) : "v"(p) : "memory");
    return v;
#else
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}

__device__ __forceinline__ void p2p_store_u32(uint32_t * p, uint32_t v) {
#ifdef FNFL_HIP
    asm volatile("global_store_dword %0, %1, off glc slc dlc\n\ts_waitcnt vmcnt(0)"
                 :: "v"(p), "v"(v) : "memory");
#else
    asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ float4 p2p_load_f4(const float4 * p) {
#ifdef FNFL_HIP
    uint4 v;
    asm volatile("global_load_dwordx4 %0, %1, off glc slc dlc"
                 : "=v"(v) : "v"(p) : "memory");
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
    const uint64_t lo = static_cast<uint64_t>(__float_as_uint(val.x)) |
                        (static_cast<uint64_t>(__float_as_uint(val.y)) << 32);
    const uint64_t hi = static_cast<uint64_t>(__float_as_uint(val.z)) |
                        (static_cast<uint64_t>(__float_as_uint(val.w)) << 32);
    uint64_t * p64 = reinterpret_cast<uint64_t *>(p);
    asm volatile("global_store_dwordx2 %0, %1, off glc slc dlc" :: "v"(p64),     "v"(lo) : "memory");
    asm volatile("global_store_dwordx2 %0, %1, off glc slc dlc" :: "v"(p64 + 1), "v"(hi) : "memory");
#else
    *p = val;
#endif
}

// ---- Generic 32-value sub-block decode (F16 aside, every format without a tuned path) ----
// Q5_0, Q2_0, Q4_1, Q5_1, Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S. A sub-block (32 values, one q8_1 x block)
// decodes to 8 words of packed int8 codes (word k = values 4k .. 4k + 3), a scale per 16-value half and, for the
// formats with a min term (Q4_1, Q5_1, Q2_K), an offset per half: value = s * code (one product) or
// fmaf(s, code, o). qwen35_host_embd.h's decode_sub32 is the CPU mirror (host_embd must stay bit-identical to
// embed_lookup). IQ grids come from the card's grid buffer (qmat::aux, qwen35_types.h k_grid_*). Every block size
// is even and every multi-byte field sits at an even offset, so 2-byte aligned loads cover all of them.
namespace gen {

template <qfmt F>
constexpr bool is_gen = F == qfmt::q5_0 || F == qfmt::q2_0 || F == qfmt::q4_1 || F == qfmt::q5_1 ||
                        F == qfmt::q2_k || F == qfmt::q3_k || F == qfmt::iq2_xxs || F == qfmt::iq2_xs ||
                        F == qfmt::iq2_s || F == qfmt::iq3_xxs || F == qfmt::iq3_s;
template <qfmt F>
constexpr bool has_min = F == qfmt::q4_1 || F == qfmt::q5_1 || F == qfmt::q2_k;

struct sub32 {
    uint32_t q[8];
    float    s0, s1, o0, o1;
};

__device__ __forceinline__ uint32_t ld32(const uint8_t * p) { // 2-byte aligned
    const uint16_t * h = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
}
// bytes v - k (each byte of v in [0, 127], k <= 128), as int8
__device__ __forceinline__ uint32_t sub_bias(uint32_t v, uint32_t k) {
    return ((v | 0x80808080u) - k * 0x01010101u) ^ 0x80808080u;
}
// the four 2-bit fields of a byte, one a byte
__device__ __forceinline__ uint32_t spread2(uint32_t v) {
    return (v & 3u) | ((v & 0xCu) << 6) | ((v & 0x30u) << 12) | ((v & 0xC0u) << 18);
}
// bits 0..3 of x to bit 4 of bytes 0..3
__device__ __forceinline__ uint32_t spread4(uint32_t x) {
    return ((x & 1u) << 4) | ((x & 2u) << 11) | ((x & 4u) << 18) | ((x & 8u) << 25);
}
// 0xFF in byte i where bit i (lo) / bit 4 + i (hi) of the sign byte is set
__device__ __forceinline__ uint32_t msb_ff(uint32_t x) { return ((x & 0x80808080u) >> 7) * 0xFFu; }
__device__ __forceinline__ uint32_t sign_lo(uint32_t sg) { return msb_ff((sg & 0x0Fu) * 0x10204080u); }
__device__ __forceinline__ uint32_t sign_hi(uint32_t sg) { return msb_ff((sg & 0xF0u) * 0x01020408u); }
// negate the bytes under mask m (grid bytes are 1..127, never 0, so ~v + 1 never carries into the next byte)
__device__ __forceinline__ uint32_t apply_sign(uint32_t v, uint32_t m) { return (v ^ m) + (m & 0x01010101u); }
// ksigns_iq2xs[i]: the 7 sign bits plus their parity as bit 7
__device__ __forceinline__ uint32_t ksigns(uint32_t i) { return i | ((static_cast<uint32_t>(__popc(i)) & 1u) << 7); }

__device__ __forceinline__ int32_t q3k_scale(const uint8_t * sc, int32_t is) {
    const int32_t lo = is < 8 ? (sc[is] & 0xF) : (sc[is - 8] >> 4);
    const int32_t hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    return (lo | (hi << 4)) - 32;
}

template <qfmt F>
__device__ __forceinline__ void decode_sub32(const uint8_t * __restrict__ row, int32_t sbi,
                                             const uint8_t * __restrict__ aux, sub32 & o) {
    const int32_t ib = sbi & 7; // sub-block of a 256-value superblock
    (void)ib;
    (void)aux;
    o.o0 = 0.0f;
    o.o1 = 0.0f;
    if constexpr (F == qfmt::q5_0) {
        const uint8_t * b  = row + static_cast<int64_t>(sbi) * 22;
        const float     d  = half_to_f32(ld_u16(b));
        const uint32_t  qh = ld32(b + 2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = ld32(b + 6 + 4 * k);
            o.q[k]     = sub_bias((w & 0x0f0f0f0fu) | spread4((qh >> (4 * k)) & 0xFu), 16);
            o.q[k + 4] = sub_bias(((w >> 4) & 0x0f0f0f0fu) | spread4((qh >> (16 + 4 * k)) & 0xFu), 16);
        }
        o.s0 = d;
        o.s1 = d;
    } else if constexpr (F == qfmt::q4_1 || F == qfmt::q5_1) {
        constexpr bool  q5 = F == qfmt::q5_1;
        const uint8_t * b  = row + static_cast<int64_t>(sbi) * (q5 ? 24 : 20);
        const float     d  = half_to_f32(ld_u16(b));
        const float     m  = half_to_f32(ld_u16(b + 2));
        const uint32_t  qh = q5 ? ld32(b + 4) : 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = ld32(b + (q5 ? 8 : 4) + 4 * k);
            o.q[k]     = (w & 0x0f0f0f0fu) | spread4((qh >> (4 * k)) & 0xFu);
            o.q[k + 4] = ((w >> 4) & 0x0f0f0f0fu) | spread4((qh >> (16 + 4 * k)) & 0xFu);
        }
        o.s0 = d;
        o.s1 = d;
        o.o0 = m;
        o.o1 = m;
    } else if constexpr (F == qfmt::q2_0) {
        const uint8_t * b  = row + static_cast<int64_t>(sbi >> 1) * 18;
        const float     d  = half_to_f32(ld_u16(b));
        const uint8_t * qs = b + 2 + 8 * (sbi & 1);
        const uint32_t  w0 = ld32(qs), w1 = ld32(qs + 4);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t byte = ((k < 4 ? w0 : w1) >> (8 * (k & 3))) & 0xFFu;
            o.q[k] = sub_bias(spread2(byte), 1);
        }
        o.s0 = d;
        o.s1 = d;
    } else if constexpr (F == qfmt::q2_k) {
        const uint8_t * b    = row + static_cast<int64_t>(sbi >> 3) * 84;
        const float     d    = half_to_f32(ld_u16(b + 80));
        const float     dmin = half_to_f32(ld_u16(b + 82));
        const int32_t   n = ib >> 2, j = ib & 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) o.q[k] = (ld32(b + 16 + 32 * n + 4 * k) >> (2 * j)) & 0x03030303u;
        const uint32_t sc0 = b[8 * n + 2 * j], sc1 = b[8 * n + 2 * j + 1];
        o.s0 = d * static_cast<float>(sc0 & 0xFu);
        o.s1 = d * static_cast<float>(sc1 & 0xFu);
        o.o0 = -(dmin * static_cast<float>(sc0 >> 4));
        o.o1 = -(dmin * static_cast<float>(sc1 >> 4));
    } else if constexpr (F == qfmt::q3_k) {
        const uint8_t * b = row + static_cast<int64_t>(sbi >> 3) * 110;
        const float     d = half_to_f32(ld_u16(b + 108));
        const int32_t   n = ib >> 2, j = ib & 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t qw = (ld32(b + 32 + 32 * n + 4 * k) >> (2 * j)) & 0x03030303u;
            const uint32_t hw = (ld32(b + 4 * k) >> (4 * n + j)) & 0x01010101u;
            o.q[k] = sub_bias(qw | (hw << 2), 4);
        }
        o.s0 = d * static_cast<float>(q3k_scale(b + 96, 8 * n + 2 * j));
        o.s1 = d * static_cast<float>(q3k_scale(b + 96, 8 * n + 2 * j + 1));
    } else if constexpr (F == qfmt::iq2_xxs) {
        const uint64_t * grid = reinterpret_cast<const uint64_t *>(aux + k_grid_iq2xxs);
        const uint8_t *  b    = row + static_cast<int64_t>(sbi >> 3) * 66;
        const float      d    = half_to_f32(ld_u16(b));
        const uint32_t   aux0 = ld32(b + 2 + 8 * ib);
        const uint32_t   aux1 = ld32(b + 6 + 8 * ib);
        const float      db   = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g  = grid[(aux0 >> (8 * l)) & 0xFFu];
            const uint32_t sg = ksigns((aux1 >> (7 * l)) & 127u);
            o.q[2 * l]     = apply_sign(static_cast<uint32_t>(g), sign_lo(sg));
            o.q[2 * l + 1] = apply_sign(static_cast<uint32_t>(g >> 32), sign_hi(sg));
        }
        o.s0 = db;
        o.s1 = db;
    } else if constexpr (F == qfmt::iq2_xs) {
        const uint64_t * grid = reinterpret_cast<const uint64_t *>(aux + k_grid_iq2xs);
        const uint8_t *  b    = row + static_cast<int64_t>(sbi >> 3) * 74;
        const float      d    = half_to_f32(ld_u16(b));
        const uint32_t   sc   = b[66 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q16 = ld_u16(b + 2 + 2 * (4 * ib + l));
            const uint64_t g   = grid[q16 & 511u];
            const uint32_t sg  = ksigns(q16 >> 9);
            o.q[2 * l]     = apply_sign(static_cast<uint32_t>(g), sign_lo(sg));
            o.q[2 * l + 1] = apply_sign(static_cast<uint32_t>(g >> 32), sign_hi(sg));
        }
        o.s0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        o.s1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    } else if constexpr (F == qfmt::iq2_s) {
        const uint64_t * grid = reinterpret_cast<const uint64_t *>(aux + k_grid_iq2s);
        const uint8_t *  b    = row + static_cast<int64_t>(sbi >> 3) * 82;
        const float      d    = half_to_f32(ld_u16(b));
        const uint32_t   qh   = b[66 + ib];
        const uint32_t   sc   = b[74 + ib];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u);
            const uint64_t g   = grid[idx];
            const uint32_t sg  = b[34 + 4 * ib + l];
            o.q[2 * l]     = apply_sign(static_cast<uint32_t>(g), sign_lo(sg));
            o.q[2 * l + 1] = apply_sign(static_cast<uint32_t>(g >> 32), sign_hi(sg));
        }
        o.s0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        o.s1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
    } else if constexpr (F == qfmt::iq3_xxs) {
        const uint32_t * grid = reinterpret_cast<const uint32_t *>(aux + k_grid_iq3xxs);
        const uint8_t *  b    = row + static_cast<int64_t>(sbi >> 3) * 98;
        const float      d    = half_to_f32(ld_u16(b));
        const uint32_t   a32  = ld32(b + 66 + 4 * ib);
        const float      db   = d * (0.5f + static_cast<float>(a32 >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = ksigns((a32 >> (7 * l)) & 127u);
            o.q[2 * l]     = apply_sign(grid[b[2 + 8 * ib + 2 * l]], sign_lo(sg));
            o.q[2 * l + 1] = apply_sign(grid[b[2 + 8 * ib + 2 * l + 1]], sign_hi(sg));
        }
        o.s0 = db;
        o.s1 = db;
    } else if constexpr (F == qfmt::iq3_s) {
        const uint32_t * grid = reinterpret_cast<const uint32_t *>(aux + k_grid_iq3s);
        const uint8_t *  b    = row + static_cast<int64_t>(sbi >> 3) * 110;
        const float      d    = half_to_f32(ld_u16(b));
        const uint32_t   qhb  = b[66 + ib];
        const int32_t    nib  = (b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = grid[b[2 + 8 * ib + 2 * l] | ((qhb << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = grid[b[2 + 8 * ib + 2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u)];
            const uint32_t sg = b[74 + 4 * ib + l];
            o.q[2 * l]     = apply_sign(g1, sign_lo(sg));
            o.q[2 * l + 1] = apply_sign(g2, sign_hi(sg));
        }
        o.s0 = d * static_cast<float>(1 + 2 * nib);
        o.s1 = o.s0;
    }
}

// value j of a decoded sub-block (the formula the host mirror uses)
template <qfmt F>
__device__ __forceinline__ float value(const sub32 & w, int32_t j) {
    // callers pass compile-time j (unrolled loops): a runtime w.q[j >> 2] would move the array to scratch / LDS
    const float q = static_cast<float>(static_cast<int8_t>((w.q[j >> 2] >> (8 * (j & 3))) & 0xFFu));
    const float s = j < 16 ? w.s0 : w.s1;
    if constexpr (has_min<F>) {
        return fmaf(s, q, j < 16 ? w.o0 : w.o1);
    } else {
        return s * q;
    }
}

// Token rows of a generic-format embedding: one thread a 32-value sub-block of one row (grid: (sub-blocks, B))
template <qfmt F>
__global__ void embed_lookup_kernel(const uint8_t * data, int32_t row_bytes, int32_t D_card, const uint8_t * aux,
                                    const int32_t * tokens, int32_t B, float * out) {
    const int32_t b   = static_cast<int32_t>(blockIdx.y);
    const int32_t sbi = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= B || sbi >= (D_card >> 5)) return;
    const uint8_t * row = data + static_cast<int64_t>(tokens[b]) * row_bytes;
    sub32 w;
    decode_sub32<F>(row, sbi, aux, w);
    float * o = out + static_cast<int64_t>(b) * D_card + (static_cast<int64_t>(sbi) << 5);
#pragma unroll
    for (int j = 0; j < 32; ++j) o[j] = value<F>(w, j);
}

} // namespace gen

// ---- Exact single-element decoder for embedding lookup ----
// Mirrored bit-for-bit on the CPU by fn/qwen35/qwen35_host_embd.h (host-RAM token_embd): keep the two in sync.
// Products are evaluated left to right; the K-quant "d*sc*q - dmin*m" is an EXPLICIT fmaf so neither nvcc --fmad
// nor clang -ffp-contract can pick a different fusion than the host's std::fma.

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

// (the generic formats take gen::embed_lookup_kernel<F> instead: embed_lookup dispatches on the format)
__device__ __forceinline__ float decode_elem(const uint8_t * row, qfmt f, int32_t col) {
    switch (f) {
        case qfmt::f32:
            return reinterpret_cast<const float *>(row)[col];
        case qfmt::bf16:
            return bf16_to_f32(reinterpret_cast<const uint16_t *>(row)[col]);
        case qfmt::f16:
            return half_to_f32(reinterpret_cast<const uint16_t *>(row)[col]);
        case qfmt::q8_0: {
            const uint8_t * b = row + (col >> 5) * 34;
            const float d = half_to_f32(ld_u16(b));
            return d * static_cast<float>(reinterpret_cast<const int8_t *>(b + 2)[col & 31]);
        }
        case qfmt::q4_0: {
            const uint8_t * b = row + (col >> 5) * 18;
            const float d = half_to_f32(ld_u16(b));
            const int32_t i = col & 31;
            const uint8_t byte = b[2 + (i & 15)];
            const int32_t q = (i < 16) ? (byte & 0xF) : (byte >> 4);
            return d * static_cast<float>(q - 8);
        }
        case qfmt::iq4_nl: {
            const uint8_t * b = row + (col >> 5) * 18;
            const float d = half_to_f32(ld_u16(b));
            const int32_t i = col & 31;
            const uint8_t byte = b[2 + (i & 15)];
            const int32_t q = (i < 16) ? (byte & 0xF) : (byte >> 4);
            return d * static_cast<float>(c_iq4_nl[q]);
        }
        case qfmt::q4_k: {
            const uint8_t * b = row + (col >> 8) * 144;
            const float d    = half_to_f32(ld_u16(b));
            const float dmin = half_to_f32(ld_u16(b + 2));
            const uint8_t * sc = b + 4;
            const uint8_t * qs = b + 16;
            const int32_t i = col & 255;
            const int32_t chunk = i >> 6;        // 0..3
            const int32_t off   = i & 63;        // 0..63
            const int32_t is    = 2 * chunk + (off >= 32 ? 1 : 0);
            uint8_t s, m;
            get_scale_min_k4(is, sc, s, m);
            const uint8_t byte = qs[32 * chunk + (off & 31)];
            const int32_t q = (off < 32) ? (byte & 0xF) : (byte >> 4);
            return fmaf(d * static_cast<float>(s), static_cast<float>(q), -(dmin * static_cast<float>(m)));
        }
        case qfmt::q5_k: {
            const uint8_t * b = row + (col >> 8) * 176;
            const float d    = half_to_f32(ld_u16(b));
            const float dmin = half_to_f32(ld_u16(b + 2));
            const uint8_t * sc = b + 4;
            const uint8_t * qh = b + 16;
            const uint8_t * qs = b + 48;
            const int32_t i = col & 255;
            const int32_t chunk = i >> 6;
            const int32_t off   = i & 63;
            const int32_t l     = off & 31;
            const int32_t is    = 2 * chunk + (off >= 32 ? 1 : 0);
            uint8_t s, m;
            get_scale_min_k4(is, sc, s, m);
            const uint8_t byte = qs[32 * chunk + l];
            const int32_t ql = (off < 32) ? (byte & 0xF) : (byte >> 4);
            const int32_t hb = (qh[l] >> is) & 1;
            const int32_t q  = ql | (hb << 4);
            return fmaf(d * static_cast<float>(s), static_cast<float>(q), -(dmin * static_cast<float>(m)));
        }
        case qfmt::q6_k: {
            const uint8_t * b = row + (col >> 8) * 210;
            const uint8_t * ql = b;
            const uint8_t * qh = b + 128;
            const int8_t *  sc = reinterpret_cast<const int8_t *>(b + 192);
            const float     d  = half_to_f32(ld_u16(b + 208));
            const int32_t i = col & 255;
            const int32_t n = i >> 7;         // 0 or 1
            const int32_t r = i & 127;        // 0..127
            const int32_t q_idx = r >> 5;     // 0..3
            const int32_t l     = r & 31;     // 0..31
            const int32_t is    = 8 * n + 2 * q_idx + (l >> 4);
            const uint8_t * qln = ql + 64 * n;
            const uint8_t * qhn = qh + 32 * n;
            const uint8_t lo_b  = qln[l + ((q_idx & 1) ? 32 : 0)];
            const int32_t lo4   = (q_idx < 2) ? (lo_b & 0xF) : (lo_b >> 4);
            const int32_t hi2   = (qhn[l] >> (2 * q_idx)) & 3;
            const int32_t q     = (lo4 | (hi2 << 4)) - 32;
            return d * static_cast<float>(sc[is]) * static_cast<float>(q);
        }
        case qfmt::iq4_xs: {
            const uint8_t * b = row + (col >> 8) * 136;
            const float    d  = half_to_f32(ld_u16(b));
            const uint16_t sh = ld_u16(b + 2);
            const uint8_t * sl = b + 4;
            const uint8_t * qs = b + 8;
            const int32_t i  = col & 255;
            const int32_t ib = i >> 5;        // 0..7
            const int32_t j  = i & 31;        // 0..31
            const int32_t ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const float   dl = d * static_cast<float>(ls - 32);
            const uint8_t byte = qs[16 * ib + (j & 15)];
            const int32_t q = (j < 16) ? (byte & 0xF) : (byte >> 4);
            return dl * static_cast<float>(c_iq4_nl[q]);
        }
        default:
            return 0.0f;
    }
}

// ---- Embedding Lookup ----

__global__ void embed_lookup_kernel(const uint8_t * data, qfmt f, int32_t row_bytes, int32_t D_card,
                                    const int32_t * tokens, int32_t B, float * out) {
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= B || i >= D_card) return;
    const int32_t tok = tokens[b];
    const uint8_t * row = data + static_cast<int64_t>(tok) * row_bytes;
    out[static_cast<int64_t>(b) * D_card + i] = decode_elem(row, f, i);
}

// ---- P2P All-Gather & All-Reduce (2 GPUs, 1-block coherent ping-pong) ----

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
        if (seq >= 2u) {
            while (p2p_load_u32(p2p.flag_rem + 1) < seq - 1u) {}
        }
    }
    __syncthreads();
    const uint32_t seq  = s_seq;
    const int32_t  slot = static_cast<int32_t>(seq & 1u);
    const size_t   slot_stride = static_cast<size_t>(p2p.slot_stride);
    float * my_send   = p2p.send_buf + slot * slot_stride;
    const float * peer_send = p2p.peer_buf + slot * slot_stride;

    const int32_t total4 = total >> 2;
    for (int32_t i = tid; i < total4; i += nthr) {
        p2p_store_f4(reinterpret_cast<float4 *>(my_send) + i,
                     reinterpret_cast<const float4 *>(local_half)[i]);
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        p2p_store_u32(p2p.flag_loc + 0, seq);
        while (p2p_load_u32(p2p.flag_rem + 0) < seq) {}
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
        if (seq >= 2u) {
            while (p2p_load_u32(fl_rem + 1) < seq - 1u) {}
        }
    }
    __syncthreads();
    const uint32_t seq  = s_seq;
    const int32_t  slot = static_cast<int32_t>(seq & 1u);
    float *       my_send   = p2p.send_buf + static_cast<size_t>(slot) * slot_stride_elems;
    const float * peer_send = p2p.peer_buf + static_cast<size_t>(slot) * slot_stride_elems;

    for (int32_t i = i0 + tid; i < i1; i += nthr) {
        p2p_store_f4(reinterpret_cast<float4 *>(my_send) + i,
                     reinterpret_cast<const float4 *>(local_in)[i]);
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        p2p_store_u32(fl_loc + 0, seq);
        while (p2p_load_u32(fl_rem + 0) < seq) {}
    }
    __syncthreads();

    for (int32_t i = i0 + tid; i < i1; i += nthr) {
        const float4 lv = reinterpret_cast<const float4 *>(local_in)[i];
        const float4 pv = p2p_load_f4(reinterpret_cast<const float4 *>(peer_send) + i);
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
    return pack4_i8(c_iq4_nl[u & 0xF], c_iq4_nl[(u >> 8) & 0xF],
                    c_iq4_nl[(u >> 16) & 0xF], c_iq4_nl[(u >> 24) & 0xF]);
}
__device__ __forceinline__ uint32_t iq4_nibbles_hi(uint32_t u) {
    return pack4_i8(c_iq4_nl[(u >> 4) & 0xF], c_iq4_nl[(u >> 12) & 0xF],
                    c_iq4_nl[(u >> 20) & 0xF], c_iq4_nl[(u >> 28) & 0xF]);
}

__device__ __forceinline__ int32_t q6_signed4(uint32_t q) {
    const uint32_t neg = ~q & 0x20202020u;
    return static_cast<int32_t>((q & 0x1f1f1f1fu) | neg | (neg << 1) | (neg << 2));
}

// 2-byte aligned 64-bit load (single global_load_dwordx2 on RDNA2 HIP; 4x uint16_t on CUDA sm_70)
__device__ __forceinline__ uint2 ld_u64_2aligned(const uint8_t * p) {
#ifdef FNFL_HIP
    return *reinterpret_cast<const uint2 *>(p);
#else
    const uint16_t * q = reinterpret_cast<const uint16_t *>(p);
    const uint32_t lo = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
    const uint32_t hi = static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16);
    return make_uint2(lo, hi);
#endif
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

// Multi-row shared-x dot product: computes R weight rows simultaneously reusing x_q8/x_f32 in registers!
template <qfmt F, int B, int R>
__device__ __forceinline__ void multi_row_dot_t(const uint8_t * const (&rows)[R], int32_t n_valid,
                                                int32_t K, const float * __restrict__ x_f32,
                                                const q8_1_blk * __restrict__ xq, int32_t lane,
                                                float (&acc)[R][B], const uint8_t * __restrict__ aux) {
    const int32_t nblk = K >> 5;
    (void)aux;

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
            int32_t xv0a[B], xv0b[B], xv1a[B], xv1b[B];
            float xd0[B], xd1[B], xs0[B], xs1[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const q8_1_blk & x0 = xq[b * nblk + blk0];
                const q8_1_blk & x1 = xq[b * nblk + blk0 + 1];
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
                for (int b = 0; b < B; ++b) {
                    const int32_t dp0 = __dp4a(w0a, xv0a[b], __dp4a(w0b, xv0b[b], 0));
                    const int32_t dp1 = __dp4a(w1a, xv1a[b], __dp4a(w1b, xv1b[b], 0));
                    acc[rr][b] = fmaf(ds0 * xd0[b], static_cast<float>(dp0), acc[rr][b]);
                    acc[rr][b] = fmaf(ds1 * xd1[b], static_cast<float>(dp1), acc[rr][b]);
                    if (i2 == 0) {
                        acc[rr][b] = fmaf(-dm0, xs0[b], acc[rr][b]);
                        acc[rr][b] = fmaf(-dm1, xs1[b], acc[rr][b]);
                    }
                }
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
            int32_t xv0a[B], xv0b[B], xv1a[B], xv1b[B];
            float xd0[B], xd1[B], xs0[B], xs1[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const q8_1_blk & x0 = xq[b * nblk + blk0];
                const q8_1_blk & x1 = xq[b * nblk + blk0 + 1];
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
                for (int b = 0; b < B; ++b) {
                    const int32_t dp0 = __dp4a(w0a, xv0a[b], __dp4a(w0b, xv0b[b], 0));
                    const int32_t dp1 = __dp4a(w1a, xv1a[b], __dp4a(w1b, xv1b[b], 0));
                    acc[rr][b] = fmaf(ds0 * xd0[b], static_cast<float>(dp0), acc[rr][b]);
                    acc[rr][b] = fmaf(ds1 * xd1[b], static_cast<float>(dp1), acc[rr][b]);
                    if (i2 == 0) {
                        acc[rr][b] = fmaf(-dm0, xs0[b], acc[rr][b]);
                        acc[rr][b] = fmaf(-dm1, xs1[b], acc[rr][b]);
                    }
                }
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
            int32_t xvAa[B], xvAb[B], xvBa[B], xvBb[B];
            float xdA[B], xdB[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const q8_1_blk & xA = xq[b * nblk + blkA];
                const q8_1_blk & xB = xq[b * nblk + blkB];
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
                for (int b = 0; b < B; ++b) {
                    const int32_t dpA = __dp4a(wAa, xvAa[b], __dp4a(wAb, xvAb[b], 0));
                    const int32_t dpB = __dp4a(wBa, xvBa[b], __dp4a(wBb, xvBb[b], 0));
                    acc[rr][b] = fmaf(scA * xdA[b], static_cast<float>(dpA), acc[rr][b]);
                    acc[rr][b] = fmaf(scB * xdB[b], static_cast<float>(dpB), acc[rr][b]);
                }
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
            int32_t x0a[B], x0b[B], x1a[B], x1b[B];
            float xd[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const q8_1_blk & xb = xq[b * nblk + blk];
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
                for (int b = 0; b < B; ++b) {
                    int32_t dp = __dp4a(w0a, x0a[b], __dp4a(w0b, x0b[b], 0));
                    dp         = __dp4a(w1a, x1a[b], __dp4a(w1b, x1b[b], dp));
                    acc[rr][b] = fmaf(dl * xd[b], static_cast<float>(dp), acc[rr][b]);
                }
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
                const q8_1_blk & xb = xq[b * nblk + blk];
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
            int32_t x0a[B], x0b[B], x1a[B], x1b[B];
            float xd[B], xs[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const q8_1_blk & xb = xq[b * nblk + blk];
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
                for (int b = 0; b < B; ++b) {
                    int32_t dp = __dp4a(w0a, x0a[b], __dp4a(w0b, x0b[b], 0));
                    dp         = __dp4a(w1a, x1a[b], __dp4a(w1b, x1b[b], dp));
                    acc[rr][b] = fmaf(dw * xd[b], static_cast<float>(dp), acc[rr][b]);
                    if (i2 == 0) acc[rr][b] = fmaf(-dw, xs[b], acc[rr][b]);
                }
            }
        }
    } else if constexpr (F == qfmt::iq4_nl) {
        const int32_t blk0 = lane >> 1;
        const int32_t i2   = lane & 1;
        for (int32_t blk = blk0; blk < nblk; blk += 16) {
            int32_t x0a[B], x0b[B], x1a[B], x1b[B];
            float xd[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const q8_1_blk & xb = xq[b * nblk + blk];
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
                for (int b = 0; b < B; ++b) {
                    int32_t dp = __dp4a(w0a, x0a[b], __dp4a(w0b, x0b[b], 0));
                    dp         = __dp4a(w1a, x1a[b], __dp4a(w1b, x1b[b], dp));
                    acc[rr][b] = fmaf(dw * xd[b], static_cast<float>(dp), acc[rr][b]);
                }
            }
        }
    } else if constexpr (F == qfmt::bf16) {
        const int32_t k4 = K >> 2;
        for (int32_t idx = lane; idx < k4; idx += 32) {
            float4 xv[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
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
                xv[b] = reinterpret_cast<const float4 *>(x_f32 + static_cast<int64_t>(b) * K)[idx];
            }
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const float4 w = reinterpret_cast<const float4 *>(rows[rr])[idx];
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    acc[rr][b] = fmaf(w.x, xv[b].x, fmaf(w.y, xv[b].y, fmaf(w.z, xv[b].z, fmaf(w.w, xv[b].w, acc[rr][b]))));
                }
            }
        }
    } else if constexpr (F == qfmt::f16) {
        const int32_t k4 = K >> 2;
        for (int32_t idx = lane; idx < k4; idx += 32) {
            float4 xv[B];
#pragma unroll
            for (int b = 0; b < B; ++b) {
                xv[b] = reinterpret_cast<const float4 *>(x_f32 + static_cast<int64_t>(b) * K)[idx];
            }
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                const uint2 w = reinterpret_cast<const uint2 *>(rows[rr])[idx];
                const float w0 = half_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
                const float w1 = half_to_f32(static_cast<uint16_t>(w.x >> 16));
                const float w2 = half_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
                const float w3 = half_to_f32(static_cast<uint16_t>(w.y >> 16));
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    acc[rr][b] = fmaf(w0, xv[b].x, fmaf(w1, xv[b].y, fmaf(w2, xv[b].z, fmaf(w3, xv[b].w, acc[rr][b]))));
                }
            }
        }
    } else if constexpr (gen::is_gen<F>) {
        // One lane a 32-value sub-block (one q8_1 x block): decode the R rows' sub-blocks once, then every x-row.
        // Per-row accumulation order is independent of B (batch-invariant like the tuned paths).
        for (int32_t sbi = lane; sbi < nblk; sbi += 32) {
#pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                if (rr >= n_valid) break;
                gen::sub32 w;
                gen::decode_sub32<F>(rows[rr], sbi, aux, w);
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    const q8_1_blk & xb = xq[b * nblk + sbi];
                    const int32_t * xw = reinterpret_cast<const int32_t *>(xb.qs);
                    const int32_t dp0 = __dp4a(static_cast<int32_t>(w.q[0]), xw[0],
                                        __dp4a(static_cast<int32_t>(w.q[1]), xw[1],
                                        __dp4a(static_cast<int32_t>(w.q[2]), xw[2],
                                        __dp4a(static_cast<int32_t>(w.q[3]), xw[3], 0))));
                    const int32_t dp1 = __dp4a(static_cast<int32_t>(w.q[4]), xw[4],
                                        __dp4a(static_cast<int32_t>(w.q[5]), xw[5],
                                        __dp4a(static_cast<int32_t>(w.q[6]), xw[6],
                                        __dp4a(static_cast<int32_t>(w.q[7]), xw[7], 0))));
                    const float xd = half_to_f32(xb.d);
                    float a = acc[rr][b];
                    a = fmaf(w.s0 * xd, static_cast<float>(dp0), a);
                    a = fmaf(w.s1 * xd, static_cast<float>(dp1), a);
                    if constexpr (gen::has_min<F>) {
                        constexpr int32_t ones = 0x01010101;
                        const int32_t sx0 = __dp4a(ones, xw[0], __dp4a(ones, xw[1], __dp4a(ones, xw[2], __dp4a(ones, xw[3], 0))));
                        const int32_t sx1 = __dp4a(ones, xw[4], __dp4a(ones, xw[5], __dp4a(ones, xw[6], __dp4a(ones, xw[7], 0))));
                        a = fmaf(w.o0 * xd, static_cast<float>(sx0), a);
                        a = fmaf(w.o1 * xd, static_cast<float>(sx1), a);
                    }
                    acc[rr][b] = a;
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

    multi_row_dot_t<F, B, R>(rows, n_valid, w.cols, x_f32, xq, lane, acc, w.aux);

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

    multi_row_dot_t<F, B, 2>(rows, 2, w_gate.cols, x_f32, xq, lane, acc, w_gate.aux);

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
#ifdef FNFL_HIP
    const uint32_t sel = n & 0x07070707u;
    const uint32_t lo  = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel); // c_iq4_nl[0..7]
    const uint32_t hi  = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel); // c_iq4_nl[8..15]
    const uint32_t m   = ((n & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
#else
    return iq4_nibbles_lo(n);
#endif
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
        case qfmt::f32:    launch_qgemv_fmt<qfmt::f32,    B>(w, x_f32, xq, y, st); break;
        case qfmt::f16:     launch_qgemv_fmt<qfmt::f16,     B>(w, x_f32, xq, y, st); break;
        case qfmt::q5_0:    launch_qgemv_fmt<qfmt::q5_0,    B>(w, x_f32, xq, y, st); break;
        case qfmt::q4_1:    launch_qgemv_fmt<qfmt::q4_1,    B>(w, x_f32, xq, y, st); break;
        case qfmt::q5_1:    launch_qgemv_fmt<qfmt::q5_1,    B>(w, x_f32, xq, y, st); break;
        case qfmt::q2_0:    launch_qgemv_fmt<qfmt::q2_0,    B>(w, x_f32, xq, y, st); break;
        case qfmt::q2_k:    launch_qgemv_fmt<qfmt::q2_k,    B>(w, x_f32, xq, y, st); break;
        case qfmt::q3_k:    launch_qgemv_fmt<qfmt::q3_k,    B>(w, x_f32, xq, y, st); break;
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
        case qfmt::f32:    launch_swiglu_fmt<qfmt::f32,    B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::f16:     launch_swiglu_fmt<qfmt::f16,     B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::q5_0:    launch_swiglu_fmt<qfmt::q5_0,    B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::q4_1:    launch_swiglu_fmt<qfmt::q4_1,    B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::q5_1:    launch_swiglu_fmt<qfmt::q5_1,    B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::q2_0:    launch_swiglu_fmt<qfmt::q2_0,    B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::q2_k:    launch_swiglu_fmt<qfmt::q2_k,    B>(wg, wu, x_f32, xq, out_f32, st); break;
        case qfmt::q3_k:    launch_swiglu_fmt<qfmt::q3_k,    B>(wg, wu, x_f32, xq, out_f32, st); break;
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
#ifdef FNFL_HIP
    return *reinterpret_cast<const uint32_t *>(p);
#else
    const uint16_t * q = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
#endif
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
    } else if constexpr (F == qfmt::f32) {
        const float4 v = reinterpret_cast<const float4 *>(w.data)[idx4];
        reinterpret_cast<uint2 *>(dst)[idx4] = pack4_f16(v.x, v.y, v.z, v.w);
    } else if constexpr (F == qfmt::f16) {
        reinterpret_cast<uint2 *>(dst)[idx4] = reinterpret_cast<const uint2 *>(w.data)[idx4];
    }
}

// Generic formats: one thread a 32-value sub-block (gen::value: the embed / host formula)
template <qfmt F>
__global__ void dequant_to_f16_gen_kernel(qmat w, uint16_t * __restrict__ dst) {
    const int64_t id     = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int32_t nsub_r = w.cols >> 5;
    const int64_t tot    = static_cast<int64_t>(w.rows) * nsub_r;
    if (id >= tot) return;
    const int32_t r   = static_cast<int32_t>(id / nsub_r);
    const int32_t sbi = static_cast<int32_t>(id - static_cast<int64_t>(r) * nsub_r);
    gen::sub32 sb;
    gen::decode_sub32<F>(w.data + static_cast<int64_t>(r) * w.row_bytes, sbi, w.aux, sb);
    uint2 * out = reinterpret_cast<uint2 *>(dst + static_cast<int64_t>(r) * w.cols + (static_cast<int64_t>(sbi) << 5));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        out[k] = pack4_f16(gen::value<F>(sb, 4 * k), gen::value<F>(sb, 4 * k + 1),
                           gen::value<F>(sb, 4 * k + 2), gen::value<F>(sb, 4 * k + 3));
    }
}

template <qfmt F>
void launch_dequant_gen(const qmat & w, uint16_t * dst, cudaStream_t st) {
    const int64_t n = static_cast<int64_t>(w.rows) * (w.cols >> 5);
    dequant_to_f16_gen_kernel<F><<<static_cast<uint32_t>((n + 127) / 128), 128, 0, st>>>(w, dst);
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
        case qfmt::q5_0:    launch_dequant_gen<qfmt::q5_0>(w, dst, st); break;
        case qfmt::q4_1:    launch_dequant_gen<qfmt::q4_1>(w, dst, st); break;
        case qfmt::q5_1:    launch_dequant_gen<qfmt::q5_1>(w, dst, st); break;
        case qfmt::q2_0:    launch_dequant_gen<qfmt::q2_0>(w, dst, st); break;
        case qfmt::q2_k:    launch_dequant_gen<qfmt::q2_k>(w, dst, st); break;
        case qfmt::q3_k:    launch_dequant_gen<qfmt::q3_k>(w, dst, st); break;
        case qfmt::iq2_xxs: launch_dequant_gen<qfmt::iq2_xxs>(w, dst, st); break;
        case qfmt::iq2_xs:  launch_dequant_gen<qfmt::iq2_xs>(w, dst, st); break;
        case qfmt::iq2_s:   launch_dequant_gen<qfmt::iq2_s>(w, dst, st); break;
        case qfmt::iq3_xxs: launch_dequant_gen<qfmt::iq3_xxs>(w, dst, st); break;
        case qfmt::iq3_s:   launch_dequant_gen<qfmt::iq3_s>(w, dst, st); break;
        default: break;
    }
}

__global__ void swiglu_f32_kernel(const float * g, const float * u, float * out, int32_t n) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    out[i] = silu_f(g[i]) * u[i];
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

// Prefill Causal FlashAttention: grid = (n_head, T), block = 256 (1 thread per head_dim elem)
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

template <qfmt F>
void launch_embed_gen(const qmat & embd, const int32_t * d_tokens, int32_t B, float * out, cudaStream_t st) {
    const dim3 grid(static_cast<uint32_t>(((embd.cols >> 5) + 63) / 64), static_cast<uint32_t>(B));
    gen::embed_lookup_kernel<F><<<grid, 64, 0, st>>>(embd.data, embd.row_bytes, embd.cols, embd.aux, d_tokens, B, out);
}

void embed_lookup(const qmat & embd, const int32_t * d_tokens, int32_t B, float * out, void * stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (embd.fmt) {
        case qfmt::q5_0:    launch_embed_gen<qfmt::q5_0>(embd, d_tokens, B, out, st); return;
        case qfmt::q4_1:    launch_embed_gen<qfmt::q4_1>(embd, d_tokens, B, out, st); return;
        case qfmt::q5_1:    launch_embed_gen<qfmt::q5_1>(embd, d_tokens, B, out, st); return;
        case qfmt::q2_0:    launch_embed_gen<qfmt::q2_0>(embd, d_tokens, B, out, st); return;
        case qfmt::q2_k:    launch_embed_gen<qfmt::q2_k>(embd, d_tokens, B, out, st); return;
        case qfmt::q3_k:    launch_embed_gen<qfmt::q3_k>(embd, d_tokens, B, out, st); return;
        case qfmt::iq2_xxs: launch_embed_gen<qfmt::iq2_xxs>(embd, d_tokens, B, out, st); return;
        case qfmt::iq2_xs:  launch_embed_gen<qfmt::iq2_xs>(embd, d_tokens, B, out, st); return;
        case qfmt::iq2_s:   launch_embed_gen<qfmt::iq2_s>(embd, d_tokens, B, out, st); return;
        case qfmt::iq3_xxs: launch_embed_gen<qfmt::iq3_xxs>(embd, d_tokens, B, out, st); return;
        case qfmt::iq3_s:   launch_embed_gen<qfmt::iq3_s>(embd, d_tokens, B, out, st); return;
        default: break;
    }
    const dim3 grid((embd.cols + 255) / 256, static_cast<uint32_t>(B));
    embed_lookup_kernel<<<grid, 256, 0, st>>>(embd.data, embd.fmt, embd.row_bytes, embd.cols, d_tokens, B, out);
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
    if (w_gate.fmt == w_up.fmt) {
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
    launch_dequant_f16(w, w_f16, st);

    const int64_t a_n4 = (static_cast<int64_t>(T) * w.cols) >> 2;
    f32_to_f16_vec4_kernel<<<static_cast<uint32_t>((a_n4 + 255) / 256), 256, 0, st>>>(x_f32, a_f16, a_n4);

    // Row-major Y[T, M] = X[T, K] @ W[M, K]^T
    // In column-major BLAS: Y^T[M, T] = W_cm[M, K] (W^T transposed -> opA=T, lda=K) @ X_cm[K, T] (opB=N, ldb=K)
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    (void)cublasGemmEx(static_cast<cublasHandle_t>(blas),
                 CUBLAS_OP_T, CUBLAS_OP_N,
                 w.rows, T, w.cols,
                 &alpha,
                 w_f16, CUDA_R_16F, w.cols,
                 a_f16, CUDA_R_16F, w.cols,
                 &beta,
                 y_f32, CUDA_R_32F, w.rows,
                 CUBLAS_COMPUTE_32F,
#ifdef FNFL_HIP
                 HIPBLAS_GEMM_DEFAULT
#else
                 CUBLAS_GEMM_DEFAULT
#endif
    );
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
    const dim3 grid(static_cast<uint32_t>(n_head), static_cast<uint32_t>(T));
    attn_prefill_kernel<<<grid, head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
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
                 float * gdn_state, float * gdn_conv,
                 float * out, int32_t T,
                 int32_t n_group, int32_t n_v_head, int32_t head_dim, int32_t d_conv,
                 float rms_eps, void * stream) {
    // Identical fused pipeline with speculative = false (updates gdn_state & gdn_conv in place with S in registers!)
    gdn_decode(qkv_in, z_in, alpha_in, beta_in, conv_w, ssm_a, ssm_dt_bias, ssm_norm,
               gdn_state, gdn_conv, nullptr, nullptr, nullptr, nullptr,
               out, T, false, n_group, n_v_head, head_dim, d_conv, rms_eps, stream);
}

void logits_argmax(const float * logits, int32_t B, int32_t vocab_n,
                   int32_t vocab_off, const int32_t * subset_ids,
                   int32_t * d_id, float * d_val, void * stream) {
    logits_argmax_kernel<<<B, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, vocab_n, vocab_off, subset_ids, d_id, d_val);
}

void copy_f32(float * dst, const float * src, int32_t n_elems, void * stream) {
    copy_f32_kernel<<<(n_elems + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, n_elems);
}

} // namespace fn::qwen35::kern
