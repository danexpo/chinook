#include "fn/kernels/mma_sm61.cuh"
#include "fn/kernels/qsa/attend.h"
#include "fn/kernels/qsa/imrope.cuh"
#include "fn/kernels/qsa/kv_q8.cuh"
#include "fn/kernels/qsa/qsa_prompt.h"
#include "fn/kernels/sm61_compat.cuh"
#include "fn/kernels/tc/tc_gemm.cuh"
#include "fn/model/shapes.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace fn::qsa {
namespace {

constexpr int32_t HD         = attn::head_dim;  // 256
constexpr int32_t NH         = attn::n_head;    // 12
constexpr int32_t QS         = attn::q_stride;  // 512
constexpr int32_t at_threads = 256;
constexpr float   inv16      = 1.0f / 16.0f;

// round to nearest even (finite inputs; attend.cu's bf16_bits)
__device__ __forceinline__ uint32_t bf16_bits(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

// attend.cu's norm_rope with every rope plane the row's position: a lane holds dims 8 lane .. 8 lane + 7
__device__ void norm_rope_pos(float (&y)[8],
                              const float * src,
                              const float * w,
                              int32_t       pos,
                              float         theta_scale,
                              int32_t       lane) {
    const float4 a    = __ldg(reinterpret_cast<const float4 *>(src) + 2 * lane);
    const float4 b    = __ldg(reinterpret_cast<const float4 *>(src) + 2 * lane + 1);
    const float  x[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    float        ss   = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        ss = fmaf(x[e], x[e], ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, o);
    }
    const float r = 1.0f / sqrtf(ss * (1.0f / HD) + fn::rms_eps);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        y[e] = x[e] * r * __ldg(w + 8 * lane + e);
    }
    float theta = static_cast<float>(pos);
#pragma unroll
    for (int i = 0; i < 31; ++i) {
        theta = i < lane ? theta * theta_scale : theta;
    }
    float s = 0.0f, c = 0.0f;
    sincosf(theta, &s, &c);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float ce    = __shfl_sync(0xffffffffu, c, 8 * (lane & 3) + e);
        const float se    = __shfl_sync(0xffffffffu, s, 8 * (lane & 3) + e);
        const float other = __shfl_xor_sync(0xffffffffu, y[e], 4);
        if (lane < 4) {
            y[e] = y[e] * ce - other * se;
        } else if (lane < 8) {
            y[e] = other * se + y[e] * ce;
        }
    }
}

// KV8: a row's 8 values quantized (kv8::quantize8, every lane of the warp) to the row's codes and its group's scale
__device__ __forceinline__ void put_q8(const float (&x)[8], uint16_t * cache, uint16_t * scale, int64_t cell,
                                       int32_t lane) {
    uint2 codes;
    uint16_t sbits = 0;
    kv8::quantize8(x, codes, sbits);
    // reason: in q8 the cache array holds int8 codes [cell][256]
    reinterpret_cast<uint2 *>(reinterpret_cast<int8_t *>(cache) + cell * HD)[lane] = codes;
    if ((lane & 7) == 0) {
        scale[cell * kv8::scale_stride + lane / 8] = sbits;
    }
}

// a warp a row: k normed and roped and v, BF16 (KV8, Q8: the 8-bit format), at the row's cell
template <bool Q8> __global__ void __launch_bounds__(256) kv_kernel(const qsp_kv_args a, float theta_scale) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t t    = static_cast<int32_t>(blockIdx.x) * 8 + static_cast<int32_t>(threadIdx.x >> 5);
    if (t >= a.rows) {
        return;
    }
    const int64_t cell = int64_t(a.pos0) + t;
    float         y[8];
    norm_rope_pos(y, a.kv_k + int64_t(t) * HD, a.k_norm, prompt_rope_pos(a.planes, a.pos0 + a.rope_off, t, lane),
                  theta_scale, lane);
    if constexpr (Q8) {
        put_q8(y, a.k_cache, a.k_scale, cell, lane);
        const float4 v0 = __ldg(reinterpret_cast<const float4 *>(a.kv_v + int64_t(t) * HD) + 2 * lane);
        const float4 v1 = __ldg(reinterpret_cast<const float4 *>(a.kv_v + int64_t(t) * HD) + 2 * lane + 1);
        const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        put_q8(vv, a.v_cache, a.v_scale, cell, lane);
    } else {
        uint32_t w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = bf16_bits(y[2 * i]) | (bf16_bits(y[2 * i + 1]) << 16);
        }
        reinterpret_cast<uint4 *>(a.k_cache + cell * HD)[lane] = make_uint4(w[0], w[1], w[2], w[3]);
        const float4 v0 = __ldg(reinterpret_cast<const float4 *>(a.kv_v + int64_t(t) * HD) + 2 * lane);
        const float4 v1 = __ldg(reinterpret_cast<const float4 *>(a.kv_v + int64_t(t) * HD) + 2 * lane + 1);
        const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = bf16_bits(vv[2 * i]) | (bf16_bits(vv[2 * i + 1]) << 16);
        }
        reinterpret_cast<uint4 *>(a.v_cache + cell * HD)[lane] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

__device__ __forceinline__ float bf_lo(uint32_t w) {
    return __uint_as_float(w << 16);
}

__device__ __forceinline__ float bf_hi(uint32_t w) {
    return __uint_as_float(w & 0xffff0000u);
}

// ---- the attention on tensor cores (PB3; Amendment 2: FP16 operands, F32 accumulation and softmax statistics) ----
// The tile structure, fragment layouts and online softmax are datc.cu's (DA-TC, the draft's attention), with the
// prompt's per-row cell list and the cache's BF16 K and V rounded once to FP16 as their fragments load.

constexpr int32_t tc_tile  = 64;   // cells a tile
constexpr int32_t m_blocks = (NH + 7) / 8;  // 1 M-block for Qwen4 (NH=8), 2 for NH=12
constexpr int32_t m_rows   = 8 * m_blocks;
constexpr int32_t q_ld    = 272;  // Q16 row stride (halves): conflict-free A fragments
constexpr int32_t s_ld    = 68;   // S row stride (floats)
constexpr int32_t p_ld    = 72;   // P row stride (halves)
static_assert(tc_tile == 8 * (at_threads / 32), "S: a warp takes 8 cells of the tile");
static_assert(HD == 32 * (at_threads / 32), "P V: a warp takes 32 dims, a quadpair 8");
static_assert(m_rows * tc_tile <= 4 * at_threads, "softmax: at most 4 scores a thread");

// D = A B + D, m8n8k4, F16 inputs, F32 accumulators (PTX ISA 9.7.14.5.14): a quadpair's independent 8x8x4 product.
// A row-major: a lane's 4 halves are row lane % 4 (+4 for lanes >= 16), columns 0..3. B .col: column lane % 4 (+4),
// rows 0..3; B .row: row lane % 4, columns 0..3 (+4 for lanes >= 16)
__device__ __forceinline__ void mma_rc(float (&c)[8], uint2 a, uint2 b) {
#ifdef FNFL_HIP
    fnfl_hip_mma884(c, a.x, a.y, b.x, b.y);
#elif defined(FNFL_SM61)
    fnfl_sm61_mma884(c, a.x, a.y, b.x, b.y);  // Pascal: no tensor cores
#else
    asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
#endif
}

__device__ __forceinline__ void mma_rr(float (&c)[8], uint2 a, uint2 b) {
#ifdef FNFL_HIP
    fnfl_hip_mma884_rr(c, a.x, a.y, b.x, b.y);
#elif defined(FNFL_SM61)
    fnfl_sm61_mma884_rr(c, a.x, a.y, b.x, b.y);  // Pascal: no tensor cores
#else
    asm("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
#endif
}

// accumulator i of a lane: row (lane & 1) + (i & 2) (+4 for lanes >= 16), column (i & 4) + (lane & 2) + (i & 1)
__device__ __forceinline__ int32_t c_row(int32_t lane, int32_t i) {
    return (lane & 1) + (i & 2) + (lane >= 16 ? 4 : 0);
}

__device__ __forceinline__ int32_t c_col(int32_t lane, int32_t i) {
    return (i & 4) + (lane & 2) + (i & 1);
}

// 4 BF16 values (8 bytes of the cache) to 4 FP16: widened exactly, rounded once to nearest even
__device__ __forceinline__ uint2 bf4_h4(uint2 w) {
    return make_uint2(fn::tc::pack2(bf_lo(w.x), bf_hi(w.x)), fn::tc::pack2(bf_lo(w.y), bf_hi(w.y)));
}

// KV8: a word's two halves as a half2 and back (the bits unchanged)
__device__ __forceinline__ __half2 h2_of(uint32_t u) {
    __half2 h;
    static_assert(sizeof(h) == 4, "half2 is a word");
    memcpy(&h, &u, 4);
    return h;
}

__device__ __forceinline__ uint32_t u32_of(__half2 h) {
    uint32_t u = 0;
    memcpy(&u, &h, 4);
    return u;
}

// KV8: one FP16 scale (the low 16 bits of s) in both halves
__device__ __forceinline__ uint32_t dup_lo(uint32_t s) {
    return __byte_perm(s, 0u, 0x1010u);
}

// KV8: 4 codes (one word of the cache, value i in byte i) times their group's FP16 scale s2 (in both halves), in FP16
// pairs: a biased byte under FP16's exponent byte 0x64 (a PRMT) is 1152 + code exactly; less 1152 (HSUB2) the code
// exactly (|code| <= 127); times s (HMUL2) code x s rounded once to nearest even. The product is exact before that
// rounding (8 x 11 significant bits), so this is bit for bit the F32 path's exact float(code) * s rounded once by
// F2F.F16.F32 (be1aa909's form), subnormal results and overflow to inf alike. No F2F.
__device__ __forceinline__ uint2 q4_h4(uint32_t w, uint32_t s2) {
    const uint32_t b = w ^ 0x80808080u;
    const __half2 bias = h2_of(0x64806480u); // 1152 in both halves
    const __half2 s = h2_of(s2);
    const __half2 lo = __hmul2_rn(__hsub2_rn(h2_of(__byte_perm(b, 0x64u, 0x4140u)), bias), s);
    const __half2 hi = __hmul2_rn(__hsub2_rn(h2_of(__byte_perm(b, 0x64u, 0x4342u)), bias), s);
    return make_uint2(u32_of(lo), u32_of(hi));
}

struct tc_smem {
    uint16_t q[m_rows][q_ld];  // F16 q / 16, rows 12..15 zero
    float    s[m_rows][s_ld];  // the tile's scores (-inf past the last cell)
    uint16_t p[m_rows][p_ld];  // F16 probabilities
    float    m[m_rows];        // running max a row
    float    l[m_rows];        // running sum of the rounded P a row
    float    alpha[m_rows];    // the tile's rescale of the accumulators
    int32_t  cell[tc_tile];    // the tile's cells (-1 past the row's last)
};

// KV8 (attend_kernel<true>): the tile's cells' 4 K and 4 V FP16 scales (zero for a -1 cell), staged with the cells
struct tc_smem_q8 : tc_smem {
    uint2 ks[tc_tile];
    uint2 vs[tc_tile];
};

// a CTA a row: the row's cells in body order (its blocks' 4 cells each, then its tail) in tiles of 64. S = Q K^T: warp
// w takes cells 8 w .. 8 w + 7, quadpair qp the k-chunks 4 j + qp, summed across quadpairs (xor 4, 8). The online
// softmax: thread tid takes row tid / 16, columns 4 (tid % 16) .. + 3. O = O alpha + P V: warp w takes dims 32 w ..,
// quadpair qp 8 of them. The finish: out = O / l x sigmoid(gate), F32 and FP16.
template <bool Q8>
__global__ void __launch_bounds__(at_threads, 2) attend_kernel(const qsp_attend_args a, float theta_scale) {
    __shared__ std::conditional_t<Q8, tc_smem_q8, tc_smem> sm;
    const int32_t      t   = static_cast<int32_t>(blockIdx.x);
    const int32_t      tid = static_cast<int32_t>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int32_t      qp  = (lane >> 2) & 3;
    const int32_t      fr  = (lane & 3) + (lane >= 16 ? 4 : 0);
    const int32_t      pos = prompt_rope_pos(a.planes, a.pos0 + a.rope_off, t, lane);  // MUP1: its rotary position
    const int32_t      slab = t / prompt_slab, rr = t % prompt_slab;
    const uint32_t * body = a.body + int64_t(slab) * prompt_slab_words + a.offsets[slab * (prompt_slab + 1) + rr] / 4;
    const int32_t    nb = static_cast<int32_t>(body[0]), ntail = static_cast<int32_t>(body[1]);
    const int32_t    n_cells = 4 * nb + ntail;
    for (int32_t h = warp; h < NH; h += at_threads / 32) {
        float y[8];
        norm_rope_pos(y, a.qfull + (int64_t(t) * NH + h) * QS, a.q_norm, pos, theta_scale, lane);
        *reinterpret_cast<uint4 *>(&sm.q[h][8 * lane]) =
            make_uint4(fn::tc::pack2(y[0] * inv16, y[1] * inv16), fn::tc::pack2(y[2] * inv16, y[3] * inv16),
                       fn::tc::pack2(y[4] * inv16, y[5] * inv16), fn::tc::pack2(y[6] * inv16, y[7] * inv16));
    }
    for (int32_t u = tid; u < (m_rows - NH) * (HD / 8); u += at_threads) {
        *reinterpret_cast<uint4 *>(&sm.q[NH + u / (HD / 8)][8 * (u % (HD / 8))]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < m_rows) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.0f;
    }
    float o[m_blocks][8];
#pragma unroll
    for (int32_t mb = 0; mb < m_blocks; ++mb) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            o[mb][i] = 0.0f;
        }
    }
    const int32_t d0 = 32 * warp + 8 * qp + (lane >= 16 ? 4 : 0);  // P V: the lane's B .row dims d0 .. d0 + 3
    for (int32_t c0 = 0; c0 < n_cells; c0 += tc_tile) {
        const int32_t nc = min(tc_tile, n_cells - c0);
        if (tid < tc_tile) {
            const int32_t c    = c0 + tid;
            int32_t       cell = -1;
            if (c < 4 * nb) {
                cell = 4 * static_cast<int32_t>(body[2 + c / 4]) + (c % 4);
            } else if (c < n_cells) {
                cell = static_cast<int32_t>(body[2 + nb + (c - 4 * nb)]);
            }
            sm.cell[tid] = cell;
            if constexpr (Q8) {
                // KV8: the cell's scales once a tile (8 bytes each), read by the fragments from shared memory
                uint2 kz = make_uint2(0u, 0u), vz = make_uint2(0u, 0u);
                if (cell >= 0) {
                    kz = __ldg(reinterpret_cast<const uint2 *>(a.k_scale + int64_t(cell) * kv8::scale_stride));
                    vz = __ldg(reinterpret_cast<const uint2 *>(a.v_scale + int64_t(cell) * kv8::scale_stride));
                }
                sm.ks[tid] = kz;
                sm.vs[tid] = vz;
            }
        }
        __syncthreads();
        // the tile's fragments: K (S: cell 8 warp + fr, dims 16 j + 4 qp ..) and V (P V: cell 4 kc + lane % 4, dims
        // d0 ..), zero past the row's last cell
        const int32_t kcell = sm.cell[8 * warp + fr];
        uint2         kb[16], vb[16];
        if constexpr (Q8) {
            // KV8: the cell's 4 K scales from the tile's shared copy, then a word of codes a fragment (k-chunk j:
            // group j / 4); V: a word of codes and the lane's group's scale (dims d0 .. d0 + 3 are group warp / 2),
            // also from shared memory; each decoded in FP16 pairs (q4_h4)
            // reason: in q8 the cache arrays hold int8 codes
            const int8_t * kq = reinterpret_cast<const int8_t *>(a.k_cache);
            const int8_t * vq = reinterpret_cast<const int8_t *>(a.v_cache);
            const uint2 sw = sm.ks[8 * warp + fr];
            const uint32_t ks[kv8::row_groups] = {dup_lo(sw.x), dup_lo(sw.x >> 16), dup_lo(sw.y), dup_lo(sw.y >> 16)};
            const uint32_t * kp = reinterpret_cast<const uint32_t *>(kq + int64_t(max(kcell, 0)) * HD);
#pragma unroll
            for (int32_t j = 0; j < 16; ++j) {
                kb[j] = kcell >= 0 ? q4_h4(__ldg(kp + 4 * j + qp), ks[j / 4]) : make_uint2(0u, 0u);
            }
            const int32_t vg = warp / 2;
#pragma unroll
            for (int32_t kc = 0; kc < 16; ++kc) {
                const int32_t slot = 4 * kc + (lane & 3);
                const int32_t vcell = sm.cell[slot];
                // reason: the staged scales as their 4 halves
                const uint32_t vs = reinterpret_cast<const uint16_t *>(&sm.vs[slot])[vg];
                vb[kc] = vcell >= 0 ? q4_h4(__ldg(reinterpret_cast<const uint32_t *>(vq + int64_t(vcell) * HD + d0)),
                                            dup_lo(vs))
                                    : make_uint2(0u, 0u);
            }
        } else {
            const uint2 * kp = reinterpret_cast<const uint2 *>(a.k_cache + int64_t(max(kcell, 0)) * HD);
#pragma unroll
            for (int32_t j = 0; j < 16; ++j) {
                kb[j] = kcell >= 0 ? bf4_h4(__ldg(kp + 4 * j + qp)) : make_uint2(0u, 0u);
            }
#pragma unroll
            for (int32_t kc = 0; kc < 16; ++kc) {
                const int32_t vcell = sm.cell[4 * kc + (lane & 3)];
                vb[kc] = vcell >= 0
                             ? bf4_h4(__ldg(reinterpret_cast<const uint2 *>(a.v_cache + int64_t(vcell) * HD + d0)))
                             : make_uint2(0u, 0u);
            }
        }
        float sc[m_blocks][8];
#pragma unroll
        for (int32_t mb = 0; mb < m_blocks; ++mb) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                sc[mb][i] = 0.0f;
            }
        }
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
#pragma unroll
            for (int32_t mb = 0; mb < m_blocks; ++mb) {
                const uint2 af = *reinterpret_cast<const uint2 *>(&sm.q[8 * mb + fr][4 * (4 * j + qp)]);
                mma_rc(sc[mb], af, kb[j]);
            }
        }
#pragma unroll
        for (int32_t mb = 0; mb < m_blocks; ++mb) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                sc[mb][i] += __shfl_xor_sync(0xffffffffu, sc[mb][i], 4);
                sc[mb][i] += __shfl_xor_sync(0xffffffffu, sc[mb][i], 8);
            }
        }
        if (qp == 0) {
#pragma unroll
            for (int32_t mb = 0; mb < m_blocks; ++mb) {
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    const int32_t col                     = 8 * warp + c_col(lane, i);
                    sm.s[8 * mb + c_row(lane, i)][col] = col < nc ? sc[mb][i] : -INFINITY;
                }
            }
        }
        __syncthreads();
        {
            const int32_t r = tid / 16, cc = 4 * (tid % 16);
            if (r < m_rows) {
                const float4  sv = *reinterpret_cast<const float4 *>(&sm.s[r][cc]);
                float         mx = fmaxf(fmaxf(sv.x, sv.y), fmaxf(sv.z, sv.w));
#pragma unroll
                for (int32_t off = 8; off > 0; off >>= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                }
                const float  m_old = sm.m[r], l_old = sm.l[r];
                const float  m_new = fmaxf(m_old, mx);
                const __half h0 = __float2half_rn(expf(sv.x - m_new)), h1 = __float2half_rn(expf(sv.y - m_new));
                const __half h2 = __float2half_rn(expf(sv.z - m_new)), h3 = __float2half_rn(expf(sv.w - m_new));
                float        sum = __half2float(h0) + __half2float(h1);
                sum += __half2float(h2);
                sum += __half2float(h3);
#pragma unroll
                for (int32_t off = 8; off > 0; off >>= 1) {
                    sum += __shfl_xor_sync(0xffffffffu, sum, off);
                }
                *reinterpret_cast<uint2 *>(&sm.p[r][cc]) = make_uint2(
                    static_cast<uint32_t>(__half_as_ushort(h0)) | static_cast<uint32_t>(__half_as_ushort(h1)) << 16,
                    static_cast<uint32_t>(__half_as_ushort(h2)) | static_cast<uint32_t>(__half_as_ushort(h3)) << 16);
                __syncwarp();  // every lane of the row has read m and l before lane 0 of the row rewrites them
                if (tid % 16 == 0) {
                    const float alpha = expf(m_old - m_new);  // 0 for the first tile (m_old = -inf)
                    sm.m[r]           = m_new;
                    sm.l[r]           = fmaf(l_old, alpha, sum);
                    sm.alpha[r]       = alpha;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int32_t mb = 0; mb < m_blocks; ++mb) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                o[mb][i] *= sm.alpha[8 * mb + c_row(lane, i)];
            }
        }
#pragma unroll
        for (int32_t kc = 0; kc < 16; ++kc) {
#pragma unroll
            for (int32_t mb = 0; mb < m_blocks; ++mb) {
                const uint2 af = *reinterpret_cast<const uint2 *>(&sm.p[8 * mb + fr][4 * kc]);
                mma_rr(o[mb], af, vb[kc]);
            }
        }
        // the next tile writes cell before its first barrier: every thread read this tile's cells before this tile's
        // second barrier; s, p, m, l and alpha are rewritten only after the next tile's first barrier
    }
    bool bad = false;
#pragma unroll
    for (int32_t mb = 0; mb < m_blocks; ++mb) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t h = 8 * mb + c_row(lane, i);
            if (h < NH) {
                const int32_t d   = 32 * warp + 8 * qp + c_col(lane, i);
                const float   g   = __ldg(a.qfull + (int64_t(t) * NH + h) * QS + HD + d);
                const float   v   = o[mb][i] / sm.l[h] * (1.0f / (1.0f + expf(-g)));
                const int64_t off = int64_t(t) * (NH * HD) + h * HD + d;
                if (a.out != nullptr) {
                    a.out[off] = v;
                }
                bad          = bad || !(fabsf(v) <= 65504.0f);
                a.out16[off] = __half_as_ushort(__float2half_rn(v));
            }
        }
    }
    if (bad && a.err != nullptr) {
        atomicOr(a.err, 1u);
    }
}

// ---- union-bitmask sparse QSA prefill (clean-room MIT; union-bitmask sparse attention design inspired by
//      sunjeewa/amperegen) ----
// Groups u_bq = 8 consecutive query rows x u_gh = 4 query heads (u_m = 32 query vectors, 4 M-blocks of 8; grid.y =
// NH / 4 -> exact for both Qwen4 NH = 8 and Flash-Next NH = 12) into one 256-thread CTA (8 warps).
//   - Union bitmask: 1 byte per 4-token block (4 blocks per uint32_t via atomicOr) for up to u_max_blocks = 16,384
//     blocks (64K context) in 16 KiB shared memory.
//   - Direct-to-register 64-cell (16-block) tiling: matches attend_kernel's warp layout (S = Q K^T: warp w owns 8
//     cells, loads K directly into registers and reuses each K fragment + HIP bprep across all 4 M-blocks; O = P V:
//     warp w owns 32 head dims, loads V directly into registers and reuses each V fragment + HIP mma_rr bprep across
//     all 4 M-blocks). Only 3 barriers per 64 cells and zero SMEM traffic for K/V.
//   - In-place S->P overlay: softmax reads a row's 64 F32 scores into registers, __syncwarp(), then writes the row's
//     64 FP16 probabilities into the same row slot, keeping total SMEM <= 45.5 KiB (strictly <= 48 KiB on Pascal
//     sm_61, <= 64 KiB LDS on RDNA2 gfx1030, and 2 CTAs/SM on Volta sm_70).
//   - Compaction: all 8 warps scan 256 blocks per step in ascending block order via __ballot_sync + __popc into tiles
//     of u_tile_blks = 16 blocks (64 cells), loading each unique active K/V block once for all 8 query rows.
//   - Tail cells: each row's 0..3 tail cells are deduplicated across the CTA's <= 8 rows (<= 24 unique cells <= 64)
//     and processed through the same tile body as one final tile.

constexpr int32_t u_bq          = 8;
constexpr int32_t u_gh          = 4;
constexpr int32_t u_mb          = (u_bq * u_gh) / 8;  // 4 M-blocks of 8 query vectors
constexpr int32_t u_m           = u_bq * u_gh;        // 32 query vectors per CTA
constexpr int32_t u_threads     = 256;                // 8 warps
constexpr int32_t u_tile_blks   = 16;                 // 4-token blocks per tile
constexpr int32_t u_tile_cells  = 4 * u_tile_blks;    // 64 cells per tile (8 cells/warp)
constexpr int32_t u_max_blocks  = 16384;              // 64K context (65,536 cells)
constexpr int32_t u_bmask_words = u_max_blocks / 4;   // 4096 uint32_t words (16 KiB)
constexpr int32_t u_q_ld        = 272;                // FP16 stride (halves): bank-conflict-free Q reads
constexpr int32_t u_s_ld        = 68;                 // F32 stride (floats, 272 B = 136 halves): 16B aligned
constexpr int32_t u_comp_cap    = 256 + u_tile_blks;  // 272: 256-block scan + up to 15 leftover blocks

static_assert(NH % u_gh == 0, "union QSA: u_gh must divide NH");
static_assert(u_m == 32 && u_tile_cells == 64 && HD == 256, "union QSA: 32x64 tiles over HD=256");

#ifdef FNFL_HIP
// Hoisted B-fragment preparation for fnfl_hip_mma884_rr so one V fragment serves all u_mb = 4 M-blocks.
__device__ __forceinline__ fnfl_hip_mma884_b union_hip_mma884_rr_bprep(uint32_t b0, uint32_t b1) {
    const int      lane    = static_cast<int>(__lane_id());
    const bool     hi_a    = (lane & 2) != 0;
    const bool     hi_h    = (lane & 16) != 0;
    const uint32_t b0_x    = fnfl_hip_plx16_id(b0);
    const uint32_t b1_x    = fnfl_hip_plx16_id(b1);
    const uint32_t b0_lo   = hi_h ? b0_x : b0;
    const uint32_t b0_hi   = hi_h ? b0 : b0_x;
    const uint32_t b1_lo   = hi_h ? b1_x : b1;
    const uint32_t b1_hi   = hi_h ? b1 : b1_x;
    const uint32_t b0_lo_0 = fnfl_hip_dpp_quad<0x00>(b0_lo);
    const uint32_t b1_lo_0 = fnfl_hip_dpp_quad<0x00>(b1_lo);
    const uint32_t b0_lo_1 = fnfl_hip_dpp_quad<0x55>(b0_lo);
    const uint32_t b1_lo_1 = fnfl_hip_dpp_quad<0x55>(b1_lo);
    const uint32_t b0_lo_2 = fnfl_hip_dpp_quad<0xaa>(b0_lo);
    const uint32_t b1_lo_2 = fnfl_hip_dpp_quad<0xaa>(b1_lo);
    const uint32_t b0_lo_3 = fnfl_hip_dpp_quad<0xff>(b0_lo);
    const uint32_t b1_lo_3 = fnfl_hip_dpp_quad<0xff>(b1_lo);
    const uint32_t b0_hi_0 = fnfl_hip_dpp_quad<0x00>(b0_hi);
    const uint32_t b1_hi_0 = fnfl_hip_dpp_quad<0x00>(b1_hi);
    const uint32_t b0_hi_1 = fnfl_hip_dpp_quad<0x55>(b0_hi);
    const uint32_t b1_hi_1 = fnfl_hip_dpp_quad<0x55>(b1_hi);
    const uint32_t b0_hi_2 = fnfl_hip_dpp_quad<0xaa>(b0_hi);
    const uint32_t b1_hi_2 = fnfl_hip_dpp_quad<0xaa>(b1_hi);
    const uint32_t b0_hi_3 = fnfl_hip_dpp_quad<0xff>(b0_hi);
    const uint32_t b1_hi_3 = fnfl_hip_dpp_quad<0xff>(b1_hi);
    const uint32_t wl[4]   = {
        hi_a ? b1_lo_0 : b0_lo_0,
        hi_a ? b1_lo_1 : b0_lo_1,
        hi_a ? b1_lo_2 : b0_lo_2,
        hi_a ? b1_lo_3 : b0_lo_3,
    };
    const uint32_t wh[4] = {
        hi_a ? b1_hi_0 : b0_hi_0,
        hi_a ? b1_hi_1 : b0_hi_1,
        hi_a ? b1_hi_2 : b0_hi_2,
        hi_a ? b1_hi_3 : b0_hi_3,
    };
    fnfl_hip_mma884_b b;
    b.lo[0] = fnfl_u32_as_f16x2((wl[0] & 0xffffu) | (wl[1] << 16));
    b.lo[1] = fnfl_u32_as_f16x2((wl[0] >> 16) | (wl[1] & 0xffff0000u));
    b.lo[2] = fnfl_u32_as_f16x2((wh[0] & 0xffffu) | (wh[1] << 16));
    b.lo[3] = fnfl_u32_as_f16x2((wh[0] >> 16) | (wh[1] & 0xffff0000u));
    b.hi[0] = fnfl_u32_as_f16x2((wl[2] & 0xffffu) | (wl[3] << 16));
    b.hi[1] = fnfl_u32_as_f16x2((wl[2] >> 16) | (wl[3] & 0xffff0000u));
    b.hi[2] = fnfl_u32_as_f16x2((wh[2] & 0xffffu) | (wh[3] << 16));
    b.hi[3] = fnfl_u32_as_f16x2((wh[2] >> 16) | (wh[3] & 0xffff0000u));
    return b;
}
#endif

struct alignas(16) union_smem {
    uint32_t bmask[u_bmask_words];          // 16,384 B (4 blocks/word, 16,384 blocks = 64K ctx)
    uint16_t q[u_m][u_q_ld];                // 17,408 B (32 x 272 FP16)
    union {
        float    s[u_m][u_s_ld];            //  8,704 B (32 x 68 F32)
        uint16_t p[u_m][2 * u_s_ld];        //  8,704 B (32 x 136 FP16, first 64 halves/row used)
    } sp;
    uint32_t comp[u_comp_cap];              //  1,088 B
    float    m[u_m];                        //    128 B
    float    l[u_m];                        //    128 B
    float    alpha[u_m];                    //    128 B
    int32_t  cell[u_tile_cells];            //    256 B
    int32_t  row_tail[u_bq][3];             //     96 B
    int32_t  row_ntail[u_bq];               //     32 B
    int32_t  warp_cnt[8];                   //     32 B
    int32_t  n_tail_u;                      //      4 B
    uint8_t  cmask[u_tile_cells];           //     64 B
};

struct alignas(16) union_smem_q8 : union_smem {
    uint2 ks[u_tile_cells];                 //    512 B
    uint2 vs[u_tile_cells];                 //    512 B
};

static_assert(sizeof(union_smem_q8) <= 49152, "union QSA SMEM must stay <= 48 KiB (Pascal sm_61 limit)");

template <bool Q8, typename Smem>
__device__ __forceinline__ void union_stage_block_tile(Smem &                  sm,
                                                       const qsp_attend_args & a,
                                                       int32_t                 tid,
                                                       int32_t                 p,
                                                       int32_t                 k) {
    if (tid < u_tile_cells) {
        const int32_t bi    = tid >> 2;
        const int32_t r     = tid & 3;
        int32_t       cell  = -1;
        uint8_t       cmask = 0u;
        if (bi < k) {
            const uint32_t entry = sm.comp[p + bi];
            cell                 = static_cast<int32_t>(entry >> 8) * 4 + r;
            cmask                = static_cast<uint8_t>(entry & 0xffu);
        }
        sm.cell[tid]  = cell;
        sm.cmask[tid] = cmask;
        if constexpr (Q8) {
            uint2 kz = make_uint2(0u, 0u), vz = make_uint2(0u, 0u);
            if (cell >= 0) {
                kz = __ldg(reinterpret_cast<const uint2 *>(a.k_scale + int64_t(cell) * kv8::scale_stride));
                vz = __ldg(reinterpret_cast<const uint2 *>(a.v_scale + int64_t(cell) * kv8::scale_stride));
            }
            sm.ks[tid] = kz;
            sm.vs[tid] = vz;
        }
    }
}

template <bool Q8, typename Smem>
__device__ __forceinline__ void union_run_tile(Smem &                  sm,
                                               const qsp_attend_args & a,
                                               float (&o)[u_mb][8],
                                               int32_t                 tid,
                                               int32_t                 warp,
                                               int32_t                 lane,
                                               int32_t                 qp,
                                               int32_t                 fr,
                                               int32_t                 d0) {
    // S = Q @ K^T: warp w owns cells 8 w .. 8 w + 7; stream each k-chunk directly from cache into registers and
    // reuse both the loaded K fragment and its HIP bprep across active M-blocks (warp-uniform bitmask skip).
    const int32_t kcell = sm.cell[8 * warp + fr];
    uint32_t      w_mask = 0u;
#pragma unroll
    for (int32_t c = 0; c < 8; ++c) {
        w_mask |= static_cast<uint32_t>(sm.cmask[8 * warp + c]);
    }
    float sc[u_mb][8];
#pragma unroll
    for (int32_t mb = 0; mb < u_mb; ++mb) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            sc[mb][i] = 0.0f;
        }
    }
    if (w_mask != 0u) {
        if constexpr (Q8) {
            const int8_t *   kq = reinterpret_cast<const int8_t *>(a.k_cache);
            const uint32_t * kp = reinterpret_cast<const uint32_t *>(kq + int64_t(max(kcell, 0)) * HD);
            const uint16_t * ks = reinterpret_cast<const uint16_t *>(&sm.ks[8 * warp + fr]);
#pragma unroll 1
            for (int32_t j = 0; j < 16; ++j) {
                const uint2 kb = kcell >= 0 ? q4_h4(__ldg(kp + 4 * j + qp), dup_lo(ks[j >> 2])) : make_uint2(0u, 0u);
#ifdef FNFL_HIP
                const fnfl_hip_mma884_b bp = fnfl_hip_mma884_bprep(kb.x, kb.y);
#endif
#pragma unroll
                for (int32_t mb = 0; mb < u_mb; ++mb) {
                    const uint2 af = *reinterpret_cast<const uint2 *>(&sm.q[8 * mb + fr][4 * (4 * j + qp)]);
#ifdef FNFL_HIP
                    fnfl_hip_mma884_with_b(sc[mb], af.x, af.y, bp);
#else
                    mma_rc(sc[mb], af, kb);
#endif
                }
            }
        } else {
            const uint2 * kp = reinterpret_cast<const uint2 *>(a.k_cache + int64_t(max(kcell, 0)) * HD);
#pragma unroll 1
            for (int32_t j = 0; j < 16; ++j) {
                const uint2 kb = kcell >= 0 ? bf4_h4(__ldg(kp + 4 * j + qp)) : make_uint2(0u, 0u);
#ifdef FNFL_HIP
                const fnfl_hip_mma884_b bp = fnfl_hip_mma884_bprep(kb.x, kb.y);
#endif
#pragma unroll
                for (int32_t mb = 0; mb < u_mb; ++mb) {
                    const uint2 af = *reinterpret_cast<const uint2 *>(&sm.q[8 * mb + fr][4 * (4 * j + qp)]);
#ifdef FNFL_HIP
                    fnfl_hip_mma884_with_b(sc[mb], af.x, af.y, bp);
#else
                    mma_rc(sc[mb], af, kb);
#endif
                }
            }
        }
#pragma unroll
        for (int32_t mb = 0; mb < u_mb; ++mb) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                sc[mb][i] += __shfl_xor_sync(0xffffffffu, sc[mb][i], 4);
                sc[mb][i] += __shfl_xor_sync(0xffffffffu, sc[mb][i], 8);
            }
        }
    }
    if (qp == 0) {
#pragma unroll
        for (int32_t mb = 0; mb < u_mb; ++mb) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                sm.sp.s[8 * mb + c_row(lane, i)][8 * warp + c_col(lane, i)] = sc[mb][i];
            }
        }
    }
    __syncthreads();
    // Online softmax over 32 query vectors x 64 cells (8 lanes/row, 8 cells/lane), overwriting sm.sp.s[r] with
    // sm.sp.p[r] in place after __syncwarp().
    {
        const int32_t r    = tid >> 3;
        const int32_t q    = r >> 2;
        const int32_t cc   = 8 * (tid & 7);
        const uint8_t qbit = static_cast<uint8_t>(1u << q);
        const float4  s0   = *reinterpret_cast<const float4 *>(&sm.sp.s[r][cc]);
        const float4  s1   = *reinterpret_cast<const float4 *>(&sm.sp.s[r][cc + 4]);
        const float   v0   = (sm.cmask[cc + 0] & qbit) ? s0.x : -INFINITY;
        const float   v1   = (sm.cmask[cc + 1] & qbit) ? s0.y : -INFINITY;
        const float   v2   = (sm.cmask[cc + 2] & qbit) ? s0.z : -INFINITY;
        const float   v3   = (sm.cmask[cc + 3] & qbit) ? s0.w : -INFINITY;
        const float   v4   = (sm.cmask[cc + 4] & qbit) ? s1.x : -INFINITY;
        const float   v5   = (sm.cmask[cc + 5] & qbit) ? s1.y : -INFINITY;
        const float   v6   = (sm.cmask[cc + 6] & qbit) ? s1.z : -INFINITY;
        const float   v7   = (sm.cmask[cc + 7] & qbit) ? s1.w : -INFINITY;
        float         mx   = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)), fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
        mx                 = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx                 = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx                 = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        const bool   has_valid = (mx > -INFINITY);
        const float  m_old     = sm.m[r];
        const float  l_old     = sm.l[r];
        const float  m_new     = has_valid ? fmaxf(m_old, mx) : m_old;
        const __half h0        = __float2half_rn(has_valid ? expf(v0 - m_new) : 0.0f);
        const __half h1        = __float2half_rn(has_valid ? expf(v1 - m_new) : 0.0f);
        const __half h2        = __float2half_rn(has_valid ? expf(v2 - m_new) : 0.0f);
        const __half h3        = __float2half_rn(has_valid ? expf(v3 - m_new) : 0.0f);
        const __half h4        = __float2half_rn(has_valid ? expf(v4 - m_new) : 0.0f);
        const __half h5        = __float2half_rn(has_valid ? expf(v5 - m_new) : 0.0f);
        const __half h6        = __float2half_rn(has_valid ? expf(v6 - m_new) : 0.0f);
        const __half h7        = __float2half_rn(has_valid ? expf(v7 - m_new) : 0.0f);
        float        sum       = (__half2float(h0) + __half2float(h1)) + (__half2float(h2) + __half2float(h3));
        sum += (__half2float(h4) + __half2float(h5)) + (__half2float(h6) + __half2float(h7));
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        __syncwarp();  // all 8 lanes of row r have read sm.sp.s[r], sm.m[r], sm.l[r]
        *reinterpret_cast<uint4 *>(&sm.sp.p[r][cc]) = make_uint4(
            static_cast<uint32_t>(__half_as_ushort(h0)) | (static_cast<uint32_t>(__half_as_ushort(h1)) << 16),
            static_cast<uint32_t>(__half_as_ushort(h2)) | (static_cast<uint32_t>(__half_as_ushort(h3)) << 16),
            static_cast<uint32_t>(__half_as_ushort(h4)) | (static_cast<uint32_t>(__half_as_ushort(h5)) << 16),
            static_cast<uint32_t>(__half_as_ushort(h6)) | (static_cast<uint32_t>(__half_as_ushort(h7)) << 16));
        if ((tid & 7) == 0) {
            const float alpha = !has_valid ? 1.0f : (m_old == -INFINITY ? 0.0f : expf(m_old - m_new));
            sm.m[r]           = m_new;
            sm.l[r]           = fmaf(l_old, alpha, sum);
            sm.alpha[r]       = alpha;
        }
    }
    __syncthreads();
    // Rescale O accumulators.
#pragma unroll
    for (int32_t mb = 0; mb < u_mb; ++mb) {
        const int32_t r0  = 8 * mb + (lane & 1) + (lane >= 16 ? 4 : 0);
        const float   al0 = sm.alpha[r0];
        const float   al1 = sm.alpha[r0 + 2];
        o[mb][0] *= al0;
        o[mb][1] *= al0;
        o[mb][4] *= al0;
        o[mb][5] *= al0;
        o[mb][2] *= al1;
        o[mb][3] *= al1;
        o[mb][6] *= al1;
        o[mb][7] *= al1;
    }
    // O += P @ V: warp w owns 32 dims (d0 .. d0 + 3 per lane); stream each 4-cell block of V directly from cache
    // into registers and reuse both vb and its hoisted HIP mma_rr bprep across all u_mb = 4 M-blocks.
    if constexpr (Q8) {
        const int8_t * vq = reinterpret_cast<const int8_t *>(a.v_cache);
        const int32_t  vg = warp / 2;
#pragma unroll 1
        for (int32_t kc = 0; kc < 16; ++kc) {
            const uint32_t grp_mask = static_cast<uint32_t>(sm.cmask[4 * kc + 0]) |
                                      static_cast<uint32_t>(sm.cmask[4 * kc + 1]) |
                                      static_cast<uint32_t>(sm.cmask[4 * kc + 2]) |
                                      static_cast<uint32_t>(sm.cmask[4 * kc + 3]);
            if (grp_mask == 0u) {
                continue;
            }
            const int32_t  slot  = 4 * kc + (lane & 3);
            const int32_t  vcell = sm.cell[slot];
            const uint32_t vs    = reinterpret_cast<const uint16_t *>(&sm.vs[slot])[vg];
            const uint2    vb =
                vcell >= 0 ? q4_h4(__ldg(reinterpret_cast<const uint32_t *>(vq + int64_t(vcell) * HD + d0)), dup_lo(vs))
                           : make_uint2(0u, 0u);
#ifdef FNFL_HIP
            const fnfl_hip_mma884_b bp = union_hip_mma884_rr_bprep(vb.x, vb.y);
#endif
#pragma unroll
            for (int32_t mb = 0; mb < u_mb; ++mb) {
                const uint2 af = *reinterpret_cast<const uint2 *>(&sm.sp.p[8 * mb + fr][4 * kc]);
#ifdef FNFL_HIP
                fnfl_hip_mma884_with_b(o[mb], af.x, af.y, bp);
#else
                mma_rr(o[mb], af, vb);
#endif
            }
        }
    } else {
#pragma unroll 1
        for (int32_t kc = 0; kc < 16; ++kc) {
            const uint32_t grp_mask = static_cast<uint32_t>(sm.cmask[4 * kc + 0]) |
                                      static_cast<uint32_t>(sm.cmask[4 * kc + 1]) |
                                      static_cast<uint32_t>(sm.cmask[4 * kc + 2]) |
                                      static_cast<uint32_t>(sm.cmask[4 * kc + 3]);
            if (grp_mask == 0u) {
                continue;
            }
            const int32_t vcell = sm.cell[4 * kc + (lane & 3)];
            const uint2   vb =
                vcell >= 0 ? bf4_h4(__ldg(reinterpret_cast<const uint2 *>(a.v_cache + int64_t(vcell) * HD + d0)))
                           : make_uint2(0u, 0u);
#ifdef FNFL_HIP
            const fnfl_hip_mma884_b bp = union_hip_mma884_rr_bprep(vb.x, vb.y);
#endif
#pragma unroll
            for (int32_t mb = 0; mb < u_mb; ++mb) {
                const uint2 af = *reinterpret_cast<const uint2 *>(&sm.sp.p[8 * mb + fr][4 * kc]);
#ifdef FNFL_HIP
                fnfl_hip_mma884_with_b(o[mb], af.x, af.y, bp);
#else
                mma_rr(o[mb], af, vb);
#endif
            }
        }
    }
    __syncthreads();
}

template <bool Q8>
__global__ void __launch_bounds__(u_threads, 1) attend_union_kernel(const qsp_attend_args a, float theta_scale) {
    __shared__ std::conditional_t<Q8, union_smem_q8, union_smem> sm;
    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t qp   = (lane >> 2) & 3;
    const int32_t fr   = (lane & 3) + (lane >= 16 ? 4 : 0);
    const int32_t d0   = 32 * warp + 8 * qp + (lane >= 16 ? 4 : 0);
    const int32_t t0   = static_cast<int32_t>(blockIdx.x) * u_bq;
    const int32_t h0   = static_cast<int32_t>(blockIdx.y) * u_gh;
    const int32_t bq   = min(u_bq, a.rows - t0);

    // Phase 0: norm + IMROPE + FP16-pack Q for the CTA's 32 query vectors into sm.q, and zero union bitmask.
    for (int32_t m = warp; m < u_m; m += 8) {
        const int32_t q  = m >> 2;
        const int32_t gh = m & 3;
        const int32_t t  = t0 + q;
        uint4         q4 = make_uint4(0u, 0u, 0u, 0u);
        if (t < a.rows) {
            const int32_t pos = prompt_rope_pos(a.planes, a.pos0 + a.rope_off, t, lane);
            float         y[8];
            norm_rope_pos(y, a.qfull + (int64_t(t) * NH + (h0 + gh)) * QS, a.q_norm, pos, theta_scale, lane);
            q4 = make_uint4(fn::tc::pack2(y[0] * inv16, y[1] * inv16), fn::tc::pack2(y[2] * inv16, y[3] * inv16),
                            fn::tc::pack2(y[4] * inv16, y[5] * inv16), fn::tc::pack2(y[6] * inv16, y[7] * inv16));
        }
        *reinterpret_cast<uint4 *>(&sm.q[m][8 * lane]) = q4;
    }
    if (tid < u_m) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.0f;
    }
    const int32_t n_vis_cta = (a.pos0 + t0 + bq) / 4;
    const int32_t n_words   = (n_vis_cta + 3) / 4;
    for (int32_t w = tid; w < n_words; w += u_threads) {
        sm.bmask[w] = 0u;
    }
    __syncthreads();

    // Phase 1: scatter all bq rows' selected 4-token blocks into sm.bmask (1 warp per query row).
    if (warp < bq) {
        const int32_t    t     = t0 + warp;
        const int32_t    slab  = t / prompt_slab;
        const int32_t    rr    = t % prompt_slab;
        const uint32_t * body  = a.body + int64_t(slab) * prompt_slab_words +
                                 a.offsets[slab * (prompt_slab + 1) + rr] / 4;
        const int32_t    nb    = static_cast<int32_t>(body[0]);
        const int32_t    ntail = static_cast<int32_t>(body[1]);
        const uint32_t   qbit  = 1u << warp;
        for (int32_t i = lane; i < nb; i += 32) {
            const uint32_t blk = body[2 + i];
            if (blk < static_cast<uint32_t>(n_vis_cta)) {
                atomicOr(&sm.bmask[blk >> 2], qbit << ((blk & 3u) * 8u));
            }
        }
        if (lane == 0) {
            sm.row_ntail[warp] = ntail;
        }
        if (lane < ntail) {
            sm.row_tail[warp][lane] = static_cast<int32_t>(body[2 + nb + lane]);
        }
    } else if (lane == 0) {
        sm.row_ntail[warp] = 0;
    }
    __syncthreads();

    float o[u_mb][8];
#pragma unroll
    for (int32_t mb = 0; mb < u_mb; ++mb) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            o[mb][i] = 0.0f;
        }
    }

    // Phase 2 & 3: single-site tile loop over compacted active blocks (ascending order, 16 blocks = 64 cells/tile)
    // followed by one final tile for all deduplicated tail cells (at most bq * 3 <= 24 <= 64).
    int32_t scan_base = 0;
    int32_t buf_len   = 0;
    int32_t p         = 0;
    int32_t phase     = 0;  // 0: block scan & drain, 1: build tail tile, 2: done
    while (true) {
        bool have_tile = false;
        if (phase == 0) {
            while (p + u_tile_blks > buf_len && scan_base < n_vis_cta) {
                const int32_t rem = buf_len - p;
                if (p > 0) {
                    if (tid < rem) {
                        sm.comp[tid] = sm.comp[p + tid];
                    }
                    __syncthreads();
                }
                buf_len             = rem;
                p                   = 0;
                const int32_t  b    = scan_base + tid;
                const uint32_t mask = b < n_vis_cta ? ((sm.bmask[b >> 2] >> ((b & 3) * 8)) & 0xffu) : 0u;
                const uint32_t act  = __ballot_sync(0xffffffffu, mask != 0u);
                const int32_t  wcnt = __popc(act);
                const int32_t  woff = __popc(act & ((1u << lane) - 1u));
                if (lane == 0) {
                    sm.warp_cnt[warp] = wcnt;
                }
                __syncthreads();
                int32_t wbase = 0, found = 0;
#pragma unroll
                for (int32_t w = 0; w < 8; ++w) {
                    const int32_t c = sm.warp_cnt[w];
                    if (w < warp) {
                        wbase += c;
                    }
                    found += c;
                }
                if (mask != 0u) {
                    sm.comp[buf_len + wbase + woff] = (static_cast<uint32_t>(b) << 8) | mask;
                }
                __syncthreads();
                buf_len += found;
                scan_base += u_threads;
            }
            if (p + u_tile_blks <= buf_len) {
                union_stage_block_tile<Q8>(sm, a, tid, p, u_tile_blks);
                p += u_tile_blks;
                have_tile = true;
            } else if (p < buf_len) {
                union_stage_block_tile<Q8>(sm, a, tid, p, buf_len - p);
                p         = buf_len;
                phase     = 1;
                have_tile = true;
            } else {
                phase = 1;
            }
        }
        if (!have_tile) {
            if (phase == 1) {
                phase = 2;
                if (tid == 0) {
                    int32_t nu = 0;
                    for (int32_t q = 0; q < bq; ++q) {
                        const int32_t nt   = sm.row_ntail[q];
                        const uint8_t qbit = static_cast<uint8_t>(1u << q);
                        for (int32_t j = 0; j < nt; ++j) {
                            const int32_t c   = sm.row_tail[q][j];
                            int32_t       pos = -1;
                            for (int32_t u = 0; u < nu; ++u) {
                                if (sm.cell[u] == c) {
                                    pos = u;
                                    break;
                                }
                            }
                            if (pos >= 0) {
                                sm.cmask[pos] |= qbit;
                            } else {
                                sm.cell[nu]  = c;
                                sm.cmask[nu] = qbit;
                                ++nu;
                            }
                        }
                    }
                    for (int32_t u = nu; u < u_tile_cells; ++u) {
                        sm.cell[u]  = -1;
                        sm.cmask[u] = 0u;
                    }
                    sm.n_tail_u = nu;
                }
                __syncthreads();
                if (sm.n_tail_u > 0) {
                    if constexpr (Q8) {
                        if (tid < u_tile_cells) {
                            const int32_t cell = sm.cell[tid];
                            uint2         kz = make_uint2(0u, 0u), vz = make_uint2(0u, 0u);
                            if (cell >= 0) {
                                kz = __ldg(
                                    reinterpret_cast<const uint2 *>(a.k_scale + int64_t(cell) * kv8::scale_stride));
                                vz = __ldg(
                                    reinterpret_cast<const uint2 *>(a.v_scale + int64_t(cell) * kv8::scale_stride));
                            }
                            sm.ks[tid] = kz;
                            sm.vs[tid] = vz;
                        }
                    }
                    have_tile = true;
                }
            }
            if (!have_tile) {
                break;
            }
        }
        __syncthreads();
        union_run_tile<Q8>(sm, a, o, tid, warp, lane, qp, fr, d0);
    }

    // Phase 4: normalize, gate by sigmoid(gate), write F32 (optional) and FP16 outputs.
    bool bad = false;
#pragma unroll
    for (int32_t mb = 0; mb < u_mb; ++mb) {
#pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            const int32_t m = 8 * mb + c_row(lane, i);
            const int32_t t = t0 + (m >> 2);
            if (t < a.rows) {
                const int32_t h   = h0 + (m & 3);
                const int32_t d   = 32 * warp + 8 * qp + c_col(lane, i);
                const float   g   = __ldg(a.qfull + (int64_t(t) * NH + h) * QS + HD + d);
                const float   v   = o[mb][i] / sm.l[m] * (1.0f / (1.0f + expf(-g)));
                const int64_t off = int64_t(t) * (NH * HD) + h * HD + d;
                if (a.out != nullptr) {
                    a.out[off] = v;
                }
                bad          = bad || !(fabsf(v) <= 65504.0f);
                a.out16[off] = __half_as_ushort(__float2half_rn(v));
            }
        }
    }
    if (bad && a.err != nullptr) {
        atomicOr(a.err, 1u);
    }
}

bool qsa_union_enabled() {
    // Opt-in via FNFL_QSA_UNION=1 (default off: V100 HBM2 L2 already saturates attend_kernel at 13K-24K).
    static const bool enabled = []() {
        const char * v = std::getenv("FNFL_QSA_UNION");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

}  // namespace

bool qsp_kv(const qsp_kv_args & a, void * stream) {
    if (a.rows < 1 || a.rows > prompt_max_rows || a.pos0 < 0 || a.pos0 + a.rows > a.max_cells || a.kv_k == nullptr ||
        a.kv_v == nullptr || a.k_norm == nullptr || a.k_cache == nullptr || a.v_cache == nullptr || stream == nullptr ||
        (a.k_scale == nullptr) != (a.v_scale == nullptr)) {
        fprintf(stderr, "qsp_kv: rejected\n");
        return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (a.k_scale != nullptr) {
        kv_kernel<true><<<(a.rows + 7) / 8, 256, 0, st>>>(a, attn::rope_theta_scale());
    } else {
        kv_kernel<false><<<(a.rows + 7) / 8, 256, 0, st>>>(a, attn::rope_theta_scale());
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool qsp_attend(const qsp_attend_args & a, void * stream) {
    if (a.rows < 1 || a.rows > prompt_max_rows || a.pos0 < 0 || a.pos0 + a.rows > a.max_cells || a.qfull == nullptr ||
        a.q_norm == nullptr || a.body == nullptr || a.offsets == nullptr || a.k_cache == nullptr ||
        a.v_cache == nullptr || a.out16 == nullptr || stream == nullptr ||
        (a.k_scale == nullptr) != (a.v_scale == nullptr)) {
        fprintf(stderr, "qsp_attend: rejected\n");
        return false;
    }
    const cudaStream_t st             = static_cast<cudaStream_t>(stream);
    const int32_t      total_vis      = a.pos0 + a.rows;
    const int32_t      max_vis_blocks = total_vis / 4;
    // Only dispatch the BQ=8 union-bitmask path once context enters the sparse QSA regime (>= 2048 tokens),
    // keeping short dense prompts bit-identical to attend_kernel with zero extra tile overhead.
    const bool use_union =
        qsa_union_enabled() && a.rows >= u_bq && total_vis >= 2048 && max_vis_blocks <= u_max_blocks;
    if (use_union) {
#ifndef FNFL_HIP
        // Unlock Volta/Ampere 96 KiB SMEM carveout per device so 45.5 KiB static SMEM fits 2 CTAs/SM instead of 1.
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 16) {
            static bool carved[16] = {};
            if (!carved[dev]) {
                (void) cudaFuncSetAttribute(attend_union_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute(attend_union_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared);
                (void) cudaGetLastError();
                carved[dev] = true;
            }
        }
#endif
        const dim3 grid(static_cast<unsigned>((a.rows + u_bq - 1) / u_bq), static_cast<unsigned>(NH / u_gh));
        if (a.k_scale != nullptr) {
            attend_union_kernel<true><<<grid, u_threads, 0, st>>>(a, attn::rope_theta_scale());
        } else {
            attend_union_kernel<false><<<grid, u_threads, 0, st>>>(a, attn::rope_theta_scale());
        }
    } else if (a.k_scale != nullptr) {
        attend_kernel<true><<<a.rows, at_threads, 0, st>>>(a, attn::rope_theta_scale());
    } else {
        attend_kernel<false><<<a.rows, at_threads, 0, st>>>(a, attn::rope_theta_scale());
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool qsp_kernel_resources(int32_t which, qsp_resources & r) {
    cudaFuncAttributes at = {};
    cudaError_t        e  = cudaErrorInvalidValue;
    if (which == 1) {
        e = cudaFuncGetAttributes(&at, attend_kernel<false>);
    } else if (which == 2) {
        e = cudaFuncGetAttributes(&at, kv_kernel<false>);
    } else if (which == 3) {
        e = cudaFuncGetAttributes(&at, attend_kernel<true>);
    } else if (which == 4) {
        e = cudaFuncGetAttributes(&at, kv_kernel<true>);
    } else if (which == 5) {
        e = cudaFuncGetAttributes(&at, attend_union_kernel<false>);
    } else if (which == 6) {
        e = cudaFuncGetAttributes(&at, attend_union_kernel<true>);
    }
    if (e != cudaSuccess) {
        return false;
    }
    r.regs         = at.numRegs;
    r.local_bytes  = static_cast<int32_t>(at.localSizeBytes);
    r.shared_bytes = static_cast<int32_t>(at.sharedSizeBytes);
    return true;
}

}  // namespace fn::qsa
