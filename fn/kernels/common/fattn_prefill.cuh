#pragma once

// Shared FlashAttention-2 prefill kernels for Chinook's engines.
//
// - Supports HEAD_DIM = 128, 256, 512, both head-major KV ([n_kv, cells, HD] with optional ring buffer
//   and sliding-window attention, used by gemma4/glm4moe) and token-major KV ([pos, n_kv, HD] with
//   optional fused sigmoid output gate, used by qwen35/qwen35moe).
// - On AMD RDNA2 (gfx1030) and HD = 512 everywhere: uses FP16-register Q and paired-V in vectorized
//   uint4 LDS with hardware v_dot2_f32_f16 (__builtin_amdgcn_fdot2) for both Q@K^T and P@V with F32
//   accumulation (2x peak FP16->F32 throughput vs scalar FMA, zero FP16->F32 unpacks).
// - On AMD RDNA3/3.5/4 (gfx11xx/gfx12xx) and NVIDIA CUDA sm_70+ (Volta/Turing/Ampere/Ada) for
//   HD = 128/256 when n_q_rows >= 16: uses fn::wmma16 16x16x16 FP16->F32 matrix cores (experimental
//   pending live hardware validation; set FNFL_FATTN_WMMA=0 to force the dot2 kernel).
// - Set FNFL_FATTN_PREFILL=0 to fall back to the engine's original scalar attention prefill.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "fn/kernels/common/arch_caps.h"
#include "fn/kernels/common/warp_mma.cuh"

namespace fn::fattn {

struct params {
    const float *    q        = nullptr; // [T, ldq] (F32)
    int32_t          ldq      = 0;
    const float *    gate     = nullptr; // [T, ldg] (F32) when HAS_GATE (ldg defaults to n_q * HD when 0)
    int32_t          ldg      = 0;
    const uint16_t * k_cache  = nullptr; // FP16
    const uint16_t * v_cache  = nullptr; // FP16
    float *          out      = nullptr; // [T, ldo] (F32)
    int32_t          ldo      = 0;
    int32_t          cells    = 0;       // head-major KV stride (cells per KV head)
    int32_t          n_q      = 0;
    int32_t          n_kv     = 0;
    int32_t          host_pos = 0;
    int32_t          T        = 0;
    int32_t          n_swa    = 0;       // 0: full causal; >0: keys in [max(0, qp - n_swa + 1), qp - excl]
    int32_t          excl     = 0;
    float            scale    = 1.0f;
    bool             ring     = false;   // head-major ring buffer: cell = k % cells
};

inline bool enabled() {
    static const bool en = [] {
        const char * e = std::getenv("FNFL_FATTN_PREFILL");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return en;
}

namespace detail {

#ifdef FNFL_HIP
using f16x2_v = _Float16 __attribute__((ext_vector_type(2)));
#endif

__device__ __forceinline__ float fdot2_u32(uint32_t a, uint32_t b, float acc) {
#ifdef FNFL_HIP
    return __builtin_amdgcn_fdot2(*reinterpret_cast<const f16x2_v *>(&a),
                                  *reinterpret_cast<const f16x2_v *>(&b), acc, false);
#else
    const float2 fa = __half22float2(*reinterpret_cast<const __half2 *>(&a));
    const float2 fb = __half22float2(*reinterpret_cast<const __half2 *>(&b));
    return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
#endif
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

__device__ __forceinline__ uint32_t pack_lo16(uint32_t a, uint32_t b) {
#ifdef FNFL_HIP
    return __builtin_amdgcn_perm(b, a, 0x05040100u);
#else
    return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16);
#endif
}

__device__ __forceinline__ uint32_t pack_hi16(uint32_t a, uint32_t b) {
#ifdef FNFL_HIP
    return __builtin_amdgcn_perm(b, a, 0x07060302u);
#else
    return (a >> 16) | (b & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <int HD> struct dot2_cfg {
    static constexpr int NW = (HD == 512) ? 4 : 8;
    static constexpr int BQ = NW * 2;        // 2 queries per warp
    static constexpr int BC = (HD == 512) ? 16 : 32;
    static constexpr int E  = HD >> 5;       // elements per lane (4, 8, or 16)
    static constexpr int H2 = E >> 1;        // f16x2 words per lane (2, 4, or 8)
};

template <int HD, bool HEAD_MAJOR_KV>
__device__ __forceinline__ int64_t kv_row_offset(const params & p, int32_t kh, int32_t k) {
    if constexpr (HEAD_MAJOR_KV) {
        const int32_t cell = p.ring ? (k % p.cells) : k;
        return (static_cast<int64_t>(kh) * p.cells + cell) * HD;
    } else {
        return (static_cast<int64_t>(k) * p.n_kv + kh) * HD;
    }
}

template <int E>
__device__ __forceinline__ void load_f16_row_u32(const uint16_t * base, int32_t lane, uint32_t (&dst)[E >> 1]) {
    if constexpr (E == 4) {
        const uint2 v = reinterpret_cast<const uint2 *>(base)[lane];
        dst[0] = v.x; dst[1] = v.y;
    } else if constexpr (E == 8) {
        const uint4 v = reinterpret_cast<const uint4 *>(base)[lane];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    } else {
        const uint4 a = reinterpret_cast<const uint4 *>(base)[lane * 2 + 0];
        const uint4 b = reinterpret_cast<const uint4 *>(base)[lane * 2 + 1];
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    }
}

template <int E>
__device__ __forceinline__ void store_k_smem(uint32_t * sk_row, int32_t lane, const uint32_t (&src)[E >> 1]) {
    if constexpr (E == 4) {
        reinterpret_cast<uint2 *>(sk_row)[lane] = make_uint2(src[0], src[1]);
    } else if constexpr (E == 8) {
        reinterpret_cast<uint4 *>(sk_row)[lane] = make_uint4(src[0], src[1], src[2], src[3]);
    } else {
        reinterpret_cast<uint4 *>(sk_row)[lane * 2 + 0] = make_uint4(src[0], src[1], src[2], src[3]);
        reinterpret_cast<uint4 *>(sk_row)[lane * 2 + 1] = make_uint4(src[4], src[5], src[6], src[7]);
    }
}

template <int E>
__device__ __forceinline__ void load_k_smem(const uint32_t * sk_row, int32_t lane, uint32_t (&dst)[E >> 1]) {
    if constexpr (E == 4) {
        const uint2 v = reinterpret_cast<const uint2 *>(sk_row)[lane];
        dst[0] = v.x; dst[1] = v.y;
    } else if constexpr (E == 8) {
        const uint4 v = reinterpret_cast<const uint4 *>(sk_row)[lane];
        dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
    } else {
        const uint4 a = reinterpret_cast<const uint4 *>(sk_row)[lane * 2 + 0];
        const uint4 b = reinterpret_cast<const uint4 *>(sk_row)[lane * 2 + 1];
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    }
}

template <int E>
__device__ __forceinline__ void store_vp_smem(uint32_t * svp_row, int32_t lane, const uint32_t (&v0)[E >> 1],
                                              const uint32_t (&v1)[E >> 1]) {
    if constexpr (E == 4) {
        reinterpret_cast<uint4 *>(svp_row)[lane] = make_uint4(
            pack_lo16(v0[0], v1[0]), pack_hi16(v0[0], v1[0]), pack_lo16(v0[1], v1[1]), pack_hi16(v0[1], v1[1]));
    } else if constexpr (E == 8) {
        reinterpret_cast<uint4 *>(svp_row)[lane * 2 + 0] = make_uint4(
            pack_lo16(v0[0], v1[0]), pack_hi16(v0[0], v1[0]), pack_lo16(v0[1], v1[1]), pack_hi16(v0[1], v1[1]));
        reinterpret_cast<uint4 *>(svp_row)[lane * 2 + 1] = make_uint4(
            pack_lo16(v0[2], v1[2]), pack_hi16(v0[2], v1[2]), pack_lo16(v0[3], v1[3]), pack_hi16(v0[3], v1[3]));
    } else {
        reinterpret_cast<uint4 *>(svp_row)[lane * 4 + 0] = make_uint4(
            pack_lo16(v0[0], v1[0]), pack_hi16(v0[0], v1[0]), pack_lo16(v0[1], v1[1]), pack_hi16(v0[1], v1[1]));
        reinterpret_cast<uint4 *>(svp_row)[lane * 4 + 1] = make_uint4(
            pack_lo16(v0[2], v1[2]), pack_hi16(v0[2], v1[2]), pack_lo16(v0[3], v1[3]), pack_hi16(v0[3], v1[3]));
        reinterpret_cast<uint4 *>(svp_row)[lane * 4 + 2] = make_uint4(
            pack_lo16(v0[4], v1[4]), pack_hi16(v0[4], v1[4]), pack_lo16(v0[5], v1[5]), pack_hi16(v0[5], v1[5]));
        reinterpret_cast<uint4 *>(svp_row)[lane * 4 + 3] = make_uint4(
            pack_lo16(v0[6], v1[6]), pack_hi16(v0[6], v1[6]), pack_lo16(v0[7], v1[7]), pack_hi16(v0[7], v1[7]));
    }
}

template <int E>
__device__ __forceinline__ void load_vp_smem(const uint32_t * svp_row, int32_t lane, uint32_t (&dst)[E]) {
    if constexpr (E == 4) {
        const uint4 a = reinterpret_cast<const uint4 *>(svp_row)[lane];
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    } else if constexpr (E == 8) {
        const uint4 a = reinterpret_cast<const uint4 *>(svp_row)[lane * 2 + 0];
        const uint4 b = reinterpret_cast<const uint4 *>(svp_row)[lane * 2 + 1];
        dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
        dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
    } else {
        const uint4 a = reinterpret_cast<const uint4 *>(svp_row)[lane * 4 + 0];
        const uint4 b = reinterpret_cast<const uint4 *>(svp_row)[lane * 4 + 1];
        const uint4 c = reinterpret_cast<const uint4 *>(svp_row)[lane * 4 + 2];
        const uint4 d = reinterpret_cast<const uint4 *>(svp_row)[lane * 4 + 3];
        dst[0]  = a.x; dst[1]  = a.y; dst[2]  = a.z; dst[3]  = a.w;
        dst[4]  = b.x; dst[5]  = b.y; dst[6]  = b.z; dst[7]  = b.w;
        dst[8]  = c.x; dst[9]  = c.y; dst[10] = c.z; dst[11] = c.w;
        dst[12] = d.x; dst[13] = d.y; dst[14] = d.z; dst[15] = d.w;
    }
}

// Paired-V dot2 FlashAttention-2 prefill kernel:
// - Both Q@K^T and P@V execute via v_dot2_f32_f16 on RDNA2/3/4 with F32 accumulation.
// - Each warp processes 2 flattened (token, q_head) queries sharing vectorized uint4 K and paired-V LDS loads.
// - Interior 4-token micro-tiles run a branchless fast path with zero per-token mask branches.
template <int HD, bool HEAD_MAJOR_KV, bool HAS_GATE>
__global__ __launch_bounds__(dot2_cfg<HD>::NW * 32, 2) void fattn_dot2_kernel(params p) {
    static_assert(HD == 128 || HD == 256 || HD == 512, "fattn_dot2_kernel supports HD 128, 256, 512");
    using C = dot2_cfg<HD>;

    __shared__ alignas(16) uint32_t s_k[C::BC * (HD >> 1)];
    __shared__ alignas(16) uint32_t s_vp[(C::BC >> 1) * HD];

    const int32_t g_ratio = p.n_q / p.n_kv;
    const int32_t kh      = static_cast<int32_t>(blockIdx.y);
    const int32_t cta_q0  = static_cast<int32_t>(blockIdx.x) * C::BQ;
    const int32_t n_q_tot = p.T * g_ratio;
    const int32_t warp    = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane    = static_cast<int32_t>(threadIdx.x & 31);

    const int32_t q_idx0 = cta_q0 + warp;
    const int32_t q_idx1 = cta_q0 + C::NW + warp;
    const bool    valid0 = (q_idx0 < n_q_tot);
    const bool    valid1 = (q_idx1 < n_q_tot);

    const int32_t t0  = valid0 ? (q_idx0 / g_ratio) : 0;
    const int32_t h0  = valid0 ? (kh * g_ratio + (q_idx0 - t0 * g_ratio)) : 0;
    const int32_t qp0 = p.host_pos + t0;
    const int32_t hi0 = valid0 ? (qp0 - p.excl) : -1;
    const int32_t lo0 = (valid0 && p.n_swa > 0) ? max(0, qp0 - p.n_swa + 1) : 0;

    const int32_t t1  = valid1 ? (q_idx1 / g_ratio) : 0;
    const int32_t h1  = valid1 ? (kh * g_ratio + (q_idx1 - t1 * g_ratio)) : 0;
    const int32_t qp1 = p.host_pos + t1;
    const int32_t hi1 = valid1 ? (qp1 - p.excl) : -1;
    const int32_t lo1 = (valid1 && p.n_swa > 0) ? max(0, qp1 - p.n_swa + 1) : 0;

    const int32_t t_first = cta_q0 / g_ratio;
    const int32_t t_last  = min(n_q_tot - 1, cta_q0 + C::BQ - 1) / g_ratio;
    const int32_t k_start = (p.n_swa > 0) ? max(0, p.host_pos + t_first - p.n_swa + 1) : 0;
    const int32_t k_end   = p.host_pos + t_last - p.excl;

    uint32_t q0_h[C::H2], q1_h[C::H2];
    float    o0_r[C::E], o1_r[C::E];
#pragma unroll
    for (int32_t m = 0; m < C::H2; ++m) {
        q0_h[m] = 0u;
        q1_h[m] = 0u;
    }
#pragma unroll
    for (int32_t e = 0; e < C::E; ++e) {
        o0_r[e] = 0.0f;
        o1_r[e] = 0.0f;
    }

    auto load_q_h2 = [&](int32_t tok, int32_t head, uint32_t (&dst)[C::H2]) {
        const float * qp = p.q + static_cast<int64_t>(tok) * p.ldq + static_cast<int64_t>(head) * HD + lane * C::E;
        const float   sc = p.scale;
#pragma unroll
        for (int32_t g4 = 0; g4 < (C::E >> 2); ++g4) {
            const float4 v  = reinterpret_cast<const float4 *>(qp)[g4];
            dst[g4 * 2 + 0] = pack_f16x2(v.x * sc, v.y * sc);
            dst[g4 * 2 + 1] = pack_f16x2(v.z * sc, v.w * sc);
        }
    };
    if (valid0) load_q_h2(t0, h0, q0_h);
    if (valid1) load_q_h2(t1, h1, q1_h);

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    for (int32_t k_base = k_start; k_base <= k_end; k_base += C::BC) {
        const int32_t tile_len = min(C::BC, k_end - k_base + 1);

        // Cooperative coalesced load: 2 KV row pairs per warp (exact for HD = 128, 256, 512)
#pragma unroll
        for (int32_t pit = 0; pit < 2; ++pit) {
            const int32_t kp = warp + pit * C::NW;
            const int32_t c0 = kp << 1;
            const int32_t c1 = c0 + 1;
            uint32_t      k0[C::H2], k1[C::H2], v0[C::H2], v1[C::H2];
            if (c0 < tile_len) {
                const int64_t off0 = kv_row_offset<HD, HEAD_MAJOR_KV>(p, kh, k_base + c0);
                load_f16_row_u32<C::E>(p.k_cache + off0, lane, k0);
                load_f16_row_u32<C::E>(p.v_cache + off0, lane, v0);
            } else {
#pragma unroll
                for (int32_t m = 0; m < C::H2; ++m) { k0[m] = 0u; v0[m] = 0u; }
            }
            if (c1 < tile_len) {
                const int64_t off1 = kv_row_offset<HD, HEAD_MAJOR_KV>(p, kh, k_base + c1);
                load_f16_row_u32<C::E>(p.k_cache + off1, lane, k1);
                load_f16_row_u32<C::E>(p.v_cache + off1, lane, v1);
            } else {
#pragma unroll
                for (int32_t m = 0; m < C::H2; ++m) { k1[m] = 0u; v1[m] = 0u; }
            }
            store_k_smem<C::E>(s_k + c0 * (HD >> 1), lane, k0);
            store_k_smem<C::E>(s_k + c1 * (HD >> 1), lane, k1);
            store_vp_smem<C::E>(s_vp + kp * HD, lane, v0, v1);
        }
        __syncthreads();

        // 4-token micro-tiles (2 paired-V steps): zero barriers inside the tile
        for (int32_t c = 0; c < tile_len; c += 4) {
            if ((!valid0 || k_base + c > hi0) && (!valid1 || k_base + c > hi1)) {
                break;
            }
            const bool full_both = valid0 && valid1 && (c + 3 < tile_len) && (k_base + c >= lo0) &&
                                   (k_base + c >= lo1) && (k_base + c + 3 <= hi0) && (k_base + c + 3 <= hi1);
            if (full_both) {
                float s0[4], s1[4];
#pragma unroll
                for (int32_t u = 0; u < 4; ++u) {
                    uint32_t kv[C::H2];
                    load_k_smem<C::E>(s_k + (c + u) * (HD >> 1), lane, kv);
                    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
                    for (int32_t m = 0; m < C::H2; ++m) {
                        d0 = fdot2_u32(q0_h[m], kv[m], d0);
                        d1 = fdot2_u32(q1_h[m], kv[m], d1);
                    }
                    s0[u] = warp_sum(d0);
                    s1[u] = warp_sum(d1);
                }

                const float mn0   = fmaxf(m0, fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3])));
                const float corr0 = expf(m0 - mn0);
                const float w00   = expf(s0[0] - mn0);
                const float w01   = expf(s0[1] - mn0);
                const float w02   = expf(s0[2] - mn0);
                const float w03   = expf(s0[3] - mn0);
                l0 = l0 * corr0 + (w00 + w01 + w02 + w03);
                m0 = mn0;

                const float mn1   = fmaxf(m1, fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[2], s1[3])));
                const float corr1 = expf(m1 - mn1);
                const float w10   = expf(s1[0] - mn1);
                const float w11   = expf(s1[1] - mn1);
                const float w12   = expf(s1[2] - mn1);
                const float w13   = expf(s1[3] - mn1);
                l1 = l1 * corr1 + (w10 + w11 + w12 + w13);
                m1 = mn1;

                const uint32_t p0_a = pack_f16x2(w00, w01);
                const uint32_t p0_b = pack_f16x2(w02, w03);
                const uint32_t p1_a = pack_f16x2(w10, w11);
                const uint32_t p1_b = pack_f16x2(w12, w13);

                const int32_t kp0 = c >> 1;
                uint32_t      vp[C::E];
                load_vp_smem<C::E>(s_vp + kp0 * HD, lane, vp);
#pragma unroll
                for (int32_t e = 0; e < C::E; ++e) {
                    o0_r[e] = fdot2_u32(p0_a, vp[e], o0_r[e] * corr0);
                    o1_r[e] = fdot2_u32(p1_a, vp[e], o1_r[e] * corr1);
                }
                load_vp_smem<C::E>(s_vp + (kp0 + 1) * HD, lane, vp);
#pragma unroll
                for (int32_t e = 0; e < C::E; ++e) {
                    o0_r[e] = fdot2_u32(p0_b, vp[e], o0_r[e]);
                    o1_r[e] = fdot2_u32(p1_b, vp[e], o1_r[e]);
                }
                continue;
            }

            const bool do0 = valid0 && (k_base + c <= hi0) && (k_base + c + 3 >= lo0);
            const bool do1 = valid1 && (k_base + c <= hi1) && (k_base + c + 3 >= lo1);
            if (!do0 && !do1) {
                continue;
            }

            float s0[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            float s1[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#pragma unroll
            for (int32_t u = 0; u < 4; ++u) {
                const int32_t cu    = c + u;
                const int32_t key   = k_base + cu;
                const bool    k0_ok = do0 && (cu < tile_len) && (key >= lo0) && (key <= hi0);
                const bool    k1_ok = do1 && (cu < tile_len) && (key >= lo1) && (key <= hi1);
                if (!k0_ok && !k1_ok) {
                    continue;
                }
                uint32_t kv[C::H2];
                load_k_smem<C::E>(s_k + cu * (HD >> 1), lane, kv);
                if (k0_ok) {
                    float d0 = 0.0f;
#pragma unroll
                    for (int32_t m = 0; m < C::H2; ++m) {
                        d0 = fdot2_u32(q0_h[m], kv[m], d0);
                    }
                    s0[u] = warp_sum(d0);
                }
                if (k1_ok) {
                    float d1 = 0.0f;
#pragma unroll
                    for (int32_t m = 0; m < C::H2; ++m) {
                        d1 = fdot2_u32(q1_h[m], kv[m], d1);
                    }
                    s1[u] = warp_sum(d1);
                }
            }

            const float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s0[2], s0[3]));
            const float mt1 = fmaxf(fmaxf(s1[0], s1[1]), fmaxf(s1[2], s1[3]));
            const bool  up0 = (mt0 != -INFINITY);
            const bool  up1 = (mt1 != -INFINITY);
            if (!up0 && !up1) {
                continue;
            }

            uint32_t p0_a = 0u, p0_b = 0u, p1_a = 0u, p1_b = 0u;
            if (up0) {
                const float mn0   = fmaxf(m0, mt0);
                const float corr0 = expf(m0 - mn0);
                const float w00   = (s0[0] == -INFINITY) ? 0.0f : expf(s0[0] - mn0);
                const float w01   = (s0[1] == -INFINITY) ? 0.0f : expf(s0[1] - mn0);
                const float w02   = (s0[2] == -INFINITY) ? 0.0f : expf(s0[2] - mn0);
                const float w03   = (s0[3] == -INFINITY) ? 0.0f : expf(s0[3] - mn0);
                l0 = l0 * corr0 + (w00 + w01 + w02 + w03);
                m0 = mn0;
#pragma unroll
                for (int32_t e = 0; e < C::E; ++e) {
                    o0_r[e] *= corr0;
                }
                p0_a = pack_f16x2(w00, w01);
                p0_b = pack_f16x2(w02, w03);
            }
            if (up1) {
                const float mn1   = fmaxf(m1, mt1);
                const float corr1 = expf(m1 - mn1);
                const float w10   = (s1[0] == -INFINITY) ? 0.0f : expf(s1[0] - mn1);
                const float w11   = (s1[1] == -INFINITY) ? 0.0f : expf(s1[1] - mn1);
                const float w12   = (s1[2] == -INFINITY) ? 0.0f : expf(s1[2] - mn1);
                const float w13   = (s1[3] == -INFINITY) ? 0.0f : expf(s1[3] - mn1);
                l1 = l1 * corr1 + (w10 + w11 + w12 + w13);
                m1 = mn1;
#pragma unroll
                for (int32_t e = 0; e < C::E; ++e) {
                    o1_r[e] *= corr1;
                }
                p1_a = pack_f16x2(w10, w11);
                p1_b = pack_f16x2(w12, w13);
            }

            const int32_t kp0    = c >> 1;
            const bool    has_p1 = (c + 2 < tile_len);
            uint32_t      vp[C::E];
            load_vp_smem<C::E>(s_vp + kp0 * HD, lane, vp);
            if (up0) {
#pragma unroll
                for (int32_t e = 0; e < C::E; ++e) {
                    o0_r[e] = fdot2_u32(p0_a, vp[e], o0_r[e]);
                }
            }
            if (up1) {
#pragma unroll
                for (int32_t e = 0; e < C::E; ++e) {
                    o1_r[e] = fdot2_u32(p1_a, vp[e], o1_r[e]);
                }
            }
            if (has_p1) {
                load_vp_smem<C::E>(s_vp + (kp0 + 1) * HD, lane, vp);
                if (up0) {
#pragma unroll
                    for (int32_t e = 0; e < C::E; ++e) {
                        o0_r[e] = fdot2_u32(p0_b, vp[e], o0_r[e]);
                    }
                }
                if (up1) {
#pragma unroll
                    for (int32_t e = 0; e < C::E; ++e) {
                        o1_r[e] = fdot2_u32(p1_b, vp[e], o1_r[e]);
                    }
                }
            }
        }
        __syncthreads();
    }

    auto store_out = [&](int32_t tok, int32_t head, float l, const float (&o_r)[C::E]) {
        const float   inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const int64_t off = static_cast<int64_t>(tok) * p.ldo + static_cast<int64_t>(head) * HD + lane * C::E;
        float *       dst = p.out + off;
        if constexpr (HAS_GATE) {
            const int64_t g_stride = p.ldg > 0 ? p.ldg : static_cast<int64_t>(p.n_q) * HD;
            const float * gp = p.gate + static_cast<int64_t>(tok) * g_stride + static_cast<int64_t>(head) * HD + lane * C::E;
#pragma unroll
            for (int32_t g4 = 0; g4 < (C::E >> 2); ++g4) {
                const float4 gv = reinterpret_cast<const float4 *>(gp)[g4];
                reinterpret_cast<float4 *>(dst)[g4] = make_float4(
                    o_r[g4 * 4 + 0] * inv * sigmoid_f(gv.x), o_r[g4 * 4 + 1] * inv * sigmoid_f(gv.y),
                    o_r[g4 * 4 + 2] * inv * sigmoid_f(gv.z), o_r[g4 * 4 + 3] * inv * sigmoid_f(gv.w));
            }
        } else {
#pragma unroll
            for (int32_t g4 = 0; g4 < (C::E >> 2); ++g4) {
                reinterpret_cast<float4 *>(dst)[g4] = make_float4(
                    o_r[g4 * 4 + 0] * inv, o_r[g4 * 4 + 1] * inv, o_r[g4 * 4 + 2] * inv, o_r[g4 * 4 + 3] * inv);
            }
        }
    };

    if (valid0) store_out(t0, h0, l0, o0_r);
    if (valid1) store_out(t1, h1, l1, o1_r);
}

// Tri-state: 0 = forced off, 1 = forced on, -1 = auto
inline int wmma_mode() {
    static const int mode = [] {
        const char * e = std::getenv("FNFL_FATTN_WMMA");
        if (e == nullptr || e[0] == '\0') {
            return -1;
        }
        return e[0] == '0' ? 0 : 1;
    }();
    return mode;
}

// Unified Tensor-Core / RDNA3-4 WMMA FlashAttention-2 prefill (HD = 128 or 256).
// Uses fn::wmma16 (RDNA4 gfx12, RDNA3 gfx11, CUDA sm_80+ PTX mma.sync + cp.async, CUDA sm_70/75 wmma).
// NW = 4 (BQ = 64) for HD = 128; NW = 2 (BQ = 32) for HD = 256; BC = 16.
// Shared memory: 26 KiB (HD = 128) or 27 KiB (HD = 256).
template <int HD, bool HEAD_MAJOR_KV, bool HAS_GATE>
__global__ __launch_bounds__((HD == 128 ? 4 : 2) * 32) void fattn_wmma_kernel(params p) {
#if FNFL_WMMA_ACTIVE
    static_assert(HD == 128 || HD == 256, "fattn_wmma_kernel supports HD 128 or 256");
    constexpr int NW    = (HD == 128) ? 4 : 2;
    constexpr int BQ    = NW * 16;
    constexpr int BC    = 16;
    constexpr int NFRAG = HD / 16;

    __shared__ alignas(16) uint16_t s_q[BQ * HD];
    __shared__ alignas(16) uint16_t s_kv[BC * HD];
    __shared__ alignas(16) float    s_sc[NW * 16 * 16];
    __shared__ alignas(16) uint16_t s_p[NW * 16 * 16];

    const int32_t g_ratio = p.n_q / p.n_kv;
    const int32_t kh      = static_cast<int32_t>(blockIdx.y);
    const int32_t cta_q0  = static_cast<int32_t>(blockIdx.x) * BQ;
    const int32_t n_q_tot = p.T * g_ratio;
    const int32_t tid     = static_cast<int32_t>(threadIdx.x);
    const int32_t nthr    = NW * 32;
    const int32_t warp    = tid >> 5;
    const int32_t lane    = tid & 31;

    // Cooperative load of BQ scaled FP16 query rows into s_q
    for (int32_t idx = tid; idx < BQ * (HD >> 2); idx += nthr) {
        const int32_t r  = idx / (HD >> 2);
        const int32_t c4 = idx - r * (HD >> 2);
        const int32_t qi = cta_q0 + r;
        uint16_t *    dq = s_q + r * HD + c4 * 4;
        if (qi < n_q_tot) {
            const int32_t t = qi / g_ratio;
            const int32_t h = kh * g_ratio + (qi - t * g_ratio);
            const float4  v = reinterpret_cast<const float4 *>(p.q + static_cast<int64_t>(t) * p.ldq +
                                                               static_cast<int64_t>(h) * HD)[c4];
            *reinterpret_cast<uint2 *>(dq) =
                make_uint2(pack_f16x2(v.x * p.scale, v.y * p.scale), pack_f16x2(v.z * p.scale, v.w * p.scale));
        } else {
            *reinterpret_cast<uint2 *>(dq) = make_uint2(0u, 0u);
        }
    }

    const int32_t t_first = cta_q0 / g_ratio;
    const int32_t t_last  = min(n_q_tot - 1, cta_q0 + BQ - 1) / g_ratio;
    const int32_t k_start = (p.n_swa > 0) ? max(0, p.host_pos + t_first - p.n_swa + 1) : 0;
    const int32_t k_end   = p.host_pos + t_last - p.excl;

    const int32_t wq0   = cta_q0 + warp * 16;
    const int32_t r_qi  = wq0 + (lane & 15);
    const bool    r_vld = (r_qi < n_q_tot);
    const int32_t r_tok = r_vld ? (r_qi / g_ratio) : 0;
    const int32_t r_qp  = p.host_pos + r_tok;
    const int32_t r_hi  = r_vld ? (r_qp - p.excl) : -1;
    const int32_t r_lo  = (r_vld && p.n_swa > 0) ? max(0, r_qp - p.n_swa + 1) : 0;

    float m_row = -1e30f;
    float l_row = 0.0f;

    fn::wmma16::frag_c o_frag[NFRAG];
#pragma unroll
    for (int f = 0; f < NFRAG; ++f) {
        fn::wmma16::zero_c(o_frag[f]);
    }

    __shared__ float s_corr[NW * 16];
    __shared__ float s_inv[NW * 16];
    float *          w_sc   = s_sc + warp * 256;
    uint16_t *       w_p    = s_p + warp * 256;
    float *          w_corr = s_corr + warp * 16;
    float *          w_inv  = s_inv + warp * 16;

    __syncthreads();

    for (int32_t k_base = k_start; k_base <= k_end; k_base += BC) {
        const int32_t tile_len = min(BC, k_end - k_base + 1);

        // Load K tile into s_kv [BC, HD] (uses cp.async on sm_80+)
        for (int32_t idx = tid; idx < BC * (HD >> 3); idx += nthr) {
            const int32_t c  = idx / (HD >> 3);
            const int32_t g8 = idx - c * (HD >> 3);
            uint4 *       dk = reinterpret_cast<uint4 *>(s_kv + c * HD) + g8;
            if (c < tile_len) {
                const int64_t off = kv_row_offset<HD, HEAD_MAJOR_KV>(p, kh, k_base + c);
                fn::wmma16::cp_async_16b(dk, reinterpret_cast<const uint4 *>(p.k_cache + off) + g8);
            } else {
                *dk = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        fn::wmma16::cp_async_commit_and_wait();
        __syncthreads();

        // S[16, 16] = Q_warp[16, HD] @ K_tile[16, HD]^T
        fn::wmma16::frag_c s_frag;
        fn::wmma16::zero_c(s_frag);
#pragma unroll
        for (int f = 0; f < NFRAG; ++f) {
            fn::wmma16::frag_a qa;
#if defined(FNFL_WMMA_CUDA_SM70)
            fn::wmma16::frag_b_col kb;
#else
            fn::wmma16::frag_b kb;
#endif
            fn::wmma16::load_a_row(qa, s_q + warp * 16 * HD + f * 16, HD);
            fn::wmma16::load_b_col(kb, s_kv + f * 16, HD);
            fn::wmma16::mma(s_frag, qa, kb, s_frag);
        }
        fn::wmma16::store_c_row(w_sc, s_frag, 16);
        __syncwarp();

        // Row-wise masking and online softmax (lanes 0..15 handle rows 0..15)
        if (lane < 16) {
            float * sr = w_sc + lane * 16;
            float   mt = -INFINITY;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int32_t key = k_base + c;
                if (!r_vld || c >= tile_len || key < r_lo || key > r_hi) {
                    sr[c] = -INFINITY;
                } else {
                    mt = fmaxf(mt, sr[c]);
                }
            }
            uint16_t * pr = w_p + lane * 16;
            if (mt == -INFINITY) {
                w_corr[lane] = 1.0f;
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    pr[c] = 0u;
                }
            } else {
                const float mn   = fmaxf(m_row, mt);
                const float corr = expf(m_row - mn);
                float       sum  = 0.0f;
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const float pv = (sr[c] == -INFINITY) ? 0.0f : expf(sr[c] - mn);
                    sum += pv;
                    pr[c] = __half_as_ushort(__float2half_rn(pv));
                }
                l_row        = l_row * corr + sum;
                m_row        = mn;
                w_corr[lane] = corr;
            }
        }
        __syncthreads();

        // Load V tile into s_kv [BC, HD] (reusing s_kv)
        for (int32_t idx = tid; idx < BC * (HD >> 3); idx += nthr) {
            const int32_t c  = idx / (HD >> 3);
            const int32_t g8 = idx - c * (HD >> 3);
            uint4 *       dv = reinterpret_cast<uint4 *>(s_kv + c * HD) + g8;
            if (c < tile_len) {
                const int64_t off = kv_row_offset<HD, HEAD_MAJOR_KV>(p, kh, k_base + c);
                fn::wmma16::cp_async_16b(dv, reinterpret_cast<const uint4 *>(p.v_cache + off) + g8);
            } else {
                *dv = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        fn::wmma16::cp_async_commit_and_wait();
        __syncthreads();

        // Rescale o_frag (in-register on RDNA3/4 & CUDA sm_80+, SMEM on sm_70/75) and accumulate P @ V
        fn::wmma16::frag_a pa;
        fn::wmma16::load_a_row(pa, w_p, 16);
#pragma unroll
        for (int f = 0; f < NFRAG; ++f) {
#if defined(FNFL_WMMA_CUDA_SM70)
            fn::wmma16::store_c_row(w_sc, o_frag[f], 16);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                w_sc[idx] *= w_corr[idx >> 4];
            }
            __syncwarp();
            fn::wmma16::load_c_row(o_frag[f], w_sc, 16);
            fn::wmma16::frag_b_row vb;
#else
            fn::wmma16::scale_c_rows(o_frag[f], w_corr);
            fn::wmma16::frag_b vb;
#endif
            fn::wmma16::load_b_row(vb, s_kv + f * 16, HD);
            fn::wmma16::mma(o_frag[f], pa, vb, o_frag[f]);
        }
        __syncthreads();
    }

    if (lane < 16) {
        w_inv[lane] = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
    }
    __syncwarp();

    // Epilogue: normalize (and optional sigmoid gate) and store to global out
#pragma unroll
    for (int f = 0; f < NFRAG; ++f) {
        fn::wmma16::store_c_row(w_sc, o_frag[f], 16);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int32_t r  = idx >> 4;
            const int32_t c  = idx & 15;
            const int32_t qi = wq0 + r;
            if (qi < n_q_tot) {
                const int32_t tok = qi / g_ratio;
                const int32_t qh  = kh * g_ratio + (qi - tok * g_ratio);
                const int32_t col = f * 16 + c;
                float         val = w_sc[idx] * w_inv[r];
                if constexpr (HAS_GATE) {
                    const int64_t g_stride = p.ldg > 0 ? p.ldg : static_cast<int64_t>(p.n_q) * HD;
                    const float gv = p.gate[static_cast<int64_t>(tok) * g_stride + static_cast<int64_t>(qh) * HD + col];
                    val *= sigmoid_f(gv);
                }
                p.out[static_cast<int64_t>(tok) * p.ldo + static_cast<int64_t>(qh) * HD + col] = val;
            }
        }
        __syncwarp();
    }
#else
    // Defensive scalar fallback if a non-WMMA PTX slice is ever JIT-executed on a WMMA-capable GPU
    constexpr int NW      = (HD == 128) ? 4 : 2;
    constexpr int BQ      = NW * 16;
    const int32_t g_ratio = p.n_q / p.n_kv;
    const int32_t kh      = static_cast<int32_t>(blockIdx.y);
    const int32_t cta_q0  = static_cast<int32_t>(blockIdx.x) * BQ;
    const int32_t n_q_tot = p.T * g_ratio;
    const int32_t warp    = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane    = static_cast<int32_t>(threadIdx.x & 31);
    constexpr int E       = HD >> 5;
    for (int32_t r = 0; r < 16; ++r) {
        const int32_t qi = cta_q0 + warp * 16 + r;
        if (qi >= n_q_tot) {
            continue;
        }
        const int32_t tok = qi / g_ratio;
        const int32_t qh  = kh * g_ratio + (qi - tok * g_ratio);
        const int32_t qp  = p.host_pos + tok;
        const int32_t hi  = qp - p.excl;
        const int32_t lo  = (p.n_swa > 0) ? max(0, qp - p.n_swa + 1) : 0;
        const float * qptr = p.q + static_cast<int64_t>(tok) * p.ldq + static_cast<int64_t>(qh) * HD + lane * E;
        float qr[E], or_v[E];
#pragma unroll
        for (int e = 0; e < E; ++e) {
            qr[e]   = qptr[e] * p.scale;
            or_v[e] = 0.0f;
        }
        float m = -1e30f, l = 0.0f;
        for (int32_t k = lo; k <= hi; ++k) {
            const int64_t    off = kv_row_offset<HD, HEAD_MAJOR_KV>(p, kh, k);
            const uint16_t * kp  = p.k_cache + off + lane * E;
            const uint16_t * vp  = p.v_cache + off + lane * E;
            float            dot = 0.0f;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                dot = fmaf(qr[e], __half2float(__ushort_as_half(kp[e])), dot);
            }
            const float sc   = warp_sum(dot);
            const float mn   = fmaxf(m, sc);
            const float corr = expf(m - mn);
            const float w    = expf(sc - mn);
            l = l * corr + w;
            m = mn;
#pragma unroll
            for (int e = 0; e < E; ++e) {
                or_v[e] = fmaf(w, __half2float(__ushort_as_half(vp[e])), or_v[e] * corr);
            }
        }
        const float   inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        float *       dst = p.out + static_cast<int64_t>(tok) * p.ldo + static_cast<int64_t>(qh) * HD + lane * E;
        const int64_t g_stride = p.ldg > 0 ? p.ldg : static_cast<int64_t>(p.n_q) * HD;
        const float * gp  = HAS_GATE ? (p.gate + static_cast<int64_t>(tok) * g_stride + static_cast<int64_t>(qh) * HD + lane * E) : nullptr;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            float v = or_v[e] * inv;
            if constexpr (HAS_GATE) {
                v *= sigmoid_f(gp[e]);
            }
            dst[e] = v;
        }
    }
#endif
}

inline bool device_has_wmma() {
#if defined(FNFL_PASCAL)
    return false;
#else
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
#ifdef FNFL_HIP
    return fn::arch_caps::has_rdna_wmma(dev);
#else
    return fn::arch_caps::has_fp16_matrix_cores(dev);
#endif
#endif
}

inline bool device_is_volta_sm70() {
#if defined(FNFL_PASCAL) || defined(FNFL_HIP)
    return false;
#else
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    return fn::arch_caps::is_volta_sm70(dev);
#endif
}

} // namespace detail

template <int HD, bool HEAD_MAJOR_KV, bool HAS_GATE>
inline void launch_prefill(const params & p, cudaStream_t st) {
    if (p.T <= 0 || p.n_q <= 0 || p.n_kv <= 0) {
        return;
    }
    const int32_t g_ratio = p.n_q / p.n_kv;
    const int32_t n_q_tot = p.T * g_ratio;
    if constexpr (HD == 128 || HD == 256) {
        const int  wm             = detail::wmma_mode();
        const bool skip_volta_swa = (wm < 0) && HEAD_MAJOR_KV && (HD == 256) && (p.n_swa > 0) &&
                                    detail::device_is_volta_sm70();
        if (n_q_tot >= 16 && wm != 0 && !skip_volta_swa && detail::device_has_wmma()) {
            constexpr int NW = (HD == 128) ? 4 : 2;
            constexpr int BQ = NW * 16;
            const dim3    gr(static_cast<uint32_t>((n_q_tot + BQ - 1) / BQ), static_cast<uint32_t>(p.n_kv));
            detail::fattn_wmma_kernel<HD, HEAD_MAJOR_KV, HAS_GATE><<<gr, NW * 32, 0, st>>>(p);
            return;
        }
    }
    using C = detail::dot2_cfg<HD>;
    const dim3 gr(static_cast<uint32_t>((n_q_tot + C::BQ - 1) / C::BQ), static_cast<uint32_t>(p.n_kv));
    detail::fattn_dot2_kernel<HD, HEAD_MAJOR_KV, HAS_GATE><<<gr, C::NW * 32, 0, st>>>(p);
}

} // namespace fn::fattn
