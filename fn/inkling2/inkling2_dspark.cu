// Device kernels of the Inkling 2 DSpark drafter (inkling2_dspark.h): HIP (RDNA2 Wave32, gfx1030), CUDA sm_70+ and
// Pascal sm_61 (FNFL_PASCAL). Every kernel's static shared memory stays under 48 KiB; no sm_70-only intrinsic; warps
// are 32 lanes (Wave32 on RDNA). Activations F32; weights stay in their GGUF blocks and are decoded in registers.
// The math is llama.cpp's src/models/dflash.cpp + dspark.cpp (see inkling2_dspark.h).

// the runtime first: inkling2_types.h's host + device helpers use its __forceinline__ / intrinsics
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "fn/inkling2/inkling2_dspark.h"
#include "fn/kernels/sm61_compat.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace fn::inkling2::dspark_kern {
namespace {

cudaStream_t to_stream(void * s) {
    return static_cast<cudaStream_t>(s);
}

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

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 64u); // NaN stays NaN
    }
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t ld16(const uint8_t * p) {
    return *reinterpret_cast<const uint16_t *>(p);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// block-wide sum; s holds >= 32 floats; blockDim.x a multiple of 32; every thread gets it
__device__ __forceinline__ float block_sum(float v, float * s) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t nw   = static_cast<int32_t>(blockDim.x >> 5);
    v                  = warp_sum(v);
    __syncthreads(); // s may still be read by an earlier call
    if (lane == 0) {
        s[warp] = v;
    }
    __syncthreads();
    float t = lane < nw ? s[lane] : 0.0f;
    return warp_sum(t);
}

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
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

// the 32 weights [32 sb, 32 sb + 32) of a row as F32 (ggml's dequantize_row_* values)
template <qfmt F>
__device__ __forceinline__ void dec32(const uint8_t * __restrict__ rw, int32_t sb, float (&w)[32]) {
    if constexpr (F == qfmt::f32) {
        const float * p = reinterpret_cast<const float *>(rw) + sb * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            w[i] = p[i];
        }
    } else if constexpr (F == qfmt::f16 || F == qfmt::bf16) {
        const uint16_t * p = reinterpret_cast<const uint16_t *>(rw) + sb * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            if constexpr (F == qfmt::f16) {
                w[i] = half_to_f32(p[i]);
            } else {
                w[i] = bf16_to_f32(p[i]);
            }
        }
    } else if constexpr (F == qfmt::q8_0) {
        const uint8_t * b = rw + sb * 34;
        const float     d = half_to_f32(static_cast<uint16_t>(ld16(b)));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t u = ld16(b + 2 + 2 * i);
            w[2 * i]         = d * static_cast<float>(static_cast<int8_t>(u & 0xffu));
            w[2 * i + 1]     = d * static_cast<float>(static_cast<int8_t>(u >> 8));
        }
    } else if constexpr (F == qfmt::q4_0) {
        const uint8_t * b = rw + sb * 18;
        const float     d = half_to_f32(static_cast<uint16_t>(ld16(b)));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = ld16(b + 2 + 2 * i);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t byte = (u >> (8 * k)) & 0xffu;
                w[2 * i + k]        = d * static_cast<float>(static_cast<int32_t>(byte & 0xFu) - 8);
                w[16 + 2 * i + k]   = d * static_cast<float>(static_cast<int32_t>(byte >> 4) - 8);
            }
        }
    } else if constexpr (F == qfmt::q4_k || F == qfmt::q5_k) {
        constexpr bool  q5 = F == qfmt::q5_k;
        const uint8_t * b  = rw + (sb >> 3) * (q5 ? 176 : 144);
        const int32_t   j  = sb & 7;
        const float     d    = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const float     dmin = half_to_f32(static_cast<uint16_t>(ld16(b + 2)));
        uint32_t        sc, m;
        get_scale_min_k4(j, b + 4, sc, m);
        const float     d1 = d * static_cast<float>(sc);
        const float     m1 = dmin * static_cast<float>(m);
        const uint8_t * qs = b + (q5 ? 48 : 16) + 32 * (j >> 1);
        const int32_t   sh = (j & 1) ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t u = ld16(qs + 2 * i);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int32_t l = 2 * i + k;
                uint32_t      q = ((u >> (8 * k)) >> sh) & 0xFu;
                if constexpr (q5) {
                    q |= ((static_cast<uint32_t>(b[16 + l]) >> j) & 1u) << 4;
                }
                w[l] = d1 * static_cast<float>(q) - m1;
            }
        }
    } else if constexpr (F == qfmt::q6_k) {
        const uint8_t * b  = rw + (sb >> 3) * 210;
        const int32_t   j  = sb & 7;
        const int32_t   n  = j >> 2, k = j & 3;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b + 208)));
        const uint8_t * ql = b + 64 * n + 32 * (k & 1);
        const uint8_t * qh = b + 128 + 32 * n;
        const int8_t *  sc = reinterpret_cast<const int8_t *>(b + 192) + 8 * n + 2 * k;
        const float     d0 = d * static_cast<float>(sc[0]);
        const float     d1 = d * static_cast<float>(sc[1]);
        const int32_t   sl = (k >= 2) ? 4 : 0;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int32_t q = static_cast<int32_t>(((ql[l] >> sl) & 0xFu) | (((qh[l] >> (2 * k)) & 3u) << 4)) - 32;
            w[l]            = (l < 16 ? d0 : d1) * static_cast<float>(q);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            w[i] = 0.0f;
        }
    }
}

template <class Fn> bool with_fmt(qfmt f, Fn && fn) {
    switch (f) {
        case qfmt::f32:  fn(std::integral_constant<qfmt, qfmt::f32>{}); return true;
        case qfmt::f16:  fn(std::integral_constant<qfmt, qfmt::f16>{}); return true;
        case qfmt::bf16: fn(std::integral_constant<qfmt, qfmt::bf16>{}); return true;
        case qfmt::q8_0: fn(std::integral_constant<qfmt, qfmt::q8_0>{}); return true;
        case qfmt::q4_0: fn(std::integral_constant<qfmt, qfmt::q4_0>{}); return true;
        case qfmt::q4_k: fn(std::integral_constant<qfmt, qfmt::q4_k>{}); return true;
        case qfmt::q5_k: fn(std::integral_constant<qfmt, qfmt::q5_k>{}); return true;
        case qfmt::q6_k: fn(std::integral_constant<qfmt, qfmt::q6_k>{}); return true;
        default:         return false;
    }
}

template <class Fn> void with_nb(int32_t nb, Fn && fn) {
    if (nb <= 1) {
        fn(std::integral_constant<int, 1>{});
    } else if (nb <= 2) {
        fn(std::integral_constant<int, 2>{});
    } else if (nb <= 4) {
        fn(std::integral_constant<int, 4>{});
    } else {
        fn(std::integral_constant<int, 8>{});
    }
}

// ---- GEMV: 8 warps a block; LPR lanes a weight row (32 for long rows, 8 for short ones such as the rank-256 Markov
// products), each lane decoding its sub-blocks of 32 in registers and dotting them with the B activation rows ----

constexpr int32_t k_gv_threads = 256;
constexpr int32_t k_gv_warps   = k_gv_threads / 32;

template <qfmt F, int NB, int LPR>
__global__ void __launch_bounds__(k_gv_threads)
    k_gemv(const uint8_t * __restrict__ W, int64_t rb, int32_t rows, int32_t K, const float * __restrict__ x,
           int32_t ldx, float * __restrict__ y, int32_t ldy, int32_t B) {
    constexpr int32_t RPW  = 32 / LPR;
    const int32_t     lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t     warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t     gl   = lane % LPR;
    const int32_t     r    = (static_cast<int32_t>(blockIdx.x) * k_gv_warps + warp) * RPW + lane / LPR;
    const bool        ok   = r < rows;
    float             acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        acc[b] = 0.0f;
    }
    if (ok) {
        const uint8_t * rw  = W + static_cast<int64_t>(r) * rb;
        const int32_t   nsb = K >> 5;
        if constexpr (F == qfmt::q8_0 && LPR >= 8) {
            // 4 lanes per Q8_0 sub-block (8 contiguous weights/lane) for coalesced W and float4 x reads
            constexpr int32_t G_STRIDE = LPR / 4;
            const int32_t     g        = gl >> 2;
            const int32_t     t        = gl & 3;
            for (int32_t sb = g; sb < nsb; sb += G_STRIDE) {
                const uint8_t * blk = rw + sb * 34;
                const float     d   = half_to_f32(static_cast<uint16_t>(ld16(blk)));
                const uint8_t * qp  = blk + 2 + 8 * t;
                const uint32_t  u0  = ld16(qp);
                const uint32_t  u1  = ld16(qp + 2);
                const uint32_t  u2  = ld16(qp + 4);
                const uint32_t  u3  = ld16(qp + 6);
                const float     w0  = d * static_cast<float>(static_cast<int8_t>(u0 & 0xffu));
                const float     w1  = d * static_cast<float>(static_cast<int8_t>(u0 >> 8));
                const float     w2  = d * static_cast<float>(static_cast<int8_t>(u1 & 0xffu));
                const float     w3  = d * static_cast<float>(static_cast<int8_t>(u1 >> 8));
                const float     w4  = d * static_cast<float>(static_cast<int8_t>(u2 & 0xffu));
                const float     w5  = d * static_cast<float>(static_cast<int8_t>(u2 >> 8));
                const float     w6  = d * static_cast<float>(static_cast<int8_t>(u3 & 0xffu));
                const float     w7  = d * static_cast<float>(static_cast<int8_t>(u3 >> 8));
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (b < B) {
                        const float4 * xp =
                            reinterpret_cast<const float4 *>(x + static_cast<int64_t>(b) * ldx + 32 * sb + 8 * t);
                        const float4 v0 = xp[0];
                        const float4 v1 = xp[1];
                        float        s  = fmaf(w0, v0.x, 0.0f);
                        s               = fmaf(w1, v0.y, s);
                        s               = fmaf(w2, v0.z, s);
                        s               = fmaf(w3, v0.w, s);
                        s               = fmaf(w4, v1.x, s);
                        s               = fmaf(w5, v1.y, s);
                        s               = fmaf(w6, v1.z, s);
                        s               = fmaf(w7, v1.w, s);
                        acc[b] += s;
                    }
                }
            }
        } else {
            for (int32_t sb = gl; sb < nsb; sb += LPR) {
                float w[32];
                dec32<F>(rw, sb, w);
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (b < B) {
                        const float4 * xp = reinterpret_cast<const float4 *>(x + static_cast<int64_t>(b) * ldx + 32 * sb);
                        float          s  = 0.0f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float4 v = xp[i];
                            s              = fmaf(w[4 * i], v.x, s);
                            s              = fmaf(w[4 * i + 1], v.y, s);
                            s              = fmaf(w[4 * i + 2], v.z, s);
                            s              = fmaf(w[4 * i + 3], v.w, s);
                        }
                        acc[b] += s;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
        for (int off = LPR / 2; off > 0; off >>= 1) {
            acc[b] += __shfl_xor_sync(0xffffffffu, acc[b], off);
        }
    }
    if (ok && gl == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b < B) {
                y[static_cast<int64_t>(b) * ldy + r] = acc[b];
            }
        }
    }
}

// ---- Row kernels ----

__global__ void __launch_bounds__(256)
    k_mix_norm(mix_args a, int32_t D, const float * __restrict__ g, float eps, float * __restrict__ out, int32_t ldo) {
    __shared__ float s_red[32];
    const int64_t    t  = blockIdx.x;
    float *          o  = out + t * ldo;
    float            ss = 0.0f;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < D; c += static_cast<int32_t>(blockDim.x)) {
        float v = 0.0f;
        for (int32_t i = 0; i < a.n_taps; ++i) {
            v = fmaf(a.w[i], a.taps[i][t * a.ld + c], v);
        }
        o[c] = v;
        ss   = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, s_red) / static_cast<float>(D) + eps);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < D; c += static_cast<int32_t>(blockDim.x)) {
        o[c] = o[c] * inv * (g ? g[c] : 1.0f);
    }
}

__global__ void __launch_bounds__(256) k_rms_rows(const float * x, int32_t ldx, const float * __restrict__ w, float eps,
                                                  float * y, int32_t ldy, int32_t n) {
    __shared__ float s_red[32];
    const float *    xr = x + static_cast<int64_t>(blockIdx.x) * ldx;
    float *          yr = y + static_cast<int64_t>(blockIdx.x) * ldy;
    float            ss = 0.0f;
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < n; c += static_cast<int32_t>(blockDim.x)) {
        const float v = xr[c];
        ss            = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, s_red) / static_cast<float>(n) + eps);
    for (int32_t c = static_cast<int32_t>(threadIdx.x); c < n; c += static_cast<int32_t>(blockDim.x)) {
        yr[c] = xr[c] * inv * (w ? w[c] : 1.0f);
    }
}

__global__ void k_add(float * __restrict__ x, const float * __restrict__ a, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += a[i];
    }
}

__global__ void k_copy_rows(float * __restrict__ dst, int32_t ldd, const float * __restrict__ src, int32_t lds,
                            int32_t n) {
    const int64_t b = blockIdx.y;
    for (int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); c < n;
         c += static_cast<int32_t>(gridDim.x * blockDim.x)) {
        dst[b * ldd + c] = src[b * lds + c];
    }
}

__global__ void k_silu_mul(float * __restrict__ g, const float * __restrict__ u, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = g[i];
        g[i]          = v / (1.0f + expf(-v)) * u[i];
    }
}

// one block a (head, row); hd threads (hd <= 256, even)
__global__ void __launch_bounds__(256) k_head_norm_rope(head_args a) {
    __shared__ float s_red[32];
    __shared__ float s_v[256];
    const int32_t    h   = static_cast<int32_t>(blockIdx.x);
    const int32_t    b   = static_cast<int32_t>(blockIdx.y);
    const int32_t    d   = static_cast<int32_t>(threadIdx.x);
    const int32_t    hd  = a.hd;
    float *          row = a.v + static_cast<int64_t>(b) * a.ldv + static_cast<int64_t>(h) * hd;
    float            v   = row[d];
    if (a.w) {
        const float inv = rsqrtf(block_sum(v * v, s_red) / static_cast<float>(hd) + a.eps);
        v               = v * inv * a.w[d];
    }
    const int32_t pos = a.pos0 + b;
    if (a.rope) {
        s_v[d] = v;
        __syncthreads();
        const int32_t half = hd / 2;
        const int32_t i    = d < half ? d : d - half;
        // ggml rope_neox: theta = p * theta_scale^i, theta_scale = base^(-2 / n_dims)
        const float   theta_scale = powf(a.theta, -2.0f / static_cast<float>(hd));
        const float   theta       = static_cast<float>(pos) * powf(theta_scale, static_cast<float>(i));
        const float   c = cosf(theta), s = sinf(theta);
        const float   x0 = s_v[i], x1 = s_v[i + half];
        v = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    row[d] = v;
    if (a.cache) {
        const int64_t cell = a.ring ? pos % a.cells : pos;
        a.cache[(static_cast<int64_t>(h) * a.cells + cell) * hd + d] = f32_to_half(v);
    }
}

// ---- Block attention (non-causal, split over keys): one block a (split, kv head) holds every query of the head's
// GQA group for every block row (nq = B * G <= 48); keys in tiles of 16 staged in shared memory; online softmax ----

constexpr int32_t k_at_hd      = 128;
constexpr int32_t k_at_maxq    = 48;
constexpr int32_t k_at_tile    = 16;
constexpr int32_t k_at_threads = 256;
constexpr int32_t k_at_qpt     = k_at_maxq / (k_at_threads / k_at_hd); // queries a thread accumulates (24)
constexpr int32_t k_at_chunk   = 128;                                  // keys a split at least
constexpr int32_t k_at_max_split = 128;

__global__ void __launch_bounds__(k_at_threads) k_attn(attn_args a, int32_t B, int32_t n_split, float * part) {
    __shared__ float sQ[k_at_maxq * k_at_hd];
    __shared__ float sK[k_at_tile * (k_at_hd + 1)];
    __shared__ float sV[k_at_tile * k_at_hd];
    __shared__ float sS[k_at_maxq * (k_at_tile + 1)];
    __shared__ float sM[k_at_maxq], sL[k_at_maxq], sC[k_at_maxq];

    const int32_t split = static_cast<int32_t>(blockIdx.x);
    const int32_t g     = static_cast<int32_t>(blockIdx.y); // kv head
    const int32_t G     = a.n_q / a.n_kv;
    const int32_t NQ    = B * G;
    const int32_t t     = static_cast<int32_t>(threadIdx.x);
    const int32_t d     = t & (k_at_hd - 1);
    const int32_t qpar  = t / k_at_hd;

    for (int32_t idx = t; idx < NQ * k_at_hd; idx += k_at_threads) {
        const int32_t qi = idx / k_at_hd, dd = idx - qi * k_at_hd;
        const int32_t b = qi / G, h = g * G + (qi - b * G);
        sQ[idx] = a.q[static_cast<int64_t>(b) * a.ldq + static_cast<int64_t>(h) * k_at_hd + dd] * a.scale;
    }
    if (t < k_at_maxq) {
        sM[t] = -INFINITY;
        sL[t] = 0.0f;
        sC[t] = 0.0f;
    }
    float acc[k_at_qpt];
#pragma unroll
    for (int i = 0; i < k_at_qpt; ++i) {
        acc[i] = 0.0f;
    }

    const int32_t n_keys = a.hi - a.lo;
    const int32_t per    = (n_keys + n_split - 1) / n_split;
    const int32_t k_beg  = a.lo + split * per;
    const int32_t k_end  = min(a.hi, k_beg + per);
    const uint16_t * kc  = a.kc + static_cast<int64_t>(g) * a.cells * k_at_hd;
    const uint16_t * vc  = a.vc + static_cast<int64_t>(g) * a.cells * k_at_hd;
    __syncthreads();

    for (int32_t k0 = k_beg; k0 < k_end; k0 += k_at_tile) {
        const int32_t nk = min(k_at_tile, k_end - k0);
        for (int32_t idx = t; idx < k_at_tile * k_at_hd; idx += k_at_threads) {
            const int32_t kk = idx / k_at_hd, dd = idx - kk * k_at_hd;
            float         kv = 0.0f, vv = 0.0f;
            if (kk < nk) {
                const int32_t p    = k0 + kk;
                const int64_t cell = a.ring ? p % a.cells : p;
                kv                 = half_to_f32(kc[cell * k_at_hd + dd]);
                vv                 = half_to_f32(vc[cell * k_at_hd + dd]);
            }
            sK[kk * (k_at_hd + 1) + dd] = kv;
            sV[kk * k_at_hd + dd]       = vv;
        }
        __syncthreads();
        for (int32_t idx = t; idx < NQ * k_at_tile; idx += k_at_threads) {
            const int32_t qi = idx / k_at_tile, kk = idx - qi * k_at_tile;
            float         s  = -INFINITY;
            if (kk < nk) {
                const float * qr = sQ + qi * k_at_hd;
                const float * kr = sK + kk * (k_at_hd + 1);
                s                = 0.0f;
#pragma unroll 16
                for (int32_t e = 0; e < k_at_hd; ++e) {
                    s = fmaf(qr[e], kr[e], s);
                }
            }
            sS[qi * (k_at_tile + 1) + kk] = s;
        }
        __syncthreads();
        if (t < NQ) {
            float *     sr = sS + t * (k_at_tile + 1);
            const float mo = sM[t];
            float       mx = mo;
            for (int32_t kk = 0; kk < nk; ++kk) {
                mx = fmaxf(mx, sr[kk]);
            }
            const float corr = mo == -INFINITY ? 0.0f : expf(mo - mx);
            float       sum  = 0.0f;
            for (int32_t kk = 0; kk < k_at_tile; ++kk) {
                const float p = kk < nk ? expf(sr[kk] - mx) : 0.0f;
                sr[kk]        = p;
                sum += p;
            }
            sL[t] = sL[t] * corr + sum;
            sM[t] = mx;
            sC[t] = corr;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < k_at_qpt; ++i) {
            const int32_t qi = qpar + 2 * i;
            if (qi < NQ) {
                const float * sr = sS + qi * (k_at_tile + 1);
                float         v  = acc[i] * sC[qi];
#pragma unroll
                for (int32_t kk = 0; kk < k_at_tile; ++kk) {
                    v = fmaf(sr[kk], sV[kk * k_at_hd + d], v);
                }
                acc[i] = v;
            }
        }
        __syncthreads();
    }

    // part [split][g][NQ][hd + 2]: acc, m, l
    const int32_t stride = k_at_hd + 2;
    float *       pp     = part + (static_cast<int64_t>(split) * a.n_kv + g) * k_at_maxq * stride;
#pragma unroll
    for (int i = 0; i < k_at_qpt; ++i) {
        const int32_t qi = qpar + 2 * i;
        if (qi < NQ) {
            pp[qi * stride + d] = acc[i];
        }
    }
    if (t < NQ) {
        pp[t * stride + k_at_hd]     = sM[t];
        pp[t * stride + k_at_hd + 1] = sL[t];
    }
}

// one block a (query, kv head), hd threads
__global__ void __launch_bounds__(k_at_hd)
    k_attn_combine(const float * __restrict__ part, int32_t n_split, int32_t n_q, int32_t n_kv, float * out,
                   int32_t ldo) {
    const int32_t qi = static_cast<int32_t>(blockIdx.x);
    const int32_t g  = static_cast<int32_t>(blockIdx.y);
    const int32_t d  = static_cast<int32_t>(threadIdx.x);
    const int32_t G  = n_q / n_kv;
    const int32_t stride = k_at_hd + 2;
    float         M      = -INFINITY;
    for (int32_t s = 0; s < n_split; ++s) {
        const float * pp = part + ((static_cast<int64_t>(s) * n_kv + g) * k_at_maxq + qi) * stride;
        M                = fmaxf(M, pp[k_at_hd]);
    }
    float num = 0.0f, den = 0.0f;
    for (int32_t s = 0; s < n_split; ++s) {
        const float * pp = part + ((static_cast<int64_t>(s) * n_kv + g) * k_at_maxq + qi) * stride;
        const float   m  = pp[k_at_hd];
        if (m == -INFINITY) {
            continue;
        }
        const float e = expf(m - M);
        num           = fmaf(e, pp[d], num);
        den           = fmaf(e, pp[k_at_hd + 1], den);
    }
    const int32_t b = qi / G, h = g * G + (qi - b * G);
    out[static_cast<int64_t>(b) * ldo + static_cast<int64_t>(h) * k_at_hd + d] = den > 0.0f ? num / den : 0.0f;
}

// ---- Markov head ----

template <qfmt F>
__global__ void __launch_bounds__(256)
    k_markov_joint(const float * __restrict__ state, const uint8_t * __restrict__ w1, int64_t rb, int32_t rows,
                   const int32_t * __restrict__ d_prev, const float * __restrict__ hidden, const float * __restrict__ f_rnn,
                   int32_t R, int32_t D, float * __restrict__ joint) {
    const int32_t t    = static_cast<int32_t>(threadIdx.x);
    const int32_t prev = *d_prev;
    for (int32_t i = t; i < R; i += static_cast<int32_t>(blockDim.x)) {
        joint[i] = state[i];
    }
    const int32_t nsb = R >> 5;
    for (int32_t sb = t; sb < nsb; sb += static_cast<int32_t>(blockDim.x)) {
        float w[32];
        if (prev >= 0 && prev < rows) {
            dec32<F>(w1 + static_cast<int64_t>(prev) * rb, sb, w);
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                w[i] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            joint[R + 32 * sb + i] = w[i];
        }
    }
    for (int32_t i = t; i < D; i += static_cast<int32_t>(blockDim.x)) {
        joint[2 * R + i] = hidden[i];
        if (f_rnn) {
            joint[2 * R + D + i] = f_rnn[i];
        }
    }
}

__global__ void k_markov_gru(float * __restrict__ g, const float * __restrict__ b, float * __restrict__ state,
                             float * __restrict__ latent, int32_t R) {
    const int32_t r = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= R) {
        return;
    }
    const float g0   = g[r] + (b ? b[r] : 0.0f);
    const float g1   = g[R + r] + (b ? b[R + r] : 0.0f);
    const float g2   = g[2 * R + r] + (b ? b[2 * R + r] : 0.0f);
    const float gate = sigmoidf_(g0);
    const float cand = tanhf(g1);
    state[r]         = cand + gate * (state[r] - cand);
    latent[r]        = tanhf(g2);
}

constexpr int32_t k_am_threads = 256;
constexpr int32_t k_am_per     = 2048; // elements a stage-1 block at least
constexpr int32_t k_am_max     = 256;  // stage-1 blocks at most

// the better of (v, i) and (v2, i2): larger value, then the lower id; NaN loses
__device__ __forceinline__ void am_pick(float & v, int32_t & i, float v2, int32_t i2) {
    if (v2 > v || (v2 == v && i2 < i)) {
        v = v2;
        i = i2;
    }
}

__device__ __forceinline__ void am_block(float & v, int32_t & i, float * sv, int32_t * si) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   v2 = __shfl_xor_sync(0xffffffffu, v, off);
        const int32_t i2 = __shfl_xor_sync(0xffffffffu, i, off);
        am_pick(v, i, v2, i2);
    }
    if (lane == 0) {
        sv[warp] = v;
        si[warp] = i;
    }
    __syncthreads();
    if (warp == 0) {
        const int32_t nw = static_cast<int32_t>(blockDim.x >> 5);
        v                = lane < nw ? sv[lane] : -INFINITY;
        i                = lane < nw ? si[lane] : INT32_MAX;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   v2 = __shfl_xor_sync(0xffffffffu, v, off);
            const int32_t i2 = __shfl_xor_sync(0xffffffffu, i, off);
            am_pick(v, i, v2, i2);
        }
    }
}

__global__ void __launch_bounds__(k_am_threads)
    k_argmax1(const float * __restrict__ base, const float * __restrict__ bias, const float * __restrict__ bias2,
              int32_t n, float cap, float * __restrict__ part_v, int32_t * __restrict__ part_i) {
    __shared__ float   sv[32];
    __shared__ int32_t si[32];
    float              v = -INFINITY;
    int32_t            i = INT32_MAX;
    for (int32_t k = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x); k < n;
         k += static_cast<int32_t>(gridDim.x * blockDim.x)) {
        float x = base[k] + (bias ? bias[k] : 0.0f) + (bias2 ? bias2[k] : 0.0f);
        if (cap > 0.0f) {
            x = cap * tanhf(x / cap);
        }
        if (x != x) {
            x = -INFINITY;
        }
        am_pick(v, i, x, k);
    }
    am_block(v, i, sv, si);
    if (threadIdx.x == 0) {
        part_v[blockIdx.x] = v;
        part_i[blockIdx.x] = i;
    }
}

__global__ void __launch_bounds__(k_am_threads)
    k_argmax2(const float * __restrict__ part_v, const int32_t * __restrict__ part_i, int32_t n_parts,
              int32_t * __restrict__ d_tok_out, int32_t * __restrict__ d_prev) {
    __shared__ float   sv[32];
    __shared__ int32_t si[32];
    float              v = -INFINITY;
    int32_t            i = INT32_MAX;
    for (int32_t k = static_cast<int32_t>(threadIdx.x); k < n_parts; k += static_cast<int32_t>(blockDim.x)) {
        am_pick(v, i, part_v[k], part_i[k]);
    }
    am_block(v, i, sv, si);
    if (threadIdx.x == 0) {
        const int32_t tok = i == INT32_MAX ? 0 : i;
        *d_tok_out        = tok;
        if (d_prev) {
            *d_prev = tok;
        }
    }
}

__global__ void k_transpose_bf16(const float * __restrict__ src, int64_t ld, int32_t R, int32_t rows,
                                 uint16_t * __restrict__ dst) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(R) * rows) {
        return;
    }
    const int32_t k = static_cast<int32_t>(idx / rows);
    const int32_t r = static_cast<int32_t>(idx - static_cast<int64_t>(k) * rows);
    dst[static_cast<int64_t>(r) * R + k] = f32_to_bf16(src[static_cast<int64_t>(k) * ld + r]);
}

__global__ void k_fill_i32(int32_t * dst, int32_t v, int32_t n) {
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst[i] = v;
    }
}

uint32_t blocks_for(int64_t n, int32_t t) {
    return static_cast<uint32_t>((n + t - 1) / t);
}

} // namespace

bool gemv_supported(qfmt f) {
    return with_fmt(f, [](auto) {});
}

bool gemv(const qmat & w, const float * x, int32_t ldx, float * y, int32_t ldy, int32_t B, void * stream) {
    if (B <= 0 || w.rows <= 0) {
        return true;
    }
    const int32_t be = qfmt_block_elems(w.fmt);
    if (be <= 0 || w.cols % 32 != 0 || w.cols % be != 0 || B > 8) {
        return false;
    }
    cudaStream_t  st  = to_stream(stream);
    const int32_t nsb = w.cols / 32;
    return with_fmt(w.fmt, [&](auto fc) {
        constexpr qfmt F = decltype(fc)::value;
        with_nb(B, [&](auto nbc) {
            constexpr int NB = decltype(nbc)::value;
            if (nsb >= 32) {
                const uint32_t grid = blocks_for(w.rows, k_gv_warps);
                k_gemv<F, NB, 32><<<grid, k_gv_threads, 0, st>>>(w.data, w.row_bytes, w.rows, w.cols, x, ldx, y, ldy, B);
            } else {
                const uint32_t grid = blocks_for(w.rows, k_gv_warps * 4);
                k_gemv<F, NB, 8><<<grid, k_gv_threads, 0, st>>>(w.data, w.row_bytes, w.rows, w.cols, x, ldx, y, ldy, B);
            }
        });
    });
}

void mix_norm(const mix_args & a, int32_t T, int32_t D, const float * g, float eps, float * out, int32_t ldo,
              void * stream) {
    if (T <= 0) {
        return;
    }
    k_mix_norm<<<T, 256, 0, to_stream(stream)>>>(a, D, g, eps, out, ldo);
}

void rms_rows(const float * x, int32_t ldx, const float * w, float eps, float * y, int32_t ldy, int32_t B, int32_t n,
              void * stream) {
    if (B <= 0) {
        return;
    }
    k_rms_rows<<<B, 256, 0, to_stream(stream)>>>(x, ldx, w, eps, y, ldy, n);
}

void add_rows(float * x, const float * a, int32_t B, int32_t n, void * stream) {
    const int64_t total = static_cast<int64_t>(B) * n;
    if (total <= 0) {
        return;
    }
    k_add<<<blocks_for(total, 256), 256, 0, to_stream(stream)>>>(x, a, total);
}

void copy_rows(float * dst, int32_t ldd, const float * src, int32_t lds, int32_t B, int32_t n, void * stream) {
    if (B <= 0 || n <= 0) {
        return;
    }
    const dim3 grid(std::min<uint32_t>(blocks_for(n, 256), 64u), static_cast<uint32_t>(B));
    k_copy_rows<<<grid, 256, 0, to_stream(stream)>>>(dst, ldd, src, lds, n);
}

void silu_mul(float * g, const float * u, int32_t B, int32_t n, void * stream) {
    const int64_t total = static_cast<int64_t>(B) * n;
    if (total <= 0) {
        return;
    }
    k_silu_mul<<<blocks_for(total, 256), 256, 0, to_stream(stream)>>>(g, u, total);
}

void head_norm_rope(const head_args & a, int32_t B, void * stream) {
    if (B <= 0 || a.n_head <= 0) {
        return;
    }
    const dim3 grid(static_cast<uint32_t>(a.n_head), static_cast<uint32_t>(B));
    k_head_norm_rope<<<grid, a.hd, 0, to_stream(stream)>>>(a);
}

int32_t attn_splits(int32_t n_keys) {
    return std::clamp((n_keys + k_at_chunk - 1) / k_at_chunk, 1, k_at_max_split);
}

int64_t attn_part_floats(int32_t /*B*/, int32_t n_q, int32_t hd, int32_t n_split) {
    // the kernel's layout is [split][n_kv][k_at_maxq][hd + 2]; n_kv <= n_q
    return static_cast<int64_t>(n_split) * n_q * k_at_maxq * (hd + 2);
}

void attention(const attn_args & a, int32_t B, float * part, float * out, int32_t ldo, void * stream) {
    const int32_t n_keys = a.hi - a.lo;
    if (B <= 0 || n_keys <= 0) {
        return;
    }
    cudaStream_t  st      = to_stream(stream);
    const int32_t n_split = attn_splits(n_keys);
    k_attn<<<dim3(static_cast<uint32_t>(n_split), static_cast<uint32_t>(a.n_kv)), k_at_threads, 0, st>>>(a, B, n_split,
                                                                                                        part);
    const int32_t NQ = B * (a.n_q / a.n_kv);
    k_attn_combine<<<dim3(static_cast<uint32_t>(NQ), static_cast<uint32_t>(a.n_kv)), k_at_hd, 0, st>>>(
        part, n_split, a.n_q, a.n_kv, out, ldo);
}

bool markov_joint(const float * state, const qmat & w1, const int32_t * d_prev, const float * hidden,
                  const float * f_rnn, int32_t R, int32_t D, float * joint, void * stream) {
    if (w1.cols != R || R % 32 != 0 || R % std::max(1, qfmt_block_elems(w1.fmt)) != 0) {
        return false;
    }
    cudaStream_t st = to_stream(stream);
    return with_fmt(w1.fmt, [&](auto fc) {
        constexpr qfmt F = decltype(fc)::value;
        k_markov_joint<F><<<1, 256, 0, st>>>(state, w1.data, w1.row_bytes, w1.rows, d_prev, hidden, f_rnn, R, D, joint);
    });
}

void markov_gru(float * g, const float * b, float * state, float * latent, int32_t R, void * stream) {
    k_markov_gru<<<blocks_for(R, 256), 256, 0, to_stream(stream)>>>(g, b, state, latent, R);
}

int32_t argmax_parts(int32_t n) {
    return std::clamp((n + k_am_per - 1) / k_am_per, 1, k_am_max);
}

void markov_argmax(const float * base, const float * bias, const float * bias2, int32_t n, float cap, float * part_v,
                   int32_t * part_i, int32_t * d_tok_out, int32_t * d_prev, void * stream) {
    cudaStream_t  st = to_stream(stream);
    const int32_t np = argmax_parts(n);
    k_argmax1<<<np, k_am_threads, 0, st>>>(base, bias, bias2, n, cap, part_v, part_i);
    k_argmax2<<<1, k_am_threads, 0, st>>>(part_v, part_i, np, d_tok_out, d_prev);
}

void transpose_to_bf16(const float * src, int64_t ld, int32_t R, int32_t rows, uint16_t * dst, void * stream) {
    const int64_t total = static_cast<int64_t>(R) * rows;
    if (total <= 0) {
        return;
    }
    k_transpose_bf16<<<blocks_for(total, 256), 256, 0, to_stream(stream)>>>(src, ld, R, rows, dst);
}

void fill_i32(int32_t * dst, int32_t v, int32_t n, void * stream) {
    if (n <= 0) {
        return;
    }
    k_fill_i32<<<blocks_for(n, 256), 256, 0, to_stream(stream)>>>(dst, v, n);
}

} // namespace fn::inkling2::dspark_kern
