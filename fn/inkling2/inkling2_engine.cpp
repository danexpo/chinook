// Runtime of the Inkling 2 engine: the layer-visit schedule (inkling2_loop's prelude / looped core / coda, one cache
// slot a visit), prefill chunks (FP16 dequant + BLAS, tiled MoE), decode / verify graphs (B = 1..k_max_b), n-gram
// lookup drafts (--fnfl-lookup), the thinking budget, short-convolution state (committed after verification, with
// checkpoints so a shorter prefix can be resumed), the prompt-cache state blob and the server's read jobs. One slot.
// The CPU host-expert path (FNFL_INK_CPU_EXPERTS) runs the routed experts of host-resident layers on the CPU.

#include "fn/inkling2/inkling2.h"
#include "fn/inkling2/inkling2_dspark.h"
#include "fn/inkling2/inkling2_kernels.cuh"
#include "fn/inkling2/inkling2_types.h"
#include "fn/borrowed/gguf_meta.h"
#include "fn/runtime/think_budget.h"
#include "fn/runtime/penalty_host.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <random>
#include <thread>

#include <cuda_runtime.h>

#if defined(__x86_64__) || defined(__i386__)
#    include <immintrin.h>
#endif

// ================================ CPU host-expert kernels ================================
// The routed experts of the layers whose experts sit in pinned host memory (FNFL_INK_CPU_EXPERTS): each card's host
// thread copies the FFN inputs and the routing (a few KiB) to the host, its share of the CPU threads computes the
// card's (token, expert) pairs with FP32 activations (the weights decoded to ggml's dequantize_row_* values), and the
// partial sums [T, D] go back before the all-reduce. Decoders: a portable scalar one a format (the reference, mirroring
// the kernels' dec32), and AVX2 / FMA / F16C ones (runtime-detected) for the float, Q8_0, NVFP4, IQ2 / IQ3 / IQ1
// formats; the others decode scalar into a buffer and take the AVX2 dot.

namespace fn::inkling2::cpu {
namespace {

inline uint32_t ld16h(const uint8_t * p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t ld32h(const uint8_t * p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t grid64(const uint8_t * grids, int32_t off, uint32_t i) {
    uint64_t v;
    std::memcpy(&v, grids + off + 8 * static_cast<size_t>(i), 8);
    return v;
}

inline uint32_t grid32(const uint8_t * grids, int32_t off, uint32_t i) {
    uint32_t v;
    std::memcpy(&v, grids + off + 4 * static_cast<size_t>(i), 4);
    return v;
}

inline float f16_to_f32(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16;
    uint32_t       e = (h >> 10) & 0x1fu;
    uint32_t       m = h & 0x3ffu;
    uint32_t       bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else { // subnormal: normalize
            e = 113;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            bits = s | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float bf16_to_f32(uint32_t b) {
    const uint32_t u = b << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint32_t ksigns_h(uint32_t i) {
    return i | ((static_cast<uint32_t>(__builtin_popcount(i)) & 1u) << 7);
}

constexpr int8_t k_iq4nl_h[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline void scale_min_k4(int32_t j, const uint8_t * q, uint32_t & d, uint32_t & m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// the scalar decoders (the kernels' dec32, line by line)
template <qfmt F> inline void dec32_t(const uint8_t * rw, int32_t sb, const uint8_t * grids, float * w) {
    if constexpr (F == qfmt::f32) {
        std::memcpy(w, rw + static_cast<size_t>(sb) * 128, 128);
    } else if constexpr (F == qfmt::f16 || F == qfmt::bf16) {
        const uint8_t * p = rw + static_cast<size_t>(sb) * 64;
        for (int i = 0; i < 32; ++i) {
            const uint32_t h = ld16h(p + 2 * i);
            w[i]             = F == qfmt::f16 ? f16_to_f32(h) : bf16_to_f32(h);
        }
    } else if constexpr (F == qfmt::q8_0) {
        const uint8_t * b = rw + static_cast<size_t>(sb) * 34;
        const float     d = f16_to_f32(ld16h(b));
        for (int i = 0; i < 32; ++i) {
            w[i] = d * static_cast<float>(static_cast<int8_t>(b[2 + i]));
        }
    } else if constexpr (F == qfmt::q4_0 || F == qfmt::iq4_nl) {
        const uint8_t * b = rw + static_cast<size_t>(sb) * 18;
        const float     d = f16_to_f32(ld16h(b));
        for (int i = 0; i < 16; ++i) {
            const uint32_t byte = b[2 + i];
            if constexpr (F == qfmt::q4_0) {
                w[i]      = d * static_cast<float>(static_cast<int32_t>(byte & 0xFu) - 8);
                w[16 + i] = d * static_cast<float>(static_cast<int32_t>(byte >> 4) - 8);
            } else {
                w[i]      = d * static_cast<float>(k_iq4nl_h[byte & 0xFu]);
                w[16 + i] = d * static_cast<float>(k_iq4nl_h[byte >> 4]);
            }
        }
    } else if constexpr (F == qfmt::q5_0) {
        // ggml's dequantize_row_q5_0 (qh by memcpy as ggml reads it; 22-byte blocks are only 2-byte aligned)
        const uint8_t * b  = rw + static_cast<size_t>(sb) * k_q5_0_block;
        const float     d  = f16_to_f32(ld16h(b));
        const uint32_t  qh = ld32h(b + 2);
        for (int i = 0; i < 16; ++i) {
            const uint32_t byte = b[6 + i];
            const int32_t  lo   = static_cast<int32_t>((byte & 0xFu) | (((qh >> i) & 1u) << 4)) - 16;
            const int32_t  hi   = static_cast<int32_t>((byte >> 4) | (((qh >> (i + 16)) & 1u) << 4)) - 16;
            w[i]                = d * static_cast<float>(lo);
            w[16 + i]           = d * static_cast<float>(hi);
        }
    } else if constexpr (F == qfmt::q2_0) {
        const uint8_t * b = rw + static_cast<size_t>(sb >> 1) * 18;
        const float     d = f16_to_f32(ld16h(b));
        const uint8_t * q = b + 2 + 8 * (sb & 1);
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ld16h(q + 2 * i);
            for (int k = 0; k < 8; ++k) {
                w[8 * i + k] = d * static_cast<float>(static_cast<int32_t>((u >> (2 * k)) & 3u) - 1);
            }
        }
    } else if constexpr (F == qfmt::q4_k || F == qfmt::q5_k) {
        constexpr bool  q5   = F == qfmt::q5_k;
        const uint8_t * b    = rw + static_cast<size_t>(sb >> 3) * (q5 ? 176 : 144);
        const int32_t   j    = sb & 7;
        const float     d    = f16_to_f32(ld16h(b));
        const float     dmin = f16_to_f32(ld16h(b + 2));
        uint32_t        sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const float     d1 = d * static_cast<float>(sc);
        const float     m1 = dmin * static_cast<float>(m);
        const uint8_t * qs = b + (q5 ? 48 : 16) + 32 * (j >> 1);
        const int32_t   sh = (j & 1) ? 4 : 0;
        for (int l = 0; l < 32; ++l) {
            uint32_t q = (static_cast<uint32_t>(qs[l]) >> sh) & 0xFu;
            if constexpr (q5) {
                q |= ((static_cast<uint32_t>(b[16 + l]) >> j) & 1u) << 4;
            }
            w[l] = d1 * static_cast<float>(q) - m1;
        }
    } else if constexpr (F == qfmt::q6_k) {
        const uint8_t * b  = rw + static_cast<size_t>(sb >> 3) * 210;
        const int32_t   j  = sb & 7;
        const int32_t   n  = j >> 2, k = j & 3;
        const float     d  = f16_to_f32(ld16h(b + 208));
        const uint8_t * ql = b + 64 * n + 32 * (k & 1);
        const uint8_t * qh = b + 128 + 32 * n;
        const int8_t *  sc = reinterpret_cast<const int8_t *>(b + 192) + 8 * n + 2 * k;
        const float     d0 = d * static_cast<float>(sc[0]);
        const float     d1 = d * static_cast<float>(sc[1]);
        const int32_t   sl = (k >= 2) ? 4 : 0;
        for (int l = 0; l < 32; ++l) {
            const int32_t q = static_cast<int32_t>(((ql[l] >> sl) & 0xFu) | (((qh[l] >> (2 * k)) & 3u) << 4)) - 32;
            w[l]            = (l < 16 ? d0 : d1) * static_cast<float>(q);
        }
    } else if constexpr (F == qfmt::iq4_xs) {
        const uint8_t * b  = rw + static_cast<size_t>(sb >> 3) * 136;
        const int32_t   j  = sb & 7;
        const float     d  = f16_to_f32(ld16h(b));
        const uint32_t  sh = ld16h(b + 2);
        const uint32_t  ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 0xFu) | (((sh >> (2 * j)) & 3u) << 4);
        const float     dl = d * static_cast<float>(static_cast<int32_t>(ls) - 32);
        const uint8_t * qs = b + 8 + 16 * j;
        for (int i = 0; i < 16; ++i) {
            w[i]      = dl * static_cast<float>(k_iq4nl_h[qs[i] & 0xFu]);
            w[16 + i] = dl * static_cast<float>(k_iq4nl_h[qs[i] >> 4]);
        }
    } else if constexpr (F == qfmt::iq3_s || F == qfmt::iq3_xxs) {
        const int32_t j = sb & 7;
        float         db;
        uint32_t      g1[4], g2[4], s[4];
        if constexpr (F == qfmt::iq3_s) {
            const uint8_t * b  = rw + static_cast<size_t>(sb >> 3) * 110;
            const float     d  = f16_to_f32(ld16h(b));
            db                 = d * static_cast<float>(1 + 2 * ((b[106 + (j >> 1)] >> (4 * (j & 1))) & 0xF));
            const uint8_t * qs = b + 2 + 8 * j;
            const uint32_t  qh = b[66 + j];
            for (int l = 0; l < 4; ++l) {
                g1[l] = grid32(grids, k_grid_iq3s, qs[2 * l] | ((qh << (8 - 2 * l)) & 256u));
                g2[l] = grid32(grids, k_grid_iq3s, qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u));
                s[l]  = b[74 + 4 * j + l];
            }
        } else {
            const uint8_t * b   = rw + static_cast<size_t>(sb >> 3) * 98;
            const float     d   = f16_to_f32(ld16h(b));
            const uint32_t  aux = ld32h(b + 66 + 4 * j);
            db                  = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t * qs  = b + 2 + 8 * j;
            for (int l = 0; l < 4; ++l) {
                s[l]  = ksigns_h((aux >> (7 * l)) & 127u);
                g1[l] = grid32(grids, k_grid_iq3xxs, qs[2 * l]);
                g2[l] = grid32(grids, k_grid_iq3xxs, qs[2 * l + 1]);
            }
        }
        for (int l = 0; l < 4; ++l) {
            for (int k = 0; k < 4; ++k) {
                const float v1   = static_cast<float>((g1[l] >> (8 * k)) & 0xffu);
                const float v2   = static_cast<float>((g2[l] >> (8 * k)) & 0xffu);
                w[8 * l + k]     = db * ((s[l] >> k) & 1u ? -v1 : v1);
                w[8 * l + 4 + k] = db * ((s[l] >> (4 + k)) & 1u ? -v2 : v2);
            }
        }
    } else if constexpr (F == qfmt::iq2_xxs || F == qfmt::iq2_xs || F == qfmt::iq2_s) {
        constexpr int32_t bb = F == qfmt::iq2_xxs ? 66 : F == qfmt::iq2_xs ? 74 : 82;
        const uint8_t *   b  = rw + static_cast<size_t>(sb >> 3) * bb;
        const int32_t     j  = sb & 7;
        const float       d  = f16_to_f32(ld16h(b));
        uint64_t          g[4];
        uint32_t          s[4];
        float             db[2];
        if constexpr (F == qfmt::iq2_xxs) {
            const uint32_t a0 = ld32h(b + 2 + 8 * j);
            const uint32_t a1 = ld32h(b + 6 + 8 * j);
            db[0] = db[1] = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                g[l] = grid64(grids, k_grid_iq2xxs, (a0 >> (8 * l)) & 0xffu);
                s[l] = ksigns_h((a1 >> (7 * l)) & 127u);
            }
        } else if constexpr (F == qfmt::iq2_xs) {
            const uint32_t sc = b[66 + j];
            db[0]             = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
            db[1]             = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint32_t q = ld16h(b + 2 + 2 * (4 * j + l));
                g[l]             = grid64(grids, k_grid_iq2xs, q & 511u);
                s[l]             = ksigns_h(q >> 9);
            }
        } else {
            const uint32_t sc = b[74 + j];
            const uint32_t qh = b[66 + j];
            db[0]             = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
            db[1]             = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                g[l] = grid64(grids, k_grid_iq2s, b[2 + 4 * j + l] | ((qh << (8 - 2 * l)) & 0x300u));
                s[l] = b[34 + 4 * j + l];
            }
        }
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l >> 1];
            for (int k = 0; k < 8; ++k) {
                const float v = static_cast<float>(static_cast<uint32_t>(g[l] >> (8 * k)) & 0xffu);
                w[8 * l + k]  = dl * ((s[l] >> k) & 1u ? -v : v);
            }
        }
    } else if constexpr (F == qfmt::iq1_s || F == qfmt::iq1_m) {
        const int32_t j = sb & 7;
        uint32_t      idx[4];
        float         dl[4], delta[4];
        if constexpr (F == qfmt::iq1_s) {
            const uint8_t * b  = rw + static_cast<size_t>(sb >> 3) * 50;
            const float     d  = f16_to_f32(ld16h(b));
            const uint32_t  qh = ld16h(b + 34 + 2 * j);
            const float     dd = d * static_cast<float>(2 * ((qh >> 12) & 7u) + 1);
            const float     de = (qh & 0x8000u) ? -0.125f : 0.125f;
            for (int l = 0; l < 4; ++l) {
                idx[l]   = b[2 + 4 * j + l] | (((qh >> (3 * l)) & 7u) << 8);
                dl[l]    = dd;
                delta[l] = de;
            }
        } else {
            const uint8_t * b   = rw + static_cast<size_t>(sb >> 3) * 56;
            const uint32_t  s0  = ld16h(b + 48), s1 = ld16h(b + 50), s2 = ld16h(b + 52), s3 = ld16h(b + 54);
            const uint32_t  du  = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
            const float     d   = f16_to_f32(du);
            const uint32_t  sc  = ld16h(b + 48 + 2 * (j >> 1));
            const float     dl1 = d * static_cast<float>(2 * ((sc >> (6 * (j & 1))) & 7u) + 1);
            const float     dl2 = d * static_cast<float>(2 * ((sc >> (6 * (j & 1) + 3)) & 7u) + 1);
            const uint8_t * qs  = b + 4 * j;
            const uint32_t  h0  = b[32 + 2 * j], h1 = b[33 + 2 * j];
            idx[0]   = qs[0] | ((h0 << 8) & 0x700u);
            idx[1]   = qs[1] | ((h0 << 4) & 0x700u);
            idx[2]   = qs[2] | ((h1 << 8) & 0x700u);
            idx[3]   = qs[3] | ((h1 << 4) & 0x700u);
            delta[0] = (h0 & 0x08u) ? -0.125f : 0.125f;
            delta[1] = (h0 & 0x80u) ? -0.125f : 0.125f;
            delta[2] = (h1 & 0x08u) ? -0.125f : 0.125f;
            delta[3] = (h1 & 0x80u) ? -0.125f : 0.125f;
            dl[0] = dl[1] = dl1;
            dl[2] = dl[3] = dl2;
        }
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = grid64(grids, k_grid_iq1s, idx[l]);
            for (int k = 0; k < 8; ++k) {
                const float v = static_cast<float>(static_cast<int8_t>((g >> (8 * k)) & 0xffu));
                w[8 * l + k]  = dl[l] * (v + delta[l]);
            }
        }
    } else if constexpr (F == qfmt::nvfp4) {
        const uint8_t * b  = rw + static_cast<size_t>(sb >> 1) * k_nvfp4_block;
        const int32_t   h  = sb & 1;
        const float     d0 = ue4m3_to_f32(b[2 * h]);
        const float     d1 = ue4m3_to_f32(b[2 * h + 1]);
        const uint8_t * q  = b + 4 + 16 * h;
        for (int jj = 0; jj < 16; ++jj) {
            const float   d = jj < 8 ? d0 : d1;
            const int32_t o = 16 * (jj >> 3) + (jj & 7);
            w[o]            = static_cast<float>(e2m1_value(q[jj] & 0xFu)) * d;
            w[o + 8]        = static_cast<float>(e2m1_value(static_cast<uint32_t>(q[jj]) >> 4)) * d;
        }
    } else {
        for (int i = 0; i < 32; ++i) {
            w[i] = 0.0f;
        }
    }
}

template <class Fn> bool with_fmt_h(qfmt f, Fn && fn) {
    switch (f) {
        case qfmt::f32:     fn(std::integral_constant<qfmt, qfmt::f32>{}); return true;
        case qfmt::f16:     fn(std::integral_constant<qfmt, qfmt::f16>{}); return true;
        case qfmt::bf16:    fn(std::integral_constant<qfmt, qfmt::bf16>{}); return true;
        case qfmt::q4_0:    fn(std::integral_constant<qfmt, qfmt::q4_0>{}); return true;
        case qfmt::q5_0:    fn(std::integral_constant<qfmt, qfmt::q5_0>{}); return true;
        case qfmt::q8_0:    fn(std::integral_constant<qfmt, qfmt::q8_0>{}); return true;
        case qfmt::q2_0:    fn(std::integral_constant<qfmt, qfmt::q2_0>{}); return true;
        case qfmt::q4_k:    fn(std::integral_constant<qfmt, qfmt::q4_k>{}); return true;
        case qfmt::q5_k:    fn(std::integral_constant<qfmt, qfmt::q5_k>{}); return true;
        case qfmt::q6_k:    fn(std::integral_constant<qfmt, qfmt::q6_k>{}); return true;
        case qfmt::iq4_nl:  fn(std::integral_constant<qfmt, qfmt::iq4_nl>{}); return true;
        case qfmt::iq4_xs:  fn(std::integral_constant<qfmt, qfmt::iq4_xs>{}); return true;
        case qfmt::iq3_s:   fn(std::integral_constant<qfmt, qfmt::iq3_s>{}); return true;
        case qfmt::iq3_xxs: fn(std::integral_constant<qfmt, qfmt::iq3_xxs>{}); return true;
        case qfmt::iq2_xxs: fn(std::integral_constant<qfmt, qfmt::iq2_xxs>{}); return true;
        case qfmt::iq2_xs:  fn(std::integral_constant<qfmt, qfmt::iq2_xs>{}); return true;
        case qfmt::iq2_s:   fn(std::integral_constant<qfmt, qfmt::iq2_s>{}); return true;
        case qfmt::iq1_s:   fn(std::integral_constant<qfmt, qfmt::iq1_s>{}); return true;
        case qfmt::iq1_m:   fn(std::integral_constant<qfmt, qfmt::iq1_m>{}); return true;
        case qfmt::nvfp4:   fn(std::integral_constant<qfmt, qfmt::nvfp4>{}); return true;
        default:            return false;
    }
}

// NT rows of x (padded: the extra pointers repeat a real row, their sums discarded)
template <qfmt F, int NT>
void dot_scalar(const uint8_t * row, int32_t nsb, const float * const * x, float * out, const uint8_t * grids) {
    float acc[NT] = {};
    float w[32];
    for (int32_t sb = 0; sb < nsb; ++sb) {
        dec32_t<F>(row, sb, grids, w);
        for (int t = 0; t < NT; ++t) {
            const float * xp = x[t] + static_cast<size_t>(sb) * 32;
            float         s  = 0.0f;
            for (int i = 0; i < 32; ++i) {
                s += w[i] * xp[i];
            }
            acc[t] += s;
        }
    }
    for (int t = 0; t < NT; ++t) {
        out[t] = acc[t];
    }
}

#if defined(__x86_64__) || defined(__i386__)
#    define FN_INK_AVX2 __attribute__((target("avx2,fma,f16c")))

FN_INK_AVX2 inline __m256 vec8_signed(uint64_t g, uint32_t s, __m256 d) {
    const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i v   = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(g)));
    const __m256i neg = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(static_cast<int>(s)), bit), bit);
    const __m256  f   = _mm256_xor_ps(_mm256_cvtepi32_ps(v), _mm256_castsi256_ps(_mm256_slli_epi32(neg, 31)));
    return _mm256_mul_ps(f, d);
}

FN_INK_AVX2 inline __m256 vec8_delta(uint64_t g, float delta, float dl) {
    const __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(static_cast<long long>(g))));
    return _mm256_mul_ps(_mm256_set1_ps(dl), _mm256_add_ps(v, _mm256_set1_ps(delta)));
}

FN_INK_AVX2 inline __m256 vec8_i8(const uint8_t * p, __m256 d) {
    long long v;
    std::memcpy(&v, p, 8);
    return _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(v))));
}

// the 32 weights of sub-block sb as 4 vectors
template <qfmt F>
FN_INK_AVX2 inline void dec32_avx2(const uint8_t * rw, int32_t sb, const uint8_t * grids, __m256 (&w)[4]) {
    if constexpr (F == qfmt::f32) {
        const float * p = reinterpret_cast<const float *>(rw) + static_cast<size_t>(sb) * 32;
        for (int i = 0; i < 4; ++i) {
            w[i] = _mm256_loadu_ps(p + 8 * i);
        }
    } else if constexpr (F == qfmt::f16) {
        const uint8_t * p = rw + static_cast<size_t>(sb) * 64;
        for (int i = 0; i < 4; ++i) {
            w[i] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 16 * i)));
        }
    } else if constexpr (F == qfmt::bf16) {
        const uint8_t * p = rw + static_cast<size_t>(sb) * 64;
        for (int i = 0; i < 4; ++i) {
            const __m256i u = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 16 * i)));
            w[i]            = _mm256_castsi256_ps(_mm256_slli_epi32(u, 16));
        }
    } else if constexpr (F == qfmt::q8_0) {
        const uint8_t * b = rw + static_cast<size_t>(sb) * 34;
        const __m256    d = _mm256_set1_ps(f16_to_f32(ld16h(b)));
        for (int i = 0; i < 4; ++i) {
            w[i] = vec8_i8(b + 2 + 8 * i, d);
        }
    } else if constexpr (F == qfmt::nvfp4) {
        const uint8_t * b   = rw + static_cast<size_t>(sb >> 1) * k_nvfp4_block;
        const int32_t   h   = sb & 1;
        const __m256    d0  = _mm256_set1_ps(ue4m3_to_f32(b[2 * h]));
        const __m256    d1  = _mm256_set1_ps(ue4m3_to_f32(b[2 * h + 1]));
        const __m128i   lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
        const __m128i   m4  = _mm_set1_epi8(0x0f);
        const __m128i   q   = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 4 + 16 * h));
        const __m128i   lo  = _mm_shuffle_epi8(lut, _mm_and_si128(q, m4));
        const __m128i   hi  = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
        w[0] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), d0);
        w[1] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), d0);
        w[2] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), d1);
        w[3] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), d1);
    } else if constexpr (F == qfmt::iq2_xxs || F == qfmt::iq2_xs || F == qfmt::iq2_s) {
        constexpr int32_t bb = F == qfmt::iq2_xxs ? 66 : F == qfmt::iq2_xs ? 74 : 82;
        const uint8_t *   b  = rw + static_cast<size_t>(sb >> 3) * bb;
        const int32_t     j  = sb & 7;
        const float       d  = f16_to_f32(ld16h(b));
        if constexpr (F == qfmt::iq2_xxs) {
            const uint32_t a0 = ld32h(b + 2 + 8 * j);
            const uint32_t a1 = ld32h(b + 6 + 8 * j);
            const __m256   db = _mm256_set1_ps(d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f);
            for (int l = 0; l < 4; ++l) {
                w[l] = vec8_signed(grid64(grids, k_grid_iq2xxs, (a0 >> (8 * l)) & 0xffu),
                                   ksigns_h((a1 >> (7 * l)) & 127u), db);
            }
        } else if constexpr (F == qfmt::iq2_xs) {
            const uint32_t sc    = b[66 + j];
            const __m256   db[2] = {_mm256_set1_ps(d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f),
                                    _mm256_set1_ps(d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f)};
            for (int l = 0; l < 4; ++l) {
                const uint32_t q = ld16h(b + 2 + 2 * (4 * j + l));
                w[l]             = vec8_signed(grid64(grids, k_grid_iq2xs, q & 511u), ksigns_h(q >> 9), db[l >> 1]);
            }
        } else {
            const uint32_t sc    = b[74 + j];
            const uint32_t qh    = b[66 + j];
            const __m256   db[2] = {_mm256_set1_ps(d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f),
                                    _mm256_set1_ps(d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f)};
            for (int l = 0; l < 4; ++l) {
                w[l] = vec8_signed(grid64(grids, k_grid_iq2s, b[2 + 4 * j + l] | ((qh << (8 - 2 * l)) & 0x300u)),
                                   b[34 + 4 * j + l], db[l >> 1]);
            }
        }
    } else if constexpr (F == qfmt::iq3_s || F == qfmt::iq3_xxs) {
        const int32_t j = sb & 7;
        if constexpr (F == qfmt::iq3_s) {
            const uint8_t * b  = rw + static_cast<size_t>(sb >> 3) * 110;
            const float     d  = f16_to_f32(ld16h(b));
            const __m256    db = _mm256_set1_ps(d * static_cast<float>(1 + 2 * ((b[106 + (j >> 1)] >> (4 * (j & 1))) & 0xF)));
            const uint8_t * qs = b + 2 + 8 * j;
            const uint32_t  qh = b[66 + j];
            for (int l = 0; l < 4; ++l) {
                const uint64_t g1 = grid32(grids, k_grid_iq3s, qs[2 * l] | ((qh << (8 - 2 * l)) & 256u));
                const uint64_t g2 = grid32(grids, k_grid_iq3s, qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u));
                w[l]              = vec8_signed(g1 | (g2 << 32), b[74 + 4 * j + l], db);
            }
        } else {
            const uint8_t * b   = rw + static_cast<size_t>(sb >> 3) * 98;
            const float     d   = f16_to_f32(ld16h(b));
            const uint32_t  aux = ld32h(b + 66 + 4 * j);
            const __m256    db  = _mm256_set1_ps(d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f);
            const uint8_t * qs  = b + 2 + 8 * j;
            for (int l = 0; l < 4; ++l) {
                const uint64_t g1 = grid32(grids, k_grid_iq3xxs, qs[2 * l]);
                const uint64_t g2 = grid32(grids, k_grid_iq3xxs, qs[2 * l + 1]);
                w[l]              = vec8_signed(g1 | (g2 << 32), ksigns_h((aux >> (7 * l)) & 127u), db);
            }
        }
    } else if constexpr (F == qfmt::iq1_s) {
        const int32_t   j  = sb & 7;
        const uint8_t * b  = rw + static_cast<size_t>(sb >> 3) * 50;
        const float     d  = f16_to_f32(ld16h(b));
        const uint32_t  qh = ld16h(b + 34 + 2 * j);
        const float     dd = d * static_cast<float>(2 * ((qh >> 12) & 7u) + 1);
        const float     de = (qh & 0x8000u) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; ++l) {
            w[l] = vec8_delta(grid64(grids, k_grid_iq1s, b[2 + 4 * j + l] | (((qh >> (3 * l)) & 7u) << 8)), de, dd);
        }
    } else {
        alignas(32) float buf[32];
        dec32_t<F>(rw, sb, grids, buf);
        for (int i = 0; i < 4; ++i) {
            w[i] = _mm256_load_ps(buf + 8 * i);
        }
    }
}

FN_INK_AVX2 inline float hsum8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}

// one decode of each sub-block for NT rows of x; independent FMA chains (4 for one row, 2 for two)
template <qfmt F, int NT>
FN_INK_AVX2 void dot_avx2(const uint8_t * row, int32_t nsb, const float * const * x, float * out,
                          const uint8_t * grids) {
    constexpr int NA = NT == 1 ? 4 : (NT == 2 ? 2 : 1);
    __m256        acc[NT][NA];
    for (int t = 0; t < NT; ++t) {
        for (int a = 0; a < NA; ++a) {
            acc[t][a] = _mm256_setzero_ps();
        }
    }
    for (int32_t sb = 0; sb < nsb; ++sb) {
        __m256 w[4];
        dec32_avx2<F>(row, sb, grids, w);
        for (int t = 0; t < NT; ++t) {
            const float * xp = x[t] + static_cast<size_t>(sb) * 32;
            for (int i = 0; i < 4; ++i) {
                acc[t][i % NA] = _mm256_fmadd_ps(w[i], _mm256_loadu_ps(xp + 8 * i), acc[t][i % NA]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m256 s = acc[t][0];
        for (int a = 1; a < NA; ++a) {
            s = _mm256_add_ps(s, acc[t][a]);
        }
        out[t] = hsum8(s);
    }
}

bool detect_avx2() {
    if (const char * e = std::getenv("FNFL_INK_CPU_AVX2")) {
        if (std::atoi(e) == 0) {
            return false;
        }
    }
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
#else
bool detect_avx2() {
    return false;
}
#endif

template <int NT>
void dot_nt(qfmt f, const uint8_t * row, int32_t nsb, const float * const * x, float * out, const uint8_t * grids,
            bool avx2) {
    with_fmt_h(f, [&](auto fc) {
        constexpr qfmt F = decltype(fc)::value;
#if defined(__x86_64__) || defined(__i386__)
        if (avx2) {
            dot_avx2<F, NT>(row, nsb, x, out, grids);
            return;
        }
#endif
        (void) avx2;
        dot_scalar<F, NT>(row, nsb, x, out, grids);
    });
}

} // namespace

bool has_avx2() {
    static const bool v = detect_avx2();
    return v;
}

void dec32(qfmt f, const uint8_t * row, int32_t sb, const uint8_t * grids, float * w) {
    if (!with_fmt_h(f, [&](auto fc) { dec32_t<decltype(fc)::value>(row, sb, grids, w); })) {
        std::memset(w, 0, 32 * sizeof(float));
    }
}

void row_dot(qfmt f, const uint8_t * row, int32_t K, const float * const * x, int32_t nt, float * out,
             const uint8_t * grids, bool use_avx2) {
    const bool    avx2 = use_avx2 && has_avx2();
    const int32_t nsb  = K >> 5;
    for (int32_t t0 = 0; t0 < nt; t0 += k_max_b) {
        const int32_t n = std::min<int32_t>(k_max_b, nt - t0);
        const int32_t nb = n <= 1 ? 1 : (n <= 2 ? 2 : (n <= 4 ? 4 : 8));
        const float * xs[k_max_b];
        float         o[k_max_b];
        for (int32_t t = 0; t < nb; ++t) {
            xs[t] = x[t0 + std::min(t, n - 1)];
        }
        switch (nb) {
            case 1:  dot_nt<1>(f, row, nsb, xs, o, grids, avx2); break;
            case 2:  dot_nt<2>(f, row, nsb, xs, o, grids, avx2); break;
            case 4:  dot_nt<4>(f, row, nsb, xs, o, grids, avx2); break;
            default: dot_nt<8>(f, row, nsb, xs, o, grids, avx2); break;
        }
        for (int32_t t = 0; t < n; ++t) {
            out[t0 + t] = o[t];
        }
    }
}

} // namespace fn::inkling2::cpu

namespace fn::inkling2 {
namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

// one host thread a card, so the two cards' P2P kernels are launched together
struct tp_pool {
    int32_t                      n = 1;
    std::vector<std::thread>     threads;
    std::mutex                   mu;
    std::condition_variable      cv_go, cv_done;
    std::function<void(int32_t)> task;
    uint64_t                     gen  = 0;
    int32_t                      rem  = 0;
    bool                         stop = false;

    void init(int32_t n_cards, const int32_t * devices) {
        n = n_cards;
        if (n <= 1) {
            return;
        }
        for (int32_t c = 0; c < n; ++c) {
            const int32_t dev = devices[c];
            threads.emplace_back([this, c, dev]() {
                (void) cudaSetDevice(dev);
                uint64_t my_gen = 0;
                for (;;) {
                    std::function<void(int32_t)> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) {
                            return;
                        }
                        my_gen = gen;
                        fn     = task;
                    }
                    fn(c);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--rem == 0) {
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    void run(const std::function<void(int32_t)> & fn) {
        if (n <= 1) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            task = fn;
            rem  = n;
            ++gen;
        }
        cv_go.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return rem == 0; });
    }

    void shutdown() {
        if (threads.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_go.notify_all();
        for (auto & t : threads) {
            if (t.joinable()) {
                t.join();
            }
        }
        threads.clear();
    }

    ~tp_pool() { shutdown(); }
};

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// a card's CPU workers for the host-expert path: run(n, fn) calls fn(0 .. n) on the workers and the caller (tasks
// claimed from an atomic counter), returning when all are done. Workers spin briefly between runs (a layer's runs
// come back to back), then sleep
struct cpu_pool {
    std::vector<std::thread>             threads;
    std::mutex                           mu;
    std::condition_variable              cv;
    std::atomic<uint64_t>                gen{0};
    std::atomic<int32_t>                 next{0};
    std::atomic<int32_t>                 busy{0};
    std::atomic<bool>                    stop{false};
    int32_t                              n_tasks = 0;
    const std::function<void(int32_t)> * fn      = nullptr;

    explicit cpu_pool(int32_t n_threads) {
        for (int32_t i = 1; i < n_threads; ++i) {
            threads.emplace_back([this]() { worker(); });
        }
    }

    cpu_pool(const cpu_pool &)             = delete;
    cpu_pool & operator=(const cpu_pool &) = delete;

    ~cpu_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop.store(true);
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    int32_t size() const { return static_cast<int32_t>(threads.size()) + 1; }

    void work() {
        for (;;) {
            const int32_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_tasks) {
                return;
            }
            (*fn)(i);
        }
    }

    void worker() {
        uint64_t seen = 0;
        for (;;) {
            uint64_t g     = gen.load(std::memory_order_acquire);
            int32_t  spins = 0;
            while (g == seen && !stop.load(std::memory_order_relaxed)) {
                if (++spins < 8192) {
                    cpu_relax();
                } else {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&]() { return gen.load(std::memory_order_acquire) != seen || stop.load(); });
                }
                g = gen.load(std::memory_order_acquire);
            }
            if (stop.load()) {
                return;
            }
            seen = g;
            work();
            busy.fetch_sub(1, std::memory_order_release);
        }
    }

    void run(int32_t n, const std::function<void(int32_t)> & f) {
        if (threads.empty() || n <= 1) {
            for (int32_t i = 0; i < n; ++i) {
                f(i);
            }
            return;
        }
        fn      = &f;
        n_tasks = n;
        next.store(0, std::memory_order_relaxed);
        busy.store(static_cast<int32_t>(threads.size()), std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        work();
        while (busy.load(std::memory_order_acquire) != 0) {
            cpu_relax();
        }
    }
};

float situ_h(float g, float u, float beta, float lb) {
    const float act = beta * std::tanh(g / beta) * (1.0f / (1.0f + std::exp(-g)));
    const float up  = lb > 0.0f ? lb * std::tanh(u / lb) : u;
    return act * up;
}

// the CPU host-expert state of a card: pinned staging and scratch
struct cpu_card {
    std::unique_ptr<cpu_pool> pool;
    float *                   h_x    = nullptr; // [max_t, D] the normed FFN inputs
    int32_t *                 h_e    = nullptr; // [max_t * top_k]
    float *                   h_w    = nullptr;
    float *                   h_part = nullptr; // [max_t, D]
    std::vector<float>        hbuf;             // [pairs, n_ff]
    std::vector<float>        ybuf;             // [pairs, D]
    std::vector<int32_t>      order;
    struct chunk {
        int32_t e = 0;
        int32_t n = 0;
        int32_t p[k_max_b] = {};
    };
    std::vector<chunk> chunks;
    double             ms = 0.0; // CPU expert time (profile)
};

struct prob_entry {
    int32_t id;
    float   p;
};

// the request's sampler over the (soft-capped) logits: greedy at temperature 0, else top-k, softmax, min-p, top-p
int32_t sample_from_logits(const float * logits, int32_t V, const fnfl_sampling & s, std::mt19937_64 & rng) {
    if (s.temperature <= 0.0f) {
        int32_t best = 0;
        float   bv   = logits[0];
        for (int32_t i = 1; i < V; ++i) {
            if (logits[i] > bv) {
                bv   = logits[i];
                best = i;
            }
        }
        return best;
    }
    const int32_t           k = (s.top_k > 0 && s.top_k < V) ? s.top_k : std::min(V, 256);
    std::vector<prob_entry> cand(static_cast<size_t>(V));
    for (int32_t i = 0; i < V; ++i) {
        cand[static_cast<size_t>(i)] = {i, logits[i]};
    }
    auto gt = [](const prob_entry & a, const prob_entry & b) { return a.p > b.p || (a.p == b.p && a.id < b.id); };
    std::nth_element(cand.begin(), cand.begin() + (k - 1), cand.end(), gt);
    cand.resize(static_cast<size_t>(k));
    std::sort(cand.begin(), cand.end(), gt);
    const float max_l = cand[0].p;
    const float inv_t = 1.0f / s.temperature;
    double      sum   = 0.0;
    for (auto & e : cand) {
        e.p = std::exp((e.p - max_l) * inv_t);
        sum += e.p;
    }
    for (auto & e : cand) {
        e.p = static_cast<float>(e.p / sum);
    }
    if (s.min_p > 0.0f && cand.size() > 1) {
        const float thresh = cand[0].p * s.min_p;
        size_t      keep   = 1;
        while (keep < cand.size() && cand[keep].p >= thresh) {
            ++keep;
        }
        cand.resize(keep);
    }
    if (s.top_p > 0.0f && s.top_p < 1.0f && cand.size() > 1) {
        float  cum  = 0.0f;
        size_t keep = 0;
        while (keep < cand.size()) {
            cum += cand[keep].p;
            ++keep;
            if (cum >= s.top_p) {
                break;
            }
        }
        cand.resize(std::max<size_t>(1, keep));
    }
    double rsum = 0.0;
    for (const auto & e : cand) {
        rsum += e.p;
    }
    std::uniform_real_distribution<double> dist(0.0, rsum);
    double                                 u = dist(rng);
    for (const auto & e : cand) {
        u -= e.p;
        if (u <= 0.0) {
            return e.id;
        }
    }
    return cand.back().id;
}

constexpr uint32_t k_blob_magic   = 0x49324b56u; // "I2KV"
constexpr uint32_t k_blob_version = 1u;

struct blob_header {
    uint32_t magic     = k_blob_magic;
    uint32_t version   = k_blob_version;
    int32_t  n_cards   = 0;
    int32_t  n_slot    = 0;
    int32_t  pos       = 0; // the tokens the blob holds
    int32_t  ring_lo   = 0;
    int32_t  swa_cells = 0;
    int32_t  n_embd    = 0;
    int32_t  conv_ch   = 0;
    int32_t  n_conv    = 0;
};

// one layer visit of the forward pass
struct visit {
    int32_t              slot  = 0;  // the cache slot (KV, conv state)
    int32_t              phys  = 0;  // the weights
    int32_t              ip    = 0;  // the layer index of the block rule
    int32_t              pass  = 0;
    std::vector<int32_t> blocks;     // the block buffers before the layer
    int32_t              push  = -1; // ip % block_size == 0: the buffer the layer input is pushed to
    bool                 save_prelude = false; // copy cur to the prelude buffer first (the first core visit)
    bool                 restart      = false; // a pass > 0 starts: bank_out = cur, cur = prelude
    std::vector<int32_t> bank;                 // pass > 0: the previous pass's blocks after its first
    bool                 msgs = false;
};

int32_t nb_for(int32_t B) {
    return B <= 1 ? 1 : (B <= 2 ? 2 : (B <= 4 ? 4 : 8));
}

// a boolean switch from the environment: -1 unset, 0 (0 / off / false / no), 1 (anything else)
int32_t env_switch(const char * name) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') {
        return -1;
    }
    const std::string s = v;
    return s == "0" || s == "off" || s == "false" || s == "no" ? 0 : 1;
}

// bytes of a card's Q8_1 scratch (kern::q8_buf): the widest of the dense GEMVs' (k_gemv_jobs distinct x of k_max_b
// rows, the widest dense K) and the decode MoE's (x [k_max_b, D], then h [k_max_b * top_k, n_ff]); 256-byte slots
int64_t q8_scratch_bytes(const hparams & hp, const card_ctx & cc) {
    auto    al = [](int64_t b) { return (b + 255) & ~static_cast<int64_t>(255); };
    int32_t kd = std::max(hp.n_embd, cc.lm_head.cols);
    for (const auto & lw : cc.layers) {
        for (const qmat * m : {&lw.wq, &lw.wk, &lw.wv, &lw.wgate, &lw.wrel, &lw.wsink, &lw.wo, &lw.k_dyn, &lw.v_dyn,
                               &lw.gate_inp}) {
            kd = std::max(kd, m->cols);
        }
        for (const auto & c : lw.ctrl) {
            kd = std::max({kd, c.down.cols, c.gain.cols, c.forget.cols});
        }
    }
    kd                  = (kd + 31) & ~31;
    const int32_t nff   = (hp.n_ff_exp + 31) & ~31;
    const int64_t dense = kern::k_gemv_jobs * al(kern::q8_bytes(k_max_b, kd));
    const int64_t moe   = al(kern::q8_bytes(k_max_b, (hp.n_embd + 31) & ~31)) +
                        al(kern::q8_bytes(k_max_b * std::max(1, hp.n_expert_used), nff));
    return std::max(dense, moe);
}

// The adaptive DSpark draft depth (--fnfl-adaptive-d 1 or FNFL_INK_ADAPTIVE_D=1): a throughput-aware hysteresis over
// closed DSpark steps. It keeps per depth n the EMA wall (ms) of a step drafting n rows (draft + verify) and per draft
// position j the EMA of P(accepted >= j) (sampled up to the rows drafted); tokens(n) = 1 + sum_{j <= n} reach[j],
// throughput(n) = tokens(n) / wall(n). Down one when two steps in a row accept nothing or the shallower depth's
// throughput beats the current one by the margin; up one after two full-block steps in a row unless a fresh reading of
// the deeper depth says it loses (a reading older than k_stale steps is probed again). A change waits k_cool steps. An
// unmeasured wall extrapolates the measured row cost (k_row_guess of the wall before two depths are measured), an
// unmeasured reach the last measured ratio. Off: depth() is the fixed spec_d, observe() does nothing.
struct adapt_depth {
    static constexpr double  k_w         = 0.125; // EMA weight: a ~8-step memory (fast to react)
    static constexpr double  k_margin    = 0.03;  // the throughput hysteresis band
    static constexpr double  k_row_guess = 0.08;  // a draft row's wall share before two depths are measured
    static constexpr int32_t k_cool      = 3;     // decided steps between changes
    static constexpr int32_t k_stale     = 64;    // steps after which a depth's reading is re-probed
    static constexpr int32_t k_n         = k_max_b; // depths 1 .. k_max_b - 1

    bool    on = false;
    int32_t lo = 1, hi = 1, start = 1, d = 1;
    int32_t full_run = 0, zero_run = 0, cool = 0;
    int64_t obs           = 0;
    double  reach[k_n]    = {};
    double  wall[k_n]     = {};
    int64_t wall_obs[k_n] = {};
    // statistics (kept across resets)
    int64_t hist[k_n] = {};
    int64_t ups = 0, downs = 0;

    void arm(int32_t lo_, int32_t hi_, int32_t start_) {
        on    = true;
        lo    = std::max(1, lo_);
        hi    = std::max(lo, std::min(k_n - 1, hi_));
        start = std::max(lo, std::min(hi, start_));
        reset();
    }

    // a new conversation / prefill: the start depth, no readings
    void reset() {
        d        = start;
        full_run = 0;
        zero_run = 0;
        cool     = 0;
        obs      = 0;
        for (int32_t j = 0; j < k_n; ++j) {
            reach[j]    = -1.0;
            wall[j]     = -1.0;
            wall_obs[j] = 0;
        }
    }

    int32_t depth(int32_t fixed) const { return on ? d : fixed; }

    double tokens(int32_t n) const {
        double t = 1.0, r1 = 1.0, r2 = 1.0; // r1: reach[j - 1], r2: reach[j - 2] (reach[0] = 1)
        for (int32_t j = 1; j <= n; ++j) {
            const double r = reach[j] >= 0.0 ? reach[j] : (r2 > 1e-9 ? std::min(1.0, r1 * r1 / r2) : 0.0);
            t += r;
            r2 = r1;
            r1 = r;
        }
        return t;
    }

    // the wall of one more draft row: the slope between the measured depths furthest apart
    double row_ms() const {
        int32_t a = -1, b = -1;
        for (int32_t n = 1; n < k_n; ++n) {
            if (wall[n] >= 0.0) {
                a = a < 0 ? n : a;
                b = n;
            }
        }
        if (a >= 0 && b > a) {
            return std::max(0.0, (wall[b] - wall[a]) / static_cast<double>(b - a));
        }
        return a >= 0 ? k_row_guess * wall[a] : 0.0;
    }

    double tput(int32_t n) const {
        const double w = wall[n] >= 0.0 ? wall[n] : wall[d] + static_cast<double>(n - d) * row_ms();
        return w > 1e-6 ? tokens(n) / w : 0.0;
    }

    // one closed DSpark step: n rows drafted (the depth asked, fewer near the context or budget end), acc accepted by
    // the verify, the step's wall ms
    void observe(int32_t n, int32_t acc, double ms) {
        if (!on || n <= 0 || n >= k_n) {
            return;
        }
        ++obs;
        ++hist[n];
        for (int32_t j = 1; j <= n; ++j) {
            const double r = acc >= j ? 1.0 : 0.0;
            reach[j]        = reach[j] < 0.0 ? r : reach[j] + k_w * (r - reach[j]);
        }
        wall[n]     = wall[n] < 0.0 ? ms : wall[n] + k_w * (ms - wall[n]);
        wall_obs[n] = obs;
        if (n != d) {
            return; // a capped step: sampled, no decision
        }
        full_run = acc >= n ? full_run + 1 : 0;
        zero_run = acc <= 0 ? zero_run + 1 : 0;
        if (cool > 0) {
            --cool;
            return;
        }
        const double t_cur = tput(d);
        int32_t      nd    = d;
        if (d > lo && (zero_run >= 2 || tput(d - 1) > t_cur * (1.0 + k_margin))) {
            nd = d - 1;
        } else if (d < hi && full_run >= 2) {
            const bool fresh = wall[d + 1] >= 0.0 && obs - wall_obs[d + 1] <= k_stale;
            if (!fresh || tput(d + 1) >= t_cur * (1.0 - k_margin)) {
                nd = d + 1;
            }
        }
        if (nd == d) {
            return;
        }
        (nd > d ? ups : downs) += 1;
        d        = nd;
        cool     = k_cool;
        full_run = 0;
        zero_run = 0;
    }
};

} // namespace

static_assert(k_max_b <= static_cast<int32_t>(sizeof(fnfl_step_result::tokens) / sizeof(int32_t)),
              "k_max_b: verify rows past fnfl_step_result::tokens");

struct engine::impl {
    hparams               hp;
    load_result           lr;
    int32_t               n_cards   = 1;
    int32_t               n_ctx     = 0;
    int32_t               lookup_n  = 0;
    int32_t               look_max  = k_max_b - 1;
    int32_t               spec_d    = 2;
    bool                  look_full = false;
    bool                  use_graph = true;
    bool                  has_ring  = false;
    std::vector<int32_t>  eog_ids;
    std::vector<card_ctx> cards;
    std::vector<visit>    sched;
    std::vector<int32_t>  final_blocks;
    tp_pool               pool;
    std::string           last_err;

    // the CPU host-expert path (empty: off)
    std::vector<cpu_card> cpuc;
    std::vector<uint8_t>  grids_h;      // the host grid tables
    int32_t               cpu_max_t = 32; // rows a CPU MoE takes (decode / verify always); more: the mapped kernels
    int32_t               cpu_threads = 0;

    // the slot
    fnfl_sampling        samp;
    std::mt19937_64      rng{0};
    fn::think::tracker   think;
    std::vector<int32_t> tokens;
    int32_t              pos         = 0;  // the KV's tokens
    int32_t              cpos        = 0;  // the position the conv state is at (== pos unless truncated)
    int32_t              uncommitted = 0;  // rows of the last step's conv inputs not yet committed
    int32_t              pending     = -1;
    bool                 bootstrap   = false;
    int32_t              ring_lo     = 0;
    int32_t              budget      = 0;

    // conv-state checkpoints (device ring of n_ckpt)
    struct ckpt {
        int32_t pos = 0;
        int32_t idx = 0;
    };
    std::vector<ckpt> ckpts;
    int32_t           ck_next = 0;
    int32_t           ck_last = 0;

    struct read_state {
        bool                 active = false;
        bool                 cancel = false;
        std::vector<int32_t> full;
        int32_t              from = 0, done = 0, total = 0, chunks = 0, chunks_done = 0, steps = 0;
        double               service_ms = 0.0, longest_ms = 0.0;
        clk::time_point      t0;
    } rj;

    bool    prof     = std::getenv("FNFL_INK_PROFILE") != nullptr && std::atoi(std::getenv("FNFL_INK_PROFILE")) != 0;
    int64_t st_steps = 0, st_tokens = 0, st_look_prop = 0, st_look_acc = 0;
    int64_t st_dspark_prop = 0, st_dspark_acc = 0;
    double  pr_gpu_ms = 0.0, pr_host_ms = 0.0;
    double  pr_ds_emb_ms = 0.0, pr_ds_fwd_ms = 0.0, pr_ds_lm_ms = 0.0, pr_ds_mk_ms = 0.0;
    double  pr_verify_ms = 0.0, pr_ingest_ms = 0.0;

    // optional DSpark drafter on GPU 0 (dflash or inkling2-mtp GGUF via -md / auto sibling)
    dspark_drafter       dspark;
    bool                 has_dspark   = false;
    int32_t              dspark_max_d = 0;
    adapt_depth          adapt;           // the adaptive DSpark depth (off: spec_d)

    // the LRU device cache of host experts (any card's cache on; decode refills it, eager launches)
    bool xc_on = false;
    std::vector<int32_t> tap_slot_of_visit; // [n_visits + 1] -> tap index in [0..n_taps) or -1
    float *              d_taps[k_dspark_max_taps] = {};

    void free_dspark() {
        if (!cards.empty()) {
            (void) cudaSetDevice(cards[0].device);
            if (cards[0].stream != nullptr) {
                (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cards[0].stream));
            }
        }
        for (int32_t i = 0; i < k_dspark_max_taps; ++i) {
            if (d_taps[i] != nullptr) {
                (void) cudaFree(d_taps[i]);
                d_taps[i] = nullptr;
            }
        }
        dspark.unload();
        has_dspark = false;
        dspark_max_d = 0;
        tap_slot_of_visit.clear();
    }

    bool is_eog(int32_t tok) const { return std::find(eog_ids.begin(), eog_ids.end(), tok) != eog_ids.end(); }

    const p2p_card * p2p_of(const card_ctx & cc) const { return n_cards == 2 ? &cc.p2p : nullptr; }

    // ---- the schedule ----
    void build_schedule() {
        sched.clear();
        std::vector<int32_t> blocks;
        int32_t              nbuf = 0;
        auto add = [&](int32_t slot, int32_t phys, int32_t ip, int32_t pass) -> visit & {
            visit v;
            v.slot   = slot;
            v.phys   = phys;
            v.ip     = ip;
            v.pass   = pass;
            v.blocks = blocks;
            if (ip % hp.block_size == 0) {
                v.push = nbuf++;
                blocks.push_back(v.push);
            }
            sched.push_back(v);
            return sched.back();
        };
        if (!hp.loop) {
            for (int32_t il = 0; il < hp.n_layer; ++il) {
                add(il, il, il, 0);
            }
        } else {
            const int32_t s = hp.loop_start, e = hp.loop_end;
            for (int32_t il = 0; il < s; ++il) {
                add(il, il, il, 0);
            }
            const std::vector<int32_t> prelude_blocks = blocks;
            for (int32_t pass = 0; pass < hp.loop_count; ++pass) {
                std::vector<int32_t> bank;
                if (pass > 0) {
                    bank.assign(blocks.begin() + static_cast<std::ptrdiff_t>(prelude_blocks.size()) + 1, blocks.end());
                    blocks = prelude_blocks;
                }
                for (int32_t ip = s; ip < e; ++ip) {
                    const int32_t slot = pass == 0 ? ip : hp.n_layer + (pass - 1) * (e - s) + (ip - s);
                    const bool    first = ip == s;
                    // the copies happen before the layer's block bookkeeping (add() reads blocks after the reset)
                    visit & v = add(slot, ip, ip, pass);
                    v.save_prelude = pass == 0 && first;
                    v.restart      = pass > 0 && first;
                    if (pass > 0) {
                        v.msgs = true;
                        v.bank = bank;
                    }
                }
            }
            for (int32_t il = e; il < hp.n_layer; ++il) {
                add(il, il, il, 0);
            }
        }
        final_blocks = blocks;
    }

    float * blk_buf(const card_ctx & cc, int32_t i) const {
        return cc.blk + static_cast<size_t>(i) * k_prefill_chunk * hp.n_embd;
    }

    kern::gemm_scratch scratch(const card_ctx & cc) const {
        kern::gemm_scratch s;
        s.blas        = cc.blas;
        s.w_f16       = cc.w_f16;
        s.w_f16_elems = cc.w_f16_elems;
        s.a_f16       = cc.a_f16;
        s.a_scale     = cc.a_scale;
        s.q8          = q8_of(cc);
        return s;
    }

    // the card's Q8_1 scratch of the dp4a decode GEMVs ({}: FNFL_INK_DP4A=0, the exact F32 GEMVs)
    static kern::q8_buf q8_of(const card_ctx & cc) {
        kern::q8_buf q;
        q.p     = cc.xq8;
        q.bytes = cc.xq8_bytes;
        return q;
    }

    // out = control(cur, msg) with controller j of layer lw (T rows)
    void control(card_ctx & cc, const layer_weights & lw, int32_t j, const float * cur, const float * msg, float * out,
                 int32_t T) {
        void *                   st = cc.stream;
        const int32_t            D  = hp.n_embd;
        const kern::gemm_scratch gs = scratch(cc);
        kern::ctrl_prep(cur, msg, cc.g2, T, D, st);
        kern::matmul(gs, lw.ctrl[j].down, cc.g2, 2 * D, cc.cdown, hp.gate_rank, T, cc.grids, st);
        if (T <= k_max_b) {
            const kern::gemv_job jobs[2] = {{&lw.ctrl[j].gain, cc.cdown, cc.cgain, D},
                                            {&lw.ctrl[j].forget, cc.cdown, cc.cforget, D}};
            kern::gemv_multi(jobs, 2, hp.gate_rank, T, cc.grids, st, q8_of(cc));
        } else {
            kern::matmul(gs, lw.ctrl[j].gain, cc.cdown, hp.gate_rank, cc.cgain, D, T, cc.grids, st);
            kern::matmul(gs, lw.ctrl[j].forget, cc.cdown, hp.gate_rank, cc.cforget, D, T, cc.grids, st);
        }
        kern::ctrl_apply(cur, msg, cc.cgain, cc.cforget, out, T, D, st);
    }

    // norm_outs: also the RMSNorm of each output with norm_ws (the bitwise rms_rows result, one launch)
    void mix_into(card_ctx & cc, const std::vector<int32_t> & blocks, const float * last, const float * query,
                  int32_t nq, float * const * outs, int32_t T, size_t row_off, float * const * norm_outs = nullptr,
                  const float * const * norm_ws = nullptr) {
        kern::mix_args m;
        m.n_states = 0;
        for (int32_t b : blocks) {
            m.states[m.n_states++] = blk_buf(cc, b) + row_off;
        }
        m.states[m.n_states++] = last + row_off;
        m.query                = query;
        m.nq                   = nq;
        for (int32_t q = 0; q < nq; ++q) {
            m.out[q] = outs[q] + row_off;
        }
        m.D           = hp.n_embd;
        m.norm_values = hp.norm_values;
        if (norm_outs != nullptr) {
            for (int32_t q = 0; q < nq; ++q) {
                m.norm_out[q] = norm_outs[q] != nullptr ? norm_outs[q] + row_off : nullptr;
                m.norm_w[q]   = norm_ws[q];
            }
            m.norm_eps = hp.rms_eps;
        }
        kern::mix(m, T, cc.stream);
    }

    // ---- one layer visit on card c, T rows (decode: positions from d_meta; prefill: from start) ----
    void layer(int32_t c, int32_t vi, const visit & v, int32_t T, bool decode, int32_t start) {
        card_ctx &               cc   = cards[static_cast<size_t>(c)];
        const layer_weights &    lw   = cc.layers[static_cast<size_t>(v.phys)];
        void *                   st   = cc.stream;
        const p2p_card *         p2p  = p2p_of(cc);
        const kern::gemm_scratch gs   = scratch(cc);
        const int32_t            D    = hp.n_embd;
        const int32_t            hd   = hp.hd;
        const int32_t            L    = hp.n_conv;
        const int32_t            nq   = lw.n_q, nkv = lw.n_kv;
        const size_t             mD   = static_cast<size_t>(k_prefill_chunk) * D;
        const bool               full = !lw.is_swa;
        float *                  x    = cc.x;

        if (v.save_prelude) {
            kern::copy_rows(cc.prelude, x, T, D, st);
        }
        if (v.restart) {
            kern::copy_rows(cc.bank_out, x, T, D, st);
            kern::copy_rows(x, cc.prelude, T, D, st);
        }
        if (c == 0 && has_dspark && vi >= 0 && vi < static_cast<int32_t>(tap_slot_of_visit.size()) &&
            tap_slot_of_visit[static_cast<size_t>(vi)] >= 0) {
            kern::copy_rows(d_taps[tap_slot_of_visit[static_cast<size_t>(vi)]], x, T, D, st);
        }

        // attention inputs
        const float * in[3] = {x, x, x};
        float *       ninp[3] = {cc.ninp, cc.ninp + mD, cc.ninp + 2 * mD};
        bool          normed  = false; // the input norms done by the mix (no loop messages in between)
        if (lw.attn_res_q != nullptr) {
            float * outs[3] = {cc.mixo, cc.mixo + mD, cc.mixo + 2 * mD};
            if (!v.msgs) {
                const float * nw[3] = {full ? lw.q_in_norm : lw.attn_norm, lw.k_in_norm, lw.v_in_norm};
                mix_into(cc, v.blocks, x, lw.attn_res_q, lw.attn_res_nq, outs, T, 0, ninp, nw);
                normed = true;
            } else {
                mix_into(cc, v.blocks, x, lw.attn_res_q, lw.attn_res_nq, outs, T, 0);
            }
            for (int32_t j = 0; j < 3; ++j) {
                in[j] = outs[full ? j : 0];
            }
        }
        if (v.msgs) {
            float * mo[4] = {cc.msg, cc.msg + mD, cc.msg + 2 * mD, cc.msg + 3 * mD};
            mix_into(cc, v.bank, cc.bank_out, lw.msg_query, k_ctrl, mo, T, 0);
            for (int32_t j = 0; j < 3; ++j) {
                control(cc, lw, j, in[j], mo[j], ninp[j], T);
                in[j] = ninp[j];
            }
        }
        const float * n0;
        const float * n1;
        const float * n2;
        if (normed) {
            n0 = ninp[0];
            n1 = full ? ninp[1] : ninp[0];
            n2 = full ? ninp[2] : ninp[0];
        } else if (!full && v.msgs) {
            for (int32_t j = 0; j < 3; ++j) {
                kern::rms_rows(in[j], D, lw.attn_norm, hp.rms_eps, ninp[j], D, T, D, st);
            }
            n0 = ninp[0];
            n1 = ninp[1];
            n2 = ninp[2];
        } else if (!full) {
            kern::rms_rows(in[0], D, lw.attn_norm, hp.rms_eps, ninp[0], D, T, D, st);
            n0 = n1 = n2 = ninp[0];
        } else {
            kern::rms_rows(in[0], D, lw.q_in_norm, hp.rms_eps, ninp[0], D, T, D, st);
            kern::rms_rows(in[1], D, lw.k_in_norm, hp.rms_eps, ninp[1], D, T, D, st);
            kern::rms_rows(in[2], D, lw.v_in_norm, hp.rms_eps, ninp[2], D, T, D, st);
            n0 = ninp[0];
            n1 = ninp[1];
            n2 = ninp[2];
        }

        // projections
        const int32_t qw = nq * hd, kw = nkv * hd;
        if (T <= k_max_b) {
            // decode / verify: the projections in one launch a weight format (bitwise the same rows as one GEMV each)
            kern::gemv_job jobs[8] = {{&lw.wq, n0, cc.q, qw},          {&lw.wgate, n0, cc.gte, qw},
                                      {&lw.wrel, n0, cc.r, nq * hp.n_rel}, {&lw.wsink, n0, cc.snk, nq},
                                      {&lw.wk, n1, cc.k_pre, kw},       {&lw.wv, n2, cc.v_pre, kw},
                                      {&lw.k_dyn, n1, cc.kd, nkv * L},  {&lw.v_dyn, n2, cc.vd, nkv * L}};
            kern::gemv_multi(jobs, full ? 8 : 6, D, T, cc.grids, st, q8_of(cc));
        } else {
            kern::matmul(gs, lw.wq, n0, D, cc.q, qw, T, cc.grids, st);
            kern::matmul(gs, lw.wgate, n0, D, cc.gte, qw, T, cc.grids, st);
            kern::matmul(gs, lw.wrel, n0, D, cc.r, nq * hp.n_rel, T, cc.grids, st);
            kern::matmul(gs, lw.wsink, n0, D, cc.snk, nq, T, cc.grids, st);
            kern::matmul(gs, lw.wk, n1, D, cc.k_pre, kw, T, cc.grids, st);
            kern::matmul(gs, lw.wv, n2, D, cc.v_pre, kw, T, cc.grids, st);
            if (full) {
                kern::matmul(gs, lw.k_dyn, n1, D, cc.kd, nkv * L, T, cc.grids, st);
                kern::matmul(gs, lw.v_dyn, n2, D, cc.vd, nkv * L, T, cc.grids, st);
            }
        }

        // short convolutions of K and V (the slot's state: K channels, V channels, attn out, FFN out)
        float * state = cc.conv_all + static_cast<size_t>(v.slot) * cc.conv_ch * (L - 1);
        float * ext   = decode ? cc.conv_ext + static_cast<size_t>(v.slot) * k_max_b * cc.conv_ch : nullptr;
        kern::conv_args ca;
        ca.L       = L;
        ca.state   = state;
        ca.ext     = ext;
        ca.conv_ch = cc.conv_ch;
        ca.commit  = !decode;
        ca.hd      = hd;
        {
            kern::conv_args k = ca;
            k.in      = cc.k_pre;
            k.ld_in   = kw;
            k.w       = lw.k_conv;
            k.taps    = full ? cc.kd : nullptr;
            k.ld_taps = nkv * L;
            k.ch_off  = 0;
            k.n_ch    = kw;
            k.out     = cc.k_post;
            k.ld_out  = kw;
            k.scale   = 1.0f / std::sqrt(static_cast<float>((full ? 2 : 1) * L + 1));
            kern::conv_args vv = k;
            vv.in              = cc.v_pre;
            vv.w               = lw.v_conv;
            vv.taps            = full ? cc.vd : nullptr;
            vv.ch_off          = kw;
            vv.out             = cc.v_post;
            kern::conv2(k, vv, T, st);
        }

        // clips, tau, the cache writes and the relative bias
        kern::qkv_post_args qa;
        qa.q          = cc.q;
        qa.ldq        = qw;
        qa.r          = cc.r;
        qa.ldr        = nq * hp.n_rel;
        qa.k          = cc.k_post;
        qa.v          = cc.v_post;
        qa.ldkv       = kw;
        qa.n_q        = nq;
        qa.n_kv       = nkv;
        qa.hd         = hd;
        qa.n_rel      = hp.n_rel;
        qa.q_clip     = lw.q_clip;
        qa.rel_clip   = lw.rel_clip;
        qa.qk_clip    = hp.qk_clip;
        qa.rel_clip_t = hp.rel_clip;
        qa.eps        = hp.rms_eps;
        qa.full       = full;
        qa.value_norm = hp.value_norm;
        qa.log_floor  = hp.log_floor;
        qa.log_alpha  = hp.log_alpha;
        qa.kc         = cc.k_cache[static_cast<size_t>(v.slot)];
        qa.vc         = cc.v_cache[static_cast<size_t>(v.slot)];
        qa.cells      = cc.kv_cells[static_cast<size_t>(v.slot)];
        qa.ring       = cc.kv_ring[static_cast<size_t>(v.slot)];
        qa.d_pos      = decode ? cc.d_meta : nullptr;
        qa.host_pos   = start;
        qa.rel_table  = lw.rel_table;
        qa.extent     = lw.extent;
        qa.bias       = cc.bias;
        qa.bias_ld    = cc.bias_ld;
        kern::qkv_post(qa, T, st);

        kern::attn_args aa;
        aa.q        = cc.q;
        aa.ldq      = qw;
        aa.kc       = qa.kc;
        aa.vc       = qa.vc;
        aa.cells    = qa.cells;
        aa.ring     = qa.ring;
        aa.n_q      = nq;
        aa.n_kv     = nkv;
        aa.hd       = hd;
        aa.bias     = cc.bias;
        aa.bias_ld  = cc.bias_ld;
        aa.extent   = lw.extent;
        aa.sinks    = cc.snk;
        aa.ld_sink  = nq;
        aa.gate     = cc.gte;
        aa.ldg      = qw;
        aa.d_pos    = qa.d_pos;
        aa.host_pos = start;
        aa.n_swa    = full ? 0 : hp.n_swa;
        aa.scale    = 1.0f / std::sqrt(static_cast<float>(hd));
        const int32_t n_split = decode ? (full ? k_attn_splits_glob : k_attn_splits_swa) : k_attn_splits_pf;
        kern::attention(aa, T, n_split, cc.attn_part, cc.attn_o, qw, st);

        // the output projection (row-parallel), the all-reduce, the post-attention conv and the block rule
        kern::matmul(gs, lw.wo, cc.attn_o, qw, cc.part, D, T, cc.grids, st);
        kern::all_reduce(p2p, cc.part, T, D, st);
        {
            kern::conv_args p = ca;
            p.in              = cc.part;
            p.ld_in           = D;
            p.w               = lw.post_conv;
            p.ch_off          = 2 * kw;
            p.n_ch            = D;
            p.out             = x;
            p.ld_out          = D;
            p.scale           = 1.0f / std::sqrt(static_cast<float>(L + 1));
            if (v.push >= 0) {
                kern::copy_rows(blk_buf(cc, v.push), x, T, D, st);
            } else {
                p.resid    = x;
                p.ld_resid = D;
            }
            kern::conv(p, T, st);
        }

        // MoE
        std::vector<int32_t> blocks = v.blocks;
        if (v.push >= 0) {
            blocks.push_back(v.push);
        }
        float * fo[1] = {cc.mixo};
        if (v.msgs) {
            mix_into(cc, blocks, x, lw.ffn_res_q, 1, fo, T, 0);
            control(cc, lw, 3, cc.mixo, cc.msg + 3 * mD, ninp[0], T);
            kern::rms_rows(ninp[0], D, lw.ffn_norm, hp.rms_eps, cc.fnorm, D, T, D, st);
        } else {
            float *       fn_out[1] = {cc.fnorm};
            const float * fn_w[1]   = {lw.ffn_norm};
            mix_into(cc, blocks, x, lw.ffn_res_q, 1, fo, T, 0, fn_out, fn_w);
        }
        const int32_t E = hp.n_expert, top_k = hp.n_expert_used;
        kern::matmul(gs, lw.gate_inp, cc.fnorm, D, cc.rlogits, E, T, cc.grids, st);
        if (lw.exp_host && !cpuc.empty() && T <= cpu_max_t) {
            // the CPU host-expert path: the inputs and the routing to the host, the card's pairs on its CPU
            // threads, the partial sums back
            kern::route(cc.rlogits, T, E, top_k, lw.exp_probs_b, hp.w_scale, cc.sel_e, cc.sel_w, st);
            cpu_card &         k  = cpuc[static_cast<size_t>(c)];
            const cudaStream_t cs = static_cast<cudaStream_t>(st);
            (void) cudaMemcpyAsync(k.h_x, cc.fnorm, static_cast<size_t>(T) * D * sizeof(float),
                                   cudaMemcpyDeviceToHost, cs);
            (void) cudaMemcpyAsync(k.h_e, cc.sel_e, static_cast<size_t>(T) * top_k * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, cs);
            (void) cudaMemcpyAsync(k.h_w, cc.sel_w, static_cast<size_t>(T) * top_k * sizeof(float),
                                   cudaMemcpyDeviceToHost, cs);
            const cudaError_t se = cudaStreamSynchronize(cs);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "FNFL inkling2: card %d CPU experts sync error: %s\n", c, cudaGetErrorString(se));
            }
            cpu_moe(c, lw, T);
            (void) cudaMemcpyAsync(cc.part, k.h_part, static_cast<size_t>(T) * D * sizeof(float),
                                   cudaMemcpyHostToDevice, cs);
        } else {
            moe_gpu(c, v.phys, lw, T, decode);
        }
        kern::all_reduce(p2p, cc.part, T, D, st);
        {
            kern::conv_args p = ca;
            p.in              = cc.part;
            p.ld_in           = D;
            p.w               = lw.ffn_conv;
            p.ch_off          = 2 * kw + D;
            p.n_ch            = D;
            p.resid           = x;
            p.ld_resid        = D;
            p.out             = x;
            p.ld_out          = D;
            p.scale           = 1.0f / std::sqrt(static_cast<float>(L + 1));
            kern::conv(p, T, st);
        }
    }

    // the routed experts on the card (device or mapped host memory): part = this card's share of the MoE output
    void moe_gpu(int32_t c, int32_t phys, const layer_weights & lw, int32_t T, bool decode) {
        card_ctx &    cc  = cards[static_cast<size_t>(c)];
        void *        st  = cc.stream;
        const int32_t D   = hp.n_embd;
        const int32_t E = hp.n_expert, top_k = hp.n_expert_used;
        const int32_t dec_tb    = std::min(T, 4);
        const int32_t max_tiles = decode ? T * top_k : (T * top_k) / k_moe_tb + cc.exp_n;
        if (decode) {
            kern::route_tiles(cc.rlogits, T, E, top_k, lw.exp_probs_b, hp.w_scale, cc.sel_e, cc.sel_w, cc.exp_off,
                              cc.exp_n, dec_tb, max_tiles, cc.tiles, cc.tiles_n, st);
            if (xc_on) {
                exp_cache_fill(c, phys, T);
            }
        } else {
            kern::route(cc.rlogits, T, E, top_k, lw.exp_probs_b, hp.w_scale, cc.sel_e, cc.sel_w, st);
            kern::build_tiles(cc.sel_e, T * top_k, cc.exp_off, cc.exp_n, k_moe_tb, max_tiles, cc.tiles, cc.tiles_n,
                              st);
        }
        kern::moe_args ma;
        ma.gate      = lw.gate;
        ma.up        = lw.up;
        ma.down      = lw.down;
        ma.fused     = lw.gu_fused;
        ma.n_ff      = hp.n_ff_exp;
        ma.D         = D;
        ma.top_k     = top_k;
        ma.beta      = hp.situ_beta;
        ma.lb        = hp.situ_lb;
        ma.tiles     = cc.tiles;
        ma.tiles_n   = cc.tiles_n;
        ma.max_tiles = max_tiles;
        ma.x         = cc.fnorm;
        ma.ldx       = D;
        ma.h         = cc.moe_h;
        ma.h2        = cc.moe_h + static_cast<size_t>(k_prefill_chunk) * top_k * hp.n_ff_exp;
        ma.y         = cc.moe_y;
        ma.sel_w     = cc.sel_w;
        ma.n_pairs   = T * top_k;
        if (decode || T <= k_max_b) {
            ma.q8 = q8_of(cc);
        }
        kern::moe_experts(ma, decode ? nb_for(dec_tb) : k_moe_tb, cc.grids, st);
        kern::moe_sum(cc.moe_y, cc.sel_e, top_k, cc.exp_off, cc.exp_n, cc.part, T, D, st);
    }

    // the LRU expert cache (exp_cache, inkling2_types.h): slot s to the front of the list, used by request req
    static void xc_touch(exp_cache & xc, int32_t s, uint64_t req) {
        xc.stamp[static_cast<size_t>(s)] = req;
        if (xc.head == s) {
            return;
        }
        const int32_t pv = xc.prev[static_cast<size_t>(s)], nx = xc.next[static_cast<size_t>(s)];
        if (pv >= 0) {
            xc.next[static_cast<size_t>(pv)] = nx;
        }
        if (nx >= 0) {
            xc.prev[static_cast<size_t>(nx)] = pv;
        }
        if (xc.tail == s) {
            xc.tail = pv;
        }
        xc.prev[static_cast<size_t>(s)] = -1;
        xc.next[static_cast<size_t>(s)] = xc.head;
        if (xc.head >= 0) {
            xc.prev[static_cast<size_t>(xc.head)] = s;
        }
        xc.head = s;
        if (xc.tail < 0) {
            xc.tail = s;
        }
    }

    // A decode / verify step's routed experts of a layer with host-resident experts, before the expert kernels: the
    // selection (T * top_k ids) to the host, the card's experts looked up in the cache (hits first, so they are never
    // evicted by this request), each miss copied into the least recently used slot no expert of this request holds
    // (none left: the expert stays on the mapped host copy, still exact), the evicted expert's table entries back to
    // its mapped host copy, and the changed pointer tables uploaded. Everything after the host sync is stream ordered
    // before the layer's kernels (and every earlier reader of a slot or a table has finished at the sync).
    void exp_cache_fill(int32_t c, int32_t phys, int32_t T) {
        card_ctx &  cc = cards[static_cast<size_t>(c)];
        exp_cache & xc = cc.xcache;
        if (xc.n_slots <= 0 || phys < 0 || phys >= static_cast<int32_t>(xc.layers.size())) {
            return;
        }
        exp_cache_layer & xl = xc.layers[static_cast<size_t>(phys)];
        if (xl.t.empty()) {
            return;
        }
        const auto         t0    = clk::now();
        const cudaStream_t st    = static_cast<cudaStream_t>(cc.stream);
        const int32_t      top_k = hp.n_expert_used;
        const int32_t      P     = std::min(T * top_k, k_max_b * k_top_k_max);
        (void) cudaMemcpyAsync(xc.h_sel, cc.sel_e, static_cast<size_t>(P) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                               st);
        const cudaError_t se = cudaStreamSynchronize(st);
        if (se != cudaSuccess) {
            std::fprintf(stderr, "FNFL inkling2: card %d expert cache sync error: %s\n", c, cudaGetErrorString(se));
            return; // the tables are unchanged: the layer reads its experts where they are
        }
        xc.calls += 1;
        const uint64_t req = ++xc.now;
        int32_t        miss[k_max_b * k_top_k_max];
        int32_t        n_miss = 0;
        for (int32_t p = 0; p < P; ++p) {
            const int32_t e = xc.h_sel[p] - cc.exp_off;
            if (e < 0 || e >= cc.exp_n || xc.seen[static_cast<size_t>(e)] == req) {
                continue;
            }
            xc.seen[static_cast<size_t>(e)] = req;
            const int32_t s                 = xl.slot_of[static_cast<size_t>(e)];
            if (s >= 0) {
                xc.hits += 1;
                xc_touch(xc, s, req);
            } else {
                miss[n_miss++] = e;
            }
        }
        int32_t dirty[k_max_b * k_top_k_max + 1];
        int32_t n_dirty = 0;
        auto    mark    = [&](int32_t l) {
            exp_cache_layer & dl = xc.layers[static_cast<size_t>(l)];
            if (!dl.dirty) {
                dl.dirty         = true;
                dirty[n_dirty++] = l;
            }
        };
        for (int32_t i = 0; i < n_miss; ++i) {
            const int32_t e = miss[i];
            const int32_t s = xc.tail;
            if (s < 0 || xc.stamp[static_cast<size_t>(s)] == req) {
                xc.overflow += 1; // every slot holds an expert of this request
                continue;
            }
            const size_t  si = static_cast<size_t>(s);
            const int32_t ol = xc.key_layer[si];
            if (ol >= 0) {
                exp_cache_layer & ox = xc.layers[static_cast<size_t>(ol)];
                const size_t      oe = static_cast<size_t>(xc.key_e[si]);
                ox.slot_of[oe]       = -1;
                for (exp_cache_tensor & t : ox.t) {
                    t.htab[oe] = t.mapped[oe];
                }
                mark(ol);
            }
            xc.key_layer[si]                = phys;
            xc.key_e[si]                    = e;
            xl.slot_of[static_cast<size_t>(e)] = s;
            uint8_t * dst                   = xc.slots + static_cast<size_t>(s) * static_cast<size_t>(xc.slot_bytes);
            for (exp_cache_tensor & t : xl.t) {
                (void) cudaMemcpyAsync(dst + t.slot_off, t.host + static_cast<size_t>(e) * static_cast<size_t>(t.ebytes),
                                       static_cast<size_t>(t.ebytes), cudaMemcpyHostToDevice, st);
                t.htab[static_cast<size_t>(e)] = reinterpret_cast<uint64_t>(dst + t.slot_off);
                xc.bytes_in += t.ebytes;
            }
            mark(phys);
            xc.misses += 1;
            xc_touch(xc, s, req);
        }
        for (int32_t i = 0; i < n_dirty; ++i) {
            exp_cache_layer & dl = xc.layers[static_cast<size_t>(dirty[i])];
            for (exp_cache_tensor & t : dl.t) {
                (void) cudaMemcpyAsync(t.dtab + cc.exp_off, t.htab, static_cast<size_t>(cc.exp_n) * sizeof(uint64_t),
                                       cudaMemcpyHostToDevice, st);
            }
            dl.dirty = false;
        }
        xc.ms += ms_since(t0);
    }

    // the card's (token, expert) pairs of a host-resident layer on its CPU threads: h_x / h_e / h_w in, h_part out
    // (the same sums as moe_sum: each token's pairs in k order). Gate / up rows, then down rows, a task a row block
    // of one expert's pairs (up to k_max_b, so a weight row is decoded once for all of them)
    void cpu_moe(int32_t c, const layer_weights & lw, int32_t T) {
        const auto    t0    = clk::now();
        card_ctx &    cc    = cards[static_cast<size_t>(c)];
        cpu_card &    k     = cpuc[static_cast<size_t>(c)];
        const int32_t D     = hp.n_embd;
        const int32_t n_ff  = hp.n_ff_exp;
        const int32_t top_k = hp.n_expert_used;
        const int32_t P     = T * top_k;
        const int32_t e_lo  = cc.exp_off, e_hi = cc.exp_off + cc.exp_n;
        k.order.clear();
        for (int32_t p = 0; p < P; ++p) {
            if (k.h_e[p] >= e_lo && k.h_e[p] < e_hi) {
                k.order.push_back(p);
            }
        }
        std::stable_sort(k.order.begin(), k.order.end(), [&](int32_t a, int32_t b) { return k.h_e[a] < k.h_e[b]; });
        k.chunks.clear();
        for (size_t i = 0; i < k.order.size();) {
            cpu_card::chunk ch;
            ch.e = k.h_e[k.order[i]];
            while (i < k.order.size() && k.h_e[k.order[i]] == ch.e && ch.n < k_max_b) {
                ch.p[ch.n++] = k.order[i++];
            }
            k.chunks.push_back(ch);
        }
        if (k.hbuf.size() < static_cast<size_t>(P) * n_ff) {
            k.hbuf.resize(static_cast<size_t>(P) * n_ff);
        }
        if (k.ybuf.size() < static_cast<size_t>(P) * D) {
            k.ybuf.resize(static_cast<size_t>(P) * D);
        }
        const uint8_t * grids = grids_h.data();
        const exp_mat & G     = lw.gate;
        const exp_mat & U     = lw.up;
        const exp_mat & Dn    = lw.down;
        const bool      fused = lw.gu_fused;
        const qfmt      u_fmt = fused ? G.fmt : U.fmt;
        const int64_t   u_rb  = fused ? G.row_bytes : U.row_bytes;
        const float *   u_sc  = fused ? G.scale_h : U.scale_h;
        const int32_t   u_sr  = fused ? G.scale_rows : U.scale_rows;
        const int32_t   u_so  = fused && G.scale_rows > 1 ? n_ff : 0;
        const float     beta = hp.situ_beta, lb = hp.situ_lb;
        const int32_t   n_ch = static_cast<int32_t>(k.chunks.size());

        constexpr int32_t rb_a = 16;
        const int32_t     na   = (n_ff + rb_a - 1) / rb_a;
        const std::function<void(int32_t)> gate_up = [&](int32_t task) {
            const cpu_card::chunk & ch = k.chunks[static_cast<size_t>(task / na)];
            const int32_t           r0 = (task % na) * rb_a, r1 = std::min(n_ff, r0 + rb_a);
            const int64_t           e  = ch.e;
            const uint8_t *         gb = G.host + (e - G.e0) * G.ebytes;
            const uint8_t *         ub = fused ? gb + static_cast<int64_t>(n_ff) * G.row_bytes : U.host + (e - U.e0) * U.ebytes;
            const float *           xs[k_max_b];
            for (int32_t t = 0; t < ch.n; ++t) {
                xs[t] = k.h_x + static_cast<size_t>(ch.p[t] / top_k) * D;
            }
            float g[k_max_b], u[k_max_b];
            for (int32_t r = r0; r < r1; ++r) {
                cpu::row_dot(G.fmt, gb + r * G.row_bytes, D, xs, ch.n, g, grids);
                cpu::row_dot(u_fmt, ub + r * u_rb, D, xs, ch.n, u, grids);
                const float sg = G.scale_h != nullptr ? G.scale_h[e * G.scale_rows + (G.scale_rows > 1 ? r : 0)] : 1.0f;
                const float su = u_sc != nullptr ? u_sc[e * u_sr + (u_sr > 1 ? u_so + r : 0)] : 1.0f;
                for (int32_t t = 0; t < ch.n; ++t) {
                    const float gv = G.scale_h != nullptr ? g[t] * sg : g[t];
                    const float uv = u_sc != nullptr ? u[t] * su : u[t];
                    k.hbuf[static_cast<size_t>(ch.p[t]) * n_ff + r] = situ_h(gv, uv, beta, lb);
                }
            }
        };
        k.pool->run(n_ch * na, gate_up);

        constexpr int32_t rb_b = 32;
        const int32_t     nb   = (D + rb_b - 1) / rb_b;
        const std::function<void(int32_t)> down = [&](int32_t task) {
            const cpu_card::chunk & ch = k.chunks[static_cast<size_t>(task / nb)];
            const int32_t           r0 = (task % nb) * rb_b, r1 = std::min(D, r0 + rb_b);
            const int64_t           e  = ch.e;
            const uint8_t *         db = Dn.host + (e - Dn.e0) * Dn.ebytes;
            const float *           xs[k_max_b];
            for (int32_t t = 0; t < ch.n; ++t) {
                xs[t] = k.hbuf.data() + static_cast<size_t>(ch.p[t]) * n_ff;
            }
            float y[k_max_b];
            for (int32_t r = r0; r < r1; ++r) {
                cpu::row_dot(Dn.fmt, db + r * Dn.row_bytes, n_ff, xs, ch.n, y, grids);
                const float sd = Dn.scale_h != nullptr ? Dn.scale_h[e * Dn.scale_rows + (Dn.scale_rows > 1 ? r : 0)] : 1.0f;
                for (int32_t t = 0; t < ch.n; ++t) {
                    const float v = Dn.scale_h != nullptr ? y[t] * sd : y[t];
                    k.ybuf[static_cast<size_t>(ch.p[t]) * D + r] = k.h_w[ch.p[t]] * v;
                }
            }
        };
        k.pool->run(n_ch * nb, down);

        const std::function<void(int32_t)> sum = [&](int32_t t) {
            float * o = k.h_part + static_cast<size_t>(t) * D;
            std::fill(o, o + D, 0.0f);
            for (int32_t kk = 0; kk < top_k; ++kk) {
                const int32_t p = t * top_k + kk;
                if (k.h_e[p] < e_lo || k.h_e[p] >= e_hi) {
                    continue;
                }
                const float * y = k.ybuf.data() + static_cast<size_t>(p) * D;
                for (int32_t i = 0; i < D; ++i) {
                    o[i] += y[i];
                }
            }
        };
        k.pool->run(T, sum);
        k.ms += ms_since(t0);
    }

    // the embedding of T tokens (d_tok) into x
    void embed(int32_t c, const int32_t * d_tok, int32_t T) {
        card_ctx & cc = cards[static_cast<size_t>(c)];
        void *     st = cc.stream;
        kern::embed_rows(cc.tok_embd, cc.vocab_off, d_tok, T, cc.part, hp.n_embd, cc.grids, st);
        kern::all_reduce(p2p_of(cc), cc.part, T, hp.n_embd, st);
        kern::rms_rows(cc.part, hp.n_embd, cc.tok_norm, hp.rms_eps, cc.x, hp.n_embd, T, hp.n_embd, st);
    }

    // the head of B rows starting at row r0: soft-capped logits, the exchanged argmax in d_final_id
    void head(int32_t c, int32_t r0, int32_t B) {
        card_ctx &    cc  = cards[static_cast<size_t>(c)];
        void *        st  = cc.stream;
        const int32_t D   = hp.n_embd;
        const size_t  off = static_cast<size_t>(r0) * D;
        float *       outs[1] = {cc.h_out};
        mix_into(cc, final_blocks, cc.x, cc.output_res_q, 1, outs, B, off);
        kern::rms_rows(cc.h_out + off, D, cc.output_norm, hp.rms_eps, cc.h_out, D, B, D, st);
        if (c == 0 && has_dspark && r0 == 0) {
            const int32_t nv = static_cast<int32_t>(sched.size());
            if (nv < static_cast<int32_t>(tap_slot_of_visit.size()) &&
                tap_slot_of_visit[static_cast<size_t>(nv)] >= 0) {
                kern::copy_rows(d_taps[tap_slot_of_visit[static_cast<size_t>(nv)]], cc.h_out, B, D, st);
            }
        }
        kern::gemv(cc.lm_head, cc.h_out, D, cc.logits, cc.vocab_n, B, cc.grids, st, q8_of(cc));
        kern::argmax_softcap(cc.logits, B, cc.vocab_n, cc.vocab_off, hp.n_vocab_out, hp.softcap, cc.d_argmax_id,
                             cc.d_argmax_v, st);
        kern::argmax_exchange(p2p_of(cc), cc.d_argmax_id, cc.d_argmax_v, B, cc.d_final_id, st);
    }

    // ---- the decode / verify of B rows (d_tokens, positions d_meta[0] + b), the last step's conv rows committed ----
    void enqueue_decode(int32_t c, int32_t B) {
        card_ctx & cc = cards[static_cast<size_t>(c)];
        kern::conv_commit_all(cc.conv_all, cc.conv_ext, hp.n_slot(), cc.conv_ch, hp.n_conv, cc.d_meta + 1, 0,
                              cc.stream);
        embed(c, cc.d_tokens, B);
        for (int32_t vi = 0; vi < static_cast<int32_t>(sched.size()); ++vi) {
            layer(c, vi, sched[static_cast<size_t>(vi)], B, true, 0);
        }
        head(c, 0, B);
    }

    bool capture(int32_t c, const std::function<void()> & body, void *& exec, std::string & err) {
        card_ctx &         cc = cards[static_cast<size_t>(c)];
        const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
        cudaError_t        e  = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
        if (e != cudaSuccess) {
            err = std::string("begin capture: ") + cudaGetErrorString(e);
            return false;
        }
        body();
        cudaGraph_t g = nullptr;
        e             = cudaStreamEndCapture(st, &g);
        if (e != cudaSuccess || g == nullptr) {
            err = std::string("end capture: ") + cudaGetErrorString(e);
            return false;
        }
        cudaGraphExec_t ge = nullptr;
        e                  = cudaGraphInstantiate(&ge, g, 0);
        (void) cudaGraphDestroy(g);
        if (e != cudaSuccess) {
            err = std::string("instantiate: ") + cudaGetErrorString(e);
            return false;
        }
        exec = ge;
        return true;
    }

    bool capture_graphs(std::string & err) {
        std::vector<std::string> errs(cards.size());
        std::vector<char>        ok(cards.size(), 1);
        int32_t max_spec = 0;
        if (lookup_n > 0) {
            max_spec = std::max(max_spec, look_max);
        }
        if (has_dspark) {
            max_spec = std::max(max_spec, dspark_max_d);
        }
        const int32_t b_cap = std::min(k_max_b, max_spec + 1);
        pool.run([&](int32_t c) {
            card_ctx & cc = cards[static_cast<size_t>(c)];
            (void) cudaSetDevice(cc.device);
            for (int32_t B = 1; B <= b_cap && ok[static_cast<size_t>(c)]; ++B) {
                if (!capture(c, [&]() { enqueue_decode(c, B); }, cc.graph_target[B], errs[static_cast<size_t>(c)])) {
                    ok[static_cast<size_t>(c)] = 0;
                }
            }
            (void) cudaGetLastError();
        });
        for (size_t c = 0; c < cards.size(); ++c) {
            if (!ok[c]) {
                err = errs[c];
                return false;
            }
        }
        return true;
    }

    // ---- one decode step on every card: rows tok[0..B) at pos; final_ids[b] = the argmax of row b ----
    void run_step(const int32_t * tok, int32_t B, int32_t * final_ids) {
        pool.run([&](int32_t c) {
            card_ctx &         cc = cards[static_cast<size_t>(c)];
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void) cudaSetDevice(cc.device);
            std::memcpy(cc.h_tokens, tok, static_cast<size_t>(B) * sizeof(int32_t));
            cc.h_meta[0] = pos;
            cc.h_meta[1] = uncommitted;
            (void) cudaMemcpyAsync(cc.d_tokens, cc.h_tokens, static_cast<size_t>(B) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st);
            (void) cudaMemcpyAsync(cc.d_meta, cc.h_meta, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            if (use_graph && cc.graph_target[B] != nullptr) {
                (void) cudaGraphLaunch(static_cast<cudaGraphExec_t>(cc.graph_target[B]), st);
            } else {
                enqueue_decode(c, B);
            }
            (void) cudaMemcpyAsync(cc.h_argmax_id, cc.d_final_id, static_cast<size_t>(B) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, st);
            const cudaError_t se = cudaStreamSynchronize(st);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "FNFL inkling2: card %d run_step sync error: %s\n", c, cudaGetErrorString(se));
            }
        });
        uncommitted = 0; // the graph committed them
        std::memcpy(final_ids, cards[0].h_argmax_id, static_cast<size_t>(B) * sizeof(int32_t));
    }

    // the conv inputs of the last step's accepted rows into the state (before a prefill, checkpoint or save)
    void flush_commit() {
        if (uncommitted <= 0) {
            return;
        }
        const int32_t n = uncommitted;
        for (card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            kern::conv_commit_all(cc.conv_all, cc.conv_ext, hp.n_slot(), cc.conv_ch, hp.n_conv, nullptr, n, cc.stream);
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        }
        uncommitted = 0;
    }

    size_t conv_floats() const {
        return static_cast<size_t>(hp.n_slot()) * cards[0].conv_ch * (hp.n_conv - 1);
    }

    void take_ckpt(int32_t at) {
        if (cards[0].n_ckpt <= 0) {
            return;
        }
        flush_commit();
        const int32_t idx = ck_next;
        ck_next           = (ck_next + 1) % cards[0].n_ckpt;
        ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const ckpt & k) { return k.idx == idx || k.pos == at; }),
                    ckpts.end());
        const size_t n = conv_floats();
        for (card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpyAsync(cc.conv_ckpt + static_cast<size_t>(idx) * n, cc.conv_all, n * sizeof(float),
                                   cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(cc.stream));
        }
        ckpts.push_back({at, idx});
        ck_last = at;
    }

    void restore_ckpt(const ckpt & k) {
        const size_t n = conv_floats();
        for (card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpyAsync(cc.conv_all, cc.conv_ckpt + static_cast<size_t>(k.idx) * n, n * sizeof(float),
                                   cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(cc.stream));
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        }
    }

    void zero_conv() {
        for (card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            (void) cudaMemsetAsync(cc.conv_all, 0, conv_floats() * sizeof(float), static_cast<cudaStream_t>(cc.stream));
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        }
    }

    void drop_ckpts_after(int32_t p) {
        ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const ckpt & k) { return k.pos > p; }), ckpts.end());
        ck_last = std::min(ck_last, p);
    }

    // the soft-capped logits of decode row b (temperature > 0)
    void gather_logits_row(int32_t b, std::vector<float> & out) {
        out.resize(static_cast<size_t>(hp.n_vocab));
        for (const card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpy(out.data() + cc.vocab_off, cc.logits + static_cast<size_t>(b) * cc.vocab_n,
                              static_cast<size_t>(cc.vocab_n) * sizeof(float), cudaMemcpyDeviceToHost);
        }
    }

    void note_written(int32_t hi) {
        if (has_ring) {
            ring_lo = std::max(ring_lo, hi - lr.swa_cells);
        }
    }

    bool ring_keeps(int32_t n) const { return !has_ring || n <= 0 || std::max(0, n - hp.n_swa + 1) >= ring_lo; }

    // ---- one prefill chunk: tokens tok[0..T) at positions start..; last: the head on row T - 1 ----
    void run_prefill_chunk(const int32_t * tok, int32_t T, int32_t start, bool last) {
        pool.run([&](int32_t c) {
            card_ctx &         cc = cards[static_cast<size_t>(c)];
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpyAsync(cc.d_tok_pf, tok, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   st);
            embed(c, cc.d_tok_pf, T);
            for (int32_t vi = 0; vi < static_cast<int32_t>(sched.size()); ++vi) {
                layer(c, vi, sched[static_cast<size_t>(vi)], T, false, start);
            }
            if (c == 0 && has_dspark) {
                const int32_t nv = static_cast<int32_t>(sched.size());
                if (nv < static_cast<int32_t>(tap_slot_of_visit.size()) &&
                    tap_slot_of_visit[static_cast<size_t>(nv)] >= 0) {
                    float * outs[1] = {cc.h_out};
                    mix_into(cc, final_blocks, cc.x, cc.output_res_q, 1, outs, T, 0);
                    kern::rms_rows(cc.h_out, hp.n_embd, cc.output_norm, hp.rms_eps,
                                   d_taps[tap_slot_of_visit[static_cast<size_t>(nv)]], hp.n_embd, T, hp.n_embd, st);
                }
                (void) dspark.ingest_context(start, T, d_taps, hp.n_embd, st);
            }
            if (last) {
                head(c, T - 1, 1);
                (void) cudaMemcpyAsync(cc.h_argmax_id, cc.d_final_id, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            }
            const cudaError_t se = cudaStreamSynchronize(st);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "FNFL inkling2: card %d prefill sync error: %s\n", c, cudaGetErrorString(se));
            }
        });
    }

    std::vector<int32_t> history() const {
        std::vector<int32_t> h(tokens.begin(), tokens.begin() + std::min<size_t>(tokens.size(), static_cast<size_t>(pos)));
        if (static_cast<int32_t>(tokens.size()) == pos && !bootstrap && pending >= 0) {
            h.push_back(pending);
        } else if (static_cast<int32_t>(tokens.size()) > pos) {
            h.assign(tokens.begin(), tokens.end()); // truncated: the kept tokens past the state
        }
        return h;
    }

    // a prefill's plan: the whole prompt and where the work starts (the KV and conv state adjusted to it)
    fnfl_status plan_prefill(const int32_t * tok, int32_t n_tokens, int32_t n_reuse, std::vector<int32_t> & full,
                             int32_t & from, bool & no_ctx) {
        no_ctx                         = false;
        const std::vector<int32_t> his = history();
        if (n_reuse < 0 || n_reuse > static_cast<int32_t>(his.size())) {
            n_reuse = 0;
        }
        full.assign(his.begin(), his.begin() + n_reuse);
        if (n_tokens > 0) {
            full.insert(full.end(), tok, tok + n_tokens);
        }
        const int32_t total = static_cast<int32_t>(full.size());
        if (total <= 0) {
            last_err = "inkling2: empty prompt";
            return FNFL_BAD_REQUEST;
        }
        if (total >= n_ctx) {
            last_err = "inkling2: the prompt (" + std::to_string(total) + " tokens) does not fit the context (" +
                       std::to_string(n_ctx) + ")";
            no_ctx = true;
            return FNFL_BAD_REQUEST;
        }
        flush_commit();
        from = std::min({n_reuse, pos, total - 1});
        if (!ring_keeps(from)) {
            from = 0;
        }
        if (from > 0 && from != cpos) {
            // the conv state is recurrent: resume from the latest checkpoint at or before from
            const ckpt * best = nullptr;
            for (const ckpt & k : ckpts) {
                if (k.pos <= from && k.pos > 0 && ring_keeps(k.pos) && (best == nullptr || k.pos > best->pos)) {
                    best = &k;
                }
            }
            if (best != nullptr) {
                from = best->pos;
                restore_ckpt(*best);
            } else {
                from = 0;
            }
        }
        if (from == 0) {
            zero_conv();
            ring_lo = 0;
        }
        if (has_dspark) {
            (void) cudaSetDevice(cards[0].device);
            if (from == 0) {
                dspark.reset(cards[0].stream);
            } else if (from < dspark.kv_pos()) {
                dspark.truncate(from, cards[0].stream);
            }
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cards[0].stream));
        }
        adapt.reset();
        drop_ckpts_after(from);
        pos       = from;
        cpos      = from;
        pending   = -1;
        bootstrap = false;
        tokens.assign(full.begin(), full.begin() + from);
        look_full = false;
        return FNFL_OK;
    }

    void run_chunk_at(const std::vector<int32_t> & full, int32_t done, int32_t T, bool last) {
        if (done > 0 && done != ck_last) {
            take_ckpt(done);
        }
        run_prefill_chunk(full.data() + done, T, done, last);
        note_written(done + T);
        pos  = done + T;
        cpos = pos;
        tokens.assign(full.begin(), full.begin() + pos);
    }

    void finish_prefill() {
        take_ckpt(pos);
        if (samp.temperature <= 0.0f && !fn::runtime::host_penalties_active(samp)) {
            pending = cards[0].h_argmax_id[0];
        } else {
            std::vector<float> lg;
            gather_logits_row(0, lg);
            fn::runtime::host_apply_penalties(lg.data(), hp.n_vocab_out, samp, tokens);
            pending = sample_from_logits(lg.data(), hp.n_vocab_out, samp, rng);
        }
        bootstrap          = true;
        const int32_t room = n_ctx - pos;
        budget             = samp.max_tokens >= 0 ? std::min(samp.max_tokens, room) : room;
    }

    void reset_state() {
        flush_commit();
        tokens.clear();
        pos       = 0;
        cpos      = 0;
        pending   = -1;
        bootstrap = false;
        ring_lo   = 0;
        budget    = 0;
        look_full = false;
        ckpts.clear();
        ck_last = 0;
        rj      = read_state{};
        if (has_dspark && !cards.empty()) {
            (void) cudaSetDevice(cards[0].device);
            dspark.reset(cards[0].stream);
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cards[0].stream));
        }
        adapt.reset();
    }

    // the state blob: the header, then card by card the conv state of every slot and, slot by slot, K then V head by
    // head, the rows of positions [0, pos) (full slots) or [lo, pos) (SWA rings), FP16
    int32_t swa_lo() const { return std::max(0, pos - hp.n_swa + 1); }

    int32_t blob_lo(int32_t s) const { return cards[0].kv_ring[static_cast<size_t>(s)] ? swa_lo() : 0; }

    int64_t blob_bytes() const {
        int64_t n = static_cast<int64_t>(sizeof(blob_header));
        for (const card_ctx & cc : cards) {
            n += static_cast<int64_t>(conv_floats()) * 4;
            for (int32_t s = 0; s < hp.n_slot(); ++s) {
                n += 2LL * (pos - blob_lo(s)) * cc.layers[0].n_kv * hp.hd * 2;
            }
        }
        return n;
    }

    bool copy_kv(const card_ctx & cc, int32_t s, bool v, int32_t lo, int32_t hi, uint8_t * host, bool to_host) const {
        const size_t  si    = static_cast<size_t>(s);
        uint16_t *    base  = v ? cc.v_cache[si] : cc.k_cache[si];
        const int32_t cells = cc.kv_cells[si];
        const size_t  rb    = static_cast<size_t>(hp.hd) * 2;
        const bool    ring  = cc.kv_ring[si];
        size_t        off   = 0;
        for (int32_t h = 0; h < cc.layers[0].n_kv; ++h) {
            int32_t p = lo;
            while (p < hi) {
                const int32_t cell = ring ? p % cells : p;
                const int32_t run  = std::min(hi - p, cells - cell);
                uint8_t *     dev  = reinterpret_cast<uint8_t *>(base) + (static_cast<size_t>(h) * cells + cell) * rb;
                const size_t  len  = static_cast<size_t>(run) * rb;
                const cudaError_t e = to_host ? cudaMemcpy(host + off, dev, len, cudaMemcpyDeviceToHost)
                                              : cudaMemcpy(dev, host + off, len, cudaMemcpyHostToDevice);
                if (e != cudaSuccess) {
                    return false;
                }
                off += len;
                p += run;
            }
        }
        return true;
    }

    void print_profile() const {
        if (!prof || st_steps == 0) {
            return;
        }
        const double s = static_cast<double>(st_steps);
        std::fprintf(stderr,
                     "FNFL inkling2 PROFILE: steps=%lld tokens=%lld (%.2f tok/step) | lookup %lld/%lld | dspark "
                     "%lld/%lld | avg ms/step: gpu=%.2f host=%.2f\n",
                     static_cast<long long>(st_steps), static_cast<long long>(st_tokens),
                     static_cast<double>(st_tokens) / s, static_cast<long long>(st_look_acc),
                     static_cast<long long>(st_look_prop), static_cast<long long>(st_dspark_acc),
                     static_cast<long long>(st_dspark_prop), pr_gpu_ms / s, pr_host_ms / s);
        if (has_dspark) {
            std::fprintf(stderr,
                         "FNFL inkling2 PROFILE: dspark avg ms/step: emb=%.2f fwd=%.2f lm=%.2f mk=%.2f | verify=%.2f | "
                         "ingest=%.2f\n",
                         pr_ds_emb_ms / s, pr_ds_fwd_ms / s, pr_ds_lm_ms / s, pr_ds_mk_ms / s, pr_verify_ms / s,
                         pr_ingest_ms / s);
        }
        if (!cpuc.empty()) {
            std::fprintf(stderr, "FNFL inkling2 PROFILE: CPU experts avg ms/step (card 0) %.2f\n", cpuc[0].ms / s);
        }
        if (adapt.on) {
            int64_t n = 0, sum = 0;
            char    hist[160];
            int     off = 0;
            for (int32_t j = 1; j < adapt_depth::k_n; ++j) {
                n += adapt.hist[j];
                sum += adapt.hist[j] * j;
                if (adapt.hist[j] > 0 && off < static_cast<int>(sizeof(hist)) - 24) {
                    off += std::snprintf(hist + off, sizeof(hist) - static_cast<size_t>(off), " d%d=%lld", j,
                                         static_cast<long long>(adapt.hist[j]));
                }
            }
            hist[off] = '\0';
            std::fprintf(stderr,
                         "FNFL inkling2 PROFILE: adaptive d [%d..%d]: avg d=%.2f over %lld dspark steps (%s ) | now "
                         "d=%d | ups=%lld downs=%lld\n",
                         adapt.lo, adapt.hi, n > 0 ? static_cast<double>(sum) / static_cast<double>(n) : 0.0,
                         static_cast<long long>(n), off > 0 ? hist : " -", adapt.d, static_cast<long long>(adapt.ups),
                         static_cast<long long>(adapt.downs));
        }
        if (xc_on) {
            for (const card_ctx & cc : cards) {
                const exp_cache & xc  = cc.xcache;
                const int64_t     ref = xc.hits + xc.misses + xc.overflow;
                if (xc.n_slots <= 0) {
                    continue;
                }
                std::fprintf(stderr,
                             "FNFL inkling2 PROFILE: expert cache card %d: %d slots | hits=%lld misses=%lld overflow=%lld "
                             "(hit rate %.1f%%) | %.1f MiB in | host ms/step %.2f\n",
                             cc.card_idx, xc.n_slots, static_cast<long long>(xc.hits),
                             static_cast<long long>(xc.misses), static_cast<long long>(xc.overflow),
                             ref > 0 ? 100.0 * static_cast<double>(xc.hits) / static_cast<double>(ref) : 0.0,
                             static_cast<double>(xc.bytes_in) / (1024.0 * 1024.0), xc.ms / s);
            }
        }
    }

    // the n-gram lookup drafter (--fnfl-lookup N): the latest earlier match of the last N tokens
    static constexpr int32_t k_lookup_ctx_max = 32;
    int32_t try_lookup(int32_t cur, int32_t max_d, int32_t * out, int32_t * ctx) const {
        *ctx = 0;
        if (lookup_n <= 0 || max_d <= 0) {
            return 0;
        }
        const int32_t len  = static_cast<int32_t>(tokens.size());
        const int32_t tail = lookup_n - 1;
        if (len < lookup_n) {
            return 0;
        }
        for (int32_t i = len - lookup_n; i >= 0; --i) {
            bool m = tokens[static_cast<size_t>(i + tail)] == cur;
            for (int32_t j = 0; m && j < tail; ++j) {
                m = tokens[static_cast<size_t>(i + j)] == tokens[static_cast<size_t>(len - tail + j)];
            }
            if (m) {
                int32_t got = 0;
                for (int32_t k = 0; k < max_d && i + lookup_n + k < len; ++k) {
                    out[got++] = tokens[static_cast<size_t>(i + lookup_n + k)];
                }
                if (got > 0) {
                    int32_t c = 0;
                    while (c < k_lookup_ctx_max && i - 1 - c >= 0 &&
                           tokens[static_cast<size_t>(i - 1 - c)] == tokens[static_cast<size_t>(len - tail - 1 - c)]) {
                        ++c;
                    }
                    *ctx = c;
                    return got;
                }
            }
        }
        return 0;
    }

    // DSpark block drafter (GPU 0; TP=2 splits target lm_head across cards 0 & 1 and gathers into base_logits)
    int32_t try_dspark(int32_t anchor, int32_t max_d, int32_t * out) {
        if (!has_dspark || max_d <= 0 || dspark.kv_pos() != pos) {
            return 0;
        }
        if (dspark.info().has_markov_context && pos < 1) {
            return 0;
        }
        const int32_t want = std::min(max_d, dspark_max_d);
        if (want <= 0) {
            return 0;
        }
        // 1. Anchor normed embedding on card 0 (replicated across cards under TP=2). No host sync: everything after it
        //    is ordered on the cards' streams (card 0: forward_block on the same stream; card 1: behind card 0's event)
        const auto te0 = prof ? clk::now() : clk::time_point{};
        pool.run([&](int32_t c) {
            card_ctx &         cc = cards[static_cast<size_t>(c)];
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void) cudaSetDevice(cc.device);
            cc.h_tokens[0] = anchor;
            (void) cudaMemcpyAsync(cc.d_tokens, cc.h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            embed(c, cc.d_tokens, 1);
            if (prof) {
                (void) cudaStreamSynchronize(st);
            }
        });
        if (prof) pr_ds_emb_ms += ms_since(te0);
        // a draft that cannot run: the queued work done before the host reuses the pinned token staging
        auto give_up = [&]() {
            for (card_ctx & cc : cards) {
                (void) cudaSetDevice(cc.device);
                (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
            }
            return 0;
        };
        dspark_draft_out dout;
        if (n_cards == 1) {
            (void) cudaSetDevice(cards[0].device);
            const cudaStream_t st0 = static_cast<cudaStream_t>(cards[0].stream);
            const auto         tf0 = prof ? clk::now() : clk::time_point{};
            if (!dspark.forward_block(pos, cards[0].x, false, want, st0)) {
                return give_up();
            }
            if (prof) {
                (void) cudaStreamSynchronize(st0);
                pr_ds_fwd_ms += ms_since(tf0);
            }
            const auto tl0 = prof ? clk::now() : clk::time_point{};
            qmat       lm  = cards[0].lm_head;
            lm.rows        = hp.n_vocab_out;
            kern::gemv(lm, dspark.draft_hidden(), hp.n_embd, dspark.base_logits(),
                       static_cast<int32_t>(dspark.base_logits_ld()), want, cards[0].grids, st0, impl::q8_of(cards[0]));
            if (prof) {
                (void) cudaStreamSynchronize(st0);
                pr_ds_lm_ms += ms_since(tl0);
            }
            const auto tm0 = prof ? clk::now() : clk::time_point{};
            if (!dspark.markov_draft(anchor, want, dspark.base_logits(), dspark.base_logits_ld(), dout, st0)) {
                return give_up();
            }
            if (prof) pr_ds_mk_ms += ms_since(tm0);
        } else {
            // TP=2 without host round trips: card 0's block forward, its event; card 1 waits on it, pulls the draft
            // rows (peer copy on its stream), its vocabulary slice of the head into card 0's base logits, its event;
            // card 0 its own slice, waits on card 1's event, then the Markov draft (whose readback is the one sync)
            card_ctx &         c0  = cards[0];
            card_ctx &         c1  = cards[1];
            const cudaStream_t st0 = static_cast<cudaStream_t>(c0.stream);
            const cudaStream_t st1 = static_cast<cudaStream_t>(c1.stream);
            (void) cudaSetDevice(c0.device);
            const auto tf0 = prof ? clk::now() : clk::time_point{};
            if (!dspark.forward_block(pos, c0.x, false, want, st0)) {
                return give_up();
            }
            if (prof) {
                (void) cudaStreamSynchronize(st0);
                pr_ds_fwd_ms += ms_since(tf0);
            }
            const auto    tl0      = prof ? clk::now() : clk::time_point{};
            const size_t  hbytes   = static_cast<size_t>(want) * static_cast<size_t>(hp.n_embd) * sizeof(float);
            float *       dst_base = dspark.base_logits();
            const int64_t dst_ld   = dspark.base_logits_ld();
            auto head_slice = [&](card_ctx & cc, const float * hid, cudaStream_t st) {
                kern::gemv(cc.lm_head, hid, hp.n_embd, cc.logits, cc.vocab_n, want, cc.grids, st, impl::q8_of(cc));
                const int32_t cols = std::max(0, std::min(cc.vocab_n, hp.n_vocab_out - cc.vocab_off));
                if (cols > 0) {
                    (void) cudaMemcpy2DAsync(dst_base + cc.vocab_off, static_cast<size_t>(dst_ld) * sizeof(float),
                                             cc.logits, static_cast<size_t>(cc.vocab_n) * sizeof(float),
                                             static_cast<size_t>(cols) * sizeof(float), static_cast<size_t>(want),
                                             cudaMemcpyDefault, st);
                }
            };
            (void) cudaEventRecord(static_cast<cudaEvent_t>(c0.ev_done), st0);
            (void) cudaSetDevice(c1.device);
            (void) cudaStreamWaitEvent(st1, static_cast<cudaEvent_t>(c0.ev_done), 0);
            (void) cudaMemcpyPeerAsync(c1.h_out, c1.device, dspark.draft_hidden(), c0.device, hbytes, st1);
            head_slice(c1, c1.h_out, st1);
            (void) cudaEventRecord(static_cast<cudaEvent_t>(c1.ev_done), st1);
            (void) cudaSetDevice(c0.device);
            head_slice(c0, dspark.draft_hidden(), st0);
            (void) cudaStreamWaitEvent(st0, static_cast<cudaEvent_t>(c1.ev_done), 0);
            if (prof) {
                (void) cudaStreamSynchronize(st0);
                pr_ds_lm_ms += ms_since(tl0);
            }
            const auto tm0 = prof ? clk::now() : clk::time_point{};
            if (!dspark.markov_draft(anchor, want, dst_base, dst_ld, dout, st0)) {
                return give_up();
            }
            if (prof) pr_ds_mk_ms += ms_since(tm0);
        }
        const int32_t got = std::min(dout.n, max_d);
        for (int32_t i = 0; i < got; ++i) {
            out[i] = dout.tokens[i];
        }
        return got;
    }
};

engine::engine() : p_(std::make_unique<impl>()) {}

engine::~engine() {
    if (!p_) {
        return;
    }
    p_->pool.shutdown();
    p_->free_dspark();
    for (auto & c : p_->cards) {
        free_card(c);
    }
}

bool engine::load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) {
    const auto t0        = clk::now();
    int        dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        err = "inkling2: no GPU";
        return false;
    }
    if (params.n_parallel != 1) {
        err = "inkling2: one slot only (-np 1)";
        return false;
    }
    int32_t devices[2] = {0, 1};
    int32_t n_cards    = 2;
    if (params.config.single_card >= 0) {
        if (params.config.single_card >= dev_count) {
            err = "inkling2: --fnfl-single-card " + std::to_string(params.config.single_card) + " is not a device";
            return false;
        }
        devices[0] = params.config.single_card;
        n_cards    = 1;
    } else if (dev_count < 2) {
        n_cards = 1;
    }
    impl & p   = *p_;
    p.n_cards  = n_cards;
    p.spec_d   = std::max(0, std::min(k_max_b - 1, params.config.spec_d));
    if (params.config.lookup >= 0) {
        p.lookup_n = params.config.lookup;
    } else if (const char * fl = std::getenv("FNFL_LOOKUP")) {
        p.lookup_n = std::max(0, std::atoi(fl));
    } else {
        p.lookup_n = 0;
    }
    if (const char * lm = std::getenv("FNFL_INK_LOOKUP_MAX")) {
        p.look_max = std::max(1, std::min(k_max_b - 1, std::atoi(lm)));
    }
    p.eog_ids = params.eog_ids;
    for (int32_t e : params.config.test_eog) {
        p.eog_ids.push_back(e);
    }
    p.use_graph = true;
    for (const auto & kv : params.config.settings) {
        if (kv.first == "expert-executor" && kv.second == "eager") {
            p.use_graph = false;
        }
    }
    if (const char * g = std::getenv("FNFL_INK_GRAPHS")) {
        p.use_graph = std::atoi(g) != 0;
    }
    p.samp.temperature = params.temperature;
    p.samp.top_k       = params.top_k;
    p.samp.top_p           = params.top_p;
    p.samp.min_p           = params.min_p;
    p.samp.penalty_last_n  = params.penalty_last_n;
    p.samp.penalty_repeat  = params.penalty_repeat;
    p.samp.penalty_freq    = params.penalty_freq;
    p.samp.penalty_present = params.penalty_present;

    load_options opt;
    opt.n_ctx          = params.n_ctx;
    opt.reserve_mib    = std::max(0, params.config.expert_reserve_mib);
    opt.device_cap_mib = params.config.device_cap_mib;
    if (const char * ck = std::getenv("FNFL_INK_CKPT")) {
        opt.n_ckpt = std::max(0, std::min(k_max_ckpt, std::atoi(ck)));
    }
    if (const char * eh = std::getenv("FNFL_INK_EXPERTS_HOST")) {
        opt.experts_host = std::atoi(eh) != 0;
    }
    // FNFL_INK_CPU_EXPERTS: auto (default: on when the experts overflow the cards), 1 / on, 0 / off
    if (const char * ce = std::getenv("FNFL_INK_CPU_EXPERTS")) {
        const std::string v = ce;
        if (v == "0" || v == "off" || v == "false") {
            opt.cpu_experts = 0;
        } else if (v == "1" || v == "on" || v == "true") {
            opt.cpu_experts = 1;
        } else {
            opt.cpu_experts = -1;
        }
    }
    // FNFL_INK_EXP_CACHE_MIB: the LRU device cache of host experts, MiB a card (0: off; unset: auto, only when the
    // experts overflow the cards and the CPU host-expert path is off)
    if (const char * xm = std::getenv("FNFL_INK_EXP_CACHE_MIB")) {
        if (*xm != '\0') {
            opt.exp_cache_mib = std::max(0, std::atoi(xm));
        }
    }
    if (p.spec_d > 0 && !params.draft_path.empty()) {
        std::error_code ec;
        const auto      fsz = std::filesystem::file_size(params.draft_path, ec);
        if (!ec && fsz > 0) {
            const int32_t mib = static_cast<int32_t>((fsz + (1ull << 20) - 1) >> 20);
            // DSpark lives on card 0 only; opt.reserve_mib already covers graph/runtime headroom, so reserve the
            // drafter's weights plus ~256 MiB for its KV cache, activations, and head-fold scratch.
            opt.draft_reserve_mib = std::max<int32_t>(384, mib + 256);
        } else {
            opt.draft_reserve_mib = 768;
        }
    }
    opt.lora_adapters = &params.lora_adapters;
    if (!load_weights(params.model_path, n_cards, devices, opt, p.hp, p.cards, p.lr, err)) {
        for (auto & c : p.cards) {
            free_card(c);
        }
        p.cards.clear();
        return false;
    }
    p.n_ctx    = p.lr.n_ctx;
    p.has_ring = p.lr.swa_cells < p.n_ctx;
    p.build_schedule();
    p.pool.init(n_cards, devices);

    // the dp4a decode / verify GEMVs' Q8_1 activation scratch, all-or-nothing across cards so TP=2 cards never diverge
    // on router logits. Auto-enables when MoE experts are q8_capable (or when NVFP4 MoE models have q8_capable Q8_0
    // dense projections, so Q8_0 attention uses dp4a while NVFP4 experts use the faster exact bitwise F32 path).
    // IQ2/IQ3/IQ1 models stay on exact F32 with zero quantize overhead. FNFL_INK_DP4A=1/0 overrides explicitly.
    const int dp4a_env = env_switch("FNFL_INK_DP4A");
    bool      use_dp4a = (dp4a_env == 1);
    if (dp4a_env < 0 && !p.cards.empty()) {
        for (const auto & lw : p.cards[0].layers) {
            if (kern::q8_capable(lw.gate.fmt) || kern::q8_capable(lw.down.fmt) ||
                ((lw.gate.fmt == qfmt::nvfp4 || lw.down.fmt == qfmt::nvfp4) && kern::q8_capable(lw.wq.fmt))) {
                use_dp4a = true;
                break;
            }
        }
    }
    if (use_dp4a) {
        bool all_ok = true;
        for (auto & cc : p.cards) {
            const int64_t bytes = q8_scratch_bytes(p.hp, cc);
            void *        q     = nullptr;
            (void) cudaSetDevice(cc.device);
            if (bytes > 0 && cudaMalloc(&q, static_cast<size_t>(bytes)) == cudaSuccess) {
                cc.dev_allocs.push_back(q);
                cc.xq8       = static_cast<uint8_t *>(q);
                cc.xq8_bytes = bytes;
            } else {
                (void) cudaGetLastError();
                std::fprintf(stderr, "FNFL inkling2: card %d: no Q8_1 scratch (%lld bytes); disabling dp4a on all cards\n",
                             cc.card_idx, static_cast<long long>(bytes));
                all_ok = false;
                break;
            }
        }
        if (!all_ok) {
            for (auto & cc : p.cards) {
                if (cc.xq8 != nullptr) {
                    (void) cudaSetDevice(cc.device);
                    if (!cc.dev_allocs.empty() && cc.dev_allocs.back() == cc.xq8) {
                        cc.dev_allocs.pop_back();
                    }
                    (void) cudaFree(cc.xq8);
                    cc.xq8       = nullptr;
                    cc.xq8_bytes = 0;
                }
            }
        }
    }

    // optional DSpark drafter (-md / auto sibling) on GPU 0
    if (p.spec_d > 0 && !params.draft_path.empty()) {
        const int32_t n_visits = static_cast<int32_t>(p.sched.size());
        std::string   derr;
        if (!p.dspark.load(params.draft_path, p.cards[0].device, p.hp.n_embd, p.hp.n_vocab_out, n_visits, p.n_ctx,
                           derr)) {
            err = "inkling2: " + derr;
            p.free_dspark();
            for (auto & c : p.cards) {
                free_card(c);
            }
            p.cards.clear();
            return false;
        }
        if (p.dspark.needs_head_fold()) {
            (void) cudaSetDevice(p.cards[0].device);
            bool fold_ok = true;
            for (int32_t c = 0; c < n_cards && fold_ok; ++c) {
                fold_ok = p.dspark.fold_head(p.cards[static_cast<size_t>(c)].lm_head,
                                             p.cards[static_cast<size_t>(c)].vocab_off, p.cards[0].stream, derr,
                                             p.cards[static_cast<size_t>(c)].device);
            }
            if (fold_ok) {
                fold_ok = p.dspark.finish_fold(p.cards[0].stream, derr);
            }
            if (!fold_ok) {
                err = "inkling2: " + derr;
                p.free_dspark();
                for (auto & c : p.cards) {
                    free_card(c);
                }
                p.cards.clear();
                return false;
            }
        }
        (void) cudaSetDevice(p.cards[0].device);
        const size_t tap_bytes = static_cast<size_t>(k_prefill_chunk) * static_cast<size_t>(p.hp.n_embd) * sizeof(float);
        p.tap_slot_of_visit.assign(static_cast<size_t>(n_visits) + 1, -1);
        for (int32_t ti = 0; ti < p.dspark.n_taps(); ++ti) {
            const int32_t v = p.dspark.target_layers()[static_cast<size_t>(ti)];
            if (v >= 0 && v <= n_visits) {
                p.tap_slot_of_visit[static_cast<size_t>(v)] = ti;
            }
            if (cudaMalloc(&p.d_taps[ti], tap_bytes) != cudaSuccess) {
                err = "inkling2: OOM allocating DSpark tap buffers";
                p.free_dspark();
                for (auto & c : p.cards) {
                    free_card(c);
                }
                p.cards.clear();
                return false;
            }
        }
        p.has_dspark   = true;
        p.dspark_max_d = std::min(k_max_b - 1, p.dspark.max_draft());
        // the adaptive depth: --fnfl-adaptive-d 1 adapts within [1, min(spec_d, max_d)]; FNFL_INK_ADAPTIVE_D=1 within
        // [1, max_d] from spec_d (the graphs cover B = 1 .. max_d + 1 either way); FNFL_INK_ADAPTIVE_D=0 forces it off
        const int32_t env_ad = env_switch("FNFL_INK_ADAPTIVE_D");
        if (p.dspark_max_d > 0 && (env_ad == 1 || (env_ad < 0 && params.config.adaptive_d))) {
            const int32_t hi = env_ad == 1 ? p.dspark_max_d : std::min(p.spec_d, p.dspark_max_d);
            p.adapt.arm(1, hi, std::min(p.spec_d, hi));
        }
    }

    // the CPU host-expert path: when a layer's experts sit in host memory (the cards' share of the CPU threads each,
    // pinned staging); the host work mid-layer rules out the decode graphs
    int32_t layers_host = 0;
    for (const auto & cc : p.cards) {
        layers_host = std::max(layers_host, cc.cpu_experts ? cc.layers_host : 0);
    }
    if (layers_host > 0) {
        if (const char * mt = std::getenv("FNFL_INK_CPU_MAX_T")) {
            p.cpu_max_t = std::atoi(mt);
        }
        p.cpu_max_t = std::max(k_max_b, std::min(k_prefill_chunk, p.cpu_max_t));
        const int32_t hw    = static_cast<int32_t>(std::max(1u, std::thread::hardware_concurrency()));
        int32_t       total = std::max(1, hw / 2);
        if (const char * ct = std::getenv("FNFL_INK_CPU_THREADS")) {
            total = std::max(1, std::atoi(ct));
        }
        p.cpu_threads = total;
        p.grids_h.assign(k_grid_bytes, 0);
        (void) kern::build_grids(p.grids_h.data());
        p.cpuc.resize(static_cast<size_t>(n_cards));
        const int32_t mt    = p.cpu_max_t;
        const size_t  xs    = static_cast<size_t>(mt) * p.hp.n_embd * sizeof(float);
        const size_t  ks    = static_cast<size_t>(mt) * p.hp.n_expert_used;
        for (int32_t c = 0; c < n_cards; ++c) {
            card_ctx & cc = p.cards[static_cast<size_t>(c)];
            cpu_card & k  = p.cpuc[static_cast<size_t>(c)];
            (void) cudaSetDevice(cc.device);
            void * h = nullptr;
            if (cudaHostAlloc(&h, 2 * xs + ks * (sizeof(int32_t) + sizeof(float)), cudaHostAllocPortable) !=
                cudaSuccess) {
                err = "inkling2: pinned CPU-expert staging";
                p.cpuc.clear();
                return false;
            }
            cc.host_allocs.push_back(h);
            auto * b = static_cast<uint8_t *>(h);
            k.h_x    = reinterpret_cast<float *>(b);
            k.h_part = reinterpret_cast<float *>(b + xs);
            k.h_e    = reinterpret_cast<int32_t *>(b + 2 * xs);
            k.h_w    = reinterpret_cast<float *>(b + 2 * xs + ks * sizeof(int32_t));
            k.pool   = std::make_unique<cpu_pool>(std::max(1, total / n_cards));
        }
        p.use_graph = false;
    }

    // the expert cache refills its slots mid-step from the host (a sync a host-expert layer): eager launches
    for (const auto & cc : p.cards) {
        p.xc_on = p.xc_on || cc.xcache.n_slots > 0;
    }
    if (p.xc_on) {
        p.use_graph = false;
    }

    if (p.use_graph) {
        std::string gerr;
        if (!p.capture_graphs(gerr)) {
            std::fprintf(stderr, "FNFL inkling2: graph capture failed (%s); eager launches\n", gerr.c_str());
            p.use_graph = false;
        }
    }

    fnfl_gguf_meta gm;
    std::string    merr;
    meta = fnfl_model_meta();
    if (fnfl_gguf_read_meta(params.model_path, gm, merr)) {
        meta.arch                   = gm.arch;
        meta.name                   = gm.name;
        meta.chat_template          = gm.chat_template;
        meta.chat_template_tool_use = gm.chat_template_tool_use;
        meta.format_name            = gm.format_name;
    } else {
        meta.arch = p.hp.arch;
    }
    meta.n_ctx_train = p.hp.n_ctx_train;
    meta.n_embd      = p.hp.n_embd;
    meta.n_params    = p.lr.total_params;
    meta.size        = p.lr.file_bytes;
    meta.n_ctx_slot  = p.n_ctx;
    meta.n_slots     = 1;

    int32_t n_full = 0;
    for (int32_t il = 0; il < p.hp.n_layer; ++il) {
        n_full += p.hp.is_swa[il] ? 0 : 1;
    }
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    double           host_gib = 0.0;
    for (const auto & cc : p.cards) {
        host_gib += static_cast<double>(cc.host_expert_bytes) / gib;
    }
    char w_buf[64];
    const size_t w_diff = n_cards == 2
                              ? (p.cards[0].weight_bytes > p.cards[1].weight_bytes
                                     ? p.cards[0].weight_bytes - p.cards[1].weight_bytes
                                     : p.cards[1].weight_bytes - p.cards[0].weight_bytes)
                              : 0;
    if (n_cards == 2 && w_diff >= (16ull << 20)) {
        std::snprintf(w_buf, sizeof(w_buf), "%.2f/%.2f GiB", static_cast<double>(p.cards[0].weight_bytes) / gib,
                      static_cast<double>(p.cards[1].weight_bytes) / gib);
    } else {
        std::snprintf(w_buf, sizeof(w_buf), "%.2f GiB/card", static_cast<double>(p.cards[0].weight_bytes) / gib);
    }
    std::fprintf(stderr,
                 "FNFL inkling2: %s %dL (%d visits, %d full + %d SWA [window %d], D=%d, %d x top-%d experts, softcap "
                 "%.1f) on %d GPU(s) in %.2f s | ctx %d | weights %s, host experts %.2f GiB | lookup=%d "
                 "graphs=%s\n",
                 p.hp.arch.c_str(), p.hp.n_layer, static_cast<int32_t>(p.sched.size()), n_full, p.hp.n_layer - n_full,
                 p.hp.n_swa, p.hp.n_embd, p.hp.n_expert, p.hp.n_expert_used, static_cast<double>(p.hp.softcap),
                 n_cards, ms_since(t0) / 1000.0, p.n_ctx, w_buf, host_gib,
                 p.lookup_n, p.use_graph ? "on" : "off");
    if (!p.cpuc.empty()) {
        std::fprintf(stderr,
                     "FNFL inkling2: CPU host experts on: %d of %d layers on the host, %d threads (%d a card), %s, rows "
                     "<= %d on the CPU (FNFL_INK_CPU_EXPERTS=0: the mapped kernels)\n",
                     layers_host, p.hp.n_layer, p.cpu_threads, p.cpuc[0].pool->size(),
                     cpu::has_avx2() ? "AVX2" : "scalar", p.cpu_max_t);
    } else if (host_gib > 0.0) {
        std::fprintf(stderr, "FNFL inkling2: host experts read by the GPU over the bus (mapped)\n");
    }
    for (const auto & cc : p.cards) {
        const exp_cache & xc = cc.xcache;
        if (xc.n_slots <= 0) {
            continue;
        }
        int32_t n_host_layers = 0;
        for (const auto & xl : xc.layers) {
            n_host_layers += xl.t.empty() ? 0 : 1;
        }
        std::fprintf(stderr,
                     "FNFL inkling2: expert cache on card %d: %d slots x %.1f MiB (%.0f MiB) over %d host-expert layers, "
                     "eager decode (FNFL_INK_EXP_CACHE_MIB=0: off)\n",
                     cc.card_idx, xc.n_slots, static_cast<double>(xc.slot_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(xc.slot_bytes) * xc.n_slots / (1024.0 * 1024.0), n_host_layers);
    }
    if (p.has_dspark) {
        const std::string ad = p.adapt.on ? "[" + std::to_string(p.adapt.lo) + ".." + std::to_string(p.adapt.hi) +
                                                "] from " + std::to_string(p.adapt.start)
                                          : std::string("off");
        std::fprintf(stderr, "FNFL inkling2: DSpark drafter on: %s (spec_d=%d, max_d=%d, adaptive d %s)\n",
                     p.dspark.summary().c_str(), p.spec_d, p.dspark_max_d, ad.c_str());
    }
    std::fprintf(stderr, "FNFL inkling2: dp4a Q8_1 decode GEMVs %s (%.0f KiB scratch a card; FNFL_INK_DP4A=0/1)\n",
                 p.cards[0].xq8 != nullptr ? "on" : "off", static_cast<double>(p.cards[0].xq8_bytes) / 1024.0);
    return true;
}

fnfl_status engine::set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) {
    if (slot != 0) {
        err = "inkling2: only slot 0";
        return FNFL_BAD_REQUEST;
    }
    if (!fn::runtime::host_penalties_check(params, err)) {
        return FNFL_BAD_REQUEST;
    }
    fn::think::config tc;
    tc.budget        = params.reasoning_budget;
    tc.loop_detect   = params.reasoning_loop_detect;
    tc.open          = params.think_open;
    tc.close         = params.think_close;
    tc.ends          = params.think_ends;
    tc.open_at_start = params.think_open_at_start;
    tc.utf8          = params.think_utf8;
    tc.message       = params.think_message;
    tc.lead          = params.think_lead;
    tc.tail          = params.think_tail;
    if (!fn::think::check(tc, err)) {
        return FNFL_BAD_REQUEST;
    }
    p_->samp = params;
    p_->rng.seed(params.seed);
    p_->think.reset(tc);
    return FNFL_OK;
}

fnfl_status engine::prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                            int32_t * n_processed, fnfl_progress progress, void * user) {
    impl & p = *p_;
    if (slot != 0 || (n_tokens > 0 && tokens == nullptr) || n_tokens < 0) {
        p.last_err = "inkling2: invalid prefill arguments";
        return FNFL_BAD_REQUEST;
    }
    if (p.rj.active) {
        p.last_err = "inkling2: a read job is in progress";
        return FNFL_BAD_REQUEST;
    }
    const auto           t0 = clk::now();
    std::vector<int32_t> full;
    int32_t              from   = 0;
    bool                 no_ctx = false;
    const fnfl_status    st     = p.plan_prefill(tokens, n_tokens, n_reuse, full, from, no_ctx);
    if (st != FNFL_OK) {
        return no_ctx ? FNFL_NO_CONTEXT : st;
    }
    const int32_t total = static_cast<int32_t>(full.size());
    int32_t       done  = from;
    while (done < total) {
        const int32_t T    = std::min(k_prefill_chunk, total - done);
        const bool    last = done + T == total;
        p.run_chunk_at(full, done, T, last);
        done += T;
        if (!last && progress != nullptr && !progress(user, from, done, total)) {
            if (n_processed != nullptr) {
                *n_processed = done - from;
            }
            return FNFL_CANCELLED;
        }
    }
    p.finish_prefill();
    if (n_processed != nullptr) {
        *n_processed = total - from;
    }
    const double dt = ms_since(t0) / 1000.0;
    std::fprintf(stderr, "FNFL inkling2 prefill: %d tokens (%d kept, %d read) in %.3f s (%.1f tok/s)\n", total, from,
                 total - from, dt, (total - from) / std::max(dt, 1e-6));
    return FNFL_OK;
}

fnfl_status engine::step(int32_t slot, fnfl_step_result & result) {
    impl & p = *p_;
    result   = fnfl_step_result{};
    if (slot != 0) {
        p.last_err = "inkling2: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    if (p.pending < 0) {
        p.last_err = "inkling2: step without a prefill";
        return FNFL_BAD_REQUEST;
    }
    if (p.budget <= 0 || p.pos >= p.n_ctx - 1) {
        result.end = true;
        p.print_profile();
        return FNFL_OK;
    }
    if (p.bootstrap) {
        p.bootstrap         = false;
        int32_t       tok    = p.pending;
        const int32_t forced = p.think.active() ? p.think.forced() : -1;
        if (forced >= 0) {
            tok                 = forced;
            result.think_forced = 1u;
        }
        p.pending        = tok;
        result.tokens[0] = tok;
        result.n_tokens  = 1;
        if (p.think.tracks()) {
            const int32_t eb      = p.think.extra_n();
            result.think_add[0]   = p.think.observe(tok);
            result.think_extra[0] = p.think.extra_n() - eb;
        }
        p.budget -= 1;
        result.end = (!p.samp.ignore_eos && p.is_eog(tok)) || p.budget <= 0;
        return FNFL_OK;
    }

    const auto    t0          = clk::now();
    const int32_t room        = std::min(p.budget - 1, p.n_ctx - 1 - p.pos);
    const int32_t max_d       = std::min(p.spec_d, room);
    const int32_t ds_d        = std::min(p.adapt.depth(p.spec_d), room); // DSpark: the adaptive depth (off: spec_d)
    int32_t       drafts[k_max_b] = {};
    int32_t       n_draft     = 0;
    bool          used_lookup = false;
    bool          used_dspark = false;
    if (max_d > 0 && p.lookup_n > 0) {
        // a burst past spec_d (up to look_max drafts) when the match is strong: 8 more tokens before it agree, or the
        // last lookup step took all its drafts
        constexpr int32_t k_lookup_long_ctx = 8;
        int32_t           ctx               = 0;
        n_draft = p.try_lookup(p.pending, std::max(max_d, std::min(p.look_max, room)), drafts, &ctx);
        if (n_draft > max_d && !(p.look_full || ctx >= k_lookup_long_ctx)) {
            n_draft = max_d;
        }
        used_lookup = n_draft > 0;
    }
    if (n_draft == 0 && ds_d > 0 && p.has_dspark) {
        n_draft     = p.try_dspark(p.pending, ds_d, drafts);
        used_dspark = n_draft > 0;
    }
    int32_t batch[k_max_b] = {};
    batch[0]               = p.pending;
    for (int32_t j = 0; j < n_draft; ++j) {
        batch[j + 1] = drafts[j];
    }
    int32_t final_ids[k_max_b] = {};
    const auto tv0 = p.prof ? clk::now() : clk::time_point{};
    p.run_step(batch, n_draft + 1, final_ids);
    if (p.prof) p.pr_verify_ms += ms_since(tv0);
    p.note_written(p.pos + n_draft + 1);
    const auto t1 = clk::now();

    const bool         host_pen = fn::runtime::host_penalties_active(p.samp);
    int32_t            accepted = 0;
    int32_t            bonus    = -1;
    std::vector<float> row;
    for (int32_t j = 0; j < n_draft; ++j) {
        int32_t t;
        if (p.samp.temperature <= 0.0f && !host_pen) {
            t = final_ids[j];
        } else {
            p.gather_logits_row(j, row);
            fn::runtime::host_apply_penalties(row.data(), p.hp.n_vocab_out, p.samp, p.tokens, batch, j + 1);
            t = sample_from_logits(row.data(), p.hp.n_vocab_out, p.samp, p.rng);
        }
        if (t != drafts[j]) {
            bonus = t;
            break;
        }
        ++accepted;
    }
    const int32_t verified = accepted; // the drafts the target agreed with (before the think / EOG / budget cuts)
    if (bonus < 0) {
        if (p.samp.temperature <= 0.0f && !host_pen) {
            bonus = final_ids[n_draft];
        } else {
            p.gather_logits_row(n_draft, row);
            fn::runtime::host_apply_penalties(row.data(), p.hp.n_vocab_out, p.samp, p.tokens, batch, n_draft + 1);
            bonus = sample_from_logits(row.data(), p.hp.n_vocab_out, p.samp, p.rng);
        }
    }

    int32_t out[k_max_b];
    int32_t n_out = 0;
    for (int32_t j = 0; j < accepted; ++j) {
        out[n_out++] = drafts[j];
    }
    out[n_out++] = bonus;
    if (p.think.tracks()) {
        for (int32_t i = 0; i < n_out; ++i) {
            const int32_t forced = p.think.active() ? p.think.forced() : -1;
            if (forced >= 0) {
                result.think_forced |= 1u << i;
                if (out[i] != forced) {
                    out[i]   = forced;
                    n_out    = i + 1;
                    accepted = i;
                    bonus    = forced;
                }
            }
            const int32_t eb      = p.think.extra_n();
            result.think_add[i]   = p.think.observe(out[i]);
            result.think_extra[i] = p.think.extra_n() - eb;
        }
    }
    bool hit_eog = false;
    if (!p.samp.ignore_eos) {
        for (int32_t i = 0; i < n_out; ++i) {
            if (p.is_eog(out[i])) {
                n_out    = i + 1;
                accepted = i;
                bonus    = out[i];
                hit_eog  = true;
                break;
            }
        }
    }
    if (n_out > p.budget) {
        n_out    = p.budget;
        accepted = n_out - 1;
        bonus    = out[n_out - 1];
    }

    // commit accepted verify rows [0..accepted] into the DSpark context KV cache before advancing pos
    if (p.has_dspark && p.dspark.kv_pos() == p.pos) {
        const auto ti0 = p.prof ? clk::now() : clk::time_point{};
        (void) cudaSetDevice(p.cards[0].device);
        (void) p.dspark.ingest_context(p.pos, accepted + 1, p.d_taps, p.hp.n_embd, p.cards[0].stream);
        // no host sync: the next draft or verify runs on cards[0].stream behind it (reset / truncate / prefill / the
        // state blob sync themselves); profiling syncs so the ingest time is its own
        if (p.prof) {
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(p.cards[0].stream));
            p.pr_ingest_ms += ms_since(ti0);
        }
    }

    // the KV of rows 0..accepted is kept; their conv inputs are committed at the start of the next step
    p.tokens.resize(static_cast<size_t>(p.pos));
    p.tokens.push_back(p.pending);
    for (int32_t j = 0; j < accepted; ++j) {
        p.tokens.push_back(drafts[j]);
    }
    p.pos += accepted + 1;
    p.cpos        = p.pos;
    p.uncommitted = accepted + 1;
    p.pending     = bonus;
    p.budget -= n_out;
    if (p.pos - p.ck_last >= k_prefill_chunk) {
        p.take_ckpt(p.pos);
    }

    for (int32_t i = 0; i < n_out; ++i) {
        result.tokens[i] = out[i];
    }
    result.n_tokens = n_out;
    result.d        = n_draft;
    result.a        = accepted;
    result.lookup   = used_lookup;
    result.end      = hit_eog || p.budget <= 0 || p.pos >= p.n_ctx - 1;

    p.st_steps += 1;
    p.st_tokens += n_out;
    if (used_lookup) {
        p.st_look_prop += n_draft;
        p.st_look_acc += accepted;
        p.look_full = accepted == n_draft;
    } else {
        p.look_full = false;
        if (used_dspark) {
            p.st_dspark_prop += n_draft;
            p.st_dspark_acc += accepted;
            p.adapt.observe(n_draft, verified, std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    p.pr_gpu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    p.pr_host_ms += ms_since(t1);
    if (result.end) {
        p.print_profile();
    }
    return FNFL_OK;
}

fnfl_status engine::truncate(int32_t slot, int32_t n_keep) {
    impl & p = *p_;
    if (slot != 0) {
        return FNFL_BAD_REQUEST;
    }
    if (n_keep <= 0) {
        p.reset_state();
        p.zero_conv();
        return FNFL_OK;
    }
    const std::vector<int32_t> his = p.history();
    if (n_keep >= static_cast<int32_t>(his.size())) {
        return FNFL_OK;
    }
    p.flush_commit();
    p.tokens.assign(his.begin(), his.begin() + n_keep);
    p.pending   = -1;
    p.bootstrap = false;
    p.drop_ckpts_after(n_keep);
    if (n_keep <= p.pos && p.ring_keeps(n_keep)) {
        p.pos = n_keep; // the KV of [0, n_keep) stays; the next prefill resumes the conv state from a checkpoint
    } else {
        p.pos     = 0;
        p.ring_lo = 0;
    }
    if (p.has_dspark) {
        (void) cudaSetDevice(p.cards[0].device);
        if (p.pos == 0) {
            p.dspark.reset(p.cards[0].stream);
        } else if (p.pos < p.dspark.kv_pos()) {
            p.dspark.truncate(p.pos, p.cards[0].stream);
        }
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(p.cards[0].stream));
    }
    return FNFL_OK;
}

fnfl_status engine::slot_tokens(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const {
    if (slot != 0) {
        return FNFL_BAD_REQUEST;
    }
    tokens.assign(p_->tokens.begin(),
                  p_->tokens.begin() + std::min<size_t>(p_->tokens.size(), static_cast<size_t>(p_->pos)));
    pending = p_->pending;
    return FNFL_OK;
}

fnfl_status engine::release_slot(int32_t slot) {
    if (slot != 0) {
        return FNFL_BAD_REQUEST;
    }
    p_->rj = impl::read_state{};
    return FNFL_OK;
}

int32_t engine::held(int32_t slot) const {
    return slot == 0 ? p_->pos : 0;
}

std::string engine::last_error() const {
    return p_->last_err;
}

bool engine::resident_tp() const {
    return p_->n_cards == 2;
}

fnfl_status engine::read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                               int32_t * n_processed, std::string & err) {
    impl & p = *p_;
    if (slot != 0 || (n_tokens > 0 && tokens == nullptr) || n_tokens < 0) {
        err = "inkling2: invalid read arguments";
        return FNFL_BAD_REQUEST;
    }
    std::vector<int32_t> full;
    int32_t              from   = 0;
    bool                 no_ctx = false;
    const fnfl_status    st     = p.plan_prefill(tokens, n_tokens, n_reuse, full, from, no_ctx);
    if (st != FNFL_OK) {
        err = p.last_err;
        return no_ctx ? FNFL_NO_CONTEXT : st;
    }
    p.rj        = impl::read_state{};
    p.rj.active = true;
    p.rj.full   = std::move(full);
    p.rj.from   = from;
    p.rj.done   = from;
    p.rj.total  = static_cast<int32_t>(p.rj.full.size());
    p.rj.chunks = (p.rj.total - from + k_prefill_chunk - 1) / k_prefill_chunk;
    p.rj.t0     = clk::now();
    if (n_processed != nullptr) {
        *n_processed = p.rj.total - from;
    }
    return FNFL_OK;
}

fnfl_read_status engine::read_step(int32_t slot, int32_t n_groups) {
    (void) n_groups;
    impl & p = *p_;
    if (slot != 0 || !p.rj.active) {
        return FNFL_READ_ERROR;
    }
    if (p.rj.cancel) {
        p.rj.active = false;
        return FNFL_READ_CANCELLED;
    }
    const auto    t0   = clk::now();
    const int32_t T    = std::min(k_prefill_chunk, p.rj.total - p.rj.done);
    const bool    last = p.rj.done + T == p.rj.total;
    p.run_chunk_at(p.rj.full, p.rj.done, T, last);
    p.rj.done += T;
    p.rj.chunks_done += 1;
    p.rj.steps += 1;
    const double dt = ms_since(t0);
    p.rj.service_ms += dt;
    p.rj.longest_ms = std::max(p.rj.longest_ms, dt);
    if (!last) {
        return FNFL_READ_CHUNK_DONE;
    }
    p.finish_prefill();
    p.rj.active    = false;
    const double s = ms_since(p.rj.t0) / 1000.0;
    std::fprintf(stderr, "FNFL inkling2 read: %d tokens (%d kept, %d read) in %.3f s (%.1f tok/s)\n", p.rj.total,
                 p.rj.from, p.rj.total - p.rj.from, s, (p.rj.total - p.rj.from) / std::max(s, 1e-6));
    return FNFL_READ_DONE;
}

void engine::read_cancel(int32_t slot) {
    if (slot == 0 && p_->rj.active) {
        p_->rj.cancel = true;
    }
}

bool engine::read_info(int32_t slot, fnfl_read_report & info) const {
    if (slot != 0) {
        return false;
    }
    const impl & p   = *p_;
    info             = fnfl_read_report{};
    info.live        = p.rj.active;
    info.cancel      = p.rj.cancel;
    info.total       = p.rj.active ? p.rj.total : p.pos;
    info.from        = p.rj.active ? p.rj.from : 0;
    info.committed   = p.pos;
    info.chunk       = p.rj.chunks_done;
    info.chunks      = p.rj.chunks;
    info.next_rows   = p.rj.active ? std::min(k_prefill_chunk, p.rj.total - p.rj.done) : 0;
    info.lane        = p.rj.active ? 0 : -1;
    info.layers      = static_cast<int32_t>(p.sched.size());
    info.groups      = 1;
    info.steps       = p.rj.steps;
    info.chunks_done = p.rj.chunks_done;
    info.service_ms  = p.rj.service_ms;
    info.longest_step_ms = p.rj.longest_ms;
    return true;
}

int64_t engine::state_size(int32_t slot, std::string & err) const {
    if (slot != 0) {
        err = "inkling2: only slot 0";
        return -1;
    }
    if (p_->pos <= 0 || p_->rj.active || p_->cpos != p_->pos) {
        err = "inkling2: the slot holds no state";
        return -1;
    }
    return p_->blob_bytes();
}

fnfl_status engine::state_save(int32_t slot, void * dst, int64_t bytes, std::string & err) {
    impl & p = *p_;
    if (slot != 0 || dst == nullptr || p.pos <= 0 || p.rj.active || p.cpos != p.pos) {
        err = "inkling2: state dump: no such slot, buffer or state";
        return FNFL_BAD_REQUEST;
    }
    if (bytes < p.blob_bytes()) {
        err = "inkling2: state dump: the buffer is smaller than the state";
        return FNFL_BAD_REQUEST;
    }
    p.flush_commit();
    blob_header h;
    h.n_cards   = p.n_cards;
    h.n_slot    = p.hp.n_slot();
    h.pos       = p.pos;
    h.ring_lo   = p.swa_lo();
    h.swa_cells = p.lr.swa_cells;
    h.n_embd    = p.hp.n_embd;
    h.conv_ch   = p.cards[0].conv_ch;
    h.n_conv    = p.hp.n_conv;
    auto * out  = static_cast<uint8_t *>(dst);
    std::memcpy(out, &h, sizeof(h));
    size_t       off = sizeof(h);
    const size_t cb  = p.conv_floats() * sizeof(float);
    for (const card_ctx & cc : p.cards) {
        (void) cudaSetDevice(cc.device);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        if (cudaMemcpy(out + off, cc.conv_all, cb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "inkling2: state dump: a device copy failed";
            return FNFL_ERROR;
        }
        off += cb;
        for (int32_t s = 0; s < p.hp.n_slot(); ++s) {
            const int32_t lo  = p.blob_lo(s);
            const size_t  len = static_cast<size_t>(p.pos - lo) * cc.layers[0].n_kv * p.hp.hd * 2;
            for (int v = 0; v < 2; ++v) {
                if (!p.copy_kv(cc, s, v != 0, lo, p.pos, out + off, true)) {
                    err = "inkling2: state dump: a device copy failed";
                    return FNFL_ERROR;
                }
                off += len;
            }
        }
    }
    return FNFL_OK;
}

fnfl_status engine::state_load(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                               std::string & err) {
    impl & p = *p_;
    if (slot != 0 || src == nullptr || pfx == nullptr || bytes < static_cast<int64_t>(sizeof(blob_header))) {
        err = "inkling2: state adopt: no such slot, blob or prefix";
        return FNFL_BAD_REQUEST;
    }
    if (p.rj.active) {
        err = "inkling2: state adopt: a read is in progress";
        return FNFL_BAD_REQUEST;
    }
    blob_header h;
    std::memcpy(&h, src, sizeof(h));
    if (h.magic != k_blob_magic || h.version != k_blob_version || h.n_cards != p.n_cards ||
        h.n_slot != p.hp.n_slot() || h.swa_cells != p.lr.swa_cells || h.n_embd != p.hp.n_embd ||
        h.conv_ch != p.cards[0].conv_ch || h.n_conv != p.hp.n_conv || h.pos <= 0 || h.pos > p.n_ctx ||
        static_cast<int64_t>(h.pos) != n_pfx) {
        err = "inkling2: state adopt: the blob is not this engine's state of these tokens";
        return FNFL_BAD_REQUEST;
    }
    p.flush_commit();
    const int32_t keep_pos = p.pos;
    p.pos                  = h.pos;
    if (p.blob_bytes() != bytes) {
        p.pos = keep_pos;
        err   = "inkling2: state adopt: the blob's size does not match its header";
        return FNFL_BAD_REQUEST;
    }
    const auto * in  = static_cast<const uint8_t *>(src);
    size_t       off = sizeof(h);
    const size_t cb  = p.conv_floats() * sizeof(float);
    for (const card_ctx & cc : p.cards) {
        (void) cudaSetDevice(cc.device);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        if (cudaMemcpy(cc.conv_all, in + off, cb, cudaMemcpyHostToDevice) != cudaSuccess) {
            p.reset_state();
            err = "inkling2: state adopt: a device copy failed";
            return FNFL_ERROR;
        }
        off += cb;
        for (int32_t s = 0; s < p.hp.n_slot(); ++s) {
            const int32_t lo  = p.blob_lo(s);
            const size_t  len = static_cast<size_t>(p.pos - lo) * cc.layers[0].n_kv * p.hp.hd * 2;
            for (int v = 0; v < 2; ++v) {
                if (!p.copy_kv(cc, s, v != 0, lo, p.pos, const_cast<uint8_t *>(in + off), false)) {
                    p.reset_state();
                    err = "inkling2: state adopt: a device copy failed";
                    return FNFL_ERROR;
                }
                off += len;
            }
        }
    }
    p.tokens.assign(pfx, pfx + n_pfx);
    p.cpos      = p.pos;
    p.pending   = -1;
    p.bootstrap = false;
    p.ring_lo   = p.has_ring ? h.ring_lo : 0;
    p.ckpts.clear();
    p.ck_last = 0;
    p.take_ckpt(p.pos);
    if (p.has_dspark) {
        (void) cudaSetDevice(p.cards[0].device);
        p.dspark.reset(p.cards[0].stream);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(p.cards[0].stream));
    }
    return FNFL_OK;
}

bool engine::pool(fnfl_pool_report & out) const {
    out                = fnfl_pool_report{};
    out.on             = false;
    out.capacity_cells = p_->n_ctx;
    out.mapped[0]      = p_->pos;
    return true;
}

} // namespace fn::inkling2
