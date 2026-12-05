#pragma once

// Pascal (sm_6x, no tensor cores) software stand-ins for Volta's mma.sync.aligned.m8n8k4.{row.col,row.row}
// .f32.f16.f16.f32 (HMMA.884, F32 accumulators), for the call sites' `__CUDA_ARCH__ < 700` branches. sm_70+ keeps
// its inline PTX and FNFL_HIP its Wave32 shim (fn/hip_shim/cuda_fp16.h): neither includes any code from here.
//
// Fragments (PTX ISA 9.7.14.5.1, m8n8k4 .f16 / .f32), per quadpair p = (lane >> 2) & 3 (lanes 4p .. 4p + 3 and
// 4p + 16 .. 4p + 19, an independent 8 x 8 x 4 product), h = lane >= 16:
//   A .row: halves {a0.lo, a0.hi, a1.lo, a1.hi} = A[lane % 4 + 4h][0..3]
//   B .col: halves {b0.lo, b0.hi, b1.lo, b1.hi} = B[0..3][lane % 4 + 4h]
//   B .row: halves {b0.lo, b0.hi, b1.lo, b1.hi} = B[lane % 4][4h + 0..3]
//   D: d[i] = D[(lane & 1) + (i & 2) + 4h][(i & 4) + (lane & 2) + (i & 1)]
// so a lane needs A rows (lane & 1) + 2j + 4h, j = 0, 1 (from quadpair lane (lane & 1) | 2j | (lane & 16)) and B
// columns (lane & 2) + k + 4m, k, m = 0, 1. The emulation fetches them with __shfl_sync (12 shuffles .col, 20 .row)
// and forms each d[i] as four F32 FMAs in K order (FP16 x FP16 products are exact in F32), the same order as the HIP
// shim's two fdot2 steps. Full-rate F32 FMA on sm_61 (FP16 arithmetic there is 1/64 rate).
//
// Numerics: identical lane mapping and products; the sum rounds as four round-to-nearest FMAs, whereas Volta's
// HMMA.884 aligns and truncates its four products and C in one adder. Results agree exactly whenever the partial
// sums are representable (e.g. the exact FP16-integer dots of the quantized paths) and otherwise to within a few
// F32 ulps (as the HIP shim). Every lane of the warp must call it (as mma.sync.aligned requires).
//
// The core takes a fetch functor (reg 0..3 = a0, a1, b0, b1; source lane) so a host-side warp simulation can check
// the mapping (fn/kernels/mma_sm61_test.cu).

#if !defined(FNFL_HIP)  // HIP: fn/hip_shim/cuda_fp16.h's fnfl_hip_mma884*; nothing here

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#    include <cuda_fp16.h>
#    define FNFL_SM61_HD __host__ __device__ __forceinline__
#    if defined(__CUDA_ARCH__)
#        define FNFL_SM61_UNROLL _Pragma("unroll")
#    else
#        define FNFL_SM61_UNROLL
#    endif
#else
#    define FNFL_SM61_HD inline
#    define FNFL_SM61_UNROLL
#endif

namespace fn::sm61 {

// the FP16 in the low 16 bits of w, widened exactly to F32
FNFL_SM61_HD float h2f(uint32_t w) {
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half(static_cast<unsigned short>(w & 0xffffu)));
#else
    const uint32_t s = (w & 0x8000u) << 16, e = (w >> 10) & 0x1fu, m = w & 0x3ffu;
    uint32_t       f;
    if (e == 0x1fu) {
        f = s | 0x7f800000u | (m << 13);
    } else if (e != 0) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0) {
        f = s;
    } else {  // subnormal: normalize
        uint32_t ee = 113u, mm = m;
        while ((mm & 0x400u) == 0) {
            mm <<= 1;
            --ee;
        }
        f = s | (ee << 23) | ((mm & 0x3ffu) << 13);
    }
    float r;
    __builtin_memcpy(&r, &f, sizeof r);
    return r;
#endif
}

FNFL_SM61_HD float fma4(float d, float a0, float a1, float a2, float a3, float b0, float b1, float b2, float b3) {
    d = fmaf(a0, b0, d);
    d = fmaf(a1, b1, d);
    d = fmaf(a2, b2, d);
    return fmaf(a3, b3, d);
}

// shared tail: a[j][t] = A row (lane & 1) + 2j + 4h, b[k + 2m][t] = B column (lane & 2) + k + 4m
FNFL_SM61_HD void accumulate(float (&d)[8], const float (&a)[2][4], const float (&b)[4][4]) {
FNFL_SM61_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int j = (i >> 1) & 1, c = (i & 1) | ((i >> 1) & 2);
        d[i] = fma4(d[i], a[j][0], a[j][1], a[j][2], a[j][3], b[c][0], b[c][1], b[c][2], b[c][3]);
    }
}

template <class Fetch> FNFL_SM61_HD void load_a(float (&a)[2][4], int lane, const Fetch & fetch) {
    const int base = (lane & 12) | (lane & 16) | (lane & 1);
FNFL_SM61_UNROLL
    for (int j = 0; j < 2; ++j) {
        const uint32_t w0 = fetch(0, base | (j << 1));
        const uint32_t w1 = fetch(1, base | (j << 1));
        a[j][0] = h2f(w0);
        a[j][1] = h2f(w0 >> 16);
        a[j][2] = h2f(w1);
        a[j][3] = h2f(w1 >> 16);
    }
}

// mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
template <class Fetch> FNFL_SM61_HD void mma884_rc(float (&d)[8], int lane, const Fetch & fetch) {
    float a[2][4], b[4][4];
    load_a(a, lane, fetch);
    const int base = (lane & 12) | (lane & 2);
FNFL_SM61_UNROLL
    for (int c = 0; c < 4; ++c) {  // c = k + 2m: column (lane & 2) + k + 4m, held by quadpair lane (lane & 2) | k | 16m
        const int      src = base | (c & 1) | ((c & 2) << 3);
        const uint32_t w0  = fetch(2, src);
        const uint32_t w1  = fetch(3, src);
        b[c][0] = h2f(w0);
        b[c][1] = h2f(w0 >> 16);
        b[c][2] = h2f(w1);
        b[c][3] = h2f(w1 >> 16);
    }
    accumulate(d, a, b);
}

// mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32: B[t][(lane & 2) + k + 4m] is half k of quadpair lane t | 16m's
// b0 (lane & 2 == 0) or b1
template <class Fetch> FNFL_SM61_HD void mma884_rr(float (&d)[8], int lane, const Fetch & fetch) {
    float a[2][4], b[4][4];
    load_a(a, lane, fetch);
    const bool hi = (lane & 2) != 0;
FNFL_SM61_UNROLL
    for (int m = 0; m < 2; ++m) {
FNFL_SM61_UNROLL
        for (int t = 0; t < 4; ++t) {
            const int      src = (lane & 12) | t | (m << 4);
            const uint32_t w0  = fetch(2, src);  // both fetched: a shuffle sends the source's value, every lane
            const uint32_t w1  = fetch(3, src);  // must take part
            const uint32_t w   = hi ? w1 : w0;
            b[2 * m][t]     = h2f(w);
            b[2 * m + 1][t] = h2f(w >> 16);
        }
    }
    accumulate(d, a, b);
}

#if defined(__CUDACC__)
struct shfl_fetch {
    uint32_t r[4];
    __device__ __forceinline__ uint32_t operator()(int reg, int src) const {
        return __shfl_sync(0xffffffffu, r[reg], src);
    }
};

__device__ __forceinline__ int lane_id() {
    uint32_t l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));  // the hardware lane (valid for any block shape)
    return static_cast<int>(l);
}
#endif  // __CUDACC__

}  // namespace fn::sm61

#if defined(__CUDACC__)
// Drop-in Pascal stand-in for mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {d}, {a0, a1}, {b0, b1}, {d}
__device__ __forceinline__ void fnfl_sm61_mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    fn::sm61::mma884_rc(d, fn::sm61::lane_id(), fn::sm61::shfl_fetch{ { a0, a1, b0, b1 } });
}

// Drop-in Pascal stand-in for mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {d}, {a0, a1}, {b0, b1}, {d}
__device__ __forceinline__ void fnfl_sm61_mma884_rr(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0,
                                                    uint32_t b1) {
    fn::sm61::mma884_rr(d, fn::sm61::lane_id(), fn::sm61::shfl_fetch{ { a0, a1, b0, b1 } });
}
#endif

#endif  // !FNFL_HIP
