#pragma once

// Batched coherent 16-byte P2P loads across 1..8 peer addresses with a single wait barrier.
// On AMD ROCm HIP (RDNA2/3/4), issuing N coherent global loads back-to-back before one
// s_waitcnt vmcnt(0) (gfx10/11) or s_wait_loadcnt 0 (gfx12) collapses N serialized PCIe
// round-trips into 1. On NVIDIA CUDA, volatile 16-byte loads overlap naturally via hardware
// scoreboarding until first use.

#include <cuda_runtime.h>

#include <cstdint>

namespace fn::p2p {

#ifdef FNFL_HIP
#if defined(__GFX12__)
#define FNFL_P2P_LD128(o, a) "global_load_b128 %" #o ", %" #a ", off scope:SCOPE_SYS th:TH_LOAD_BYPASS\n\t"
#define FNFL_P2P_WAIT128     "s_wait_loadcnt 0"
#else
#define FNFL_P2P_LD128(o, a) "global_load_dwordx4 %" #o ", %" #a ", off glc slc dlc\n\t"
#define FNFL_P2P_WAIT128     "s_waitcnt vmcnt(0)"
#endif
#endif

template <int N>
__device__ __forceinline__ void load_f4_batch(const float4 * const (&p)[N], float4 (&out)[N]) {
    static_assert(N >= 1 && N <= 8, "fn::p2p::load_f4_batch: N must be in 1..8");
#ifdef FNFL_HIP
    uint4 v[N];
    if constexpr (N == 1) {
        asm volatile(FNFL_P2P_LD128(0, 1) FNFL_P2P_WAIT128 : "=&v"(v[0]) : "v"(p[0]) : "memory");
    } else if constexpr (N == 2) {
        asm volatile(FNFL_P2P_LD128(0, 2) FNFL_P2P_LD128(1, 3) FNFL_P2P_WAIT128
                     : "=&v"(v[0]), "=&v"(v[1])
                     : "v"(p[0]), "v"(p[1])
                     : "memory");
    } else if constexpr (N == 3) {
        asm volatile(FNFL_P2P_LD128(0, 3) FNFL_P2P_LD128(1, 4) FNFL_P2P_LD128(2, 5) FNFL_P2P_WAIT128
                     : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2])
                     : "v"(p[0]), "v"(p[1]), "v"(p[2])
                     : "memory");
    } else if constexpr (N == 4) {
        asm volatile(FNFL_P2P_LD128(0, 4) FNFL_P2P_LD128(1, 5) FNFL_P2P_LD128(2, 6) FNFL_P2P_LD128(3, 7)
                         FNFL_P2P_WAIT128
                     : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3])
                     : "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3])
                     : "memory");
    } else if constexpr (N == 5) {
        asm volatile(FNFL_P2P_LD128(0, 5) FNFL_P2P_LD128(1, 6) FNFL_P2P_LD128(2, 7) FNFL_P2P_LD128(3, 8)
                         FNFL_P2P_LD128(4, 9) FNFL_P2P_WAIT128
                     : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]), "=&v"(v[4])
                     : "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]), "v"(p[4])
                     : "memory");
    } else if constexpr (N == 6) {
        asm volatile(FNFL_P2P_LD128(0, 6) FNFL_P2P_LD128(1, 7) FNFL_P2P_LD128(2, 8) FNFL_P2P_LD128(3, 9)
                         FNFL_P2P_LD128(4, 10) FNFL_P2P_LD128(5, 11) FNFL_P2P_WAIT128
                     : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]), "=&v"(v[4]), "=&v"(v[5])
                     : "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]), "v"(p[4]), "v"(p[5])
                     : "memory");
    } else if constexpr (N == 7) {
        asm volatile(FNFL_P2P_LD128(0, 7) FNFL_P2P_LD128(1, 8) FNFL_P2P_LD128(2, 9) FNFL_P2P_LD128(3, 10)
                         FNFL_P2P_LD128(4, 11) FNFL_P2P_LD128(5, 12) FNFL_P2P_LD128(6, 13) FNFL_P2P_WAIT128
                     : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]), "=&v"(v[4]), "=&v"(v[5]), "=&v"(v[6])
                     : "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]), "v"(p[4]), "v"(p[5]), "v"(p[6])
                     : "memory");
    } else {
        asm volatile(FNFL_P2P_LD128(0, 8) FNFL_P2P_LD128(1, 9) FNFL_P2P_LD128(2, 10) FNFL_P2P_LD128(3, 11)
                         FNFL_P2P_LD128(4, 12) FNFL_P2P_LD128(5, 13) FNFL_P2P_LD128(6, 14) FNFL_P2P_LD128(7, 15)
                             FNFL_P2P_WAIT128
                     : "=&v"(v[0]), "=&v"(v[1]), "=&v"(v[2]), "=&v"(v[3]), "=&v"(v[4]), "=&v"(v[5]), "=&v"(v[6]),
                       "=&v"(v[7])
                     : "v"(p[0]), "v"(p[1]), "v"(p[2]), "v"(p[3]), "v"(p[4]), "v"(p[5]), "v"(p[6]), "v"(p[7])
                     : "memory");
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        out[i] = make_float4(__uint_as_float(v[i].x), __uint_as_float(v[i].y), __uint_as_float(v[i].z),
                             __uint_as_float(v[i].w));
    }
#else
#pragma unroll
    for (int i = 0; i < N; ++i) {
        uint4 v;
        asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p[i])
                     : "memory");
        out[i] = make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
    }
#endif
}

#ifdef FNFL_HIP
#undef FNFL_P2P_LD128
#undef FNFL_P2P_WAIT128
#endif

} // namespace fn::p2p
