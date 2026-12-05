#pragma once

// Pascal (sm_6x) stand-ins for the sm_70+ features the kernels use, chosen in the device pass only
// (`__CUDA_ARCH__ < 700`): on sm_70+ every name below expands or inlines to exactly the code it replaced, and under
// FNFL_HIP to the HIP shim's definitions (fn/hip_shim/cuda_runtime.h), so neither changes. The m8n8k4 tensor-core
// product is fn/kernels/mma_sm61.cuh.

#include <cstdint>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700 && !defined(FNFL_HIP)
#    define FNFL_SM61 1
#endif

// __grid_constant__ (compute_70+): on Pascal a plain const kernel parameter (one whose address is taken is read
// from the parameter bank or copied first; same values). The host pass keeps the annotation; the launch ABI is the same.
#ifdef FNFL_SM61
#    define FNFL_GRID_CONSTANT
#else
#    define FNFL_GRID_CONSTANT __grid_constant__
#endif

// a lambda's inlining forced on Pascal only (`[&](auto x) FNFL_SM61_INLINE { ... }`): the m8n8k4 emulation
// (fn/kernels/mma_sm61.cuh) grows bodies past nvcc's inlining limit, and an outlined body with more registers than its
// kernel's __launch_bounds__ allow is a ptxas error. Empty elsewhere (no change on sm_70+ or HIP).
#ifdef FNFL_SM61
#    define FNFL_SM61_INLINE __attribute__((always_inline))
#else
#    define FNFL_SM61_INLINE
#endif

#if defined(__CUDACC__) || defined(FNFL_HIP)

#include <cuda_runtime.h>

#include <type_traits>

// __nanosleep (sm_70+): the polls that call it simply spin on Pascal
__device__ __forceinline__ void fnfl_nanosleep(uint32_t ns) {
#ifdef FNFL_SM61
    (void) ns;
#else
    __nanosleep(ns);
#endif
}

// __match_any_sync (sm_70+) on a 32-bit value: on Pascal, peel off one value class a round (a leader's value by
// shuffle, its class by ballot); every lane of mask must call it, as for the intrinsic
template <class T> __device__ __forceinline__ uint32_t fnfl_match_any_sync(uint32_t mask, T v) {
    static_assert(std::is_integral_v<T> && sizeof(T) == 4, "fnfl_match_any_sync: 32-bit integers");
#ifdef FNFL_SM61
    uint32_t left = mask, mine = 0u;
    while (left != 0u) {
        const int32_t leader = __ffs(static_cast<int32_t>(left)) - 1;
        const T       lv     = __shfl_sync(mask, v, leader);
        const uint32_t eq    = __ballot_sync(mask, v == lv);
        if (v == lv) {
            mine = eq;
        }
        left &= ~eq;
    }
    return mine;
#else
    return __match_any_sync(mask, v);
#endif
}

#endif  // __CUDACC__ || FNFL_HIP
