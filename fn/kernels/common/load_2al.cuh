#pragma once

// Zero-OOB 2-byte-aligned 32-bit and 64-bit global loads for raw GGUF weight blocks
// (Q8_0=34 B, Q4_0/IQ4_NL=18 B, Q6_K=210 B, IQ3_S=110 B).
//
// - On AMD ROCm HIP (RDNA2/3/4): unaligned 32/64-bit global loads are native single instructions.
// - On NVIDIA CUDA (sm_61..sm_89): 50% of 2-byte-aligned addresses are 4-byte aligned and use
//   native 32-bit __ldg loads (zero shifts/ORs). The remaining 50% use a guaranteed-in-bounds
//   4-byte-aligned middle load (p + 2) flanked by 16-bit loads (3 loads vs 4, zero OOB risk).

#include <cstdint>

namespace fn::ld2 {

__device__ __forceinline__ uint32_t u32(const uint8_t * p) {
#ifdef FNFL_HIP
    return *reinterpret_cast<const uint32_t *>(p);
#else
    if ((reinterpret_cast<uintptr_t>(p) & 2u) == 0u) {
        return __ldg(reinterpret_cast<const uint32_t *>(p));
    }
    const uint16_t * q = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(__ldg(q)) | (static_cast<uint32_t>(__ldg(q + 1)) << 16);
#endif
}

__device__ __forceinline__ uint2 u64(const uint8_t * p) {
#ifdef FNFL_HIP
    return *reinterpret_cast<const uint2 *>(p);
#else
    if ((reinterpret_cast<uintptr_t>(p) & 2u) == 0u) {
        const uint32_t * q = reinterpret_cast<const uint32_t *>(p);
        return make_uint2(__ldg(q), __ldg(q + 1));
    }
    const uint16_t * q   = reinterpret_cast<const uint16_t *>(p);
    const uint32_t   h0  = static_cast<uint32_t>(__ldg(q));
    const uint32_t   mid = __ldg(reinterpret_cast<const uint32_t *>(p + 2));
    const uint32_t   h3  = static_cast<uint32_t>(__ldg(q + 3));
    return make_uint2(h0 | (mid << 16), (mid >> 16) | (h3 << 16));
#endif
}

} // namespace fn::ld2
