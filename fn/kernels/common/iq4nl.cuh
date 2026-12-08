#pragma once

// Register-packed ALU lookup for the 16-entry IQ4_NL / IQ4_XS codebook:
//   {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
// Avoids divergent __constant__ memory loads, which serialize warps up to 16-way on NVIDIA CUDA
// and incur scalar/vector constant traffic on AMD ROCm HIP.

#include <cstdint>

namespace fn::iq4nl {

// Single nibble (0..15) -> signed int8 value in [-127, 113].
__device__ __forceinline__ int32_t val(uint32_t nib) {
    const uint32_t n = nib & 0xFu;
#ifdef FNFL_HIP
    const uint64_t tab = (n & 8u) ? 0x7159453526190D01ull : 0xF6EADDCFBFAD9881ull;
    return static_cast<int8_t>(static_cast<uint32_t>(tab >> ((n & 7u) << 3)) & 0xffu);
#else
    const uint32_t lo = (n & 8u) ? 0x26190D01u : 0xBFAD9881u;
    const uint32_t hi = (n & 8u) ? 0x71594535u : 0xF6EADDCFu;
    return static_cast<int8_t>(__byte_perm(lo, hi, n & 7u) & 0xffu);
#endif
}

// 4 low nibbles (one per byte of u) -> 4 packed signed int8 IQ4_NL codes in one uint32_t.
__device__ __forceinline__ uint32_t lut4_lo(uint32_t u) {
#ifdef FNFL_HIP
    const uint32_t sel = u & 0x07070707u;
    const uint32_t lo  = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel); // codebook[0..7]
    const uint32_t hi  = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel); // codebook[8..15]
    const uint32_t m   = ((u & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
#else
    const uint32_t sel_b = u & 0x07070707u;
    const uint32_t t     = sel_b | (sel_b >> 4);
    const uint32_t sel   = (t & 0x0077u) | ((t >> 8) & 0x7700u);
    const uint32_t lo    = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, sel); // codebook[0..7]
    const uint32_t hi    = __byte_perm(0x26190D01u, 0x71594535u, sel); // codebook[8..15]
    const uint32_t m     = ((u & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
#endif
}

// 4 high nibbles (one per byte of u) -> 4 packed signed int8 IQ4_NL codes in one uint32_t.
__device__ __forceinline__ uint32_t lut4_hi(uint32_t u) {
    return lut4_lo(u >> 4);
}

} // namespace fn::iq4nl
