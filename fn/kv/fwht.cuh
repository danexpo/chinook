#pragma once

// Device Fast Walsh-Hadamard Transform (FWHT) for the KV substrate: D = 32, 64, 128, 256, 512.
//
// The transform is the normalized Sylvester-Hadamard matrix H_D / sqrt(D). It is orthonormal and symmetric, so it is
// its own inverse: applying it twice returns the input (up to F32 rounding). Rotating Q and K by the same H keeps every
// dot product q.k unchanged, and rotating V means the attention output comes out rotated, so one inverse transform of
// the reduced output vector undoes it. The CPU reference is fn/kv/kv_fwht_ref.cpp (fwht_ref).
//
// Two layouts, both plain warp-shuffle code (__shfl_xor_sync, 32-lane warps) that builds with nvcc (sm_61 / sm_70+)
// and with ROCm HIP Wave32 through fn/hip_shim/:
//   - fwht_warp<E>: one warp holds D = 32 E values in registers, lane l holding values [l E, l E + E). Strides below E
//     are in-register butterflies, strides E .. 16 E are xor shuffles. No shared memory, no barrier.
//   - fwht_block<D> / fwht_block_rt: one thread per value (thread d holds value d, blockDim >= D, all D threads call
//     it). Strides 1 .. 16 are xor shuffles, strides 32 .. D / 2 go through a caller-provided shared buffer of D floats
//     with two barriers a stage.

#include <cuda_runtime.h>

#include <cstdint>

namespace fn::kv {

// 1 / sqrt(D) for the supported power-of-two sizes (exact F32 constants, the same on host and device)
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr float fwht_scale(int32_t d) {
    return d == 32    ? 0.17677669529663688110f
           : d == 64  ? 0.125f
           : d == 128 ? 0.088388347648318440550f
           : d == 256 ? 0.0625f
           : d == 512 ? 0.044194173824159220275f
                      : 0.0f;
}

#if defined(__CUDACC__) || defined(__HIPCC__)

// Warp-register FWHT over D = 32 E values (lane l holds [l E, l E + E)). normalize: multiply by 1 / sqrt(D).
template <int E>
__device__ __forceinline__ void fwht_warp(float (&v)[E], int32_t lane, bool normalize = true) {
    static_assert(E == 1 || E == 2 || E == 4 || E == 8 || E == 16, "fwht_warp: E must be a power of two <= 16");
#pragma unroll
    for (int32_t h = 1; h < E; h <<= 1) {
#pragma unroll
        for (int32_t i = 0; i < E; ++i) {
            if ((i & h) == 0) {
                const float a = v[i];
                const float b = v[i + h];
                v[i]     = a + b;
                v[i + h] = a - b;
            }
        }
    }
#pragma unroll
    for (int32_t m = 1; m < 32; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int32_t i = 0; i < E; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], m);
            v[i] = hi ? (o - v[i]) : (v[i] + o);
        }
    }
    if (normalize) {
        constexpr float s = fwht_scale(32 * E);
#pragma unroll
        for (int32_t i = 0; i < E; ++i) v[i] *= s;
    }
}

// Unnormalized butterfly stages shared by the block variants: xor-shuffle strides 1 .. 16, then shared-memory strides
// 32 .. d_len / 2. Every one of the d_len threads must call it (it has barriers).
__device__ __forceinline__ float fwht_block_core(float x, int32_t d, float * s_buf, int32_t d_len) {
    const int32_t lane = d & 31;
#pragma unroll
    for (int32_t m = 1; m < 32; m <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, x, m);
        x = (lane & m) ? (o - x) : (x + o);
    }
    for (int32_t h = 32; h < d_len; h <<= 1) {
        __syncthreads(); // earlier readers of s_buf (a caller's or the previous stage's) are done
        s_buf[d] = x;
        __syncthreads();
        const float o = s_buf[d ^ h];
        x = (d & h) ? (o - x) : (x + o);
    }
    return x;
}

// Block FWHT, compile-time D (thread d holds value d). Returns the normalized transformed value d.
template <int D>
__device__ __forceinline__ float fwht_block(float x, int32_t d, float * s_buf) {
    static_assert(D == 32 || D == 64 || D == 128 || D == 256 || D == 512, "fwht_block: D must be 32 .. 512");
    return fwht_block_core(x, d, s_buf, D) * fwht_scale(D);
}

// Block FWHT, runtime d_len (one of 32 .. 512). Returns the normalized transformed value d.
__device__ __forceinline__ float fwht_block_rt(float x, int32_t d, float * s_buf, int32_t d_len) {
    return fwht_block_core(x, d, s_buf, d_len) * fwht_scale(d_len);
}

#endif // __CUDACC__ || __HIPCC__

} // namespace fn::kv
