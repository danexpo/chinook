#pragma once

// Runtime GPU capability queries shared by Chinook's engines (pure host C++, HIP and CUDA).

#include <atomic>
#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

namespace fn::arch {

// True when the device has dedicated FP16 matrix/tensor cores (CUDA sm_70+ Volta/Turing/Ampere/Ada,
// AMD HIP gfx11xx RDNA3, gfx12xx RDNA4, or gfx9xx CDNA). False on Pascal sm_61 and RDNA2 gfx1030,
// where INT8 dp4a throughput exceeds FP16 GEMM for small per-expert MoE batches.
inline bool has_fp16_matrix_cores(int device) {
    static std::atomic<int8_t> cache[16] = {};
    if (device >= 0 && device < 16) {
        const int8_t v = cache[device].load(std::memory_order_relaxed);
        if (v != 0) {
            return v > 0;
        }
    }
    cudaDeviceProp prop{};
    bool           has = false;
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
#ifdef FNFL_HIP
        has = std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
              std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 ||
              std::strncmp(prop.gcnArchName, "gfx9", 4) == 0;
#else
        has = prop.major >= 7;
#endif
    }
    if (device >= 0 && device < 16) {
        cache[device].store(has ? 1 : -1, std::memory_order_relaxed);
    }
    return has;
}

} // namespace fn::arch
