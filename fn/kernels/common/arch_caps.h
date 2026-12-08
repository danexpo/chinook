#pragma once

// Runtime GPU capability queries shared by Chinook's engines (pure host C++, HIP and CUDA).

#include <atomic>
#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

namespace fn::arch_caps {

struct device_caps {
    bool    valid            = false;
    bool    fp16_matrix_core = false; // CUDA sm_70+, HIP gfx11xx/gfx12xx/gfx9xx
    bool    rdna_wmma        = false; // HIP gfx11xx (RDNA3/3.5) or gfx12xx (RDNA4) Wave32 WMMA
    bool    unified_apu      = false; // integrated APU / unified CPU-GPU memory (e.g. Strix Halo gfx1151)
    bool    fp8_tc           = false; // CUDA sm_89+ (Ada/Hopper) or HIP gfx12xx (RDNA4)
    bool    volta_sm70       = false; // CUDA sm_70 (Volta)
    int32_t max_smem_optin   = 49152; // bytes per block (48 KiB Pascal, 64 KiB RDNA/Turing, 96+ KiB Volta/Ampere/Ada)
};

inline device_caps query_caps(int device) {
    static std::atomic<uint32_t> packed_cache[16] = {};
    if (device >= 0 && device < 16) {
        const uint32_t p = packed_cache[device].load(std::memory_order_relaxed);
        if ((p & 1u) != 0u) {
            device_caps c;
            c.valid            = true;
            c.fp16_matrix_core = ((p >> 1) & 1u) != 0u;
            c.rdna_wmma        = ((p >> 2) & 1u) != 0u;
            c.unified_apu      = ((p >> 3) & 1u) != 0u;
            c.fp8_tc           = ((p >> 4) & 1u) != 0u;
            c.volta_sm70       = ((p >> 5) & 1u) != 0u;
            c.max_smem_optin   = static_cast<int32_t>(p >> 8) * 1024;
            return c;
        }
    }

    device_caps    c;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
        c.valid = true;
#ifdef FNFL_HIP
        const bool is_gfx11 = std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
        const bool is_gfx12 = std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
        const bool is_gfx9  = std::strncmp(prop.gcnArchName, "gfx9", 4) == 0;
        const bool is_1151  = std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0;
        c.rdna_wmma         = is_gfx11 || is_gfx12;
        c.fp16_matrix_core  = is_gfx11 || is_gfx12 || is_gfx9;
        c.unified_apu       = (prop.integrated != 0) || is_1151;
        c.fp8_tc            = is_gfx12;
        c.max_smem_optin    = static_cast<int32_t>(prop.sharedMemPerBlock > 0 ? prop.sharedMemPerBlock : 65536);
#else
        c.fp16_matrix_core = prop.major >= 7;
        c.rdna_wmma        = false;
        c.unified_apu      = prop.integrated != 0;
        c.fp8_tc           = (prop.major > 8) || (prop.major == 8 && prop.minor >= 9);
        c.volta_sm70       = (prop.major == 7 && prop.minor == 0);
        int optin          = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess && optin > 0) {
            c.max_smem_optin = optin;
        } else {
            c.max_smem_optin = static_cast<int32_t>(prop.sharedMemPerBlock > 0 ? prop.sharedMemPerBlock : 49152);
        }
#endif
    }

    if (device >= 0 && device < 16 && c.valid) {
        const uint32_t kb = static_cast<uint32_t>(c.max_smem_optin / 1024);
        const uint32_t p  = 1u | (c.fp16_matrix_core ? 2u : 0u) | (c.rdna_wmma ? 4u : 0u) |
                            (c.unified_apu ? 8u : 0u) | (c.fp8_tc ? 16u : 0u) | (c.volta_sm70 ? 32u : 0u) | (kb << 8);
        packed_cache[device].store(p, std::memory_order_relaxed);
    }
    return c;
}

// True when the device has dedicated FP16 matrix/tensor cores (CUDA sm_70+ Volta/Turing/Ampere/Ada,
// AMD HIP gfx11xx RDNA3, gfx12xx RDNA4, or gfx9xx CDNA). False on Pascal sm_61 and RDNA2 gfx1030,
// where INT8 dp4a throughput exceeds FP16 GEMM for small per-expert MoE batches.
inline bool has_fp16_matrix_cores(int device) {
    return query_caps(device).fp16_matrix_core;
}

inline bool has_rdna_wmma(int device) {
    return query_caps(device).rdna_wmma;
}

inline bool is_unified_memory_apu(int device) {
    return query_caps(device).unified_apu;
}

inline bool has_fp8_tc(int device) {
    return query_caps(device).fp8_tc;
}

inline bool is_volta_sm70(int device) {
    return query_caps(device).volta_sm70;
}

inline int32_t max_optin_smem_bytes(int device) {
    return query_caps(device).max_smem_optin;
}

} // namespace fn::arch_caps
