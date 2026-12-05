#pragma once
#include "cuda_runtime.h"
#include <hip/hip_fp16.h>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
using fnfl_f16x2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ fnfl_f16x2 fnfl_u32_as_f16x2(uint32_t w) {
    fnfl_f16x2 v;
    __builtin_memcpy(&v, &w, sizeof(v));
    return v;
}

// Drop-in Wave32 RDNA2 HIP implementation of Volta mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
// Uses native 2x-rate v_dot2_f32_f16 (__builtin_amdgcn_fdot2) and fast quad XOR shuffles.
__device__ __forceinline__ void fnfl_hip_mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    const int  lane = static_cast<int>(threadIdx.x & 31);
    const bool hi_a = (lane & 2) != 0;
    const bool odd  = (lane & 1) != 0;
    const bool hi_h = (lane & 16) != 0;

    // A rows: lr[0] = lane & ~2, lr[1] = lane | 2 (single quad XOR-by-2)
    const uint32_t a0_x = __shfl_xor(a0, 2);
    const uint32_t a1_x = __shfl_xor(a1, 2);
    const fnfl_f16x2 a_lo[2] = { fnfl_u32_as_f16x2(hi_a ? a0_x : a0), fnfl_u32_as_f16x2(hi_a ? a0 : a0_x) };
    const fnfl_f16x2 a_hi[2] = { fnfl_u32_as_f16x2(hi_a ? a1_x : a1), fnfl_u32_as_f16x2(hi_a ? a1 : a1_x) };

    // B cols: lc[0..3] = {qp|(lane&2), qp|(lane&2)|1, 16|qp|(lane&2), 16|qp|(lane&2)|1}
    const uint32_t b0_x1 = __shfl_xor(b0, 1);
    const uint32_t b1_x1 = __shfl_xor(b1, 1);
    const uint32_t b0_e  = odd ? b0_x1 : b0;
    const uint32_t b0_o  = odd ? b0 : b0_x1;
    const uint32_t b1_e  = odd ? b1_x1 : b1;
    const uint32_t b1_o  = odd ? b1 : b1_x1;

    const uint32_t b0_eo = __shfl_xor(b0_e, 16);
    const uint32_t b0_oo = __shfl_xor(b0_o, 16);
    const uint32_t b1_eo = __shfl_xor(b1_e, 16);
    const uint32_t b1_oo = __shfl_xor(b1_o, 16);

    const fnfl_f16x2 b_lo[4] = {
        fnfl_u32_as_f16x2(hi_h ? b0_eo : b0_e),
        fnfl_u32_as_f16x2(hi_h ? b0_oo : b0_o),
        fnfl_u32_as_f16x2(hi_h ? b0_e : b0_eo),
        fnfl_u32_as_f16x2(hi_h ? b0_o : b0_oo),
    };
    const fnfl_f16x2 b_hi[4] = {
        fnfl_u32_as_f16x2(hi_h ? b1_eo : b1_e),
        fnfl_u32_as_f16x2(hi_h ? b1_oo : b1_o),
        fnfl_u32_as_f16x2(hi_h ? b1_e : b1_eo),
        fnfl_u32_as_f16x2(hi_h ? b1_o : b1_oo),
    };

    d[0] = __builtin_amdgcn_fdot2(a_lo[0], b_lo[0], d[0], false);
    d[0] = __builtin_amdgcn_fdot2(a_hi[0], b_hi[0], d[0], false);
    d[1] = __builtin_amdgcn_fdot2(a_lo[0], b_lo[1], d[1], false);
    d[1] = __builtin_amdgcn_fdot2(a_hi[0], b_hi[1], d[1], false);
    d[2] = __builtin_amdgcn_fdot2(a_lo[1], b_lo[0], d[2], false);
    d[2] = __builtin_amdgcn_fdot2(a_hi[1], b_hi[0], d[2], false);
    d[3] = __builtin_amdgcn_fdot2(a_lo[1], b_lo[1], d[3], false);
    d[3] = __builtin_amdgcn_fdot2(a_hi[1], b_hi[1], d[3], false);
    d[4] = __builtin_amdgcn_fdot2(a_lo[0], b_lo[2], d[4], false);
    d[4] = __builtin_amdgcn_fdot2(a_hi[0], b_hi[2], d[4], false);
    d[5] = __builtin_amdgcn_fdot2(a_lo[0], b_lo[3], d[5], false);
    d[5] = __builtin_amdgcn_fdot2(a_hi[0], b_hi[3], d[5], false);
    d[6] = __builtin_amdgcn_fdot2(a_lo[1], b_lo[2], d[6], false);
    d[6] = __builtin_amdgcn_fdot2(a_hi[1], b_hi[2], d[6], false);
    d[7] = __builtin_amdgcn_fdot2(a_lo[1], b_lo[3], d[7], false);
    d[7] = __builtin_amdgcn_fdot2(a_hi[1], b_hi[3], d[7], false);
}

// Drop-in Wave32 RDNA2 HIP implementation of Volta mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32
// B row-major: lane holds row k = (lane & 3), cols 0..3 (lane < 16) or cols 4..7 (lane >= 16).
__device__ __forceinline__ void fnfl_hip_mma884_rr(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    const int  lane = static_cast<int>(threadIdx.x & 31);
    const int  qp   = lane & 12;
    const bool hi_a = (lane & 2) != 0;

    const uint32_t a0_x = __shfl_xor(a0, 2);
    const uint32_t a1_x = __shfl_xor(a1, 2);
    const fnfl_f16x2 a_lo[2] = { fnfl_u32_as_f16x2(hi_a ? a0_x : a0), fnfl_u32_as_f16x2(hi_a ? a0 : a0_x) };
    const fnfl_f16x2 a_hi[2] = { fnfl_u32_as_f16x2(hi_a ? a1_x : a1), fnfl_u32_as_f16x2(hi_a ? a1 : a1_x) };

    uint32_t wl[4], wh[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w0_lo = __shfl(b0, qp | k);
        const uint32_t w1_lo = __shfl(b1, qp | k);
        const uint32_t w0_hi = __shfl(b0, qp | 16 | k);
        const uint32_t w1_hi = __shfl(b1, qp | 16 | k);
        wl[k] = hi_a ? w1_lo : w0_lo;
        wh[k] = hi_a ? w1_hi : w0_hi;
    }

    const fnfl_f16x2 b_lo[4] = {
        fnfl_u32_as_f16x2((wl[0] & 0xffffu) | (wl[1] << 16)),
        fnfl_u32_as_f16x2((wl[0] >> 16) | (wl[1] & 0xffff0000u)),
        fnfl_u32_as_f16x2((wh[0] & 0xffffu) | (wh[1] << 16)),
        fnfl_u32_as_f16x2((wh[0] >> 16) | (wh[1] & 0xffff0000u)),
    };
    const fnfl_f16x2 b_hi[4] = {
        fnfl_u32_as_f16x2((wl[2] & 0xffffu) | (wl[3] << 16)),
        fnfl_u32_as_f16x2((wl[2] >> 16) | (wl[3] & 0xffff0000u)),
        fnfl_u32_as_f16x2((wh[2] & 0xffffu) | (wh[3] << 16)),
        fnfl_u32_as_f16x2((wh[2] >> 16) | (wh[3] & 0xffff0000u)),
    };

    d[0] = __builtin_amdgcn_fdot2(a_lo[0], b_lo[0], d[0], false);
    d[0] = __builtin_amdgcn_fdot2(a_hi[0], b_hi[0], d[0], false);
    d[1] = __builtin_amdgcn_fdot2(a_lo[0], b_lo[1], d[1], false);
    d[1] = __builtin_amdgcn_fdot2(a_hi[0], b_hi[1], d[1], false);
    d[2] = __builtin_amdgcn_fdot2(a_lo[1], b_lo[0], d[2], false);
    d[2] = __builtin_amdgcn_fdot2(a_hi[1], b_hi[0], d[2], false);
    d[3] = __builtin_amdgcn_fdot2(a_lo[1], b_lo[1], d[3], false);
    d[3] = __builtin_amdgcn_fdot2(a_hi[1], b_hi[1], d[3], false);
    d[4] = __builtin_amdgcn_fdot2(a_lo[0], b_lo[2], d[4], false);
    d[4] = __builtin_amdgcn_fdot2(a_hi[0], b_hi[2], d[4], false);
    d[5] = __builtin_amdgcn_fdot2(a_lo[0], b_lo[3], d[5], false);
    d[5] = __builtin_amdgcn_fdot2(a_hi[0], b_hi[3], d[5], false);
    d[6] = __builtin_amdgcn_fdot2(a_lo[1], b_lo[2], d[6], false);
    d[6] = __builtin_amdgcn_fdot2(a_hi[1], b_hi[2], d[6], false);
    d[7] = __builtin_amdgcn_fdot2(a_lo[1], b_lo[3], d[7], false);
    d[7] = __builtin_amdgcn_fdot2(a_hi[1], b_hi[3], d[7], false);
}
#endif
