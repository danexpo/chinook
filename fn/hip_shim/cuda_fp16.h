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

template <int MASK>
__device__ __forceinline__ uint32_t fnfl_hip_dpp_quad(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), MASK, 0xf, 0xf, true));
}

__device__ __forceinline__ uint32_t fnfl_hip_pl16_e(uint32_t v) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlane16(static_cast<int>(v), static_cast<int>(v), 0x66442200u, 0xeeccaa88u, false, false));
}

__device__ __forceinline__ uint32_t fnfl_hip_plx16_e(uint32_t v) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v), 0x66442200u, 0xeeccaa88u, false, false));
}

__device__ __forceinline__ uint32_t fnfl_hip_pl16_o(uint32_t v) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlane16(static_cast<int>(v), static_cast<int>(v), 0x77553311u, 0xffddbb99u, false, false));
}

__device__ __forceinline__ uint32_t fnfl_hip_plx16_o(uint32_t v) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v), 0x77553311u, 0xffddbb99u, false, false));
}

__device__ __forceinline__ uint32_t fnfl_hip_plx16_id(uint32_t v) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(v), static_cast<int>(v), 0x76543210u, 0xfedcba98u, false, false));
}

struct fnfl_hip_mma884_a {
    fnfl_f16x2 lo[2];
    fnfl_f16x2 hi[2];
};

struct fnfl_hip_mma884_b {
    fnfl_f16x2 lo[4];
    fnfl_f16x2 hi[4];
};

__device__ __forceinline__ fnfl_hip_mma884_a fnfl_hip_mma884_aprep(uint32_t a0, uint32_t a1) {
    fnfl_hip_mma884_a r;
    r.lo[0] = fnfl_u32_as_f16x2(fnfl_hip_dpp_quad<0x44>(a0));
    r.lo[1] = fnfl_u32_as_f16x2(fnfl_hip_dpp_quad<0xee>(a0));
    r.hi[0] = fnfl_u32_as_f16x2(fnfl_hip_dpp_quad<0x44>(a1));
    r.hi[1] = fnfl_u32_as_f16x2(fnfl_hip_dpp_quad<0xee>(a1));
    return r;
}

__device__ __forceinline__ fnfl_hip_mma884_b fnfl_hip_mma884_bprep(uint32_t b0, uint32_t b1) {
    const bool     hi_h  = (__lane_id() & 16) != 0;
    const uint32_t b0_e  = fnfl_hip_pl16_e(b0);
    const uint32_t b0_eo = fnfl_hip_plx16_e(b0);
    const uint32_t b0_o  = fnfl_hip_pl16_o(b0);
    const uint32_t b0_oo = fnfl_hip_plx16_o(b0);
    const uint32_t b1_e  = fnfl_hip_pl16_e(b1);
    const uint32_t b1_eo = fnfl_hip_plx16_e(b1);
    const uint32_t b1_o  = fnfl_hip_pl16_o(b1);
    const uint32_t b1_oo = fnfl_hip_plx16_o(b1);
    fnfl_hip_mma884_b r;
    r.lo[0] = fnfl_u32_as_f16x2(hi_h ? b0_eo : b0_e);
    r.lo[1] = fnfl_u32_as_f16x2(hi_h ? b0_oo : b0_o);
    r.lo[2] = fnfl_u32_as_f16x2(hi_h ? b0_e  : b0_eo);
    r.lo[3] = fnfl_u32_as_f16x2(hi_h ? b0_o  : b0_oo);
    r.hi[0] = fnfl_u32_as_f16x2(hi_h ? b1_eo : b1_e);
    r.hi[1] = fnfl_u32_as_f16x2(hi_h ? b1_oo : b1_o);
    r.hi[2] = fnfl_u32_as_f16x2(hi_h ? b1_e  : b1_eo);
    r.hi[3] = fnfl_u32_as_f16x2(hi_h ? b1_o  : b1_oo);
    return r;
}

__device__ __forceinline__ void fnfl_hip_mma884_core(float (&d)[8], const fnfl_hip_mma884_a & a,
                                                     const fnfl_hip_mma884_b & b) {
    d[0] = __builtin_amdgcn_fdot2(a.lo[0], b.lo[0], d[0], false);
    d[0] = __builtin_amdgcn_fdot2(a.hi[0], b.hi[0], d[0], false);
    d[1] = __builtin_amdgcn_fdot2(a.lo[0], b.lo[1], d[1], false);
    d[1] = __builtin_amdgcn_fdot2(a.hi[0], b.hi[1], d[1], false);
    d[2] = __builtin_amdgcn_fdot2(a.lo[1], b.lo[0], d[2], false);
    d[2] = __builtin_amdgcn_fdot2(a.hi[1], b.hi[0], d[2], false);
    d[3] = __builtin_amdgcn_fdot2(a.lo[1], b.lo[1], d[3], false);
    d[3] = __builtin_amdgcn_fdot2(a.hi[1], b.hi[1], d[3], false);
    d[4] = __builtin_amdgcn_fdot2(a.lo[0], b.lo[2], d[4], false);
    d[4] = __builtin_amdgcn_fdot2(a.hi[0], b.hi[2], d[4], false);
    d[5] = __builtin_amdgcn_fdot2(a.lo[0], b.lo[3], d[5], false);
    d[5] = __builtin_amdgcn_fdot2(a.hi[0], b.hi[3], d[5], false);
    d[6] = __builtin_amdgcn_fdot2(a.lo[1], b.lo[2], d[6], false);
    d[6] = __builtin_amdgcn_fdot2(a.hi[1], b.hi[2], d[6], false);
    d[7] = __builtin_amdgcn_fdot2(a.lo[1], b.lo[3], d[7], false);
    d[7] = __builtin_amdgcn_fdot2(a.hi[1], b.hi[3], d[7], false);
}

__device__ __forceinline__ void fnfl_hip_mma884_with_b(float (&d)[8], uint32_t a0, uint32_t a1,
                                                       const fnfl_hip_mma884_b & b) {
    fnfl_hip_mma884_core(d, fnfl_hip_mma884_aprep(a0, a1), b);
}

__device__ __forceinline__ void fnfl_hip_mma884_with_a(float (&d)[8], const fnfl_hip_mma884_a & a,
                                                       uint32_t b0, uint32_t b1) {
    fnfl_hip_mma884_core(d, a, fnfl_hip_mma884_bprep(b0, b1));
}

// Drop-in Wave32 RDNA2 HIP implementation of Volta mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32
// Uses 1-cycle DPP quad_perm + 2-cycle v_permlane16/x16 + 2x-rate v_dot2c_f32_f16 (zero ds_bpermute / LDS traffic).
__device__ __forceinline__ void fnfl_hip_mma884(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    fnfl_hip_mma884_core(d, fnfl_hip_mma884_aprep(a0, a1), fnfl_hip_mma884_bprep(b0, b1));
}

// Drop-in Wave32 RDNA2 HIP implementation of Volta mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32
// Uses v_permlanex16 + DPP quad_perm (zero ds_bpermute / LDS traffic).
__device__ __forceinline__ void fnfl_hip_mma884_rr(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
    const int      lane  = static_cast<int>(__lane_id());
    const bool     hi_a  = (lane & 2) != 0;
    const bool     hi_h  = (lane & 16) != 0;
    const uint32_t b0_x  = fnfl_hip_plx16_id(b0);
    const uint32_t b1_x  = fnfl_hip_plx16_id(b1);
    const uint32_t b0_lo = hi_h ? b0_x : b0;
    const uint32_t b0_hi = hi_h ? b0   : b0_x;
    const uint32_t b1_lo = hi_h ? b1_x : b1;
    const uint32_t b1_hi = hi_h ? b1   : b1_x;

    // Compute all quad broadcasts unconditionally BEFORE selecting with divergent hi_a,
    // so Clang never emits s_and_saveexec around v_mov_b32_dpp (which would mask off source lanes).
    const uint32_t b0_lo_0 = fnfl_hip_dpp_quad<0x00>(b0_lo);
    const uint32_t b1_lo_0 = fnfl_hip_dpp_quad<0x00>(b1_lo);
    const uint32_t b0_lo_1 = fnfl_hip_dpp_quad<0x55>(b0_lo);
    const uint32_t b1_lo_1 = fnfl_hip_dpp_quad<0x55>(b1_lo);
    const uint32_t b0_lo_2 = fnfl_hip_dpp_quad<0xaa>(b0_lo);
    const uint32_t b1_lo_2 = fnfl_hip_dpp_quad<0xaa>(b1_lo);
    const uint32_t b0_lo_3 = fnfl_hip_dpp_quad<0xff>(b0_lo);
    const uint32_t b1_lo_3 = fnfl_hip_dpp_quad<0xff>(b1_lo);

    const uint32_t b0_hi_0 = fnfl_hip_dpp_quad<0x00>(b0_hi);
    const uint32_t b1_hi_0 = fnfl_hip_dpp_quad<0x00>(b1_hi);
    const uint32_t b0_hi_1 = fnfl_hip_dpp_quad<0x55>(b0_hi);
    const uint32_t b1_hi_1 = fnfl_hip_dpp_quad<0x55>(b1_hi);
    const uint32_t b0_hi_2 = fnfl_hip_dpp_quad<0xaa>(b0_hi);
    const uint32_t b1_hi_2 = fnfl_hip_dpp_quad<0xaa>(b1_hi);
    const uint32_t b0_hi_3 = fnfl_hip_dpp_quad<0xff>(b0_hi);
    const uint32_t b1_hi_3 = fnfl_hip_dpp_quad<0xff>(b1_hi);

    const uint32_t wl[4] = {
        hi_a ? b1_lo_0 : b0_lo_0,
        hi_a ? b1_lo_1 : b0_lo_1,
        hi_a ? b1_lo_2 : b0_lo_2,
        hi_a ? b1_lo_3 : b0_lo_3,
    };
    const uint32_t wh[4] = {
        hi_a ? b1_hi_0 : b0_hi_0,
        hi_a ? b1_hi_1 : b0_hi_1,
        hi_a ? b1_hi_2 : b0_hi_2,
        hi_a ? b1_hi_3 : b0_hi_3,
    };

    fnfl_hip_mma884_b b;
    b.lo[0] = fnfl_u32_as_f16x2((wl[0] & 0xffffu) | (wl[1] << 16));
    b.lo[1] = fnfl_u32_as_f16x2((wl[0] >> 16) | (wl[1] & 0xffff0000u));
    b.lo[2] = fnfl_u32_as_f16x2((wh[0] & 0xffffu) | (wh[1] << 16));
    b.lo[3] = fnfl_u32_as_f16x2((wh[0] >> 16) | (wh[1] & 0xffff0000u));
    b.hi[0] = fnfl_u32_as_f16x2((wl[2] & 0xffffu) | (wl[3] << 16));
    b.hi[1] = fnfl_u32_as_f16x2((wl[2] >> 16) | (wl[3] & 0xffff0000u));
    b.hi[2] = fnfl_u32_as_f16x2((wh[2] & 0xffffu) | (wh[3] << 16));
    b.hi[3] = fnfl_u32_as_f16x2((wh[2] >> 16) | (wh[3] & 0xffff0000u));
    fnfl_hip_mma884_with_b(d, a0, a1, b);
}
#endif
