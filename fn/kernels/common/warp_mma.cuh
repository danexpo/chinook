#pragma once

// Architecture-native warp-level 16x16x16 FP16xFP16 -> F32 matrix multiply primitive for Chinook.
//
// Computes D[16, 16] = A[16, 16] @ B[16, 16] + C[16, 16] across a 32-lane warp/wavefront:
// - AMD RDNA4 (gfx1200/gfx1201): native __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 (f16x8 A/B, f32x8 C)
// - AMD RDNA3/3.5 (gfx1100/gfx1101/gfx1102/gfx1150/gfx1151): native __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
// - NVIDIA CUDA sm_80+ (Ampere/Ada): native PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (x2) + cp.async
// - NVIDIA CUDA sm_70/sm_75 (Volta/Turing): nvcuda::wmma::mma_sync 16x16x16 FP16->F32
//
// Note: NVIDIA CUDA sm_70+ and AMD RDNA3/4 runtime paths are experimental pending live hardware validation.

#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifndef FNFL_HIP
#include <mma.h>
#endif

namespace fn::wmma16 {

#if defined(FNFL_HIP)
#  if defined(__gfx1200__) || defined(__gfx1201__)
#    define FNFL_WMMA_RDNA4 1
#  elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
#    define FNFL_WMMA_RDNA3 1
#  endif
#elif defined(__CUDA_ARCH__)
#  if __CUDA_ARCH__ >= 800
#    define FNFL_WMMA_CUDA_SM80 1
#  elif __CUDA_ARCH__ >= 700
#    define FNFL_WMMA_CUDA_SM70 1
#  endif
#endif

#if defined(FNFL_WMMA_RDNA4) || defined(FNFL_WMMA_RDNA3) || defined(FNFL_WMMA_CUDA_SM80) || defined(FNFL_WMMA_CUDA_SM70)
#  define FNFL_WMMA_ACTIVE 1
#else
#  define FNFL_WMMA_ACTIVE 0
#endif

// Async 16-byte global -> shared copy on Ampere/Ada (sm_80+), synchronous fallback elsewhere
__device__ __forceinline__ void cp_async_16b(void * smem_dst, const void * gmem_src) {
#if defined(FNFL_WMMA_CUDA_SM80)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4 *>(smem_dst) = *reinterpret_cast<const uint4 *>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_commit_and_wait() {
#if defined(FNFL_WMMA_CUDA_SM80)
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
}

#if defined(FNFL_WMMA_RDNA4)

using f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));

struct frag_a { f16x8 v; };
struct frag_b { f16x8 v; };
struct frag_c { f32x8 v; };

__device__ __forceinline__ void zero_c(frag_c & c) {
    c.v = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

// A[16, 16] stored row-major with stride lda (elements): lane l loads row (l & 15), k = (l >> 4)*8 .. +7
__device__ __forceinline__ void load_a_row(frag_a & a, const uint16_t * src, int32_t lda) {
    const int32_t    lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t    row  = lane & 15;
    const int32_t    k0   = (lane >> 4) * 8;
    const _Float16 * p    = reinterpret_cast<const _Float16 *>(src + row * lda + k0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a.v[i] = p[i];
    }
}

// B[16, 16] stored col-major (i.e. K[16, 16] row-major transposed, stride ldb): col = (l & 15), k = (l >> 4)*8 .. +7
__device__ __forceinline__ void load_b_col(frag_b & b, const uint16_t * src, int32_t ldb) {
    const int32_t    lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t    col  = lane & 15;
    const int32_t    k0   = (lane >> 4) * 8;
    const _Float16 * p    = reinterpret_cast<const _Float16 *>(src + col * ldb + k0);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        b.v[i] = p[i];
    }
}

// B[16, 16] stored row-major (e.g. V[16, HD] with stride ldb): col = (l & 15), k = (l >> 4)*8 .. +7
__device__ __forceinline__ void load_b_row(frag_b & b, const uint16_t * src, int32_t ldb) {
    const int32_t    lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t    col  = lane & 15;
    const int32_t    k0   = (lane >> 4) * 8;
    const _Float16 * p    = reinterpret_cast<const _Float16 *>(src);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        b.v[i] = p[(k0 + i) * ldb + col];
    }
}

__device__ __forceinline__ void mma(frag_c & d, const frag_a & a, const frag_b & b, const frag_c & c) {
    d.v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a.v, b.v, c.v);
}

// RDNA4 output layout: col = lane & 15, rows = (lane >> 4)*8 + i (i = 0..7)
__device__ __forceinline__ void store_c_row(float * dst, const frag_c & c, int32_t ldc) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t col  = lane & 15;
    const int32_t r0   = (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[(r0 + i) * ldc + col] = c.v[i];
    }
}

__device__ __forceinline__ void load_c_row(frag_c & c, const float * src, int32_t ldc) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t col  = lane & 15;
    const int32_t r0   = (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c.v[i] = src[(r0 + i) * ldc + col];
    }
}

// Direct in-register per-row scaling (avoids SMEM round-trip during FlashAttention-2 rescaling)
__device__ __forceinline__ void scale_c_rows(frag_c & c, const float * row_scale) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t r0   = (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c.v[i] *= row_scale[r0 + i];
    }
}

#elif defined(FNFL_WMMA_RDNA3)

using f16x16 = _Float16 __attribute__((ext_vector_type(16)));
using f32x8  = float __attribute__((ext_vector_type(8)));

struct frag_a { f16x16 v; };
struct frag_b { f16x16 v; };
struct frag_c { f32x8  v; };

__device__ __forceinline__ void zero_c(frag_c & c) {
    c.v = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

// RDNA3 A[16, 16] row-major: lane l loads full row (l & 15), k = 0..15 (replicated across halves)
__device__ __forceinline__ void load_a_row(frag_a & a, const uint16_t * src, int32_t lda) {
    const int32_t    lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t    row  = lane & 15;
    const _Float16 * p    = reinterpret_cast<const _Float16 *>(src + row * lda);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        a.v[i] = p[i];
    }
}

// RDNA3 B[16, 16] col-major (K[16, 16] row-major transposed): col = (l & 15), k = 0..15
__device__ __forceinline__ void load_b_col(frag_b & b, const uint16_t * src, int32_t ldb) {
    const int32_t    lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t    col  = lane & 15;
    const _Float16 * p    = reinterpret_cast<const _Float16 *>(src + col * ldb);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        b.v[i] = p[i];
    }
}

// RDNA3 B[16, 16] row-major (V[16, HD]): col = (l & 15), k = 0..15
__device__ __forceinline__ void load_b_row(frag_b & b, const uint16_t * src, int32_t ldb) {
    const int32_t    lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t    col  = lane & 15;
    const _Float16 * p    = reinterpret_cast<const _Float16 *>(src);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        b.v[i] = p[i * ldb + col];
    }
}

__device__ __forceinline__ void mma(frag_c & d, const frag_a & a, const frag_b & b, const frag_c & c) {
    d.v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.v, b.v, c.v);
}

// RDNA3 output layout: col = lane & 15, rows = 2*i + (lane >> 4) (i = 0..7)
__device__ __forceinline__ void store_c_row(float * dst, const frag_c & c, int32_t ldc) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t col  = lane & 15;
    const int32_t odd  = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[(i * 2 + odd) * ldc + col] = c.v[i];
    }
}

__device__ __forceinline__ void load_c_row(frag_c & c, const float * src, int32_t ldc) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t col  = lane & 15;
    const int32_t odd  = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c.v[i] = src[(i * 2 + odd) * ldc + col];
    }
}

__device__ __forceinline__ void scale_c_rows(frag_c & c, const float * row_scale) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t odd  = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        c.v[i] *= row_scale[i * 2 + odd];
    }
}

#elif defined(FNFL_WMMA_CUDA_SM80)

// Ampere/Ada (sm_80+) native PTX mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (2 halves for N=16).
// Fragment register mapping per PTX ISA 8.x:
//   gid = lane >> 2 (0..7), tid4 = lane & 3 (0..3)
//   A (4 u32 = 8 f16): a0=(gid, 2*tid4), a1=(gid+8, 2*tid4), a2=(gid, 2*tid4+8), a3=(gid+8, 2*tid4+8)
//   B_lo (2 u32 = 4 f16, cols 0..7): b0=(2*tid4, gid), b1=(2*tid4+8, gid)
//   B_hi (2 u32 = 4 f16, cols 8..15): b0=(2*tid4, gid+8), b1=(2*tid4+8, gid+8)
//   C_lo (4 f32, cols 0..7): c0=(gid, 2*tid4), c1=(gid, 2*tid4+1), c2=(gid+8, 2*tid4), c3=(gid+8, 2*tid4+1)
//   C_hi (4 f32, cols 8..15): c4=(gid, 2*tid4+8), c5=(gid, 2*tid4+9), c6=(gid+8, 2*tid4+8), c7=(gid+8, 2*tid4+9)
struct frag_a { uint32_t r[4]; };
struct frag_b { uint32_t lo[2]; uint32_t hi[2]; };
struct frag_c { float    v[8]; };

__device__ __forceinline__ void zero_c(frag_c & c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c.v[i] = 0.0f;
}

__device__ __forceinline__ uint32_t pack2_u16(uint16_t a, uint16_t b) {
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void load_a_row(frag_a & a, const uint16_t * src, int32_t lda) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t gid  = lane >> 2;
    const int32_t t4   = lane & 3;
    a.r[0] = *reinterpret_cast<const uint32_t *>(src + gid * lda + 2 * t4);
    a.r[1] = *reinterpret_cast<const uint32_t *>(src + (gid + 8) * lda + 2 * t4);
    a.r[2] = *reinterpret_cast<const uint32_t *>(src + gid * lda + 2 * t4 + 8);
    a.r[3] = *reinterpret_cast<const uint32_t *>(src + (gid + 8) * lda + 2 * t4 + 8);
}

__device__ __forceinline__ void load_b_col(frag_b & b, const uint16_t * src, int32_t ldb) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t gid  = lane >> 2;
    const int32_t t4   = lane & 3;
    b.lo[0] = *reinterpret_cast<const uint32_t *>(src + gid * ldb + 2 * t4);
    b.lo[1] = *reinterpret_cast<const uint32_t *>(src + gid * ldb + 2 * t4 + 8);
    b.hi[0] = *reinterpret_cast<const uint32_t *>(src + (gid + 8) * ldb + 2 * t4);
    b.hi[1] = *reinterpret_cast<const uint32_t *>(src + (gid + 8) * ldb + 2 * t4 + 8);
}

__device__ __forceinline__ void load_b_row(frag_b & b, const uint16_t * src, int32_t ldb) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t gid  = lane >> 2;
    const int32_t t4   = lane & 3;
    b.lo[0] = pack2_u16(src[(2 * t4) * ldb + gid], src[(2 * t4 + 1) * ldb + gid]);
    b.lo[1] = pack2_u16(src[(2 * t4 + 8) * ldb + gid], src[(2 * t4 + 9) * ldb + gid]);
    b.hi[0] = pack2_u16(src[(2 * t4) * ldb + gid + 8], src[(2 * t4 + 1) * ldb + gid + 8]);
    b.hi[1] = pack2_u16(src[(2 * t4 + 8) * ldb + gid + 8], src[(2 * t4 + 9) * ldb + gid + 8]);
}

__device__ __forceinline__ void mma(frag_c & d, const frag_a & a, const frag_b & b, const frag_c & c) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d.v[0]), "=f"(d.v[1]), "=f"(d.v[2]), "=f"(d.v[3])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
          "r"(b.lo[0]), "r"(b.lo[1]),
          "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]));
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d.v[4]), "=f"(d.v[5]), "=f"(d.v[6]), "=f"(d.v[7])
        : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
          "r"(b.hi[0]), "r"(b.hi[1]),
          "f"(c.v[4]), "f"(c.v[5]), "f"(c.v[6]), "f"(c.v[7]));
}

__device__ __forceinline__ void store_c_row(float * dst, const frag_c & c, int32_t ldc) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t gid  = lane >> 2;
    const int32_t t4   = lane & 3;
    dst[gid * ldc + 2 * t4]           = c.v[0];
    dst[gid * ldc + 2 * t4 + 1]       = c.v[1];
    dst[(gid + 8) * ldc + 2 * t4]     = c.v[2];
    dst[(gid + 8) * ldc + 2 * t4 + 1] = c.v[3];
    dst[gid * ldc + 2 * t4 + 8]       = c.v[4];
    dst[gid * ldc + 2 * t4 + 9]       = c.v[5];
    dst[(gid + 8) * ldc + 2 * t4 + 8] = c.v[6];
    dst[(gid + 8) * ldc + 2 * t4 + 9] = c.v[7];
}

__device__ __forceinline__ void load_c_row(frag_c & c, const float * src, int32_t ldc) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t gid  = lane >> 2;
    const int32_t t4   = lane & 3;
    c.v[0] = src[gid * ldc + 2 * t4];
    c.v[1] = src[gid * ldc + 2 * t4 + 1];
    c.v[2] = src[(gid + 8) * ldc + 2 * t4];
    c.v[3] = src[(gid + 8) * ldc + 2 * t4 + 1];
    c.v[4] = src[gid * ldc + 2 * t4 + 8];
    c.v[5] = src[gid * ldc + 2 * t4 + 9];
    c.v[6] = src[(gid + 8) * ldc + 2 * t4 + 8];
    c.v[7] = src[(gid + 8) * ldc + 2 * t4 + 9];
}

__device__ __forceinline__ void scale_c_rows(frag_c & c, const float * row_scale) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t gid  = lane >> 2;
    const float   s0   = row_scale[gid];
    const float   s1   = row_scale[gid + 8];
    c.v[0] *= s0; c.v[1] *= s0; c.v[4] *= s0; c.v[5] *= s0;
    c.v[2] *= s1; c.v[3] *= s1; c.v[6] *= s1; c.v[7] *= s1;
}

#elif defined(FNFL_WMMA_CUDA_SM70)

struct frag_a { nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> f; };
struct frag_b_col { nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> f; };
struct frag_b_row { nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::row_major> f; };
struct frag_c { nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> f; };

__device__ __forceinline__ void zero_c(frag_c & c) {
    nvcuda::wmma::fill_fragment(c.f, 0.0f);
}
__device__ __forceinline__ void load_a_row(frag_a & a, const uint16_t * src, int32_t lda) {
    nvcuda::wmma::load_matrix_sync(a.f, reinterpret_cast<const __half *>(src), lda);
}
__device__ __forceinline__ void load_b_col(frag_b_col & b, const uint16_t * src, int32_t ldb) {
    nvcuda::wmma::load_matrix_sync(b.f, reinterpret_cast<const __half *>(src), ldb);
}
__device__ __forceinline__ void load_b_row(frag_b_row & b, const uint16_t * src, int32_t ldb) {
    nvcuda::wmma::load_matrix_sync(b.f, reinterpret_cast<const __half *>(src), ldb);
}
__device__ __forceinline__ void mma(frag_c & d, const frag_a & a, const frag_b_col & b, const frag_c & c) {
    nvcuda::wmma::mma_sync(d.f, a.f, b.f, c.f);
}
__device__ __forceinline__ void mma(frag_c & d, const frag_a & a, const frag_b_row & b, const frag_c & c) {
    nvcuda::wmma::mma_sync(d.f, a.f, b.f, c.f);
}
__device__ __forceinline__ void store_c_row(float * dst, const frag_c & c, int32_t ldc) {
    nvcuda::wmma::store_matrix_sync(dst, c.f, ldc, nvcuda::wmma::mem_row_major);
}
__device__ __forceinline__ void load_c_row(frag_c & c, const float * src, int32_t ldc) {
    nvcuda::wmma::load_matrix_sync(c.f, src, ldc, nvcuda::wmma::mem_row_major);
}

#endif

} // namespace fn::wmma16
