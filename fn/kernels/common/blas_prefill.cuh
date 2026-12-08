#pragma once

// Shared FP16xFP16 -> F32 prefill GEMM helper for Chinook's engines.
//
// - On AMD ROCm HIP (RDNA2/3/4): hipblasGemmEx with HIP_R_32F output (HSS) falls off a 2.5-3.9x
//   rocBLAS Tensile cliff vs HIP_R_16F output + HIPBLAS_COMPUTE_32F (HSH). We stage FP16 output
//   in a shared 8 MiB per-device buffer with exact power-of-2 alpha=1/8 pre-scaling (covering
//   |y| <= 524,032 without FP16 overflow or mantissa loss for normals) and fuse FP16->F32 widen
//   with optional per-row a_scale rescaling into one pass. Set FNFL_HIP_HSH=0 to force HSS.
// - On NVIDIA CUDA (sm_70+): cublasGemmEx with CUDA_R_32F output and CUBLAS_GEMM_DEFAULT_TENSOR_OP
//   runs at full Tensor Core speed with exact F32 output (no FP16 staging needed).

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fn::blas_prefill {

namespace detail {

static __global__ void rescale_f32_rows_kernel(float * __restrict__ y, int32_t ldy, int32_t n,
                                               const float * __restrict__ a_scale) {
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    const float s = a_scale[t];
    if (s != 1.0f) {
        y[static_cast<int64_t>(t) * ldy + i] *= s;
    }
}

static __global__ void rescale_f32_heads_kernel(float * __restrict__ y, int32_t ldy, int32_t y_hs, int32_t rows,
                                                int32_t n_heads, const float * __restrict__ a_scale) {
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows * n_heads) {
        return;
    }
    const float s = a_scale[t];
    if (s != 1.0f) {
        const int32_t h = i / rows;
        y[static_cast<int64_t>(t) * ldy + static_cast<int64_t>(h) * y_hs + (i - h * rows)] *= s;
    }
}

#ifdef FNFL_HIP

constexpr int32_t k_hsh_tmp_elems = 8 * 1024 * 1024; // 16 MiB per device (fits M<=16384 x T=512 in 1 call)
constexpr float   k_hsh_alpha     = 0.125f;          // 2^-3: exact exponent shift, finite up to |y| <= 524,032
constexpr float   k_hsh_inv_alpha = 8.0f;

static __global__ void hsh_widen_rescale_vec4_kernel(const uint16_t * __restrict__ src, float * __restrict__ dst,
                                                     int32_t ldy, int32_t n4, int32_t r0, float inv_alpha,
                                                     const float * __restrict__ a_scale) {
    const int32_t t  = static_cast<int32_t>(blockIdx.y);
    const int32_t i4 = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i4 >= n4) {
        return;
    }
    const float  s  = a_scale != nullptr ? inv_alpha * a_scale[r0 + t] : inv_alpha;
    const uint2  h4 = reinterpret_cast<const uint2 *>(src + static_cast<int64_t>(t) * (n4 << 2))[i4];
    const float2 a  = __half22float2(*reinterpret_cast<const __half2 *>(&h4.x));
    const float2 b  = __half22float2(*reinterpret_cast<const __half2 *>(&h4.y));
    reinterpret_cast<float4 *>(dst + static_cast<int64_t>(r0 + t) * ldy)[i4] =
        make_float4(a.x * s, a.y * s, b.x * s, b.y * s);
}

static __global__ void hsh_widen_rescale_scalar_kernel(const uint16_t * __restrict__ src, float * __restrict__ dst,
                                                       int32_t ldy, int32_t n, int32_t r0, float inv_alpha,
                                                       const float * __restrict__ a_scale) {
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) {
        return;
    }
    const float s = a_scale != nullptr ? inv_alpha * a_scale[r0 + t] : inv_alpha;
    const float v = __half2float(__ushort_as_half(src[static_cast<int64_t>(t) * n + i]));
    dst[static_cast<int64_t>(r0 + t) * ldy + i] = v * s;
}

static __global__ void hsh_widen_rescale_heads_kernel(const uint16_t * __restrict__ src, float * __restrict__ dst,
                                                      int32_t ldy, int32_t y_hs, int32_t rows, int32_t T,
                                                      int32_t n_heads, float inv_alpha,
                                                      const float * __restrict__ a_scale) {
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows * n_heads) {
        return;
    }
    const int32_t h = i / rows;
    const int32_t r = i - h * rows;
    const float   s = a_scale != nullptr ? inv_alpha * a_scale[t] : inv_alpha;
    const float   v = __half2float(__ushort_as_half(src[(static_cast<int64_t>(h) * T + t) * rows + r]));
    dst[static_cast<int64_t>(t) * ldy + static_cast<int64_t>(h) * y_hs + r] = v * s;
}

inline bool hsh_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("FNFL_HIP_HSH");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    return enabled;
}

inline uint16_t * hsh_tmp_buf(int dev) {
    if (dev < 0 || dev >= 16) {
        return nullptr;
    }
    static std::mutex        mu;
    static uint16_t *        bufs[16]  = {};
    static std::atomic<bool> tried[16] = {};
    if (tried[dev].load(std::memory_order_acquire)) {
        return bufs[dev];
    }
    std::lock_guard<std::mutex> lk(mu);
    if (!tried[dev].load(std::memory_order_relaxed)) {
        uint16_t * p = nullptr;
        if (cudaMalloc(&p, static_cast<size_t>(k_hsh_tmp_elems) * sizeof(uint16_t)) == cudaSuccess) {
            bufs[dev] = p;
        } else {
            (void) cudaGetLastError();
        }
        tried[dev].store(true, std::memory_order_release);
    }
    return bufs[dev];
}

#endif // FNFL_HIP

} // namespace detail

// Row-major Y[T, M] (stride ldy) = X_f16[T, K] @ W_f16[M, K]^T, multiplied by optional a_scale[t].
// Column-major BLAS: Y^T[M, T] (ldc=ldy) = W_cm[M, K] (opA=T, lda=K) @ X_cm[K, T] (opB=N, ldb=K).
inline void gemm_f16_to_f32(cublasHandle_t blas, const uint16_t * w_f16, const uint16_t * a_f16, int32_t M, int32_t T,
                            int32_t K, float * y_f32, int32_t ldy, const float * a_scale, cudaStream_t st) {
    if (M <= 0 || T <= 0 || K <= 0) {
        return;
    }
    const float beta = 0.0f;
#ifdef FNFL_HIP
    if (detail::hsh_enabled() && T >= 16) {
        int dev = -1;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            uint16_t * const tmp16  = detail::hsh_tmp_buf(dev);
            int32_t          tile_r = tmp16 != nullptr ? std::min(T, detail::k_hsh_tmp_elems / M) : 0;
            if (tile_r < T && tile_r >= 64) {
                tile_r &= ~63; // keep tiled Tensile N a multiple of 64 to avoid unaligned HSH cliffs
            }
            if (tile_r >= 16) {
                const float h_alpha = detail::k_hsh_alpha;
                const bool  vec4_ok = ((M & 3) == 0) && ((ldy & 3) == 0) &&
                                      ((reinterpret_cast<uintptr_t>(y_f32) & 15u) == 0u);
                bool        ok      = true;
                for (int32_t r0 = 0; r0 < T && ok; r0 += tile_r) {
                    const int32_t tr = std::min(tile_r, T - r0);
                    ok = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, M, tr, K, &h_alpha, w_f16, CUDA_R_16F, K,
                                      a_f16 + static_cast<int64_t>(r0) * K, CUDA_R_16F, K, &beta, tmp16, CUDA_R_16F, M,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
                    if (ok) {
                        if (vec4_ok) {
                            const int32_t n4 = M >> 2;
                            const dim3    gr(static_cast<uint32_t>((n4 + 255) / 256), static_cast<uint32_t>(tr));
                            detail::hsh_widen_rescale_vec4_kernel<<<gr, 256, 0, st>>>(
                                tmp16, y_f32, ldy, n4, r0, detail::k_hsh_inv_alpha, a_scale);
                        } else {
                            const dim3 gr(static_cast<uint32_t>((M + 255) / 256), static_cast<uint32_t>(tr));
                            detail::hsh_widen_rescale_scalar_kernel<<<gr, 256, 0, st>>>(
                                tmp16, y_f32, ldy, M, r0, detail::k_hsh_inv_alpha, a_scale);
                        }
                    }
                }
                if (ok) {
                    return;
                }
            }
        }
    }
#endif
#ifdef FNFL_PASCAL
    constexpr cublasGemmAlgo_t gemm_algo = CUBLAS_GEMM_DEFAULT;
#else
    constexpr cublasGemmAlgo_t gemm_algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
#endif
    const float alpha = 1.0f;
    (void) cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &alpha, w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K,
                        &beta, y_f32, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, gemm_algo);
    if (a_scale != nullptr) {
        const dim3 gr(static_cast<uint32_t>((M + 255) / 256), static_cast<uint32_t>(T));
        detail::rescale_f32_rows_kernel<<<gr, 256, 0, st>>>(y_f32, ldy, M, a_scale);
    }
}

// Strided batched FP16xFP16 -> F32 GEMM across n_heads (used by bailingmoe3 MLA projections).
inline void gemm_f16_to_f32_strided_batched(cublasHandle_t blas, const uint16_t * w_f16, long long stride_w,
                                            const uint16_t * a_f16, long long stride_a, int32_t M, int32_t T,
                                            int32_t K, float * y_f32, int32_t ldy, int32_t y_hs, int32_t n_heads,
                                            const float * a_scale, cudaStream_t st) {
    if (M <= 0 || T <= 0 || K <= 0 || n_heads <= 0) {
        return;
    }
    const float beta = 0.0f;
#ifdef FNFL_HIP
    if (detail::hsh_enabled() && T >= 16) {
        int dev = -1;
        const int64_t total_out = static_cast<int64_t>(n_heads) * T * M;
        if (total_out <= detail::k_hsh_tmp_elems && cudaGetDevice(&dev) == cudaSuccess) {
            uint16_t * const tmp16 = detail::hsh_tmp_buf(dev);
            if (tmp16 != nullptr) {
                const float h_alpha = detail::k_hsh_alpha;
                if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &h_alpha, w_f16, CUDA_R_16F, K,
                                               stride_w, a_f16, CUDA_R_16F, K, stride_a, &beta, tmp16, CUDA_R_16F, M,
                                               static_cast<long long>(T) * M, n_heads, CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS) {
                    const dim3 gr(static_cast<uint32_t>((M * n_heads + 255) / 256), static_cast<uint32_t>(T));
                    detail::hsh_widen_rescale_heads_kernel<<<gr, 256, 0, st>>>(
                        tmp16, y_f32, ldy, y_hs, M, T, n_heads, detail::k_hsh_inv_alpha, a_scale);
                    return;
                }
            }
        }
    }
#endif
#ifdef FNFL_PASCAL
    constexpr cublasGemmAlgo_t gemm_algo = CUBLAS_GEMM_DEFAULT;
#else
    constexpr cublasGemmAlgo_t gemm_algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
#endif
    const float alpha = 1.0f;
    (void) cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &alpha, w_f16, CUDA_R_16F, K, stride_w,
                                      a_f16, CUDA_R_16F, K, stride_a, &beta, y_f32, CUDA_R_32F, ldy,
                                      static_cast<long long>(y_hs), n_heads, CUBLAS_COMPUTE_32F, gemm_algo);
    if (a_scale != nullptr) {
        const dim3 gr(static_cast<uint32_t>((M * n_heads + 255) / 256), static_cast<uint32_t>(T));
        detail::rescale_f32_heads_kernel<<<gr, 256, 0, st>>>(y_f32, ldy, y_hs, M, n_heads, a_scale);
    }
}

} // namespace fn::blas_prefill
