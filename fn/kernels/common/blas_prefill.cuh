#pragma once

// Shared FP16xFP16 -> F32 prefill GEMM helper for Chinook's engines.
//
// - On AMD ROCm HIP (RDNA2/3/4): hipblasGemmEx with HIP_R_32F output (HSS) falls off a 2.5-3.9x
//   rocBLAS Tensile cliff vs HIP_R_16F output + HIPBLAS_COMPUTE_32F (HSH). We stage FP16 output
//   in a shared 16 MiB per-device buffer with exact power-of-2 alpha=1/8 pre-scaling (covering
//   |y| <= 524,032 without FP16 overflow or mantissa loss for normals) and fuse FP16->F32 widen
//   with optional per-row a_scale rescaling into one pass. Set FNFL_HIP_HSH=0 to force HSS.
// - On NVIDIA CUDA (sm_70+): cublasGemmEx with CUDA_R_32F output and CUBLAS_GEMM_DEFAULT_TENSOR_OP
//   runs at full Tensor Core speed with exact F32 output (no FP16 staging needed).
// - On NVIDIA Pascal (FNFL_PASCAL, sm_60/61): no tensor cores and 1/64-rate FP16 math. Default stays on
//   cublasGemmEx with CUBLAS_COMPUTE_32F (matching qwen4's Pascal prefill). Set FNFL_PASCAL_SGEMM=1 to opt in
//   to widening FP16 operands into a bounded per-device FP32 scratch (48 MiB default, tiled along T and M,
//   configurable via FNFL_PASCAL_SGEMM_MIB) and running native cublasSgemm / cublasSgemmStridedBatched for
//   T >= 128 rows. If the scratch cannot be allocated, the shape does not tile well, or the stream is being
//   captured, the call falls back to cublasGemmEx.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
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
constexpr int32_t k_hsh_tile      = 512;             // rows a call when T does not fit the staging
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

#if defined(FNFL_PASCAL) && !defined(FNFL_HIP)

constexpr int32_t k_sg_default_mib = 48;  // per-device FP32 scratch (A tile + W tile)
constexpr int32_t k_sg_min_rows    = 128; // below this the extra W widen pass costs more than SGEMM can win
constexpr int32_t k_sg_min_tile_t  = 32;
constexpr int32_t k_sg_min_tile_m  = 128;
constexpr int32_t k_sg_max_devs    = 16;

// Exact FP16 -> FP32 widen of `batch` slabs of n elements (no shared memory, sm_60 safe).
static __global__ void sg_widen_vec4_kernel(const uint16_t * __restrict__ src, int64_t src_stride,
                                            float * __restrict__ dst, int64_t dst_stride, int64_t n4) {
    const uint2 * s    = reinterpret_cast<const uint2 *>(src + static_cast<int64_t>(blockIdx.y) * src_stride);
    float4 *      d    = reinterpret_cast<float4 *>(dst + static_cast<int64_t>(blockIdx.y) * dst_stride);
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += step) {
        const uint2  h4 = s[i];
        const float2 a  = __half22float2(*reinterpret_cast<const __half2 *>(&h4.x));
        const float2 b  = __half22float2(*reinterpret_cast<const __half2 *>(&h4.y));
        d[i]            = make_float4(a.x, a.y, b.x, b.y);
    }
}

static __global__ void sg_widen_scalar_kernel(const uint16_t * __restrict__ src, int64_t src_stride,
                                              float * __restrict__ dst, int64_t dst_stride, int64_t n) {
    const uint16_t * s    = src + static_cast<int64_t>(blockIdx.y) * src_stride;
    float *          d    = dst + static_cast<int64_t>(blockIdx.y) * dst_stride;
    const int64_t    step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += step) {
        d[i] = __half2float(__ushort_as_half(s[i]));
    }
}

inline void sg_widen(const uint16_t * src, int64_t src_stride, float * dst, int64_t dst_stride, int64_t n,
                     int32_t batch, cudaStream_t st) {
    const bool v4 = (n & 3) == 0 && (src_stride & 3) == 0 && (dst_stride & 3) == 0 &&
                    (reinterpret_cast<uintptr_t>(src) & 7u) == 0u && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u;
    const int64_t  work   = v4 ? (n >> 2) : n;
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>((work + 255) / 256, 2048));
    const dim3     gr(blocks, static_cast<uint32_t>(batch));
    if (v4) {
        sg_widen_vec4_kernel<<<gr, 256, 0, st>>>(src, src_stride, dst, dst_stride, work);
    } else {
        sg_widen_scalar_kernel<<<gr, 256, 0, st>>>(src, src_stride, dst, dst_stride, work);
    }
}

inline bool sg_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("FNFL_PASCAL_SGEMM");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

inline size_t sg_cap_bytes() {
    static const size_t bytes = [] {
        int64_t      mib = k_sg_default_mib;
        const char * e   = std::getenv("FNFL_PASCAL_SGEMM_MIB");
        if (e != nullptr && e[0] != '\0') {
            const long v = std::atol(e);
            if (v > 0) {
                mib = std::max<int64_t>(8, std::min<int64_t>(1024, v));
            }
        }
        return static_cast<size_t>(mib) << 20;
    }();
    return bytes;
}

// One scratch per device. Users on different streams are ordered through `done`, so a second stream on the
// same card waits for the previous user's last SGEMM before it overwrites the buffer.
struct sg_scratch {
    std::mutex  mu;
    float *     buf      = nullptr;
    int64_t     elems    = 0;
    bool        tried    = false;
    cudaEvent_t done     = nullptr;
    bool        has_last = false;
};

// Returns the device's scratch with its mutex held, or nullptr (no lock held) when the SGEMM path must not run.
inline sg_scratch * sg_acquire(cublasHandle_t blas, cudaStream_t st, const float * y_f32,
                               std::unique_lock<std::mutex> & lk) {
    if (!sg_enabled()) {
        return nullptr;
    }
    cudaStream_t hs = nullptr;
    if (cublasGetStream(blas, &hs) != CUBLAS_STATUS_SUCCESS || hs != st) {
        return nullptr; // widen kernels and SGEMM must share one stream
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cap != cudaStreamCaptureStatusNone) {
        return nullptr; // no lazy cudaMalloc or cross-stream event waits inside a capture
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= k_sg_max_devs) {
        return nullptr;
    }
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, y_f32) != cudaSuccess || attr.device != dev) {
        (void) cudaGetLastError();
        return nullptr;
    }
    static sg_scratch slots[k_sg_max_devs];
    sg_scratch &      s = slots[dev];
    lk                  = std::unique_lock<std::mutex>(s.mu);
    if (!s.tried) {
        s.tried            = true;
        const size_t bytes = sg_cap_bytes();
        float *      p     = nullptr;
        cudaEvent_t  ev    = nullptr;
        if (cudaMalloc(&p, bytes) == cudaSuccess &&
            cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
            s.buf   = p;
            s.elems = static_cast<int64_t>(bytes / sizeof(float));
            s.done  = ev;
        } else {
            if (p != nullptr) {
                (void) cudaFree(p);
            }
            (void) cudaGetLastError(); // OOM: stay on cublasGemmEx for this device
            std::fprintf(stderr,
                         "FNFL: Pascal SGEMM scratch alloc failed on device %d (%zu MiB); falling back to cublasGemmEx\n",
                         dev, bytes >> 20);
        }
    }
    if (s.buf == nullptr) {
        lk.unlock();
        return nullptr;
    }
    return &s;
}

inline void sg_begin(sg_scratch & s, cudaStream_t st) {
    if (s.has_last) {
        (void) cudaStreamWaitEvent(st, s.done, 0);
    }
}

inline void sg_end(sg_scratch & s, cudaStream_t st) {
    (void) cudaEventRecord(s.done, st);
    s.has_last = true;
}

// Y^T[M, T] (ldc=ldy) = W[M, K]^T-op @ X[K, T] in FP32 via cublasSgemm. Returns false (nothing enqueued, or a
// partial result the caller fully overwrites with beta=0) when the caller must use cublasGemmEx instead.
inline bool sg_gemm(cublasHandle_t blas, const uint16_t * w_f16, const uint16_t * a_f16, int32_t M, int32_t T,
                    int32_t K, float * y_f32, int32_t ldy, cudaStream_t st) {
    if (T < k_sg_min_rows) {
        return false;
    }
    std::unique_lock<std::mutex> lk;
    sg_scratch * const           s = sg_acquire(blas, st, y_f32, lk);
    if (s == nullptr) {
        return false;
    }
    const int64_t cap = s->elems;
    const int64_t k   = K;
    // Keep all of X resident when it fits in half the scratch so W is widened exactly once; otherwise tile T.
    int64_t tile_t = T;
    if (static_cast<int64_t>(T) * k > cap / 2) {
        tile_t = (cap / 2) / k;
        if (tile_t >= 64) {
            tile_t &= ~static_cast<int64_t>(31);
        }
    }
    if (tile_t < k_sg_min_tile_t) {
        return false;
    }
    const int64_t w_off  = (tile_t * k + 3) & ~static_cast<int64_t>(3); // 16-byte aligned W tile
    int64_t       tile_m = std::min<int64_t>(M, (cap - w_off) / k);
    if (tile_m < M) {
        tile_m &= ~static_cast<int64_t>(127);
    }
    if (tile_m < std::min<int64_t>(M, k_sg_min_tile_m)) {
        return false;
    }
    sg_begin(*s, st);
    float * const a32   = s->buf;
    float * const w32   = s->buf + w_off;
    const float   alpha = 1.0f;
    const float   beta  = 0.0f;
    bool          ok    = true;
    if (tile_t < T && tile_m < M && M > T) {
        // Both operands tile: keep the larger W matrix on the outer loop so W is widened once instead of per T tile.
        for (int64_t m0 = 0; m0 < M && ok; m0 += tile_m) {
            const int64_t tm = std::min<int64_t>(tile_m, M - m0);
            sg_widen(w_f16 + m0 * k, 0, w32, 0, tm * k, 1, st);
            for (int64_t t0 = 0; t0 < T && ok; t0 += tile_t) {
                const int64_t tt = std::min<int64_t>(tile_t, T - t0);
                sg_widen(a_f16 + t0 * k, 0, a32, 0, tt * k, 1, st);
                ok = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(tm), static_cast<int>(tt), K, &alpha,
                                 w32, K, a32, K, &beta, y_f32 + t0 * ldy + m0, ldy) == CUBLAS_STATUS_SUCCESS;
            }
        }
    } else {
        for (int64_t t0 = 0; t0 < T && ok; t0 += tile_t) {
            const int64_t tt = std::min<int64_t>(tile_t, T - t0);
            sg_widen(a_f16 + t0 * k, 0, a32, 0, tt * k, 1, st);
            for (int64_t m0 = 0; m0 < M && ok; m0 += tile_m) {
                const int64_t tm = std::min<int64_t>(tile_m, M - m0);
                sg_widen(w_f16 + m0 * k, 0, w32, 0, tm * k, 1, st);
                ok = cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(tm), static_cast<int>(tt), K, &alpha,
                                 w32, K, a32, K, &beta, y_f32 + t0 * ldy + m0, ldy) == CUBLAS_STATUS_SUCCESS;
            }
        }
    }
    sg_end(*s, st);
    return ok;
}

// Strided batched variant: heads are packed into the scratch in groups that fit.
inline bool sg_gemm_batched(cublasHandle_t blas, const uint16_t * w_f16, long long stride_w, const uint16_t * a_f16,
                            long long stride_a, int32_t M, int32_t T, int32_t K, float * y_f32, int32_t ldy,
                            int32_t y_hs, int32_t n_heads, cudaStream_t st) {
    if (T < k_sg_min_rows) {
        return false;
    }
    std::unique_lock<std::mutex> lk;
    sg_scratch * const           s = sg_acquire(blas, st, y_f32, lk);
    if (s == nullptr) {
        return false;
    }
    const int64_t w_sz   = (static_cast<int64_t>(M) * K + 3) & ~static_cast<int64_t>(3);
    const int64_t a_sz   = (static_cast<int64_t>(T) * K + 3) & ~static_cast<int64_t>(3);
    const int64_t hg_max = std::min<int64_t>(n_heads, s->elems / (w_sz + a_sz));
    if (hg_max < 1) {
        return false;
    }
    sg_begin(*s, st);
    float * const w32   = s->buf;
    float * const a32   = s->buf + hg_max * w_sz;
    const float   alpha = 1.0f;
    const float   beta  = 0.0f;
    bool          ok    = true;
    for (int64_t h0 = 0; h0 < n_heads && ok; h0 += hg_max) {
        const int32_t hg = static_cast<int32_t>(std::min<int64_t>(hg_max, n_heads - h0));
        sg_widen(w_f16 + h0 * stride_w, stride_w, w32, w_sz, static_cast<int64_t>(M) * K, hg, st);
        sg_widen(a_f16 + h0 * stride_a, stride_a, a32, a_sz, static_cast<int64_t>(T) * K, hg, st);
        ok = cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &alpha, w32, K, w_sz, a32, K, a_sz,
                                       &beta, y_f32 + h0 * y_hs, ldy, static_cast<long long>(y_hs),
                                       hg) == CUBLAS_STATUS_SUCCESS;
    }
    sg_end(*s, st);
    return ok;
}

#endif // FNFL_PASCAL && !FNFL_HIP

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
            if (tile_r < T && tile_r >= detail::k_hsh_tile) {
                // a T past the staging runs as k_hsh_tile-row calls, not one large tile and a short, slow remainder
                // (832 + 192 at M = 9984, T = 1024): a chunk of n * k_hsh_tile rows makes the calls n chunks make
                tile_r = detail::k_hsh_tile;
            } else if (tile_r < T && tile_r >= 64) {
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
#if defined(FNFL_PASCAL) && !defined(FNFL_HIP)
    if (!detail::sg_gemm(blas, w_f16, a_f16, M, T, K, y_f32, ldy, st))
#endif
    {
        (void) cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &alpha, w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F,
                            K, &beta, y_f32, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, gemm_algo);
    }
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
#if defined(FNFL_PASCAL) && !defined(FNFL_HIP)
    if (!detail::sg_gemm_batched(blas, w_f16, stride_w, a_f16, stride_a, M, T, K, y_f32, ldy, y_hs, n_heads, st))
#endif
    {
        (void) cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, M, T, K, &alpha, w_f16, CUDA_R_16F, K,
                                          stride_w, a_f16, CUDA_R_16F, K, stride_a, &beta, y_f32, CUDA_R_32F, ldy,
                                          static_cast<long long>(y_hs), n_heads, CUBLAS_COMPUTE_32F, gemm_algo);
    }
    if (a_scale != nullptr) {
        const dim3 gr(static_cast<uint32_t>((M * n_heads + 255) / 256), static_cast<uint32_t>(T));
        detail::rescale_f32_heads_kernel<<<gr, 256, 0, st>>>(y_f32, ldy, y_hs, M, n_heads, a_scale);
    }
}

} // namespace fn::blas_prefill
