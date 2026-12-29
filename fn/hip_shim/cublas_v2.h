#pragma once
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hipblas/hipblas.h>

using cublasHandle_t        = hipblasHandle_t;
using cublasStatus_t        = hipblasStatus_t;
using cublasOperation_t     = hipblasOperation_t;
using cublasComputeType_t   = hipblasComputeType_t;
using cublasGemmAlgo_t      = hipblasGemmAlgo_t;

#define CUBLAS_STATUS_SUCCESS         HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_N                   HIPBLAS_OP_N
#define CUBLAS_OP_T                   HIPBLAS_OP_T
#define CUDA_R_16F                    HIP_R_16F
#define CUDA_R_32F                    HIP_R_32F
#define CUBLAS_COMPUTE_32F            HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT
#define CUBLAS_TENSOR_OP_MATH         0

#define cublasCreate                  hipblasCreate
#define cublasDestroy                 hipblasDestroy
#define cublasSetStream               hipblasSetStream
#define cublasSgemm                   hipblasSgemm
#define cublasGemmEx                  hipblasGemmEx
#define cublasGemmStridedBatchedEx    hipblasGemmStridedBatchedEx

inline hipblasStatus_t cublasSetMathMode(hipblasHandle_t, int) {
    return HIPBLAS_STATUS_SUCCESS;
}
