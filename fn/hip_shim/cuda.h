#pragma once
#include "cuda_runtime.h"

using CUresult                     = hipError_t;
using CUstream                     = hipStream_t;
using CUdeviceptr                  = uintptr_t;
using cuuint32_t                   = uint32_t;
using CUmemGenericAllocationHandle = hipMemGenericAllocationHandle_t;
using CUmemAllocationProp          = hipMemAllocationProp;
using CUmemAccessDesc              = hipMemAccessDesc;
using CUmemAllocationGranularity_flags = hipMemAllocationGranularity_flags;

#define CUDA_SUCCESS                         hipSuccess
#define CU_MEM_ALLOCATION_TYPE_PINNED        hipMemAllocationTypePinned
#define CU_MEM_LOCATION_TYPE_DEVICE          hipMemLocationTypeDevice
#define CU_MEM_ACCESS_FLAGS_PROT_READWRITE   hipMemAccessFlagsProtReadWrite
#define CU_MEM_ALLOC_GRANULARITY_MINIMUM     hipMemAllocationGranularityMinimum
#define CU_STREAM_WAIT_VALUE_EQ              0u

enum CUmoduleLoadingMode { CU_MODULE_EAGER_LOADING = 1, CU_MODULE_LAZY_LOADING = 2 };
