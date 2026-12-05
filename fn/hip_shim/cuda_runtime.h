#pragma once
// FNFL HIP shim: maps CUDA runtime types, APIs, and Wave32 device intrinsics to ROCm HIP.
// Included ONLY when building with -DFNFL_HIP=ON (never on CUDA builds' include path).

#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstddef>

// --- Types ---
using cudaError_t               = hipError_t;
using cudaStream_t              = hipStream_t;
using cudaEvent_t               = hipEvent_t;
using cudaGraph_t               = hipGraph_t;
using cudaGraphExec_t           = hipGraphExec_t;
using cudaGraphNode_t           = hipGraphNode_t;
using cudaGraphNodeType         = hipGraphNodeType;
using cudaDeviceProp            = hipDeviceProp_t;
using cudaFuncAttributes        = hipFuncAttributes;
using cudaMemcpyKind            = hipMemcpyKind;
using cudaKernelNodeParams      = hipKernelNodeParams;
using cudaMemcpy3DParms         = hipMemcpy3DParms;
using cudaMemsetParams          = hipMemsetParams;
using cudaStreamCaptureStatus   = hipStreamCaptureStatus;
using cudaStreamCaptureMode     = hipStreamCaptureMode;
using cudaDeviceAttr            = hipDeviceAttribute_t;
using cudaFuncAttribute         = hipFuncAttribute;
using cudaHostFn_t              = hipHostFn_t;

// --- Constants & Enums ---
#define cudaSuccess                         hipSuccess
#define cudaErrorNotReady                   hipErrorNotReady
#define cudaErrorMemoryAllocation           hipErrorMemoryAllocation
#define cudaErrorInvalidValue               hipErrorInvalidValue
#define cudaErrorPeerAccessAlreadyEnabled   hipErrorPeerAccessAlreadyEnabled
#define cudaErrorCooperativeLaunchTooLarge  hipErrorCooperativeLaunchTooLarge

#define cudaMemcpyHostToHost                hipMemcpyHostToHost
#define cudaMemcpyHostToDevice              hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost              hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice            hipMemcpyDeviceToDevice
#define cudaMemcpyDefault                   hipMemcpyDefault

#define cudaStreamDefault                   hipStreamDefault
#define cudaStreamNonBlocking               hipStreamNonBlocking
#define cudaStreamPerThread                 hipStreamPerThread

#define cudaEventDefault                    hipEventDefault
#define cudaEventBlockingSync               hipEventBlockingSync
#define cudaEventDisableTiming              hipEventDisableTiming
#define cudaEventRecordExternal             hipEventRecordExternal

// Coherent host-pinned memory on RDNA2 guarantees GPU-visible control rings/flags across both cards
#define cudaHostAllocDefault                hipHostMallocDefault
#define cudaHostAllocPortable               (hipHostMallocPortable | hipHostMallocCoherent)
#define cudaHostAllocMapped                 (hipHostMallocMapped | hipHostMallocCoherent)
#define cudaHostRegisterPortable            hipHostRegisterPortable
#define cudaHostRegisterReadOnly            hipHostRegisterReadOnly

#define cudaDeviceScheduleBlockingSync      hipDeviceScheduleBlockingSync

#define cudaDevAttrMultiProcessorCount          hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrCooperativeLaunch            hipDeviceAttributeCooperativeLaunch
#define cudaDevAttrHostRegisterSupported        hipDeviceAttributeHostRegisterSupported
#define cudaDevAttrHostRegisterReadOnlySupported hipDeviceAttributeHostRegisterSupported

#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize

#define cudaStreamCaptureModeThreadLocal    hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed        hipStreamCaptureModeRelaxed
#define cudaStreamCaptureStatusNone         hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive       hipStreamCaptureStatusActive

#define cudaGraphNodeTypeKernel             hipGraphNodeTypeKernel
#define cudaGraphNodeTypeMemcpy             hipGraphNodeTypeMemcpy
#define cudaGraphNodeTypeMemset             hipGraphNodeTypeMemset
#define cudaGraphNodeTypeHost               hipGraphNodeTypeHost
#define cudaGraphNodeTypeEmpty              hipGraphNodeTypeEmpty
#define cudaGraphNodeTypeWaitEvent          hipGraphNodeTypeWaitEvent
#define cudaGraphNodeTypeEventRecord        hipGraphNodeTypeEventRecord

// --- Direct Function Mappings ---
#define cudaGetErrorString                  hipGetErrorString
#define cudaGetLastError                    hipGetLastError
#define cudaPeekAtLastError                 hipPeekAtLastError
#define cudaGetDeviceCount                  hipGetDeviceCount
#define cudaGetDevice                       hipGetDevice
#define cudaSetDevice                       hipSetDevice
#define cudaSetDeviceFlags                  hipSetDeviceFlags
#define cudaGetDeviceFlags                  hipGetDeviceFlags
#define cudaGetDeviceProperties             hipGetDeviceProperties
#define cudaDeviceGetAttribute              hipDeviceGetAttribute
#define cudaDeviceSynchronize               hipDeviceSynchronize
#define cudaDeviceCanAccessPeer             hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess          hipDeviceEnablePeerAccess
#define cudaDeviceGetStreamPriorityRange    hipDeviceGetStreamPriorityRange
#define cudaDriverGetVersion                hipDriverGetVersion
#define cudaRuntimeGetVersion               hipRuntimeGetVersion

#define cudaMalloc                          hipMalloc
#define cudaMallocHost                      hipHostMalloc
#define cudaMallocManaged                   hipMallocManaged
#define cudaFree                            hipFree
#define cudaFreeHost                        hipHostFree
#define cudaHostAlloc                       hipHostMalloc
#define cudaHostGetDevicePointer            hipHostGetDevicePointer
#define cudaHostRegister                    hipHostRegister
#define cudaHostUnregister                  hipHostUnregister
#define cudaMemGetInfo                      hipMemGetInfo

#define cudaMemcpy                          hipMemcpy
#define cudaMemcpyAsync                     hipMemcpyAsync
#define cudaMemcpy2D                        hipMemcpy2D
#define cudaMemcpy2DAsync                   hipMemcpy2DAsync
#define cudaMemcpyPeer                      hipMemcpyPeer
#define cudaMemcpyPeerAsync                 hipMemcpyPeerAsync
#define cudaMemcpyFromSymbol                hipMemcpyFromSymbol
#define cudaMemset                          hipMemset
#define cudaMemsetAsync                     hipMemsetAsync
#define cudaMemset2DAsync                   hipMemset2DAsync

#define cudaStreamCreate                    hipStreamCreate
#define cudaStreamCreateWithFlags           hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority        hipStreamCreateWithPriority
#define cudaStreamDestroy                   hipStreamDestroy
#define cudaStreamSynchronize               hipStreamSynchronize
#define cudaStreamQuery                     hipStreamQuery
#define cudaStreamWaitEvent                 hipStreamWaitEvent
#define cudaStreamBeginCapture              hipStreamBeginCapture
#define cudaStreamEndCapture                hipStreamEndCapture
#define cudaStreamIsCapturing               hipStreamIsCapturing

#define cudaEventCreate                     hipEventCreate
#define cudaEventCreateWithFlags            hipEventCreateWithFlags
#define cudaEventDestroy                    hipEventDestroy
#define cudaEventRecord                     hipEventRecord
#define cudaEventRecordWithFlags            hipEventRecordWithFlags
#define cudaEventSynchronize                hipEventSynchronize
#define cudaEventQuery                      hipEventQuery
#define cudaEventElapsedTime                hipEventElapsedTime

template <typename F>
inline hipError_t cudaFuncGetAttributes(hipFuncAttributes * attr, F * func) {
    return hipFuncGetAttributes(attr, reinterpret_cast<const void *>(func));
}
inline hipError_t cudaFuncGetAttributes(hipFuncAttributes * attr, const void * func) {
    return hipFuncGetAttributes(attr, func);
}
template <typename F>
inline hipError_t cudaFuncSetAttribute(F * func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void *>(func), attr, value);
}
inline hipError_t cudaFuncSetAttribute(const void * func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(func, attr, value);
}
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaLaunchKernel                    hipLaunchKernel
#define cudaLaunchCooperativeKernel         hipLaunchCooperativeKernel
#define cudaLaunchHostFunc                  hipLaunchHostFunc

#define cudaGraphDestroy                    hipGraphDestroy
#define cudaGraphExecDestroy                hipGraphExecDestroy
#define cudaGraphLaunch                     hipGraphLaunch
#define cudaGraphUpload                     hipGraphUpload
#define cudaGraphGetNodes                   hipGraphGetNodes
#define cudaGraphNodeGetType                hipGraphNodeGetType
#define cudaGraphKernelNodeGetParams        hipGraphKernelNodeGetParams
#define cudaGraphExecKernelNodeSetParams    hipGraphExecKernelNodeSetParams
#define cudaGraphExecMemcpyNodeSetParams    hipGraphExecMemcpyNodeSetParams
#define cudaGraphExecMemcpyNodeSetParams1D  hipGraphExecMemcpyNodeSetParams1D
#define cudaGraphExecMemsetNodeSetParams    hipGraphExecMemsetNodeSetParams
#define make_cudaPitchedPtr                 make_hipPitchedPtr
#define make_cudaExtent                     make_hipExtent
#define make_cudaPos                        make_hipPos

// --- Signature-Adapted Wrappers ---
inline hipError_t cudaGraphInstantiate(hipGraphExec_t * pExec, hipGraph_t graph, unsigned long long flags = 0) {
    (void)flags;
    return hipGraphInstantiate(pExec, graph, nullptr, nullptr, 0);
}

inline hipError_t cudaGraphGetEdges(hipGraph_t graph, hipGraphNode_t * from, hipGraphNode_t * to, size_t * numEdges) {
    return hipGraphGetEdges(graph, from, to, numEdges);
}

inline hipError_t cudaStreamGetCaptureInfo(hipStream_t stream, hipStreamCaptureStatus * pStatus,
                                           unsigned long long * pId = nullptr, hipGraph_t * pGraph = nullptr,
                                           const hipGraphNode_t ** pDeps = nullptr, size_t * pNumDeps = nullptr) {
    if (pGraph != nullptr || pDeps != nullptr || pNumDeps != nullptr) {
        return hipStreamGetCaptureInfo_v2(stream, pStatus, pId, pGraph, pDeps, pNumDeps);
    }
    return hipStreamGetCaptureInfo(stream, pStatus, pId);
}

inline hipError_t cudaFuncGetName(const char ** name, const void * func) {
    (void)func;
    if (name) *name = "<hip-kernel>";
    return hipSuccess;
}

// 3D peer async copy shim (used by vision_service.cpp to copy rows across cards)
struct cudaMemcpy3DPeerParms {
    void *        srcArray = nullptr;
    hipPos        srcPos{};
    hipPitchedPtr srcPtr{};
    int           srcDevice = 0;
    void *        dstArray = nullptr;
    hipPos        dstPos{};
    hipPitchedPtr dstPtr{};
    int           dstDevice = 0;
    hipExtent     extent{};
};

inline hipError_t cudaMemcpy3DPeerAsync(const cudaMemcpy3DPeerParms * p, hipStream_t stream) {
    if (p == nullptr) return hipErrorInvalidValue;
    const size_t w = p->extent.width;
    const size_t h = p->extent.height;
    const size_t d = p->extent.depth ? p->extent.depth : 1;
    const uint8_t * sbase = static_cast<const uint8_t *>(p->srcPtr.ptr);
    uint8_t *       dbase = static_cast<uint8_t *>(p->dstPtr.ptr);
    for (size_t z = 0; z < d; ++z) {
        for (size_t y = 0; y < h; ++y) {
            const uint8_t * sp = sbase + ((z + p->srcPos.z) * p->srcPtr.ysize + (y + p->srcPos.y)) * p->srcPtr.pitch + p->srcPos.x;
            uint8_t *       dp = dbase + ((z + p->dstPos.z) * p->dstPtr.ysize + (y + p->dstPos.y)) * p->dstPtr.pitch + p->dstPos.x;
            hipError_t e = hipMemcpyPeerAsync(dp, p->dstDevice, sp, p->srcDevice, w, stream);
            if (e != hipSuccess) return e;
        }
    }
    return hipSuccess;
}

// Cooperative attribute stub for test inspection
enum cudaLaunchAttributeID { cudaLaunchAttributeCooperative = 1 };
union cudaLaunchAttributeValue { int cooperative; };
using cudaKernelNodeAttrValue = cudaLaunchAttributeValue;
inline hipError_t cudaGraphKernelNodeGetAttribute(hipGraphNode_t, cudaLaunchAttributeID, cudaLaunchAttributeValue * v) {
    if (v) v->cooperative = 0;
    return hipSuccess;
}

// Driver entry point query stubs (used only in CUDA-only paths; HIP paths use direct HIP APIs)
enum cudaDriverEntryPointQueryResult {
    cudaDriverEntryPointSuccess = 0,
    cudaDriverEntryPointSymbolNotFound = 1
};
#define cudaEnableDefault 0
inline hipError_t cudaGetDriverEntryPointByVersion(const char *, void ** fn, unsigned int, unsigned long long,
                                                   cudaDriverEntryPointQueryResult * res) {
    if (fn) *fn = nullptr;
    if (res) *res = cudaDriverEntryPointSymbolNotFound;
    return hipSuccess;
}

// Library loading stubs (only referenced in CUDA cubin inspection test)
using cudaLibrary_t = void *;
using cudaKernel_t  = void *;
inline hipError_t cudaLibraryLoadFromFile(cudaLibrary_t *, const char *, void *, void *, unsigned int, void *, void *, unsigned int) {
    return hipErrorNotSupported;
}
inline hipError_t cudaLibraryGetKernel(cudaKernel_t *, cudaLibrary_t, const char *) {
    return hipErrorNotSupported;
}
inline hipError_t cudaKernelSetAttributeForDevice(cudaKernel_t, hipFuncAttribute, int, int) {
    return hipErrorNotSupported;
}

// --- Wave32 Device Intrinsics (gfx1030 native warpSize == 32) ---
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "FNFL HIP requires a Wave32 architecture (e.g. gfx1030)"
#endif
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
#define __shfl_sync(mask, ...)      __shfl(__VA_ARGS__)
#define __shfl_xor_sync(mask, ...)  __shfl_xor(__VA_ARGS__)
#define __shfl_up_sync(mask, ...)   __shfl_up(__VA_ARGS__)
#define __shfl_down_sync(mask, ...) __shfl_down(__VA_ARGS__)
#define __ballot_sync(mask, pred)   (static_cast<unsigned>(__ballot(pred)) & static_cast<unsigned>(mask))
#define __any_sync(mask, pred)      ((static_cast<unsigned>(__ballot(pred)) & static_cast<unsigned>(mask)) != 0u)
#define __all_sync(mask, pred)      ((static_cast<unsigned>(__ballot(pred)) & static_cast<unsigned>(mask)) == static_cast<unsigned>(mask))
#define __match_any_sync(mask, val) (static_cast<unsigned>(__match_any(val)) & static_cast<unsigned>(mask))
#ifndef __grid_constant__
#define __grid_constant__
#endif
__device__ __forceinline__ void __nanosleep(unsigned ns) {
    (void)ns;
    __builtin_amdgcn_s_sleep(1);
}
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}
template <typename T>
__device__ __forceinline__ T __ldcs(const T * p) { return *p; }
template <typename T>
__device__ __forceinline__ T __ldcg(const T * p) { return *p; }
template <typename T>
__device__ __forceinline__ void __stcs(T * p, const T & v) { *p = v; }
template <typename T>
__device__ __forceinline__ void __stcg(T * p, const T & v) { *p = v; }
#endif
