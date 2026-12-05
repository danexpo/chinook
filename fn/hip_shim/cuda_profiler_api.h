#pragma once
#include "cuda_runtime.h"
inline hipError_t cudaProfilerStart() { return hipSuccess; }
inline hipError_t cudaProfilerStop()  { return hipSuccess; }
