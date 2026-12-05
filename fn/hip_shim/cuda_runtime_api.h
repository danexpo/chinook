#pragma once
#include "cuda_runtime.h"
// ROCm hip_runtime.h defines __noinline__ which collides with GCC 16 <format> [[__gnu__::__noinline__]] in host C++ TUs
#if !defined(__HIPCC__) && defined(__noinline__)
#undef __noinline__
#endif
