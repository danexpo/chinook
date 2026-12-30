// Prompt down instantiation for routed format NVFP4 (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_dn.cuh"

namespace fn::experts::detail {

bool ep_down_attr_nvfp4() {
    return down_attr<false, fmt::nvfp4>();
}

bool ep_launch_down_nvfp4(const ep_down_args & a, cudaStream_t st) {
    return launch_down<fmt::nvfp4>(a, st);
}

} // namespace fn::experts::detail
