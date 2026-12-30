// Prompt gate/up instantiation for routed format NVFP4 (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_gu.cuh"

namespace fn::experts::detail {

bool ep_gate_up_attr_nvfp4() {
    return gate_up_attr<false, fmt::nvfp4>();
}

bool ep_launch_gate_up_nvfp4(const ep_gate_up_args & a, cudaStream_t st) {
    return launch_gate_up<fmt::nvfp4>(a, st);
}

} // namespace fn::experts::detail
