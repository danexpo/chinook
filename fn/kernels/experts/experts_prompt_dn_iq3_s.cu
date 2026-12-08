// Prompt down instantiation for routed format IQ3_S (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_dn.cuh"

namespace fn::experts::detail {

bool ep_down_attr_iq3_s() {
    return down_attr<false, fmt::iq3_s>();
}

bool ep_launch_down_iq3_s(const ep_down_args & a, cudaStream_t st) {
    return launch_down<fmt::iq3_s>(a, st);
}

} // namespace fn::experts::detail
