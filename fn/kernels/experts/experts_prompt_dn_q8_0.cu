// Prompt down instantiation for routed format Q8_0 (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_dn.cuh"

namespace fn::experts::detail {

bool ep_down_attr_q8_0() {
    return down_attr<false, fmt::q8_0>();
}

bool ep_launch_down_q8_0(const ep_down_args & a, cudaStream_t st) {
    return launch_down<fmt::q8_0>(a, st);
}

} // namespace fn::experts::detail
