// Prompt down instantiation for routed format Q5_1 (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_dn.cuh"

namespace fn::experts::detail {

bool ep_down_attr_q5_1() {
    return down_attr<false, fmt::q5_1>();
}

bool ep_launch_down_q5_1(const ep_down_args & a, cudaStream_t st) {
    return launch_down<fmt::q5_1>(a, st);
}

} // namespace fn::experts::detail
