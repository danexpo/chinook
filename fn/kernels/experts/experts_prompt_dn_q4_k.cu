// Prompt down instantiation for routed format Q4_K (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_dn.cuh"

namespace fn::experts::detail {

bool ep_down_attr_q4_k() {
    return down_attr<false, fmt::q4_k>();
}

bool ep_launch_down_q4_k(const ep_down_args & a, cudaStream_t st) {
    return launch_down<fmt::q4_k>(a, st);
}

} // namespace fn::experts::detail
