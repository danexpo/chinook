// Prompt gate/up instantiation for routed format Q5_K (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_gu.cuh"

namespace fn::experts::detail {

bool ep_gate_up_attr_q5_k() {
    return gate_up_attr<false, fmt::q5_k>();
}

bool ep_launch_gate_up_q5_k(const ep_gate_up_args & a, cudaStream_t st) {
    return launch_gate_up<fmt::q5_k>(a, st);
}

} // namespace fn::experts::detail
