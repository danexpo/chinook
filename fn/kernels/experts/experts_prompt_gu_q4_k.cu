// Prompt gate/up instantiation for routed format Q4_K (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_gu.cuh"

namespace fn::experts::detail {

bool ep_gate_up_attr_q4_k() {
    return gate_up_attr<false, fmt::q4_k>();
}

bool ep_launch_gate_up_q4_k(const ep_gate_up_args & a, cudaStream_t st) {
    return launch_gate_up<fmt::q4_k>(a, st);
}

} // namespace fn::experts::detail
