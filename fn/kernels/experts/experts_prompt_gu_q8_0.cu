// Prompt gate/up instantiation for routed format Q8_0 (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_gu.cuh"

namespace fn::experts::detail {

bool ep_gate_up_attr_q8_0() {
    return gate_up_attr<false, fmt::q8_0>();
}

bool ep_launch_gate_up_q8_0(const ep_gate_up_args & a, cudaStream_t st) {
    return launch_gate_up<fmt::q8_0>(a, st);
}

} // namespace fn::experts::detail
