// Prompt gate/up instantiation for routed format IQ3_S (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_gu.cuh"

namespace fn::experts::detail {

bool ep_gate_up_attr_iq3_s() {
    return gate_up_attr<false, fmt::iq3_s>();
}

bool ep_launch_gate_up_iq3_s(const ep_gate_up_args & a, cudaStream_t st) {
    return launch_gate_up<fmt::iq3_s>(a, st);
}

} // namespace fn::experts::detail
