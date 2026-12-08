// Prompt gate/up instantiation for routed format IQ4_XS (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_gu.cuh"

namespace fn::experts::detail {

bool ep_gate_up_attr_iq4_xs() {
    return gate_up_attr<false, fmt::iq4_xs>();
}

bool ep_launch_gate_up_iq4_xs(const ep_gate_up_args & a, cudaStream_t st) {
    return launch_gate_up<fmt::iq4_xs>(a, st);
}

} // namespace fn::experts::detail
