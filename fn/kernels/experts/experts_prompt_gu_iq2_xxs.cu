// Prompt gate/up instantiation for routed format IQ2_XXS (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_gu.cuh"

namespace fn::experts::detail {

bool ep_gate_up_attr_iq2_xxs() {
    return gate_up_attr<false, fmt::iq2_xxs>();
}

bool ep_launch_gate_up_iq2_xxs(const ep_gate_up_args & a, cudaStream_t st) {
    return launch_gate_up<fmt::iq2_xxs>(a, st);
}

} // namespace fn::experts::detail
