// Prompt down instantiation for routed format IQ4_NL (one TU per format for parallel compilation).
#include "fn/kernels/experts/experts_prompt_dn.cuh"

namespace fn::experts::detail {

bool ep_down_attr_iq4_nl() {
    return down_attr<false, fmt::iq4_nl>();
}

bool ep_launch_down_iq4_nl(const ep_down_args & a, cudaStream_t st) {
    return launch_down<fmt::iq4_nl>(a, st);
}

} // namespace fn::experts::detail
