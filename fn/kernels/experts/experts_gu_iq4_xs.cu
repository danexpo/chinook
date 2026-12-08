// Gate/up launches of routed format IQ4_XS (experts_gu.cuh), one TU per routed format for parallel compilation.
#include "fn/kernels/experts/experts_gu.cuh"

namespace fn::experts::detail {

bool gate_up_body_iq4_xs(fn::dense::fmt fg, fn::dense::fmt fu, int32_t rows, const gate_up_args & a, cudaStream_t st) {
    return gate_up_body<gu_iq4_xs>(fmt::iq4_xs, fg, fu, rows, a, st);
}

bool gate_up_lanes_iq4_xs(fmt                        f,
                          fn::dense::fmt             fg,
                          fn::dense::fmt             fu,
                          int32_t                    lanes,
                          int32_t                    rows,
                          const gate_up_lanes_args & a,
                          cudaStream_t               st) {
    return f == fmt::iq4_xs && gate_up_lanes_u<gu_iq4_xs>(f, fg, fu, lanes, rows, a, st);
}

bool gate_up_iq4_xs(fn::dense::fmt fg, fn::dense::fmt fu, int32_t rows, const gate_up_args & a, cudaStream_t st) {
    return a.map == 3 ? gate_up_body_iq4_xs(fg, fu, rows, a, st) : gate_up_for<fmt::iq4_xs>(fg, fu, rows, a, st);
}

} // namespace fn::experts::detail
