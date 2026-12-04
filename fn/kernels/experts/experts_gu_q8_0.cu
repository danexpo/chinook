// DR1: the gate/up launches of routed format Q8_0 (experts_gu.cuh), the MTP draft layer's, one file a routed format so
// the instantiations compile in parallel
#include "fn/kernels/experts/experts_gu.cuh"

namespace fn::experts::detail {

bool gate_up_body_q8_0(fn::dense::fmt fg, fn::dense::fmt fu, int32_t rows, const gate_up_args & a, cudaStream_t st) {
    return gate_up_body<gu_q8_0>(fmt::q8_0, fg, fu, rows, a, st);
}

bool gate_up_lanes_q8_0(fmt                        f,
                        fn::dense::fmt             fg,
                        fn::dense::fmt             fu,
                        int32_t                    lanes,
                        int32_t                    rows,
                        const gate_up_lanes_args & a,
                        cudaStream_t               st) {
    return f == fmt::q8_0 && gate_up_lanes_u<gu_q8_0>(f, fg, fu, lanes, rows, a, st);
}

bool gate_up_q8_0(fn::dense::fmt fg, fn::dense::fmt fu, int32_t rows, const gate_up_args & a, cudaStream_t st) {
    return a.map == 3 ? gate_up_body_q8_0(fg, fu, rows, a, st) : gate_up_for<fmt::q8_0>(fg, fu, rows, a, st);
}

} // namespace fn::experts::detail
