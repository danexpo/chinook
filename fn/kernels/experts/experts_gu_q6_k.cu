// Gate/up launches of routed format Q6_K (experts_gu.cuh), one TU per routed format for parallel compilation.
#include "fn/kernels/experts/experts_gu.cuh"

namespace fn::experts::detail {

bool gate_up_body_q6_k(fn::dense::fmt fg, fn::dense::fmt fu, int32_t rows, const gate_up_args & a, cudaStream_t st) {
    return gate_up_body<gu_q6_k>(fmt::q6_k, fg, fu, rows, a, st);
}

bool gate_up_lanes_q6_k(fmt                        f,
                        fn::dense::fmt             fg,
                        fn::dense::fmt             fu,
                        int32_t                    lanes,
                        int32_t                    rows,
                        const gate_up_lanes_args & a,
                        cudaStream_t               st) {
    return f == fmt::q6_k && gate_up_lanes_u<gu_q6_k>(f, fg, fu, lanes, rows, a, st);
}

bool gate_up_q6_k(fn::dense::fmt fg, fn::dense::fmt fu, int32_t rows, const gate_up_args & a, cudaStream_t st) {
    return a.map == 3 ? gate_up_body_q6_k(fg, fu, rows, a, st) : gate_up_for<fmt::q6_k>(fg, fu, rows, a, st);
}

} // namespace fn::experts::detail
