// Gate/up launches of routed format NVFP4 (experts_gu.cuh), one TU per routed format for parallel compilation.
#include "fn/kernels/experts/experts_gu.cuh"

namespace fn::experts::detail {

bool gate_up_body_nvfp4(fn::dense::fmt fg, fn::dense::fmt fu, int32_t rows, const gate_up_args & a, cudaStream_t st) {
    return gate_up_body<gu_nvfp4>(fmt::nvfp4, fg, fu, rows, a, st);
}

bool gate_up_lanes_nvfp4(fmt                        f,
                         fn::dense::fmt             fg,
                         fn::dense::fmt             fu,
                         int32_t                    lanes,
                         int32_t                    rows,
                         const gate_up_lanes_args & a,
                         cudaStream_t               st) {
    return f == fmt::nvfp4 && gate_up_lanes_u<gu_nvfp4>(f, fg, fu, lanes, rows, a, st);
}

bool gate_up_nvfp4(fn::dense::fmt fg, fn::dense::fmt fu, int32_t rows, const gate_up_args & a, cudaStream_t st) {
    return a.map == 3 ? gate_up_body_nvfp4(fg, fu, rows, a, st) : gate_up_for<fmt::nvfp4>(fg, fu, rows, a, st);
}

} // namespace fn::experts::detail
