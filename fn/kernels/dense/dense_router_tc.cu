// Joint tensor-core router and Q8_0F dense kernels for U = 2..4, LR = 2..5 (parallel TU split).
#include "fn/kernels/dense/dense_dev.cuh"

namespace fn::dense::detail {

namespace {
template <int U> bool launch_rtc_u(int32_t rows, const joint_desc & J, cudaStream_t st) {
    switch (rows) {
        case 2: return launch_router_tc<U, 2>(J, st);
        case 3: return launch_router_tc<U, 3>(J, st);
        case 4: return launch_router_tc<U, 4>(J, st);
        default: return launch_router_tc<U, lane_rows>(J, st);
    }
}
} // namespace

bool launch_router_tc_dispatch(int32_t lanes, int32_t rows, const joint_desc & J, cudaStream_t st) {
    switch (lanes) {
        case 2: return launch_rtc_u<2>(rows, J, st);
        case 3: return launch_rtc_u<3>(rows, J, st);
        default: return launch_rtc_u<4>(rows, J, st);
    }
}

bool launch_joint_q8f_dispatch(int32_t lanes, int32_t rows, const joint_desc & J, cudaStream_t st) {
    switch (lanes) {
        case 2: return launch_joint_q8f_u<2>(J, rows, st);
        case 3: return launch_joint_q8f_u<3>(J, rows, st);
        default: return launch_joint_q8f_u<4>(J, rows, st);
    }
}

} // namespace fn::dense::detail
