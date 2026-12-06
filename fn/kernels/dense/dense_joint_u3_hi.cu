// Joint dense product kernels for U = 3 lanes, LR = 4..5 (parallel TU split).
#include "fn/kernels/dense/dense_dev.cuh"

namespace fn::dense::detail {

bool launch_joint_u3_hi(const joint_desc & J, int32_t rows, bool f16, fset fs, const stage_steps * M, cudaStream_t st) {
    return rows == 4 ? launch_joint<3, 4>(J, f16, fs, M, st) : launch_joint<3, lane_rows>(J, f16, fs, M, st);
}

} // namespace fn::dense::detail
