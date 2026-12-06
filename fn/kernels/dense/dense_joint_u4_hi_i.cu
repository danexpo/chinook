// Joint dense product kernels for U = 4 lanes, LR = 4..5, integer step (parallel TU split).
#include "fn/kernels/dense/dense_dev.cuh"

namespace fn::dense::detail {

bool launch_joint_u4_hi_i(const joint_desc & J, int32_t rows, fset fs, const stage_steps * M, cudaStream_t st) {
    return rows == 4 ? launch_joint_fs<4, 4, false>(J, fs, M, st)
                     : launch_joint_fs<4, lane_rows, false>(J, fs, M, st);
}

} // namespace fn::dense::detail
