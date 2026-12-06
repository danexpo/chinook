// Joint dense product kernels for U = 4 lanes, LR = 4..5, FP16 step (parallel TU split).
#include "fn/kernels/dense/dense_dev.cuh"

namespace fn::dense::detail {

bool launch_joint_u4_hi_f(const joint_desc & J, int32_t rows, fset fs, const stage_steps * M, cudaStream_t st) {
    return rows == 4 ? launch_joint_fs<4, 4, true>(J, fs, M, st)
                     : launch_joint_fs<4, lane_rows, true>(J, fs, M, st);
}

} // namespace fn::dense::detail
