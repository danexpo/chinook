// Joint dense product kernels for U = 3 lanes, LR = 2..3 (parallel TU split).
#include "fn/kernels/dense/dense_dev.cuh"

namespace fn::dense::detail {

bool launch_joint_u3_lo(const joint_desc & J, int32_t rows, bool f16, fset fs, const stage_steps * M, cudaStream_t st) {
    return rows == 2 ? launch_joint<3, 2>(J, f16, fs, M, st) : launch_joint<3, 3>(J, f16, fs, M, st);
}

} // namespace fn::dense::detail
