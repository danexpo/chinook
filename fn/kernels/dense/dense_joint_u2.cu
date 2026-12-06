// Joint dense product kernels for U = 2 lanes (LR = 2..5, parallel TU split).
#include "fn/kernels/dense/dense_dev.cuh"

namespace fn::dense::detail {

bool launch_joint_u2(const joint_desc & J, int32_t rows, bool f16, fset fs, const stage_steps * M, cudaStream_t st) {
    switch (rows) {
        case 2: return launch_joint<2, 2>(J, f16, fs, M, st);
        case 3: return launch_joint<2, 3>(J, f16, fs, M, st);
        case 4: return launch_joint<2, 4>(J, f16, fs, M, st);
        default: return launch_joint<2, lane_rows>(J, f16, fs, M, st);
    }
}

} // namespace fn::dense::detail
