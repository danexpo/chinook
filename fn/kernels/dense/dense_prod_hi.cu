// Single-slot dense product kernels for B = 5..8 (parallel TU split).
#include "fn/kernels/dense/dense_dev.cuh"

namespace fn::dense::detail {

bool launch_prod_hi(int32_t rows, launch_desc & L, fset fs, const stage_steps * M, cudaStream_t st) {
    switch (rows) {
        case 5: return launch<5>(L, fs, M, st);
        case 6: return launch<6>(L, fs, M, st);
        case 7: return launch<7>(L, fs, M, st);
        default: return launch<8>(L, fs, M, st);
    }
}

} // namespace fn::dense::detail
