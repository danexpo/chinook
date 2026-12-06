// Single-slot dense product kernels for B = 1..4 and gated B = 4 (parallel TU split).
#include "fn/kernels/dense/dense_dev.cuh"

namespace fn::dense::detail {

bool launch_prod_lo(int32_t rows, launch_desc & L, fset fs, const stage_steps * M, cudaStream_t st) {
    switch (rows) {
        case 1: return launch<1>(L, fs, M, st);
        case 2: return launch<2>(L, fs, M, st);
        case 3: return launch<3>(L, fs, M, st);
        default: return launch<4>(L, fs, M, st);
    }
}

bool launch_prod_gated(const launch_desc & L, fset fs, const int32_t * gate, int32_t at, const stage_steps * M,
                       size_t smem, cudaStream_t st) {
    if (fs == fset::q8) {
        product_gated_fs_kernel<4, fset::q8><<<n_sm, n_threads, smem, st>>>(L, gate, at, *M);
    } else if (fs == fset::q8_bf16) {
        product_gated_fs_kernel<4, fset::q8_bf16><<<n_sm, n_threads, smem, st>>>(L, gate, at, *M);
    } else {
        product_gated_kernel<4><<<n_sm, n_threads, smem, st>>>(L, gate, at);
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace fn::dense::detail
