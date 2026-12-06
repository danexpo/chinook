#pragma once

// APF2: the dense ladder's per-file launch, opt-in and resource helpers over a list of sources (dense_ladder.cu,
// dense_ladder_iq.cu instantiate them; host side of those files).

#include "fn/kernels/dense/dense_ladder.cuh"

#include <atomic>

namespace fn::dense::pk {

#ifdef FNFL_PASCAL
// Pascal: a block's shared memory, static and dynamic together, is at most 48 KB, with no opt-in past it. A tile whose
// instance needs more (128 x 256: 48 KB of stages, past it with the kernel's static bytes, 16 B or IQ3 sources' 2 KB
// grid table) is left out: not opted in, and its launch and resources refuse it, so the selector (no resident CTA)
// never takes it. 1 fits, 0 does not, -1 the query failed
template <typename K> int32_t pl_pascal_fit(K kern, int32_t dyn) {
    cudaFuncAttributes at = {};
    if (cudaFuncGetAttributes(&at, kern) != cudaSuccess) {
        return -1;
    }
    return at.sharedSizeBytes + size_t(dyn) <= size_t(48) * 1024 ? 1 : 0;
}
#endif

// the shared memory opt-in of every tile of source S on the current device (one bit a device: the attribute is per
// device and the prompt path runs on both cards)
template <pl_src S> bool pl_attr_src() {
    static std::atomic<uint32_t> done{ 0u };
    int                          dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return false;
    }
    const uint32_t bit = 1u << dev;
    if ((done.load(std::memory_order_acquire) & bit) != 0u) {
        return true;
    }
    for (int32_t t = 0; t < pl_n_tiles; ++t) {
        const bool ok = pl_with_tile<S>(t, [](auto kern, auto sh) {
#ifdef FNFL_PASCAL
            const int32_t fit = pl_pascal_fit(kern, decltype(sh)::smem);
            if (fit <= 0) {
                return fit == 0;  // left out (pl_launch_src and pl_res_src refuse it), or the query's failure
            }
#endif
            return cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, decltype(sh)::smem) ==
                   cudaSuccess;
        });
        if (!ok) {
            return false;
        }
    }
    done.fetch_or(bit, std::memory_order_release);
    return true;
}

template <pl_src S> bool pl_launch_src(const pl_kargs & k, int32_t t, cudaStream_t s) {
    if (!pl_attr_src<S>()) {
        return false;
    }
    return pl_with_tile<S>(t, [&](auto kern, auto sh) {
        using T = decltype(sh);
#ifdef FNFL_PASCAL
        if (pl_pascal_fit(kern, T::smem) != 1) {
            return false;  // a tile left out on Pascal
        }
#endif
        const dim3 grid((k.e.p.rows + T::bm - 1) / T::bm, (k.e.p.n + T::bn - 1) / T::bn, k.splits);
        kern<<<grid, T::threads, T::smem, s>>>(k);
        return cudaPeekAtLastError() == cudaSuccess;
    });
}

template <pl_src S> bool pl_res_src(int32_t t, pd_resources & r) {
    if (!pl_attr_src<S>()) {
        return false;
    }
    return pl_with_tile<S>(t, [&](auto kern, auto sh) {
        using T                = decltype(sh);
#ifdef FNFL_PASCAL
        if (pl_pascal_fit(kern, T::smem) != 1) {
            return false;  // a tile left out on Pascal: no resident CTA (fn/model/prompt.cpp)
        }
#endif
        cudaFuncAttributes at  = {};
        int32_t            cta = 0;
        if (cudaFuncGetAttributes(&at, kern) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&cta, kern, T::threads, T::smem) != cudaSuccess) {
            return false;
        }
        r.regs         = at.numRegs;
        r.local_bytes  = static_cast<int32_t>(at.localSizeBytes);
        r.shared_bytes = static_cast<int32_t>(at.sharedSizeBytes) + T::smem;
        r.ctas_per_sm  = cta;
        return true;
    });
}

}  // namespace fn::dense::pk
