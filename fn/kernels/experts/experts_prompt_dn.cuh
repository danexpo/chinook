#pragma once

// Prompt down kernel template (included by one TU per routed format so instantiations compile in parallel).
#include "fn/kernels/experts/experts_prompt.h"
#include "fn/kernels/experts/experts_prompt_dev.cuh"
#include "fn/kernels/experts/experts_prompt_inst.h"
#include "fn/kernels/sm61_compat.cuh"
#include "fn/model/shapes.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

namespace fn::experts {
namespace {

using namespace epd;
using detail::ep_smem_per_device;

// ---- down kernel -------------------------------------------------------------------------------------------------
// As gate/up with 512 threads: column c of each 512-column group g of the card's [320 -> 2560] product (output
// 512 g + c), its lane unpacking the column's weights into its own B fragments; the F16 GLU rows are the activations,
// permuted as the weights. PB3: one launch takes the five groups (EP1's later item 3). The task's GLU rows (K = 320:
// 10 steps) are staged once, behind one barrier, so the K loops have none; the weight stream runs on across the groups
// (step s = 10 g + j sits in slot j & 1 and is loaded during step s - 1), so each task pays its prologue once; group g's
// partials are stored when its 10 steps end. Each partial is the same products in the same order as one launch a group.
// ME3: X as ep_gate_up_kernel's
template <bool X, fmt F> __global__ void __launch_bounds__(dn_threads, 1) ep_down_kernel(ep_down_args a) {
    extern __shared__ uint4 smem_u4[];
    uint8_t * at = reinterpret_cast<uint8_t *>(smem_u4); // [n_steps] activation tiles, step j at + j a_tile
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t w = tid >> 5, lane = tid & 31;
    const int32_t qp = (lane >> 2) & 3, r = (lane & 3) | ((lane >> 2) & 4);
    const int32_t c = 32 * w + 8 * qp + r;
    const a_rows arow = a_row(at + r * 64, asw(r));
    const int32_t n16 = 16 * c; // group g's column: n16 + g g16
    constexpr int32_t g16 = 16 * ep_col_group;
    const int32_t srow = tid >> 2, sq = tid & 3;
    constexpr int32_t n_steps = n_ff_card / ks;
    static_assert(n_steps % 2 == 0, "steps a pair: step 10 g + j sits in slot j & 1");
    const int32_t task = block_task<X>(a);
    if constexpr (X) {
        // ME4: a ring group's tasks only
        if (a.task_off != nullptr && task >= __ldg(a.task_off + a.e_hi)) {
            return;
        }
    }
    if (task >= n_tasks_of(a.route)) {
        return;
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (F == fmt::iq4_nl || F == fmt::iq4_xs) {
        const uint4 t = __ldg(reinterpret_cast<const uint4 *>(a.grids + kvalues_off));
        const uint32_t bias = F == fmt::iq4_nl ? 0x80808080u : 0u;
        kv[0] = t.x ^ bias;
        kv[1] = t.y ^ bias;
        kv[2] = t.z ^ bias;
        kv[3] = t.w ^ bias;
    }
    const uint32_t * iq3s_g = reinterpret_cast<const uint32_t *>(a.grids + grid_off_iq3s);
    {
        const task_t tk = task_of(a.route.tasks, task);
        const int32_t nt = (tk.n + 7) >> 3;
        // ME1: the task's expert from the cache's table, else from the resident bank
        const uint8_t * const wb = X ? a.wt[tk.e] : a.w;
        const int32_t eo = X ? 0 : tk.e * dn_bytes(F);
        // two raw slots with compile-time indices (R12); step 0's weights load beside the staging
        dn_raw_of<F> raw[2];
        raw[0] = dn_load<F>(wb, eo, n16, 0);
        // the GLU rows: IQ4_NL threads below 192 stage chunk t % 4 of row t / 4 (halves 4 c .. 4 c + 3 and 16 + 4 c ..
        // 16 + 4 c + 3 of the step); Q2_0 threads below 96 stage 16 halves (row t / 2, chunks 2 (t % 2) and
        // 2 (t % 2) + 1, permuted as the weights). Every step's tile, in two batches of loads then stores (the stores
        // are asm volatile: a load after one is not moved ahead of it)
        constexpr bool q2 = F == fmt::q2_0;
        const int32_t xrow = q2 ? tid >> 1 : srow, xq = q2 ? 2 * (tid & 1) : sq;
        const bool stager = tid < (q2 ? n_stage / 2 : n_stage);
        const bool sreal = stager && xrow < tk.n;
        const int32_t go = (tk.first + (sreal ? xrow : 0)) * n_ff_card + (q2 ? 8 * xq : 4 * xq);        // F16 elements
        const saddr_t xrow_a = tile_row(at + xrow * 64, asw(xrow)) ^ (static_cast<uint32_t>(xq) << 4); // chunk xq
        const auto x_load = [&](int32_t j) -> glu_raw {
            const uint4 z4 = make_uint4(0, 0, 0, 0);
            if constexpr (q2) {
                return {sreal ? __ldg(reinterpret_cast<const uint4 *>(a.glu + (go + j * ks))) : z4,
                        sreal ? __ldg(reinterpret_cast<const uint4 *>(a.glu + (go + j * ks + 8))) : z4};
            } else {
                const uint2 z2 = make_uint2(0, 0);
                const uint2 u = sreal ? __ldg(reinterpret_cast<const uint2 *>(a.glu + (go + j * ks))) : z2;
                const uint2 v = sreal ? __ldg(reinterpret_cast<const uint2 *>(a.glu + (go + j * ks + 16))) : z2;
                return {make_uint4(u.x, u.y, v.x, v.y), z4};
            }
        };
        const auto x_stage = [&](const glu_raw & x, saddr_t abuf) {
            if constexpr (q2) {
                const uint32_t wk[8] = {x.a.x, x.a.y, x.a.z, x.a.w, x.b.x, x.b.y, x.b.z, x.b.w}; // (n0, n1), ...
#pragma unroll
                for (int32_t p = 0; p < 2; ++p) {
                    st_chunk(abuf, p, __byte_perm(wk[p], wk[p + 2], 0x5410), __byte_perm(wk[p + 4], wk[p + 6], 0x5410),
                             __byte_perm(wk[p], wk[p + 2], 0x7632), __byte_perm(wk[p + 4], wk[p + 6], 0x7632));
                }
            } else {
                st_chunk(abuf, 0, x.a.x, x.a.y, x.a.z, x.a.w);
            }
        };
        if (stager) {
            constexpr int32_t batch = n_steps / 2;
#pragma unroll
            for (int32_t j0 = 0; j0 < n_steps; j0 += batch) {
                glu_raw x[batch];
#pragma unroll
                for (int32_t k = 0; k < batch; ++k) {
                    x[k] = x_load(j0 + k);
                }
#pragma unroll
                for (int32_t k = 0; k < batch; ++k) {
                    x_stage(x[k], xrow_a + (j0 + k) * a_tile);
                }
            }
        }
        __syncthreads(); // every step's tile; read-only from here
#ifdef FNFL_HIP
        if (nt > max_rt) {
            return;
        }
        {
            float acc[max_rt][8];
            const auto step = [&](auto par, int32_t g, int32_t j) {
                constexpr int32_t P = decltype(par)::value;
                if (j + 1 < n_steps) {
                    raw[P ^ 1] = dn_load<F>(wb, eo, n16 + g * g16, j + 1);
                } else if (g + 1 < ep_n_col_groups) {
                    raw[P ^ 1] = dn_load<F>(wb, eo, n16 + (g + 1) * g16, 0);
                }
                const a_rows ar = {arow.even + j * a_tile, arow.odd + j * a_tile};
#pragma unroll
                for (int32_t cq = 0; cq < 4; ++cq) {
                    mma_chunk_dyn<max_rt>(acc, nt, dn_chunk<F>(raw[P], kv, iq3s_g, cq), ar, cq);
                }
            };
#pragma unroll 1
            for (int32_t g = 0; g < ep_n_col_groups; ++g) {
#pragma unroll
                for (int32_t t = 0; t < max_rt; ++t) {
#pragma unroll
                    for (int32_t i = 0; i < 8; ++i) {
                        acc[t][i] = 0.0f;
                    }
                }
#pragma unroll 1
                for (int32_t j = 0; j < n_steps; j += 2) {
                    step(std::integral_constant<int32_t, 0>{}, g, j);
                    step(std::integral_constant<int32_t, 1>{}, g, j + 1);
                }
                const int2 fr = task_rows(a.route.tasks, block_task<X>(a));
                bool big = false;
#pragma unroll
                for (int32_t t = 0; t < max_rt; ++t) {
                    if (t < nt) {
#pragma unroll
                        for (int32_t i = 0; i < 8; i += 2) {
                            const int32_t row = 8 * t + c_row(lane, i);
                            if (row < fr.y) {
                                const int32_t cc = ep_col_group * g + 32 * w + 8 * qp + c_col(lane, i);
                                const int64_t o = int64_t(fr.x + row) * D + cc;
                                if (a.part16 != nullptr) {
                                    big = big || !(fabsf(acc[t][i]) <= 65504.0f) || !(fabsf(acc[t][i + 1]) <= 65504.0f);
                                    *reinterpret_cast<uint32_t *>(a.part16 + o) = h2_pack(acc[t][i], acc[t][i + 1]);
                                } else {
                                    *reinterpret_cast<float2 *>(a.part + o) = make_float2(acc[t][i], acc[t][i + 1]);
                                }
                            }
                        }
                    }
                }
                if (big) {
                    atomicOr(a.err, a.err_bit);
                }
            }
        }
#else
        with_nt<max_rt>(nt, [&](auto ntc) FNFL_SM61_INLINE {
            constexpr int32_t NT = decltype(ntc)::value;
            float acc[NT][8];
            // step j of group g: the next step's weights (j + 1, or the next group's step 0) into the other slot
            const auto step = [&](auto par, int32_t g, int32_t j) {
                constexpr int32_t P = decltype(par)::value;
                if (j + 1 < n_steps) {
                    raw[P ^ 1] = dn_load<F>(wb, eo, n16 + g * g16, j + 1);
                } else if (g + 1 < ep_n_col_groups) {
                    raw[P ^ 1] = dn_load<F>(wb, eo, n16 + (g + 1) * g16, 0);
                }
                const a_rows ar = {arow.even + j * a_tile, arow.odd + j * a_tile};
#pragma unroll
                for (int32_t cq = 0; cq < 4; ++cq) {
                    mma_chunk<NT>(acc, dn_chunk<F>(raw[P], kv, iq3s_g, cq), ar, cq);
                }
            };
            for (int32_t g = 0; g < ep_n_col_groups; ++g) {
#pragma unroll
                for (int32_t t = 0; t < NT; ++t) {
#pragma unroll
                    for (int32_t i = 0; i < 8; ++i) {
                        acc[t][i] = 0.0f;
                    }
                }
#pragma unroll
                for (int32_t j = 0; j < n_steps; j += 2) {
                    step(std::integral_constant<int32_t, 0>{}, g, j);
                    step(std::integral_constant<int32_t, 1>{}, g, j + 1);
                }
                // group g's partials, pairs of adjacent columns: F32, or FP16 rounded once (PB3: half the bytes the
                // sum reads back)
                const int2 fr = task_rows(a.route.tasks, block_task<X>(a));
                bool big = false;
#pragma unroll
                for (int32_t t = 0; t < NT; ++t) {
#pragma unroll
                    for (int32_t i = 0; i < 8; i += 2) {
                        const int32_t row = 8 * t + c_row(lane, i);
                        if (row < fr.y) {
                            const int32_t cc = ep_col_group * g + 32 * w + 8 * qp + c_col(lane, i);
                            const int64_t o = int64_t(fr.x + row) * D + cc;
                            if (a.part16 != nullptr) {
                                big = big || !(fabsf(acc[t][i]) <= 65504.0f) || !(fabsf(acc[t][i + 1]) <= 65504.0f);
                                *reinterpret_cast<uint32_t *>(a.part16 + o) = h2_pack(acc[t][i], acc[t][i + 1]);
                            } else {
                                *reinterpret_cast<float2 *>(a.part + o) = make_float2(acc[t][i], acc[t][i + 1]);
                            }
                        }
                    }
                }
                if (big) {
                    atomicOr(a.err, a.err_bit);
                }
            }
        });
#endif
    }
}


template <bool X, fmt F> bool down_attr() {
    static std::atomic<uint32_t> done{ 0u };  // PB1: per device, as above
    return ep_smem_per_device(done, reinterpret_cast<const void *>(ep_down_kernel<X, F>), (n_ff_card / ks) * a_tile);
}

template <bool X, fmt F> bool launch_down_x(const ep_down_args & a, cudaStream_t st) {
    constexpr int32_t smem = (n_ff_card / ks) * a_tile; // every step's GLU tile
#ifdef FNFL_PASCAL
    static_assert(smem <= ep_pascal_smem_max, "Pascal: the block's shared memory within 48 KiB");
#endif
    if (!down_attr<X, F>()) {
        return false;
    }
    const int32_t grid = X && a.task_off != nullptr && a.grid > 0 ? std::min(a.grid, ep_max_tasks) : ep_max_tasks;
    ep_down_kernel<X, F><<<grid, dn_threads, smem, st>>>(a);
    return cudaPeekAtLastError() == cudaSuccess;
}

// ME3: as launch_gate_up
template <fmt F> bool launch_down(const ep_down_args & a, cudaStream_t st) {
    return a.wt != nullptr ? launch_down_x<true, F>(a, st) : launch_down_x<false, F>(a, st);
}

} // namespace
} // namespace fn::experts
