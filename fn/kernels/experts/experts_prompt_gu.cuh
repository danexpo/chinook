#pragma once

// Prompt gate/up kernel template (included by one TU per routed format so instantiations compile in parallel).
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

// ---- gate/up kernel ----------------------------------------------------------------------------------------------
// A block a task (grid ep_max_tasks; blocks past the task count exit at once), one resident an SM: 640 threads.
// Thread (w, lane) owns column c = 32 w + 8 qp + r of the warp's 32: channel 16 w + 8 (qp & 1) + r of this card, gate
// for qp < 2, up otherwise; its lane is that column's B fragment holder (quadpair qp, row r of m8n8k4), so it unpacks
// its own column's sub-block, chunk by chunk, straight into the products: each weight is unpacked once a task and no
// weight passes through shared memory. Threads below 192 stage the activation tiles (PB3: a ring of four, step j's
// tile staged during step j - 2, one barrier every second step):
// row t / 4 of the task, 8 values (t % 4) of the step's 32 FP16 values, as the producer wrote them.
// ME3: X, the cache's instantiation (ep_gate_up_args::wt); the resident one (X false) reads the bank as 412ecbd's
// APF2: Part 1's (0f47b150) kernel, instruction for instruction (APF1 Part 4's grouped skip is gone with its grouped
// kernel; the ladder's grouped route, experts_ladder.cu, takes every expert of a layer it runs)
template <bool X, fmt F> __global__ void __launch_bounds__(nt_threads, 1) ep_gate_up_kernel(ep_gate_up_args a) {
    extern __shared__ uint4 smem_u4[];
    uint8_t * smem = reinterpret_cast<uint8_t *>(smem_u4);
    uint8_t * at = smem;
    uint8_t * ofs = smem + gu_tiles * a_tile; // [640] int4: each column's load offsets
    uint8_t * tb = ofs + 16 * nt_threads;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t w = tid >> 5, lane = tid & 31;
    const int32_t qp = (lane >> 2) & 3, r = (lane & 3) | ((lane >> 2) & 4);
    const a_rows arow = a_row(at + r * 64, asw(r)); // activation tile 0's row r; row tile t at + 512 t
    const bool up = qp >= 2;
    const int32_t ch = 16 * w + 8 * (qp & 1) + r; // channel of this card, 0..319
    const int32_t g = ch >> 5;
    const gu_col col = gu_col_of<F>(r, (up ? 4 : 0) + ((ch & 31) >> 3));
    constexpr grid_spec G = grid_of(F);
    constexpr int32_t RT = task_rows_of(F) / 8;
    constexpr int32_t rep = G.rep > 0 ? G.rep : 1; // ME1: the K-quants have no table
    const uint32_t lo = static_cast<uint32_t>((lane % rep) * G.eb);
    const int32_t srow = tid >> 2, sq = tid & 3; // staging
    const saddr_t srow_a = tile_row(at + srow * 64, asw(srow));
    constexpr int32_t n_steps = D / ks;
    constexpr int32_t TB = ep_tile_bytes(F);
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
    if constexpr (G.entries > 0) { // ME1: the K-quants have no table
        build_tables<F>(tb, a.grids);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (F == fmt::iq4_xs) {
        const uint4 t = __ldg(reinterpret_cast<const uint4 *>(a.grids + kvalues_off));
        kv[0] = t.x;
        kv[1] = t.y;
        kv[2] = t.z;
        kv[3] = t.w;
    }
    {
        const task_t tk = task_of(a.route.tasks, task);
        const int32_t nt = (tk.n + 7) >> 3;
        // ME1: the task's expert from the cache's table (offsets from its first byte), else from the resident bank
        const uint8_t * const wb = X ? a.wt[tk.e] : a.w;
        const int32_t e_tiles = X ? 0 : tk.e * n_group;
        // this column's load offsets, kept in shared memory and re-read each step (registers are the limit here)
        reinterpret_cast<int4 *>(ofs)[tid] = gu_offsets<F>(col, (e_tiles + g) * TB);
        // the staged row's FP16 values (rows of 5,120 bytes, 16-byte aligned), as a 32-bit offset in halves
        const bool sreal = tid < n_stage && srow < tk.n;
        const int32_t xo = sreal ? (__ldg(a.route.sorted + tk.first + srow) / n_used) * D + 8 * sq : 0;
        const auto x_load = [&](int32_t j) -> uint4 {
            return sreal ? __ldg(reinterpret_cast<const uint4 *>(a.x + xo + j * ks)) : make_uint4(0, 0, 0, 0);
        };
        const auto x_stage = [&](const uint4 & v, saddr_t abuf) {
            if (tid < n_stage) {
                st_chunk(abuf, sq, v.x, v.y, v.z, v.w);
            }
        };
        // a step's 64 bytes of a row: one line, one of its 4 threads (not for IQ2_S and IQ3_S: at 96 registers they
        // spill with it)
        const auto x_prefetch = [&](int32_t j) {
            if (F != fmt::iq2_s && F != fmt::iq3_s && !is_kq(F) && sreal && sq == 0) {
                prefetch_l1(a.x + xo + j * ks);
            }
        };

#ifdef FNFL_HIP
        if (nt > RT) {
            return;
        }
        {
            float acc[RT][8];
#pragma unroll
            for (int32_t t = 0; t < RT; ++t) {
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    acc[t][i] = 0.0f;
                }
            }
            raw_of<F> raw[2];
            {
                const int4 o = ld_ofs(ofs + 16 * tid);
                raw[0] = raw_load<F>(wb, o, 0);
                raw_prefetch<F>(wb, o, 1);
            }
            x_prefetch(2);
            x_stage(x_load(0), srow_a);
            x_stage(x_load(1), srow_a + a_tile);
            __syncthreads();
            const auto step = [&](auto tile, int32_t j) {
                constexpr int32_t T = decltype(tile)::value;
                constexpr int32_t P = T & 1;
                if constexpr (F == fmt::q8_0) {
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    mma_chunk_dyn<RT>(acc, nt, q8_chunk(raw[P], 0), ar, 0);
                    mma_chunk_dyn<RT>(acc, nt, q8_chunk(raw[P], 1), ar, 1);
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                    }
                    mma_chunk_dyn<RT>(acc, nt, q8_chunk(raw[P], 2), ar, 2);
                    mma_chunk_dyn<RT>(acc, nt, q8_chunk(raw[P], 3), ar, 3);
                } else if constexpr (F == fmt::iq4_xs) {
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    uint4 c0, c2;
                    iq4xs_chunks(raw[P], kv, 0, c0, c2);
                    mma_chunk_dyn<RT>(acc, nt, c0, ar, 0);
                    mma_chunk_dyn<RT>(acc, nt, c2, ar, 2);
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                    }
                    uint4 c1, c3;
                    iq4xs_chunks(raw[P], kv, 1, c1, c3);
                    mma_chunk_dyn<RT>(acc, nt, c1, ar, 1);
                    mma_chunk_dyn<RT>(acc, nt, c3, ar, 3);
                } else if constexpr (F == fmt::q6_k) {
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    uint4 c0, c2;
                    q6k_chunks(raw[P], 0, c0, c2);
                    mma_chunk_dyn<RT>(acc, nt, c0, ar, 0);
                    mma_chunk_dyn<RT>(acc, nt, c2, ar, 2);
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                    }
                    uint4 c1, c3;
                    q6k_chunks(raw[P], 1, c1, c3);
                    mma_chunk_dyn<RT>(acc, nt, c1, ar, 1);
                    mma_chunk_dyn<RT>(acc, nt, c3, ar, 3);
                } else if constexpr (F == fmt::nvfp4) {
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    uint4 c0, c2;
                    nvfp4_chunks(raw[P], 0, c0, c2);
                    mma_chunk_dyn<RT>(acc, nt, c0, ar, 0);
                    mma_chunk_dyn<RT>(acc, nt, c2, ar, 2);
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                    }
                    uint4 c1, c3;
                    nvfp4_chunks(raw[P], 1, c1, c3);
                    mma_chunk_dyn<RT>(acc, nt, c1, ar, 1);
                    mma_chunk_dyn<RT>(acc, nt, c3, ar, 3);
                } else if constexpr (is_kq(F)) {
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    const gu_scale sc = kq_scale(raw[P]);
                    mma_chunk_dyn<RT>(acc, nt, kq_chunk<F>(raw[P], sc, 0), ar, 0);
                    mma_chunk_dyn<RT>(acc, nt, kq_chunk<F>(raw[P], sc, 2), ar, 2);
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                    }
                    mma_chunk_dyn<RT>(acc, nt, kq_chunk<F>(raw[P], sc, 1), ar, 1);
                    mma_chunk_dyn<RT>(acc, nt, kq_chunk<F>(raw[P], sc, 3), ar, 3);
                } else {
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                    }
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    gu_scale sc = gu_scale_of<F>(raw[P], 0);
#pragma unroll 1
                    for (int32_t l = 0; l < 4; ++l) {
                        if (two_scales(F) && l == 2) {
                            sc = gu_scale_of<F>(raw[P], 1);
                        }
                        mma_chunk_dyn<RT>(acc, nt, gu_chunk<F>(raw[P], sc, tb, lo, l), ar, l);
                    }
                }
                if constexpr ((T & 1) != 0) {
                    __syncthreads();
                }
            };
            static_assert(n_steps % gu_tiles == 0, "whole rings");
#pragma unroll 1
            for (int32_t j = 0; j < n_steps; j += gu_tiles) {
                step(std::integral_constant<int32_t, 0>{}, j);
                step(std::integral_constant<int32_t, 1>{}, j + 1);
                step(std::integral_constant<int32_t, 2>{}, j + 2);
                step(std::integral_constant<int32_t, 3>{}, j + 3);
            }
            const int2 fr = task_rows(a.route.tasks, block_task_fresh<X>(a));
            const int32_t etid = tid_fresh(), elane = etid & 31, ew = etid >> 5, eqp = (elane >> 2) & 3;
            const bool eup = eqp >= 2;
#pragma unroll
            for (int32_t t = 0; t < RT; ++t) {
                if (t < nt) {
                    float gv[4], uv[4];
#pragma unroll
                    for (int32_t k = 0; k < 4; ++k) {
                        const float send = eup ? acc[t][k] : acc[t][k + 4];
                        const float got = __shfl_xor_sync(0xffffffffu, send, 8);
                        gv[k] = eup ? got : acc[t][k];
                        uv[k] = eup ? acc[t][k + 4] : got;
                    }
#pragma unroll
                    for (int32_t k = 0; k < 4; k += 2) {
                        const int32_t i = eup ? k + 4 : k;
                        const int32_t row = 8 * t + c_row(elane, i);
                        if (row < fr.y) {
                            const int32_t chan = 16 * ew + 8 * (eqp & 1) + c_col(elane, i);
                            const float v0 = gv[k] / (1.0f + expf(-gv[k])) * uv[k];
                            const float v1 = gv[k + 1] / (1.0f + expf(-gv[k + 1])) * uv[k + 1];
                            const int64_t o = int64_t(fr.x + row) * n_ff_card + chan;
                            const uint32_t hv = __half_as_ushort(__float2half_rn(v0)) |
                                                (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v1))) << 16);
                            *reinterpret_cast<uint32_t *>(a.glu + o) = hv;
                            if (a.glu_f32 != nullptr) {
                                *reinterpret_cast<float2 *>(a.glu_f32 + o) = make_float2(v0, v1);
                            }
                        }
                    }
                }
            }
        }
#else
        with_nt<RT>(nt, [&](auto ntc) FNFL_SM61_INLINE {
            constexpr int32_t NT = decltype(ntc)::value;
            float acc[NT][8];
#pragma unroll
            for (int32_t t = 0; t < NT; ++t) {
#pragma unroll
                for (int32_t i = 0; i < 8; ++i) {
                    acc[t][i] = 0.0f;
                }
            }
            // two raw slots with compile-time indices (R12): slot j & 1 holds sub-block j; sub-block j + 1 is loaded
            // during step j (a step ahead of its unpacking)
            raw_of<F> raw[2];
            {
                const int4 o = ld_ofs(ofs + 16 * tid);
                raw[0] = raw_load<F>(wb, o, 0);
                raw_prefetch<F>(wb, o, 1);
            }
            x_prefetch(2);
            x_stage(x_load(0), srow_a);
            x_stage(x_load(1), srow_a + a_tile);
            __syncthreads(); // the tables and activation tiles 0 and 1
            // Step j reads tile j & 3 and stages tile (j + 2) & 3, last read at step j - 2: the barrier after every odd
            // step orders that read before this write, and this write before step j + 2's read.
            const auto step = [&](auto tile, int32_t j) {
                constexpr int32_t T = decltype(tile)::value; // j & 3
                constexpr int32_t P = T & 1;                 // the raw slot
                if constexpr (F == fmt::q8_0) {
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    mma_chunk<NT>(acc, q8_chunk(raw[P], 0), ar, 0);
                    mma_chunk<NT>(acc, q8_chunk(raw[P], 1), ar, 1);
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                        if (j + 2 < n_steps) {
                            raw_prefetch<F>(wb, o, j + 2);
                        }
                    }
                    mma_chunk<NT>(acc, q8_chunk(raw[P], 2), ar, 2);
                    mma_chunk<NT>(acc, q8_chunk(raw[P], 3), ar, 3);
                    if constexpr ((T & 1) != 0) {
                        __syncthreads();
                    }
                } else if constexpr (F == fmt::iq4_xs) {
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    uint4 c0, c2;
                    iq4xs_chunks(raw[P], kv, 0, c0, c2);
                    mma_chunk<NT>(acc, c0, ar, 0);
                    mma_chunk<NT>(acc, c2, ar, 2);
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                        if (j + 2 < n_steps) {
                            raw_prefetch<F>(wb, o, j + 2);
                        }
                    }
                    uint4 c1, c3;
                    iq4xs_chunks(raw[P], kv, 1, c1, c3);
                    mma_chunk<NT>(acc, c1, ar, 1);
                    mma_chunk<NT>(acc, c3, ar, 3);
                    if constexpr ((T & 1) != 0) {
                        __syncthreads();
                    }
                } else if constexpr (F == fmt::q6_k) {
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    uint4 c0, c2;
                    q6k_chunks(raw[P], 0, c0, c2);
                    mma_chunk<NT>(acc, c0, ar, 0);
                    mma_chunk<NT>(acc, c2, ar, 2);
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                        if (j + 2 < n_steps) {
                            raw_prefetch<F>(wb, o, j + 2);
                        }
                    }
                    uint4 c1, c3;
                    q6k_chunks(raw[P], 1, c1, c3);
                    mma_chunk<NT>(acc, c1, ar, 1);
                    mma_chunk<NT>(acc, c3, ar, 3);
                    if constexpr ((T & 1) != 0) {
                        __syncthreads();
                    }
                } else if constexpr (F == fmt::nvfp4) {
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    uint4 c0, c2;
                    nvfp4_chunks(raw[P], 0, c0, c2);
                    mma_chunk<NT>(acc, c0, ar, 0);
                    mma_chunk<NT>(acc, c2, ar, 2);
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                        if (j + 2 < n_steps) {
                            raw_prefetch<F>(wb, o, j + 2);
                        }
                    }
                    uint4 c1, c3;
                    nvfp4_chunks(raw[P], 1, c1, c3);
                    mma_chunk<NT>(acc, c1, ar, 1);
                    mma_chunk<NT>(acc, c3, ar, 3);
                    if constexpr ((T & 1) != 0) {
                        __syncthreads();
                    }
                } else if constexpr (is_kq(F)) {
                    // ME1: the next sub-block is loaded once chunks 0 and 2 have consumed words x, y of this one (both
                    // slots whole spill at 96 registers); chunks in the order 0, 2, 1, 3
                    if (j + 2 < n_steps) {
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    const gu_scale sc = kq_scale(raw[P]);
                    mma_chunk<NT>(acc, kq_chunk<F>(raw[P], sc, 0), ar, 0);
                    mma_chunk<NT>(acc, kq_chunk<F>(raw[P], sc, 2), ar, 2);
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                        if (j + 2 < n_steps) {
                            raw_prefetch<F>(wb, o, j + 2);
                        }
                    }
                    mma_chunk<NT>(acc, kq_chunk<F>(raw[P], sc, 1), ar, 1);
                    mma_chunk<NT>(acc, kq_chunk<F>(raw[P], sc, 3), ar, 3);
                    if constexpr ((T & 1) != 0) {
                        __syncthreads();
                    }
                } else {
                    if (j + 3 < n_steps) {
                        x_prefetch(j + 3);
                    }
                    if (j + 1 < n_steps) {
                        const int4 o = ld_ofs(ofs + 16 * tid);
                        raw[P ^ 1] = raw_load<F>(wb, o, j + 1);
                        if (j + 2 < n_steps) {
                            raw_prefetch<F>(wb, o, j + 2);
                        }
                    }
                    if (j + 2 < n_steps) {
                        // rows hit L1 (prefetched): x is a few MB
                        x_stage(x_load(j + 2), srow_a + ((T + 2) & 3) * a_tile);
                    }
                    const a_rows ar = {arow.even + T * a_tile, arow.odd + T * a_tile};
                    gu_scale sc = gu_scale_of<F>(raw[P], 0);
#pragma unroll
                    for (int32_t l = 0; l < 4; ++l) {
                        if (two_scales(F) && l == 2) {
                            sc = gu_scale_of<F>(raw[P], 1);
                        }
                        mma_chunk<NT>(acc, gu_chunk<F>(raw[P], sc, tb, lo, l), ar, l);
                    }
                    if constexpr ((T & 1) != 0) {
                        __syncthreads();
                    }
                }
            };
            static_assert(n_steps % gu_tiles == 0, "whole rings");
            for (int32_t j = 0; j < n_steps; j += gu_tiles) {
                step(std::integral_constant<int32_t, 0>{}, j);
                step(std::integral_constant<int32_t, 1>{}, j + 1);
                step(std::integral_constant<int32_t, 2>{}, j + 2);
                step(std::integral_constant<int32_t, 3>{}, j + 3);
            }

            // GLU: lanes of quadpairs 0, 1 hold gate, their partners (lane ^ 8) up at the same places; each lane finishes
            // half of the elements (gate lanes 0..3, up lanes 4..7) and stores pairs of adjacent channels
            const int2 fr = task_rows(a.route.tasks, block_task_fresh<X>(a));
            // the thread's place, re-read rather than held across the K loop (one register short at 96)
            const int32_t etid = tid_fresh(), elane = etid & 31, ew = etid >> 5, eqp = (elane >> 2) & 3;
            const bool eup = eqp >= 2;
#pragma unroll
            for (int32_t t = 0; t < NT; ++t) {
                {
                    float gv[4], uv[4];
#pragma unroll
                    for (int32_t k = 0; k < 4; ++k) {
                        const float send = eup ? acc[t][k] : acc[t][k + 4];
                        const float got = __shfl_xor_sync(0xffffffffu, send, 8);
                        gv[k] = eup ? got : acc[t][k];
                        uv[k] = eup ? acc[t][k + 4] : got;
                    }
#pragma unroll
                    for (int32_t k = 0; k < 4; k += 2) {
                        const int32_t i = eup ? k + 4 : k;
                        const int32_t row = 8 * t + c_row(elane, i);
                        if (row < fr.y) {
                            const int32_t chan = 16 * ew + 8 * (eqp & 1) + c_col(elane, i);
                            const float v0 = gv[k] / (1.0f + expf(-gv[k])) * uv[k];
                            const float v1 = gv[k + 1] / (1.0f + expf(-gv[k + 1])) * uv[k + 1];
                            const int64_t o = int64_t(fr.x + row) * n_ff_card + chan;
                            const uint32_t hv = __half_as_ushort(__float2half_rn(v0)) |
                                                (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v1))) << 16);
                            *reinterpret_cast<uint32_t *>(a.glu + o) = hv;
                            if (a.glu_f32 != nullptr) {
                                *reinterpret_cast<float2 *>(a.glu_f32 + o) = make_float2(v0, v1);
                            }
                        }
                    }
                }
            }
        });
#endif
    }
}


// the resident and cache instances' opt-ins of format F's gate/up on the current device (one bit a device)
template <bool X, fmt F> bool gate_up_attr() {
    static std::atomic<uint32_t> done{ 0u };
    return ep_smem_per_device(done, reinterpret_cast<const void *>(ep_gate_up_kernel<X, F>), gu_smem(F));
}

template <bool X, fmt F> bool launch_gate_up_x(const ep_gate_up_args & a, cudaStream_t st) {
    constexpr int32_t smem = gu_smem(F);
#ifdef FNFL_PASCAL
    static_assert(smem <= ep_pascal_smem_max, "Pascal: the block's shared memory within 48 KiB");
#endif
    if (!gate_up_attr<X, F>()) {
        return false;
    }
    const int32_t grid = X && a.task_off != nullptr && a.grid > 0 ? std::min(a.grid, ep_max_tasks) : ep_max_tasks;
    ep_gate_up_kernel<X, F><<<grid, nt_threads, smem, st>>>(a);
    return cudaPeekAtLastError() == cudaSuccess;
}

// ME3: the cache's instantiation when the arguments carry its table, else the resident one
template <fmt F> bool launch_gate_up(const ep_gate_up_args & a, cudaStream_t st) {
    return a.wt != nullptr ? launch_gate_up_x<true, F>(a, st) : launch_gate_up_x<false, F>(a, st);
}

} // namespace
} // namespace fn::experts
