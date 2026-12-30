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

namespace detail {

// PB1: cudaFuncSetAttribute sets the current device's attribute only, and the prompt path runs these kernels on both
// cards (a process-wide static set it on the first card only, so card 1's launches failed): one bit a device, as the
// decode experts' detail::smem_attr_once keeps (experts.cu)
bool ep_smem_per_device(std::atomic<uint32_t> & done, const void * kernel, int32_t smem) {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return false;
    }
    const uint32_t bit = 1u << dev;
    if ((done.load(std::memory_order_acquire) & bit) != 0u) {
        return true;
    }
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
        return false;
    }
    done.fetch_or(bit, std::memory_order_release);
    return true;
}

} // namespace detail

namespace {

using namespace epd;

// ---- sum ---------------------------------------------------------------------------------------------------------
// Thread (b, c4): 4 columns of row b; the 10 slots' partials in route order, then the shared partial.
constexpr int32_t sum_threads = 256;

__global__ void __launch_bounds__(sum_threads) ep_sum_kernel(ep_sum_args a, int32_t rows) {
    const int32_t i = static_cast<int32_t>(blockIdx.x) * sum_threads + static_cast<int32_t>(threadIdx.x);
    constexpr int32_t n4 = D / 4;
    if (i >= rows * n4 || __ldcg(a.route.counters + 1) != 0) {
        return;
    }
    const int32_t b = i / n4, c4 = i - b * n4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int32_t k = 0; k < n_used; ++k) {
        const int32_t p = __ldg(a.route.pos + b * n_used + k);
        const float wk = __ldg(a.wts + b * n_used + k);
        float4 v;
        if (a.part16 != nullptr) {
            const uint2 hv = __ldcs(reinterpret_cast<const uint2 *>(a.part16 + int64_t(p) * D) + c4);
            const float2 lo = __half22float2(*reinterpret_cast<const half2 *>(&hv.x));
            const float2 hi = __half22float2(*reinterpret_cast<const half2 *>(&hv.y));
            v = make_float4(lo.x, lo.y, hi.x, hi.y);
        } else {
            v = __ldcs(reinterpret_cast<const float4 *>(a.part + int64_t(p) * D) + c4);
        }
        acc.x = fmaf(wk, v.x, acc.x);
        acc.y = fmaf(wk, v.y, acc.y);
        acc.z = fmaf(wk, v.z, acc.z);
        acc.w = fmaf(wk, v.w, acc.w);
    }
    const int64_t o = int64_t(b) * D + 4 * c4;
    if (a.shared != nullptr) {
        const float4 s = __ldg(reinterpret_cast<const float4 *>(a.shared + o));
        acc.x += s.x;
        acc.y += s.y;
        acc.z += s.z;
        acc.w += s.w;
    }
    if (a.out16 != nullptr) {
        if (!(fabsf(acc.x) <= 65504.0f) || !(fabsf(acc.y) <= 65504.0f) || !(fabsf(acc.z) <= 65504.0f) ||
            !(fabsf(acc.w) <= 65504.0f)) {
            atomicOr(a.err, a.err_bit);
        }
        *reinterpret_cast<uint2 *>(a.out16 + o) = make_uint2(h2_pack(acc.x, acc.y), h2_pack(acc.z, acc.w));
        return;
    }
    *reinterpret_cast<float4 *>(a.out + o) = acc;
}

// ---- group -------------------------------------------------------------------------------------------------------
// One block of 1024 threads (32 warps). Warp w takes the pairs [w P / 32, (w + 1) P / 32) in order, 32 a trip:
// __match_any_sync finds equal experts, the lowest lane of each adds the count (no atomics). Each expert's total, a
// scan over experts, and each warp's start inside each expert follow; the warps replay their pairs and place them,
// so the order is stable by pair index. Then each expert's pairs are split into ceil(n / 48) tasks of near-equal size.
constexpr int32_t grp_threads = 1024;
constexpr int32_t grp_warps = grp_threads / 32;

struct grp_smem {
    uint16_t hist[grp_warps][n_expert]; // counts, then each warp's next position minus offsets (fits: P < 65536)
    int32_t off[n_expert + 1];
    int32_t toff[n_expert + 1];
    int32_t wsum[grp_warps];
    int32_t bad;
};

// exclusive scan of v over the block's first 512 threads (others pass 0); total in *tot
__device__ int32_t block_scan(int32_t v, int32_t * wsum, int32_t * tot) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    int32_t x = v;
#pragma unroll
    for (int32_t o = 1; o < 32; o <<= 1) {
        const int32_t y = __shfl_up_sync(0xffffffffu, x, o);
        x += lane >= o ? y : 0;
    }
    if (lane == 31) {
        wsum[w] = x;
    }
    __syncthreads();
    int32_t before = 0, all = 0;
    for (int32_t k = 0; k < grp_warps; ++k) {
        const int32_t s = wsum[k];
        before += k < w ? s : 0;
        all += s;
    }
    __syncthreads();
    *tot = all;
    return before + x - v;
}

__global__ void __launch_bounds__(grp_threads, 1) ep_group_kernel(const int32_t * ids,
                                                                  ep_route        rt,
                                                                  uint32_t *      status,
                                                                  int32_t         rows,
                                                                  int32_t         task_rows,
                                                                  ep_lists        lists) {
    __shared__ grp_smem s;
    const int32_t tid = static_cast<int32_t>(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const uint32_t lt = (1u << lane) - 1u;
    const int32_t P = rows * n_used;
    const int32_t p0 = int32_t((int64_t(P) * w) / grp_warps), p1 = int32_t((int64_t(P) * (w + 1)) / grp_warps);
    for (int32_t i = tid; i < grp_warps * n_expert; i += grp_threads) {
        (&s.hist[0][0])[i] = 0;
    }
    if (tid == 0) {
        s.bad = 0;
    }
    __syncthreads();
    int32_t bad = 0;
    for (int32_t p = p0; p < p1; p += 32) {
        const bool on = p + lane < p1;
        int32_t e = on ? __ldg(ids + p + lane) : -1;
        if (on && (e < 0 || e >= n_expert)) {
            bad = 1;
            e = 0;
        }
        const uint32_t mm = fnfl_match_any_sync(0xffffffffu, e);
        if (on && (mm & lt) == 0) {
            s.hist[w][e] = static_cast<uint16_t>(s.hist[w][e] + __popc(mm)); // off lanes match only each other
        }
        __syncwarp();
    }
    if (__any_sync(0xffffffffu, bad != 0) && lane == 0) {
        s.bad = 1; // any writer stores 1
    }
    __syncthreads();
    if (s.bad != 0) {
        if (tid == 0) {
            rt.counters[0] = 0;
            rt.counters[1] = 1;
            rt.counters[2] = 0;
            rt.counters[3] = 0;
            if (status != nullptr) {
                *status = 1u;
            }
        }
        return;
    }
    // totals and offsets
    int32_t tot_e = 0;
    if (tid < n_expert) {
        for (int32_t k = 0; k < grp_warps; ++k) {
            tot_e += s.hist[k][tid];
        }
    }
    int32_t all = 0;
    const int32_t off_e = block_scan(tid < n_expert ? tot_e : 0, s.wsum, &all);
    const int32_t np = (tot_e + task_rows - 1) / task_rows;
    int32_t n_tasks = 0;
    const int32_t toff_e = block_scan(tid < n_expert ? np : 0, s.wsum, &n_tasks);
    if (tid < n_expert) {
        s.off[tid] = off_e;
        s.toff[tid] = toff_e;
        rt.offsets[tid] = off_e;
        int32_t base = 0;
        for (int32_t k = 0; k < grp_warps; ++k) {
            const int32_t h = s.hist[k][tid];
            s.hist[k][tid] = static_cast<uint16_t>(base);
            base += h;
        }
        // the tasks of expert tid
        for (int32_t k = 0; k < np; ++k) {
            const int32_t q = tot_e / np, rem = tot_e - q * np;
            const int32_t first = off_e + k * q + (k < rem ? k : rem);
            *reinterpret_cast<int4 *>(rt.tasks + 4 * (toff_e + k)) = make_int4(tid, first, q + (k < rem ? 1 : 0), 0);
        }
    }
    // APF2: the ladder's grouped task lists (lists.tasks[i] non-null): every expert's pairs in ceil(n / rows[i]) runs
    // of near-equal size, expert-major; counters[2 + i] their count (0 without the list)
    int32_t n_ltasks[2] = { 0, 0 };
#pragma unroll
    for (int32_t li = 0; li < 2; ++li) {
        const int32_t lr   = lists.rows[li];
        const int32_t ng   = lists.tasks[li] != nullptr && tid < n_expert ? (tot_e + lr - 1) / lr : 0;
        const int32_t goff = block_scan(ng, s.wsum, &n_ltasks[li]);
        for (int32_t k = 0; k < ng; ++k) {
            const int32_t q = tot_e / ng, rem = tot_e - q * ng;
            const int32_t first = off_e + k * q + (k < rem ? k : rem);
            *reinterpret_cast<int4 *>(lists.tasks[li] + 4 * (goff + k)) =
                make_int4(tid, first, q + (k < rem ? 1 : 0), 0);
        }
    }
    if (tid == 0) {
        rt.offsets[n_expert] = all;
        rt.counters[0] = n_tasks;
        rt.counters[1] = 0;
        rt.counters[2] = n_ltasks[0];
        rt.counters[3] = n_ltasks[1];
    }
    __syncthreads();
    // placement: replay in order
    for (int32_t p = p0; p < p1; p += 32) {
        const bool on = p + lane < p1;
        const int32_t e = on ? __ldg(ids + p + lane) : -1;
        const uint32_t mm = fnfl_match_any_sync(0xffffffffu, e);
        if (on) {
            const int32_t at_ = s.off[e] + s.hist[w][e] + __popc(mm & lt);
            rt.sorted[at_] = p + lane;
            rt.pos[p + lane] = at_;
        }
        __syncwarp();
        if (on && (mm & lt) == 0) {
            s.hist[w][e] = static_cast<uint16_t>(s.hist[w][e] + __popc(mm));
        }
        __syncwarp();
    }
}

// ---- launch ------------------------------------------------------------------------------------------------------
bool aligned16(const void * p) {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}
bool aligned4(const void * p) {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 3u) == 0;
}
bool lists_ok(const ep_lists & l) {
    for (int32_t i = 0; i < 2; ++i) {
        if (l.tasks[i] != nullptr && (!aligned16(l.tasks[i]) || l.rows[i] < 8 || l.rows[i] > ep_ladder_max_rows ||
                                      l.rows[i] % 8 != 0)) {
            return false;
        }
    }
    return true;
}
bool route_ok(const ep_route & r) {
    return aligned4(r.offsets) && aligned4(r.sorted) && aligned4(r.pos) && aligned16(r.tasks) && aligned4(r.counters);
}


} // namespace

bool ep_prompt_attributes() {
#ifdef FNFL_HIP
    // IQ2_XS / IQ2_S / IQ3_S replicate 64 KB lookup tables + activation tiles (> 64 KB RDNA2 LDS);
    // Qwen4 uses Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS (0 B lookup table -> ~10 KB LDS).
    return detail::ep_gate_up_attr_iq2_xxs() && detail::ep_gate_up_attr_iq3_xxs() &&
           detail::ep_gate_up_attr_q4_k() && detail::ep_gate_up_attr_q5_k() && detail::ep_gate_up_attr_q6_k() &&
           detail::ep_gate_up_attr_q8_0() && detail::ep_gate_up_attr_iq4_xs() && detail::ep_gate_up_attr_nvfp4() &&
           detail::ep_down_attr_q2_0() && detail::ep_down_attr_iq4_nl() && detail::ep_down_attr_q5_1() &&
           detail::ep_down_attr_q4_k() && detail::ep_down_attr_q5_k() && detail::ep_down_attr_q6_k() &&
           detail::ep_down_attr_q8_0() && detail::ep_down_attr_iq3_s() && detail::ep_down_attr_iq4_xs() &&
           detail::ep_down_attr_nvfp4();
#else
    return detail::ep_gate_up_attr_iq2_xxs() && detail::ep_gate_up_attr_iq2_xs() &&
           detail::ep_gate_up_attr_iq2_s() && detail::ep_gate_up_attr_iq3_xxs() &&
           detail::ep_gate_up_attr_iq3_s() && detail::ep_gate_up_attr_q4_k() && detail::ep_gate_up_attr_q5_k() &&
           detail::ep_gate_up_attr_q6_k() && detail::ep_gate_up_attr_q8_0() && detail::ep_gate_up_attr_iq4_xs() &&
           detail::ep_gate_up_attr_nvfp4() && detail::ep_down_attr_q2_0() && detail::ep_down_attr_iq4_nl() &&
           detail::ep_down_attr_q5_1() && detail::ep_down_attr_q4_k() && detail::ep_down_attr_q5_k() &&
           detail::ep_down_attr_q6_k() && detail::ep_down_attr_q8_0() && detail::ep_down_attr_iq3_s() &&
           detail::ep_down_attr_iq4_xs() && detail::ep_down_attr_nvfp4();
#endif
}

size_t ep_workspace_bytes(int32_t rows) {
    if (rows < 1 || rows > ep_max_rows) {
        return 0;
    }
    const size_t r = rows, pairs = r * n_used;
    const size_t bytes[] = {
        pairs * 4, (n_expert + 1) * 4, pairs * 4, pairs * 4, size_t(ep_max_tasks) * 16, 8 * 4, // ids, the route
        r * D * 2, pairs * n_ff_card * 2, pairs * D * 4, pairs * 4,                            // x, glu, part, wts
        r * D * 4, r * D * 4,                                                                  // out, shared
    };
    size_t total = 0;
    for (const size_t n : bytes) {
        total += (n + 255) / 256 * 256;
    }
    return total;
}

int32_t ep_task_rows(fmt gate_up) {
    return task_rows_of(gate_up);
}

// ME4: each expert's first task by a binary search of ep_group's tasks (sorted by expert); off[n_expert] the count
constexpr int32_t ep_off_threads = ((n_expert + 32) / 32) * 32;

__global__ void __launch_bounds__(ep_off_threads)
    ep_task_off_kernel(const int32_t * tasks, const int32_t * counters, int32_t * off) {
    const int32_t e = static_cast<int32_t>(threadIdx.x);
    if (e > n_expert) {
        return;
    }
    int32_t lo = 0, hi = *reinterpret_cast<const volatile int32_t *>(counters);
    while (lo < hi) {
        const int32_t mid = (lo + hi) >> 1;
        if (tasks[4 * mid] < e) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    off[e] = lo;
}

bool ep_task_offsets(const ep_route & r, int32_t * task_off, void * stream) {
    if (!route_ok(r) || !aligned4(task_off) || stream == nullptr) {
        return false;
    }
    ep_task_off_kernel<<<1, ep_off_threads, 0, static_cast<cudaStream_t>(stream)>>>(r.tasks, r.counters, task_off);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool ep_group(int32_t          rows,
              int32_t          task_rows,
              const int32_t *  ids,
              const ep_route & r,
              uint32_t *       status,
              void *           stream,
              const ep_lists & lists) {
    if (rows < 1 || rows > ep_max_rows || task_rows < 8 || task_rows > ep_pass_rows || task_rows % 8 != 0 ||
        !aligned4(ids) || !route_ok(r) || stream == nullptr || (status != nullptr && !aligned4(status)) ||
        !lists_ok(lists)) {
        return false;
    }
    ep_group_kernel<<<1, grp_threads, 0, static_cast<cudaStream_t>(stream)>>>(ids, r, status, rows, task_rows,
                                                                              lists);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool ep_gate_up(fmt f, int32_t rows, const ep_gate_up_args & a, void * stream) {
    if (rows < 1 || rows > ep_max_rows || !aligned16(a.w) || !aligned16(a.grids) || !aligned16(a.x) ||
        !route_ok(a.route) || !aligned4(a.glu) || stream == nullptr ||
        (a.glu_f32 != nullptr && !aligned16(a.glu_f32)) || (reinterpret_cast<uintptr_t>(a.wt) & 7u) != 0 ||
        (a.task_off != nullptr && (a.wt == nullptr || !aligned4(a.task_off) || a.e_lo < 0 || a.e_lo > a.e_hi ||
                                   a.e_hi > n_expert || a.grid < 0))) {
        return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (f) {
        case fmt::iq2_xxs:
            return detail::ep_launch_gate_up_iq2_xxs(a, st);
        case fmt::iq2_xs:
            return detail::ep_launch_gate_up_iq2_xs(a, st);
        case fmt::iq2_s:
            return detail::ep_launch_gate_up_iq2_s(a, st);
        case fmt::iq3_xxs:
            return detail::ep_launch_gate_up_iq3_xxs(a, st);
        case fmt::iq3_s:
            return detail::ep_launch_gate_up_iq3_s(a, st);
        case fmt::q4_k:
            return detail::ep_launch_gate_up_q4_k(a, st);
        case fmt::q5_k:
            return detail::ep_launch_gate_up_q5_k(a, st);
        case fmt::q8_0:
            return detail::ep_launch_gate_up_q8_0(a, st);
        case fmt::iq4_xs:
            return detail::ep_launch_gate_up_iq4_xs(a, st);
        case fmt::q6_k:
            return detail::ep_launch_gate_up_q6_k(a, st);
        case fmt::nvfp4:
            return detail::ep_launch_gate_up_nvfp4(a, st);
        default:
            return false;
    }
}

bool ep_down(fmt f, int32_t rows, const ep_down_args & a, void * stream) {
    if (rows < 1 || rows > ep_max_rows || !aligned16(a.w) || !aligned16(a.grids) || !aligned16(a.glu) ||
        !route_ok(a.route) || (a.part16 != nullptr ? !aligned16(a.part16) || a.err == nullptr : !aligned16(a.part)) ||
        stream == nullptr || (reinterpret_cast<uintptr_t>(a.wt) & 7u) != 0 ||
        (a.task_off != nullptr && (a.wt == nullptr || !aligned4(a.task_off) || a.e_lo < 0 || a.e_lo > a.e_hi ||
                                   a.e_hi > n_expert || a.grid < 0))) {
        return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    switch (f) {
        case fmt::q2_0:
            return detail::ep_launch_down_q2_0(a, st);
        case fmt::iq4_nl:
            return detail::ep_launch_down_iq4_nl(a, st);
        case fmt::q5_1:
            return detail::ep_launch_down_q5_1(a, st);
        case fmt::q5_k:
            return n_ff_card % 256 == 0 && detail::ep_launch_down_q5_k(a, st);
        case fmt::q6_k:
            return n_ff_card % 256 == 0 && detail::ep_launch_down_q6_k(a, st);
        case fmt::q8_0:
            return detail::ep_launch_down_q8_0(a, st);
        case fmt::iq3_s:
            return n_ff_card % 256 == 0 && detail::ep_launch_down_iq3_s(a, st);
        case fmt::q4_k:
            return n_ff_card % 256 == 0 && detail::ep_launch_down_q4_k(a, st);
        case fmt::iq4_xs:
            return n_ff_card % 256 == 0 && detail::ep_launch_down_iq4_xs(a, st);
        case fmt::nvfp4:
            return detail::ep_launch_down_nvfp4(a, st);
        default:
            return false;
    }
}

bool ep_sum(int32_t rows, const ep_sum_args & a, void * stream) {
    if (rows < 1 || rows > ep_max_rows ||
        !aligned16(a.part16 != nullptr ? static_cast<const void *>(a.part16) : a.part) || !route_ok(a.route) ||
        !aligned4(a.wts) || (a.out16 != nullptr ? !aligned16(a.out16) || a.err == nullptr : !aligned16(a.out)) ||
        stream == nullptr || (a.shared != nullptr && !aligned16(a.shared))) {
        return false;
    }
    const int32_t n = rows * (D / 4);
    ep_sum_kernel<<<(n + sum_threads - 1) / sum_threads, sum_threads, 0, static_cast<cudaStream_t>(stream)>>>(a, rows);
    return cudaPeekAtLastError() == cudaSuccess;
}

} // namespace fn::experts
