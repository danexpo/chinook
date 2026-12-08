#include "fn/kernels/qsa/kv_tier.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace fn::qsa::tier {
namespace {

constexpr int32_t remap_threads = 1024;
constexpr int32_t remap_warps = remap_threads / 32;
constexpr int32_t entries_a_thread = dedup_entries / remap_threads; // 8: the compaction's words a thread
constexpr int32_t distinct_a_thread = max_gather / remap_threads;   // 4: the LRU's classification a thread
constexpr int32_t dedup_bits = 13;
constexpr uint32_t empty_key = 0xffffffffu;
constexpr int32_t gather_ctas = 144;                        // 2 an SM
constexpr int32_t gather_threads = 256;                     // a slot's K and V: 2 x 128 16-byte words
constexpr int32_t block_words = ratio * cell_values * 2 / 16; // 128: a block of K (or V) in 16-byte words
constexpr int32_t q8_block_words = ratio * q8_cell_bytes / 16; // 64: a Q8 block of K (or V) in 16-byte words
constexpr int32_t q8_threads = 2 * q8_block_words;          // a slot's K and V codes
constexpr int32_t q8_ctas = 160;
constexpr int32_t invalidate_threads = 256;
constexpr int32_t pin_words = max_cache_slots / 32;

static_assert(entries_a_thread * remap_threads == dedup_entries, "every dedup word has one compacting thread");
static_assert(distinct_a_thread * remap_threads == max_gather, "every distinct block has one classifying thread");
static_assert((1 << dedup_bits) == dedup_entries, "the hash's bits");
static_assert(remap_warps == 32, "one warp scans the warps' sums");
static_assert(gather_threads == 2 * block_words, "a thread a 16-byte word of the slot's K and V");
static_assert(min_cache_slots == remap_threads, "the clock sweeps a CTA's slots a step");
static_assert(max_cache_slots % 32 == 0 && min_cache_slots % 32 == 0, "whole pin words");

// exclusive prefix of x over the CTA in thread order, and the total; ws is [32] shared scratch, free again on return
__device__ __forceinline__ int32_t cta_scan(int32_t x, int32_t * ws, int32_t & total) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    int32_t incl = x;
#pragma unroll
    for (int32_t d = 1; d < 32; d *= 2) {
        const int32_t v = __shfl_up_sync(0xffffffffu, incl, d);
        incl += lane >= d ? v : 0;
    }
    if (lane == 31) {
        ws[warp] = incl;
    }
    __syncthreads();
    if (warp == 0) {
        int32_t s = ws[lane];
#pragma unroll
        for (int32_t d = 1; d < 32; d *= 2) {
            const int32_t v = __shfl_up_sync(0xffffffffu, s, d);
            s += lane >= d ? v : 0;
        }
        ws[lane] = s; // inclusive over the warps
    }
    __syncthreads();
    total = ws[remap_warps - 1];
    const int32_t r = (warp > 0 ? ws[warp - 1] : 0) + incl - x;
    __syncthreads();
    return r;
}

// The distinct whole-block IDs below lo_block of the rows' bodies, ascending, in h[0 .. n) (O(1) a block: an
// open-addressed table of dedup_entries words, then compaction and a bitonic sort of next_pow2(n) words in place).
// Returns nonzero (the same in every thread) for a tail cell below lo, a block the table cannot place, or more than
// max_gather distinct blocks; h is then unsorted.
__device__ int32_t dedup_sorted(const uint32_t * body, const int32_t * offsets, int32_t rows, int32_t lo, uint32_t * h,
                                int32_t * ws, int32_t * n_sh, int32_t & n_out) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t lo_block = static_cast<uint32_t>(lo / ratio);
    for (int32_t i = tid; i < dedup_entries; i += remap_threads) {
        h[i] = empty_key;
    }
    if (tid == 0) {
        *n_sh = 0;
    }
    __syncthreads();
    int32_t bad = 0;
    for (int32_t t = 0; t < rows; ++t) {
        const int32_t w0 = offsets[t] / 4, w1 = offsets[t + 1] / 4;
        const int32_t K = static_cast<int32_t>(body[w0]);
        for (int32_t i = w0 + 2 + tid; i < w1; i += remap_threads) {
            const uint32_t v = body[i];
            if (i < w0 + 2 + K) {
                if (v >= lo_block) {
                    continue;
                }
                if (*static_cast<volatile int32_t *>(n_sh) > max_gather) {
                    bad = 1; // the round is refused already; stop filling the table
                    continue;
                }
                uint32_t s = (v * 2654435761u) >> (32 - dedup_bits);
                bool placed = false;
                for (int32_t p = 0; p < dedup_entries; ++p) {
                    const uint32_t old = atomicCAS(&h[s], empty_key, v);
                    if (old == empty_key) {
                        atomicAdd(n_sh, 1);
                        placed = true;
                        break;
                    }
                    if (old == v) {
                        placed = true;
                        break;
                    }
                    s = (s + 1u) & static_cast<uint32_t>(dedup_entries - 1);
                }
                bad |= placed ? 0 : 1;
            } else if (v < static_cast<uint32_t>(lo)) {
                bad = 1;
            }
        }
    }
    bad = __syncthreads_or(bad);
    const int32_t n = *n_sh;
    n_out = n;
    if (bad != 0 || n > max_gather) {
        return 1;
    }
    // compaction: a thread's 8 words to registers, their places by a scan (whose barriers order every read before
    // any write), then written to h[0 .. n) and the sort's padding to h[n .. P)
    uint32_t w[entries_a_thread];
    int32_t c = 0;
#pragma unroll
    for (int32_t j = 0; j < entries_a_thread; ++j) {
        w[j] = h[tid * entries_a_thread + j];
        c += w[j] != empty_key ? 1 : 0;
    }
    int32_t total = 0;
    int32_t at = cta_scan(c, ws, total);
#pragma unroll
    for (int32_t j = 0; j < entries_a_thread; ++j) {
        if (w[j] != empty_key) {
            h[at++] = w[j];
        }
    }
    int32_t P = 1;
    while (P < n) {
        P *= 2;
    }
    for (int32_t i = n + tid; i < P; i += remap_threads) {
        h[i] = empty_key;
    }
    __syncthreads();
    if (n < 2) {
        return 0;
    }
    for (int32_t k = 2; k <= P; k *= 2) {
        for (int32_t j = k / 2; j > 0; j /= 2) {
            for (int32_t q = tid; q < P / 2; q += remap_threads) {
                const int32_t i = ((q & ~(j - 1)) << 1) | (q & (j - 1));
                const int32_t ij = i | j;
                const uint32_t x = h[i], y = h[ij];
                if ((x > y) == ((i & k) == 0)) {
                    h[i] = y;
                    h[ij] = x;
                }
            }
            __syncthreads();
        }
    }
    return 0;
}

// the slot of block v in the sorted h[0 .. n) (v is there)
__device__ __forceinline__ int32_t find_sorted(const uint32_t * h, int32_t n, uint32_t v) {
    int32_t lo = 0, hi = n - 1;
    while (lo < hi) {
        const int32_t mid = (lo + hi) / 2;
        if (h[mid] < v) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// the body with the blocks below the window pointed at lo_block and the tail cells below lo at lo (a refused round)
__device__ void refuse_body(const uint32_t * body, const int32_t * offsets, int32_t rows, int32_t lo,
                            uint32_t * out_body) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t lo_block = static_cast<uint32_t>(lo / ratio);
    for (int32_t t = 0; t < rows; ++t) {
        const int32_t w0 = offsets[t] / 4, w1 = offsets[t + 1] / 4;
        const int32_t K = static_cast<int32_t>(body[w0]);
        for (int32_t i = w0 + tid; i < w1; i += remap_threads) {
            uint32_t v = body[i];
            if (i >= w0 + 2 && i < w0 + 2 + K && v < lo_block) {
                v = lo_block;
            } else if (i >= w0 + 2 + K && v < static_cast<uint32_t>(lo)) {
                v = static_cast<uint32_t>(lo);
            }
            out_body[i] = v;
        }
    }
}

__global__ void __launch_bounds__(remap_threads) remap_kernel(remap_args a) {
    __shared__ uint32_t h[dedup_entries];
    __shared__ int32_t ws[remap_warps];
    __shared__ int32_t n_sh;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lo = a.lo_d != nullptr ? static_cast<int32_t>(*a.lo_d) : a.lo;
    const int32_t base = a.lo_d != nullptr ? a.base + lo / ratio : a.base;
    const uint32_t lo_block = static_cast<uint32_t>(lo / ratio);
    int32_t n = 0;
    const bool ok =
        lo >= 0 && lo <= max_tier_cells && dedup_sorted(a.body, a.offsets, a.rows, lo, h, ws, &n_sh, n) == 0;
    if (!ok) {
        refuse_body(a.body, a.offsets, a.rows, lo, a.out_body);
        if (tid == 0) {
            *a.count = 0;
            atomicOr(a.err, a.err_bit);
        }
        return;
    }
    for (int32_t s = tid; s < n; s += remap_threads) {
        a.list[s] = static_cast<int32_t>(h[s]);
    }
    for (int32_t t = 0; t < a.rows; ++t) {
        const int32_t w0 = a.offsets[t] / 4, w1 = a.offsets[t + 1] / 4;
        const int32_t K = static_cast<int32_t>(a.body[w0]);
        for (int32_t i = w0 + tid; i < w1; i += remap_threads) {
            uint32_t v = a.body[i];
            if (i >= w0 + 2 && i < w0 + 2 + K && v < lo_block) {
                v = static_cast<uint32_t>(base + find_sorted(h, n, v));
            }
            a.out_body[i] = v;
        }
    }
    if (tid == 0) {
        *a.count = n;
        if (a.total != nullptr) {
            *a.total += static_cast<unsigned long long>(n);
        }
    }
}

__global__ void __launch_bounds__(remap_threads) remap_lru_kernel(remap_lru_args a) {
    __shared__ uint32_t h[dedup_entries];
    __shared__ uint32_t pin[pin_words];
    __shared__ int32_t ws[remap_warps];
    __shared__ int32_t n_sh, hits_sh, evict_sh, cut_sh;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lo = a.lo_d != nullptr ? static_cast<int32_t>(*a.lo_d) : a.lo;
    const int32_t base = a.lo_d != nullptr ? a.base + lo / ratio : a.base;
    const uint32_t lo_block = static_cast<uint32_t>(lo / ratio);
    const int32_t S = a.t.slots;
    int32_t n = 0;
    const bool ok = lo >= 0 && lo / ratio <= a.t.n_blocks &&
                    dedup_sorted(a.body, a.offsets, a.rows, lo, h, ws, &n_sh, n) == 0 && n <= S;
    if (!ok) {
        refuse_body(a.body, a.offsets, a.rows, lo, a.out_body);
        if (tid == 0) {
            *a.count = 0;
            atomicOr(a.err, a.err_bit);
        }
        return;
    }
    for (int32_t i = tid; i < S / 32; i += remap_threads) {
        pin[i] = 0u;
    }
    if (tid == 0) {
        hits_sh = 0;
        evict_sh = 0;
    }
    __syncthreads();
    // hits and misses: thread t classifies distinct blocks 4 t .. 4 t + 3, so the misses keep ascending block order
    uint32_t miss = 0u;
    int32_t nm = 0, nh = 0;
#pragma unroll
    for (int32_t j = 0; j < distinct_a_thread; ++j) {
        const int32_t i = tid * distinct_a_thread + j;
        if (i < n) {
            const int32_t s = a.t.block_to_slot[h[i]];
            if (s >= 0) {
                atomicOr(&pin[s / 32], 1u << (s % 32));
                a.t.slot_ref[s] = 1;
                ++nh;
            } else {
                miss |= 1u << j;
                ++nm;
            }
        }
    }
    if (nh > 0) {
        atomicAdd(&hits_sh, nh);
    }
    int32_t m = 0;
    int32_t at = cta_scan(nm, ws, m);
#pragma unroll
    for (int32_t j = 0; j < distinct_a_thread; ++j) {
        if ((miss >> j) & 1u) {
            a.gather_block[at++] = static_cast<int32_t>(h[tid * distinct_a_thread + j]);
        }
    }
    // the clock: 1,024 slots from the hand a step; a step's eligible slots (not pinned, reference bit clear) are its
    // victims in sweep order up to the need, and the reference bits it passes are cleared, as one slot at a time
    int32_t hand = *a.t.clock_hand;
    int32_t got = 0;
    const int32_t max_steps = 2 * (S / remap_threads) + 3;
    int32_t steps = 0;
    while (got < m && steps < max_steps) {
        ++steps;
        int32_t pos = hand + tid;
        pos -= pos >= S ? S : 0;
        const bool pinned = ((pin[pos / 32] >> (pos % 32)) & 1u) != 0u;
        const bool ref = a.t.slot_ref[pos] != 0;
        const int32_t elig = !pinned && !ref ? 1 : 0;
        int32_t n_elig = 0;
        const int32_t r = cta_scan(elig, ws, n_elig);
        const int32_t need = m - got;
        int32_t last = remap_threads - 1; // the last slot this step passes
        if (n_elig >= need) {
            if (elig != 0 && r == need - 1) {
                cut_sh = tid;
            }
            __syncthreads();
            last = cut_sh;
        }
        if (tid <= last) {
            if (elig != 0) {
                a.gather_slot[got + r] = pos;
                atomicOr(&pin[pos / 32], 1u << (pos % 32));
            } else if (!pinned && ref) {
                a.t.slot_ref[pos] = 0;
            }
        }
        hand += last + 1;
        hand -= hand >= S ? S : 0;
        got += n_elig >= need ? need : n_elig;
        __syncthreads(); // this step's pins and cleared bits before the next step reads them
    }
    if (got < m) { // unreachable (n <= S leaves at least m unpinned slots, all eligible by the second rotation)
        if (tid == 0) {
            *a.count = 0;
            atomicOr(a.err, a.err_bit);
        }
        return;
    }
    int32_t ev = 0;
    for (int32_t j = tid; j < m; j += remap_threads) {
        const int32_t b = a.gather_block[j], v = a.gather_slot[j];
        const int32_t old = a.t.slot_to_block[v];
        if (old >= 0) {
            a.t.block_to_slot[old] = -1; // never a block of this round: those are hits, pinned, or misses
            ++ev;
        }
        a.t.block_to_slot[b] = v;
        a.t.slot_to_block[v] = b;
        a.t.slot_ref[v] = 1;
    }
    if (ev > 0) {
        atomicAdd(&evict_sh, ev);
    }
    __syncthreads(); // the tables' writes are visible to the CTA
    for (int32_t t = 0; t < a.rows; ++t) {
        const int32_t w0 = a.offsets[t] / 4, w1 = a.offsets[t + 1] / 4;
        const int32_t K = static_cast<int32_t>(a.body[w0]);
        for (int32_t i = w0 + tid; i < w1; i += remap_threads) {
            uint32_t v = a.body[i];
            if (i >= w0 + 2 && i < w0 + 2 + K && v < lo_block) {
                v = static_cast<uint32_t>(base + a.t.block_to_slot[v]);
            }
            a.out_body[i] = v;
        }
    }
    if (tid == 0) {
        *a.count = m;
        *a.t.clock_hand = hand;
        a.t.stats[lru_hits] += static_cast<unsigned long long>(hits_sh);
        a.t.stats[lru_misses] += static_cast<unsigned long long>(m);
        a.t.stats[lru_evictions] += static_cast<unsigned long long>(evict_sh);
        if (a.total != nullptr) {
            *a.total += static_cast<unsigned long long>(m);
        }
    }
}

__global__ void __launch_bounds__(gather_threads) gather_kernel(gather_args a) {
    const int32_t n = *a.count;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t j = tid % block_words;
    const uint4 * src = reinterpret_cast<const uint4 *>(tid < block_words ? a.host_k : a.host_v);
    uint4 * dst = reinterpret_cast<uint4 *>(tid < block_words ? a.area_k : a.area_v);
    for (int32_t s = static_cast<int32_t>(blockIdx.x); s < n; s += static_cast<int32_t>(gridDim.x)) {
        const int64_t b = a.list[s];
        dst[int64_t(s) * block_words + j] = src[b * block_words + j];
    }
}

__global__ void __launch_bounds__(gather_threads) gather_lru_kernel(gather_lru_args a) {
    const int32_t n = *a.count;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t j = tid % block_words;
    const uint4 * src = reinterpret_cast<const uint4 *>(tid < block_words ? a.host_k : a.host_v);
    uint4 * dst = reinterpret_cast<uint4 *>(tid < block_words ? a.cache_k : a.cache_v);
    for (int32_t s = static_cast<int32_t>(blockIdx.x); s < n; s += static_cast<int32_t>(gridDim.x)) {
        const int64_t b = a.gather_block[s];
        const int64_t d = a.gather_slot[s];
        dst[d * block_words + j] = src[b * block_words + j];
    }
}

__global__ void __launch_bounds__(q8_threads) gather_q8_kernel(gather_q8_args a) {
    const int32_t n = *a.count;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t j = tid % q8_block_words;
    const bool is_k = tid < q8_block_words;
    const uint4 * src = reinterpret_cast<const uint4 *>(is_k ? a.host_k : a.host_v);
    uint4 * dst = reinterpret_cast<uint4 *>(is_k ? a.cache_k : a.cache_v);
    // threads 0 .. 7 also move the block's scales: cell tid % 4, K for 0 .. 3 and V for 4 .. 7 (4 FP16, 8 bytes)
    const int32_t sc = tid % ratio;
    const uint16_t * ssrc = tid < ratio ? a.host_k_scale : a.host_v_scale;
    uint16_t * sdst = tid < ratio ? a.cache_k_scale : a.cache_v_scale;
    for (int32_t s = static_cast<int32_t>(blockIdx.x); s < n; s += static_cast<int32_t>(gridDim.x)) {
        const int64_t b = a.gather_block[s];
        const int64_t d = a.gather_slot[s];
        dst[d * q8_block_words + j] = src[b * q8_block_words + j];
        if (tid < 2 * ratio) {
            const int64_t cs = b * ratio + sc, cd = d * ratio + sc;
            *reinterpret_cast<uint2 *>(sdst + cd * a.cache_scale_stride) =
                *reinterpret_cast<const uint2 *>(ssrc + cs * a.host_scale_stride);
        }
    }
}

__global__ void __launch_bounds__(invalidate_threads) lru_invalidate_kernel(lru_tables t, int32_t first) {
    const int32_t s = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= t.slots) {
        return;
    }
    const int32_t b = t.slot_to_block[s];
    if (b >= first) {
        t.block_to_slot[b] = -1;
        t.slot_to_block[s] = -1;
        t.slot_ref[s] = 0;
    }
}

bool aligned(const void * p, uintptr_t a) {
    return (reinterpret_cast<uintptr_t>(p) & (a - 1u)) == 0;
}

bool aligned16(const void * p) {
    return aligned(p, 16u);
}

constexpr int64_t al(int64_t n) {
    return (n + 255) / 256 * 256;
}

bool lru_valid(const lru_tables & t) {
    return t.block_to_slot != nullptr && t.slot_to_block != nullptr && t.slot_ref != nullptr &&
           t.clock_hand != nullptr && t.stats != nullptr && t.slots >= min_cache_slots && t.slots <= max_cache_slots &&
           t.slots % 32 == 0 && t.n_blocks >= 1 && t.n_blocks <= max_tier_blocks;
}

} // namespace

bool remap(const remap_args & a, void * stream) {
    if (a.body == nullptr || a.offsets == nullptr || a.rows < 1 || a.rows > max_rows || a.lo < 0 ||
        a.lo > max_tier_cells || a.lo % ratio != 0 || a.base < 0 || a.out_body == nullptr || a.list == nullptr ||
        a.count == nullptr || a.err == nullptr || stream == nullptr) {
        return false;
    }
    remap_kernel<<<1, remap_threads, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool gather(const gather_args & a, void * stream) {
    if (a.list == nullptr || a.count == nullptr || !aligned16(a.host_k) || !aligned16(a.host_v) ||
        !aligned16(a.area_k) || !aligned16(a.area_v) || a.host_k == nullptr || a.area_k == nullptr ||
        stream == nullptr) {
        return false;
    }
    gather_kernel<<<gather_ctas, gather_threads, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return cudaPeekAtLastError() == cudaSuccess;
}

int64_t lru_table_bytes(int32_t slots, int32_t n_blocks) {
    return al(int64_t(n_blocks) * 4) + al(int64_t(slots) * 4) + al(int64_t(slots)) + 256 + 256;
}

bool lru_bind(void * mem, int32_t slots, int32_t n_blocks, lru_tables & out) {
    if (mem == nullptr || !aligned(mem, 256u)) {
        return false;
    }
    uint8_t * p = static_cast<uint8_t *>(mem);
    lru_tables t;
    t.slots = slots;
    t.n_blocks = n_blocks;
    t.block_to_slot = reinterpret_cast<int32_t *>(p);
    p += al(int64_t(n_blocks) * 4);
    t.slot_to_block = reinterpret_cast<int32_t *>(p);
    p += al(int64_t(slots) * 4);
    t.slot_ref = p;
    p += al(int64_t(slots));
    t.clock_hand = reinterpret_cast<int32_t *>(p);
    p += 256;
    t.stats = reinterpret_cast<unsigned long long *>(p);
    if (!lru_valid(t)) {
        return false;
    }
    out = t;
    return true;
}

bool remap_lru(const remap_lru_args & a, void * stream) {
    if (a.body == nullptr || a.offsets == nullptr || a.rows < 1 || a.rows > max_rows || a.lo < 0 ||
        a.lo > max_tier_cells || a.lo % ratio != 0 || (a.lo_d == nullptr && a.lo / ratio > a.t.n_blocks) ||
        a.base < 0 || a.out_body == nullptr || !lru_valid(a.t) || a.gather_block == nullptr ||
        a.gather_slot == nullptr || a.count == nullptr || a.err == nullptr || stream == nullptr) {
        return false;
    }
    remap_lru_kernel<<<1, remap_threads, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool gather_lru(const gather_lru_args & a, void * stream) {
    if (a.gather_block == nullptr || a.gather_slot == nullptr || a.count == nullptr || a.host_k == nullptr ||
        a.host_v == nullptr || a.cache_k == nullptr || a.cache_v == nullptr || !aligned16(a.host_k) ||
        !aligned16(a.host_v) || !aligned16(a.cache_k) || !aligned16(a.cache_v) || stream == nullptr) {
        return false;
    }
    gather_lru_kernel<<<gather_ctas, gather_threads, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool gather_q8(const gather_q8_args & a, void * stream) {
    if (a.gather_block == nullptr || a.gather_slot == nullptr || a.count == nullptr || a.host_k == nullptr ||
        a.host_v == nullptr || a.cache_k == nullptr || a.cache_v == nullptr || a.host_k_scale == nullptr ||
        a.host_v_scale == nullptr || a.cache_k_scale == nullptr || a.cache_v_scale == nullptr ||
        !aligned16(a.host_k) || !aligned16(a.host_v) || !aligned16(a.cache_k) || !aligned16(a.cache_v) ||
        !aligned(a.host_k_scale, 8u) || !aligned(a.host_v_scale, 8u) || !aligned(a.cache_k_scale, 8u) ||
        !aligned(a.cache_v_scale, 8u) || a.host_scale_stride < q8_cell_scales || a.host_scale_stride % 4 != 0 ||
        a.cache_scale_stride < q8_cell_scales || a.cache_scale_stride % 4 != 0 || stream == nullptr) {
        return false;
    }
    gather_q8_kernel<<<q8_ctas, q8_threads, 0, static_cast<cudaStream_t>(stream)>>>(a);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool lru_reset(const lru_tables & t, void * stream) {
    if (!lru_valid(t) || stream == nullptr) {
        return false;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    return cudaMemsetAsync(t.block_to_slot, 0xff, size_t(t.n_blocks) * 4, s) == cudaSuccess &&
           cudaMemsetAsync(t.slot_to_block, 0xff, size_t(t.slots) * 4, s) == cudaSuccess &&
           cudaMemsetAsync(t.slot_ref, 0, size_t(t.slots), s) == cudaSuccess &&
           cudaMemsetAsync(t.clock_hand, 0, sizeof(int32_t), s) == cudaSuccess;
}

bool lru_reset_stats(const lru_tables & t, void * stream) {
    if (!lru_valid(t) || stream == nullptr) {
        return false;
    }
    return cudaMemsetAsync(t.stats, 0, sizeof(unsigned long long) * lru_n_stats, static_cast<cudaStream_t>(stream)) ==
           cudaSuccess;
}

bool lru_invalidate_from(const lru_tables & t, int32_t first_block, void * stream) {
    if (!lru_valid(t) || first_block < 0 || stream == nullptr) {
        return false;
    }
    const int32_t grid = (t.slots + invalidate_threads - 1) / invalidate_threads;
    lru_invalidate_kernel<<<grid, invalidate_threads, 0, static_cast<cudaStream_t>(stream)>>>(t, first_block);
    return cudaPeekAtLastError() == cudaSuccess;
}

} // namespace fn::qsa::tier
