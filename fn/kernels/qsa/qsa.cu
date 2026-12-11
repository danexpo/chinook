#include "fn/kernels/qsa/qsa.h"
#include "fn/kernels/qsa/imrope.cuh"
#include "fn/kernels/qsa/qsa_prompt.h"
#include "fn/kernels/sm61_compat.cuh"
#include "fn/kernels/tc/tc_gemm.cuh"
#include "fn/model/shapes.h"
#include "fn/xchg/xchg.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>

namespace fn::qsa {
namespace {

#ifdef FNFL_HIP
constexpr int32_t n_sm = 80; // RX 6900 XT (gfx1030): 80 CUs
#elif defined(FNFL_PASCAL)
constexpr int32_t n_sm = 30; // Tesla P40 (sm_61): 30 SMs
#else
constexpr int32_t n_sm = 72; // the PG500-216 (GUIDE section 1)
#endif
constexpr int32_t max_tiles = max_blocks / tile_blocks;
constexpr int32_t chunk_u4 = tile_blocks; // uint4 stride between a tile's chunks
constexpr int32_t tile_u4 = n_chunk * chunk_u4;
constexpr int32_t sel_threads = 1024; // launch 2
// bytes in flight an SM that cover HX12's loaded DRAM latency at its p90, 2,843 cycles, at 1,036 GB/s over 80 SMs
// [arithmetic, QA1b]
constexpr int32_t flight_bytes = 27000;

static_assert(head_dim == 4 * 32, "a warp holds a row as 4 values a lane");
static_assert(n_rot == 64, "rope pairs (l, l + 32) sit in one lane");
static_assert(max_blocks <= (1 << 18), "block IDs fit 18 bits in the tie select");
static_assert(max_tiles <= 65536, "tile IDs fit 16 bits in fails");
static_assert(fn::rms_eps == 1e-6f, "indexer norms use the model's rms eps");

// launch 1's threads a CTA by stream depth: deeper rings hold more registers, so fewer warps
template <int D> constexpr int score_threads() {
    return D <= 4 ? 704 : D == 8 ? 384 : 256;
}

int score_threads_of(int32_t depth) {
    return depth <= 4 ? 704 : depth == 8 ? 384 : 256;
}

// A zero that depends on v; mz is zero for every valid launch. A refill address that carries it cannot be issued
// before v exists, so ptxas keeps D loads in flight instead of hoisting all of a tile's (HC1c).
__device__ __forceinline__ uint32_t order_after(uint32_t v, uint32_t mz) {
    return v & mz;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, off, 32);
    }
    return x;
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x = max(x, __shfl_xor_sync(0xffffffffu, x, off, 32));
    }
    return x;
}

// ggml_qsa_select's key: larger float, larger key; subnormals count as +0; 0 means not selectable
__device__ __forceinline__ uint32_t select_key(float v) {
    if (!(v > -INFINITY)) {
        return 0;
    }
    uint32_t b = __float_as_uint(v);
    if ((b & 0x7f800000u) == 0) {
        b = 0;
    }
    return b ^ ((b >> 31) ? 0xffffffffu : 0x80000000u);
}

__device__ __forceinline__ float relu(float d) {
    return d > 0.0f ? d : 0.0f;
}

// RMS norm times w, then the indexer rope at pos, of one 128-wide row held as x[m] = column 32m + lane. The operations
// and their order are qsa_pool_rope_f32's (ggml-cuda rope.cu, built with -use_fast_math, as this file is): the
// rms_norm_f32<256> butterfly per 32 columns and over the four warp sums, mean + eps as one FFMA with MUFU.RCP,
// MUFU.RSQ, (rscale * x) * w, theta = freq_scale * (pos * __powf(theta_scale, i)), __cosf and __sinf times attn_factor,
// and the two products of each rotation in the FFMAs that kernel's SASS uses. Columns 64..127 pass through.
__device__ __forceinline__ void norm_rope(float (&x)[4], const float * __restrict__ w, const float eps, const int ncols,
                                          const int pos, const rope_params rp, const int lane) {
    float ws[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float tmp = 0.0f;
        tmp += x[m] * x[m];
        ws[m] = warp_sum(tmp);
    }
    float tmp = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (lane == m) {
            tmp = ws[m];
        }
    }
    tmp = warp_sum(tmp);
    const float mean = tmp / ncols;
    const float rscale = rsqrtf(mean + eps);
    float y[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        y[m] = rscale * x[m] * w[m * 32 + lane];
    }
    const int iw = 2 * lane;
    const float theta_base = pos * powf(rp.theta_scale, iw / 2.0f);
    const float theta = rp.freq_scale * theta_base;
    const float c = cosf(theta) * rp.attn_factor;
    const float s = sinf(theta) * rp.attn_factor;
    x[0] = __fmaf_rn(y[0], c, -__fmul_rn(y[1], s));
    x[1] = __fmaf_rn(y[0], s, __fmul_rn(y[1], c));
    x[2] = y[2];
    x[3] = y[3];
}

// ---- summary update ----

struct update_kargs {
    const uint16_t * keys;
    const float * k_norm;
    float * summaries;
    int32_t first, count;
    float scale, bias, eps;
    int32_t ncols;
    rope_params rope;
    const float * ik;   // the new cells' raw keys (QA2), F32
    uint16_t * key_out; // where they are stored
    int32_t new_first;  // the first new cell
    int32_t n_new;
    const int32_t * depth; // the round form: first, count, new_first and n_new from the device depth (n_new = rows)
    int32_t cap;           // the round form: the key cache's cells
    const int64_t * shift; // ME6, the round form: optional device word w; cell c at keys + (c - *w) * head_dim
    const int32_t * off;   // MUP1: the round form's rotary offset (device word; null: off0)
    int32_t off0;          // MUP1: the cache form's rotary offset
    const int32_t * planes; // VIS1: the cache form's blocks' first rows' planes [count][4] (null: cell + offset)
};

// round to nearest even (finite keys), as the cache stores them
__device__ __forceinline__ uint16_t bf16_rn(float f) {
    const uint32_t u = __float_as_uint(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// One warp a block: the mean of its 4 cells' raw keys, norm and rope at position 4b, as qsa_pool_rope_f32 computes it
// (members summed in cell order, then scale * x + bias), stored as F32 in the tiled layout.
// FMS2 (build item 2): summary_update_kernel's warp; L, the joint catch-up's lanes launch: the new cells *rows (the
// lane's descriptor's) instead of a.n_new
template <bool L> __device__ __forceinline__ void update_warp(const update_kargs & a, const int32_t * rows) {
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int32_t n_new = L && rows != nullptr ? *rows : a.n_new;
    int first = a.first, count = a.count, new_first = a.new_first;
    if (a.depth != nullptr) {
        new_first = *a.depth;
        if (new_first < 0 || new_first > a.cap - n_new) {
            return; // refused by the runtime before launch (FC-RD1); nothing is written
        }
        first = new_first / ratio;
        count = (new_first + n_new) / ratio - first;
    }
    if (i >= count + n_new) {
        return;
    }
    // ME6: the host-backed tier's window start (graph mode); the window holds every cell the launch touches
    const int64_t shift = a.shift != nullptr ? *a.shift : 0;
    if (i >= count) {
        // a new cell's raw key: the warp stores its 128 values rounded to BF16
        const int n = i - count;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            a.key_out[(static_cast<int64_t>(new_first) + n - shift) * head_dim + m * 32 + lane] =
                bf16_rn(a.ik[n * head_dim + m * 32 + lane]);
        }
        return;
    }
    const int b = first + i;
    float x[4];
#pragma unroll
    for (int r = 0; r < ratio; ++r) {
        const int64_t c = static_cast<int64_t>(b) * ratio + r;
        const int64_t n = c - new_first;
        const uint16_t * k = a.keys + (c - shift) * head_dim;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            // a cell this launch writes is taken from ik, never read back from the cache
            const uint16_t h = n >= 0 && n < n_new ? bf16_rn(a.ik[n * head_dim + m * 32 + lane]) : k[m * 32 + lane];
            const float v = __uint_as_float(static_cast<uint32_t>(h) << 16);
            x[m] = r == 0 ? v : x[m] + v;
        }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        x[m] = a.scale * x[m] + a.bias;
    }
    const int32_t off = a.off != nullptr ? *a.off : a.off0; // MUP1: rotary position = cell + the slot's offset
    // VIS1: with planes, the block's first row's plane for this lane's rotation pair (IMROPE's sector rule); text
    // planes are all the cell plus the offset, the same integer
    const int32_t pos = a.planes != nullptr ? __ldg(a.planes + 4 * i + imrope_plane(lane)) : b * ratio + off;
    norm_rope(x, a.k_norm, a.eps, a.ncols, pos, a.rope, lane);
    float * tile =
        a.summaries + static_cast<int64_t>(b / tile_blocks) * (n_chunk * tile_blocks * 4) + (b % tile_blocks) * 4;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int e = m * 32 + lane;
        tile[(e / 4) * (tile_blocks * 4) + e % 4] = x[m];
    }
}

__global__ void __launch_bounds__(128) summary_update_kernel(const update_kargs a) {
    update_warp<false>(a, nullptr);
}

// FMS2 (build item 2, the joint catch-up): lanes 2 .. 4 in one launch, blockIdx.y the lane, each lane's new cells
// *rows[u] (read on the device: its descriptor's rows); build item 3: rows[u] null, a[u].n_new
struct update_lanes_kargs {
    update_kargs a[fn::xchg::max_lanes];
    const int32_t * rows[fn::xchg::max_lanes];
};

__global__ void __launch_bounds__(128) summary_update_lanes_kernel(const FNFL_GRID_CONSTANT update_lanes_kargs p) {
    update_warp<true>(p.a[blockIdx.y], p.rows[blockIdx.y]);
}

// ---- launch 1: score ----

struct score_kargs {
    const uint4 * summaries;
    const float * q;
    const float * q_norm;
    rope_params rope;
    float eps;
    int32_t ncols;
    const int32_t * depth; // device (FC-RD1); the tiles and blocks loaded follow from it
    int32_t max_cells;     // the grid's capacity: depth + B beyond it is refused
    int32_t tpc;           // tiles a CTA: warps 0 .. tpc - 1 own tiles; the others only help with the queries
    uint32_t * keys;
    uint32_t * best1;
    uint32_t * best2;
    uint16_t * lanes;
    int32_t stride_blocks;
    int32_t stride_tiles;
    uint32_t mz; // an opaque zero (order_after)
    const int32_t * off; // MUP1: the rotary offset (device word; null: 0)
};

// acc += the 4 summary elements s times the query elements a, in element order
__device__ __forceinline__ float dot4(const float (&s)[4], float4 a, float acc) {
    acc = fmaf(s[0], a.x, acc);
    acc = fmaf(s[1], a.y, acc);
    acc = fmaf(s[2], a.z, acc);
    acc = fmaf(s[3], a.w, acc);
    return acc;
}

// 16 bytes from a shared-window byte address
#ifdef FNFL_HIP
using saddr_t = uintptr_t;
#else
using saddr_t = uint32_t;
#endif
__device__ __forceinline__ float4 lds128(saddr_t addr) {
#ifdef FNFL_HIP
    return *reinterpret_cast<const float4 *>(addr);
#else
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr));
    return v;
#endif
}

__device__ __forceinline__ uint4 load_chunk(const uint4 * p, bool ok) {
    return ok ? __ldcs(p) : make_uint4(0, 0, 0, 0);
}

// Warp = one 32-block tile (lane = block), tiles g, g + G, ... for global tile warp g (warps past tpc in a CTA only
// normalize queries). Each lane streams its block's 32 chunks with D loads in flight: chunk c's 16 bytes are taken
// into registers when they arrive and its slot is reissued at once for chunk c + D (in this tile or the next), before
// chunk c's FMAs, so D loads stay in flight through the FMAs. The B*4 normalized, rotated queries sit in shared memory
// and every lane reads the same address (broadcast). At the end of a tile each row's 32 keys are written and the
// tile's best two blocks a row (key, then the lower lane).
// QA (SP2, the sparse draft): the query of row t sits at position depth + t + QA; the draft's one query is at its own
// cell N with depth N - 1, so it sees the N / 4 whole blocks of the processed prefix. The target's launches are QA = 0.
// FMS2 (build item 3, W3): the kernel's body, a's tiles over blockIdx.x; L false: score_kernel's, L true: a lane's of
// score_lanes_kernel (its own instantiation, so the lone kernel's code is its own)
// PoC Stream E: TB true reads the tombstone mask tomb (score_tomb_kernel, score_lanes_tomb_kernel); TB false is the
// code from before the mask
template <int B, int D, int QA, bool L, bool TB = false>
__device__ __forceinline__ void score_body(const score_kargs & a, const uint32_t * tomb = nullptr) {
    static_assert(n_chunk % D == 0, "D must divide the chunks");
    constexpr int NV = B * n_idx_head;
    constexpr int LAG = B >= 3 && D == 4 ? 1 : 2;
    __shared__ float4 qs[NV][head_dim / 4];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int W = blockDim.x >> 5;
    const int G = gridDim.x * a.tpc;
    const int depth = *a.depth;
    const int rope_off = a.off != nullptr ? *a.off : 0; // MUP1: the queries' rotary positions are cell + offset
    const int n_vis_max = (depth + B) / ratio; // blocks loaded: 0 .. n_vis_max - 1
    if (depth < 0 || depth > a.max_cells - B || n_vis_max <= top_blocks) {
        return; // no row selects (launch 2 takes every visible block), or a refused depth (launch 2 flags it)
    }
    const int n_tiles = (n_vis_max + tile_blocks - 1) / tile_blocks;
    int tile = warp < a.tpc ? blockIdx.x * a.tpc + warp : n_tiles;

    // this warp's first query first: its reads are not to wait behind the summary stream
    float x0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (warp < NV) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            x0[m] = a.q[warp * head_dim + m * 32 + lane];
        }
    }

    // the first D chunks of this warp's first tile
    uint4 ring[D];
    const uint4 * cur = a.summaries + static_cast<int64_t>(tile) * tile_u4 + lane;
    bool cur_ok = tile < n_tiles && tile * tile_blocks + lane < n_vis_max;
#pragma unroll
    for (int c = 0; c < D; ++c) {
        ring[c] = load_chunk(cur + c * chunk_u4, cur_ok);
    }

    // normalized, rotated queries into shared memory; query row t sits at position depth + t
    for (int v = warp; v < NV; v += W) {
        float x[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            x[m] = v == warp ? x0[m] : a.q[v * head_dim + m * 32 + lane];
        }
        norm_rope(x, a.q_norm, a.eps, a.ncols, depth + v / n_idx_head + QA + rope_off, a.rope, lane);
        float * row = reinterpret_cast<float *>(qs[v]);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            row[m * 32 + lane] = x[m];
        }
    }
    __syncthreads();

#ifdef FNFL_HIP
    const saddr_t qs_addr = reinterpret_cast<uintptr_t>(&qs[0][0]);
#else
    const saddr_t qs_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&qs[0][0]));
#endif
    for (; tile < n_tiles; tile += G) {
        const int next = tile + G;
        const uint4 * nxt = a.summaries + static_cast<int64_t>(next) * tile_u4 + lane;
        const bool next_ok = next < n_tiles && next * tile_blocks + lane < n_vis_max;

        // the queries do not change from tile to tile; an opaque zero keeps ptxas from hoisting their shared reads
        // out of the loop into registers
        const saddr_t qrow = qs_addr + order_after(static_cast<uint32_t>(tile), a.mz);
        // PoC Stream E: the tile's evicted blocks (a tile is one mask word), issued now so it lands under the FMAs
        [[maybe_unused]] uint32_t tw = 0u;
        if constexpr (TB) {
            if (tomb != nullptr) { // a joint round's lane may have none
                tw = __ldg(tomb + tile);
            }
        }
        float acc[NV];
#pragma unroll
        for (int v = 0; v < NV; ++v) {
            acc[v] = 0.0f;
        }
        // chunks in groups of D: the group loop is not unrolled, so ptxas cannot read later groups' query values
        // ahead into registers (it spills when it does). Chunk c's slot is reissued as soon as chunk c has arrived:
        // the refill address carries an opaque zero of the arrived bytes, so it issues on arrival and not earlier.
        uint32_t z = 0u; // chunk c - 1's last FMA result (raw bits), masked to a zero where it orders
#pragma unroll 1
        for (int c0 = 0; c0 < n_chunk; c0 += D) {
            const bool same = c0 + D < n_chunk;
            const uint4 * src = same ? cur + (c0 + D) * chunk_u4 : nxt;
            const bool src_ok = same ? cur_ok : next_ok;
            const saddr_t qc = qrow + 16u * c0;
#pragma unroll
            for (int j = 0; j < D; ++j) {
                // take: chunk c's bytes leave the ring through an opaque-zero OR (after chunk c - 1's last FMA), so
                // the slot's registers are free and the refill lands in them; without it ptxas keeps the FMAs on the
                // ring registers, puts the refill in new ones and copies them back at the loop end, which waits for
                // the refills to arrive
                const uint4 r = ring[j];
                const uint32_t zz = order_after(z, a.mz);
                const uint32_t w[4] = {r.x | zz, r.y | zz, r.z | zz, r.w | zz};
                ring[j] = load_chunk(src + j * chunk_u4 + order_after(w[0] ^ w[1] ^ w[2] ^ w[3], a.mz), src_ok);
                __syncwarp();
                const float s[4] = {__uint_as_float(w[0]), __uint_as_float(w[1]), __uint_as_float(w[2]),
                                    __uint_as_float(w[3])};
                // vector v's query reads wait for vector v - LAG's FMAs: at most LAG vectors' query values in registers
                // (LAG 1 at B >= 3 keeps D = 4 within 704 threads' registers). The shared byte address ORs in the opaque
                // zero: (x & mz) | qj is one LOP3 (ALU pipe) a vector, and the vector's offset is the load's immediate.
                const saddr_t qj = qc + 16u * j;
#pragma unroll
                for (int v = 0; v < NV; ++v) {
                    const uint32_t x = v < LAG ? z : __float_as_uint(acc[v - LAG]);
                    const saddr_t qa = static_cast<saddr_t>(x & a.mz) | qj;
                    acc[v] = dot4(s, lds128(qa + static_cast<uint32_t>(v * head_dim * 4)), acc[v]);
                }
                z = __float_as_uint(acc[NV - 1]);
            }
        }

        // keys and the tile's best two blocks, per row
        const int b = tile * tile_blocks + lane;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float sc = ((relu(acc[4 * t]) + relu(acc[4 * t + 1])) + relu(acc[4 * t + 2])) + relu(acc[4 * t + 3]);
            const int n_vis = (depth + t + 1) / ratio;
            uint32_t key;
            if constexpr (TB) {
                key = b < n_vis && ((tw >> lane) & 1u) == 0u ? select_key(sc) : 0u;
            } else {
                key = b < n_vis ? select_key(sc) : 0u;
            }
            a.keys[static_cast<int64_t>(t) * a.stride_blocks + b] = key;
            const uint32_t m1 = warp_max_u32(key);
            const uint32_t bal1 = __ballot_sync(0xffffffffu, m1 != 0 && key == m1);
            const int l1 = bal1 != 0 ? __ffs(bal1) - 1 : 0xff;
            const uint32_t k2 = lane == l1 ? 0u : key;
            const uint32_t m2 = warp_max_u32(k2);
            const uint32_t bal2 = __ballot_sync(0xffffffffu, m2 != 0 && k2 == m2);
            const int l2 = bal2 != 0 ? __ffs(bal2) - 1 : 0xff;
            if (lane == 0) {
                a.best1[static_cast<int64_t>(t) * a.stride_tiles + tile] = m1;
                a.best2[static_cast<int64_t>(t) * a.stride_tiles + tile] = m2;
                a.lanes[static_cast<int64_t>(t) * a.stride_tiles + tile] = static_cast<uint16_t>(l1 | (l2 << 8));
            }
        }
        cur = nxt;
        cur_ok = next_ok;
    }
}

template <int B, int D, int QA = 0>
__global__ void __launch_bounds__(score_threads<D>(), 1) score_kernel(const score_kargs a) {
    score_body<B, D, QA, false>(a);
}

// PoC Stream E: the masked forms are kernels of their own with the mask a separate argument, so the unmasked kernels'
// code and argument blocks stay exactly as before (8 more argument bytes alone cost about 1 us a select on gfx1030)
template <int B, int D, int QA = 0>
__global__ void __launch_bounds__(score_threads<D>(), 1) score_tomb_kernel(const score_kargs a, const uint32_t * tomb) {
    score_body<B, D, QA, false, true>(a, tomb);
}

// FMS2 (build item 3, W3): the joint verify round's lanes in one launch, blockIdx.y the lane (target form, QA 0)
struct score_lanes_kargs {
    score_kargs a[fn::xchg::max_lanes];
};

// PoC Stream E: each lane's tombstone mask (null: that lane has none)
struct lanes_tomb {
    const uint32_t * w[fn::xchg::max_lanes];
};

template <int B, int D>
__global__ void __launch_bounds__(score_threads<D>(), 1)
score_lanes_kernel(const FNFL_GRID_CONSTANT score_lanes_kargs p) {
    score_body<B, D, 0, true>(p.a[blockIdx.y]);
}

template <int B, int D>
__global__ void __launch_bounds__(score_threads<D>(), 1)
score_lanes_tomb_kernel(const FNFL_GRID_CONSTANT score_lanes_kargs p, const FNFL_GRID_CONSTANT lanes_tomb t) {
    score_body<B, D, 0, true, true>(p.a[blockIdx.y], t.w[blockIdx.y]);
}

// ---- launch 2: select ----

struct select_kargs {
    const uint32_t * keys;
    const uint32_t * best1;
    const uint32_t * best2;
    const uint16_t * lanes;
    uint32_t * fails;
    uint32_t * words;
    uint32_t * error;
    uint32_t * stats;
    uint32_t * body;
    int32_t * offsets;
    const int32_t * depth; // device (FC-RD1)
    int32_t max_cells, rows;
    int32_t stride_blocks, stride_tiles;
};

#if defined(FNFL_HIP) || defined(FNFL_SMEM_64K)
constexpr int32_t top_bits = 14;          // 16K bins = 32 KB hist so sel_smem (~41.3 KB) fits 64 KiB (RDNA2-4 / Turing)
#elif defined(FNFL_PASCAL)
constexpr int32_t top_bits = 13;          // 8K bins = 16 KB hist so sel_smem (~25.3 KB) fits Pascal's 48 KB a block
#else
constexpr int32_t top_bits = 15;          // the first digit: a key's top 15 bits (64 KB hist, ~73.3 KB sel_smem <= 96 KB)
#endif
constexpr int32_t n_bins = 1 << top_bits; // 16-bit counts, two a word: 64 KB (CUDA), 32 KB (HIP), 16 KB (Pascal)
constexpr int32_t bins_per_thread = n_bins / sel_threads;
constexpr int32_t fine_bits = 9;          // the digits after it, only for a bin over fin_cap (ties)
constexpr int32_t fin_cap = 128;          // a bin one warp finishes: four order values a lane
constexpr int32_t fail_regs = 8;          // failing tiles a warp keeps in registers (256 a CTA)
constexpr int32_t fail_packed_max = 1600; // up to this many failing tiles no 16-bit count can wrap at 8,192 tiles
constexpr int32_t blk_bits = 18;          // 262,144 blocks (1M cells) fit 18 bits
constexpr uint32_t blk_mask = (1u << blk_bits) - 1u;
constexpr int32_t order_bits = 32 + blk_bits; // 50: the key (32), then the inverted block ID (18)
constexpr int32_t tiles_per_thread = max_tiles / sel_threads; // 8 tiles per thread at 8,192 tiles / 1,024 threads
constexpr int32_t smem_fails = 2048;      // fast-path failing tiles in shared memory (8 KB); overflow uses a.fails
constexpr bool words_in_smem = (n_bins / 2) >= max_tiles; // true on V100/HIP/Turing; Pascal uses a.words
static_assert(bins_per_thread == 32 || bins_per_thread == 16 || bins_per_thread == 8,
              "find_top walks 4, 8 or 16 count words a thread");
static_assert((1 << fine_bits) <= n_bins / 2, "a fine pass's 32-bit counts fit the histogram's words");
static_assert(tiles_per_thread * sel_threads == max_tiles && tiles_per_thread == 8, "a thread owns eight tiles");
static_assert(2 * max_tiles + (tile_blocks - 2) * fail_packed_max < 65536, "16-bit counts");
static_assert((1 << fine_bits) <= sel_threads, "find_small: a bin a thread");

// the body of the row at position q: its count words, min(n_vis, 512) blocks and (q + 1) % 4 tail cells
__host__ __device__ __forceinline__ int32_t row_words_of(int32_t q) {
    const int32_t n_vis = (q + 1) / ratio;
    return 2 + (n_vis < top_blocks ? n_vis : top_blocks) + (q + 1 - n_vis * ratio);
}

// larger first: key descending, then block ascending (block IDs are below 262,144)
__device__ __forceinline__ uint64_t order_value(uint32_t key, int32_t blk) {
    return (static_cast<uint64_t>(key) << blk_bits) | static_cast<uint64_t>(blk_mask - static_cast<uint32_t>(blk));
}

// dynamic shared memory of launch 2: hist, words (when hist >= max_tiles words) and sel have disjoint lifetimes
struct sel_smem {
    union {
        uint32_t hist[n_bins / 2]; // the top digit's counts: bin 2i in the low half of word i, 2i + 1 in the high
        uint32_t words[words_in_smem ? max_tiles : 1]; // a failing tile's taken blocks, a bit a block
        uint32_t sel[top_blocks];  // a row's taken blocks, ascending (18-bit block IDs)
    } u;
    uint32_t fails[smem_fails]; // failing tiles: the tile (13 bits), and its best two lanes << 16
    uint64_t fin[fin_cap];      // the threshold bin's order values
    int s_w[2][32];             // warp totals of the CTA scans (two, so a scan never waits on the last one)
    int n_fail, n_fin;
    int bin, rank, cnt, total;  // find_top and find_small
    uint64_t tv;                // the 512th order value
};
#ifdef FNFL_PASCAL
// Pascal (sm_6x): 48 KB of shared memory a block at most, no opt-in above it (select_kernel and select_lanes_kernel
// have no static shared memory). Exact either way: a coarser top digit only widens the threshold bin, which the
// fine passes narrow
static_assert(sizeof(sel_smem) <= 48 * 1024, "sel_smem fits Pascal's 48 KB a block");
#endif
// the opt-in above 48 KB of dynamic shared memory (cudaFuncSetAttribute) is needed only past it
constexpr bool sel_opt_in = sizeof(sel_smem) > 48 * 1024;

__device__ __forceinline__ int warp_incl_scan(int v, const int lane) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, v, o, 32);
        if (lane >= o) {
            v += y;
        }
    }
    return v;
}

// Exclusive scan of v over the CTA with one barrier: every warp scans the 32 warp totals itself. sw is read after the
// barrier, so it is not written again before the next barrier (the callers alternate s_w[0] and s_w[1]).
__device__ __forceinline__ int cta_scan(int v, int * total, int * sw) {
    static_assert(sel_threads == 32 * 32, "a warp total a lane");
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int incl = warp_incl_scan(v, lane);
    if (lane == 31) {
        sw[warp] = incl;
    }
    __syncthreads();
    const int wi = warp_incl_scan(sw[lane], lane);
    *total = __shfl_sync(0xffffffffu, wi, 31, 32);
    const int below = __shfl_sync(0xffffffffu, wi, (warp + 31) & 31, 32);
    return (warp > 0 ? below : 0) + incl - v;
}

__device__ __forceinline__ uint32_t word_of(const uint4 & v, int k) {
    return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w;
}

// The top digit's bin that holds the rank-th count from the top (rank >= 1): s.bin, s.rank (the rank within it) and
// s.cnt (its count); s.bin = -1 when fewer than rank were counted. Thread i sums the 32 bins below n_bins - 32 i, one
// scan places the runs, and the thread whose run holds rank walks it. Ends with a barrier.
__device__ void find_top(sel_smem & s, const int rank, int * sw) {
    const int tid = threadIdx.x;
    const int lo = n_bins - bins_per_thread * (tid + 1);
    // the counts as 16-byte vectors; lo / 2 is a multiple of 8 or 16 words
    constexpr int n_vec = bins_per_thread / 8;
    const uint4 * h4 = reinterpret_cast<const uint4 *>(s.u.hist + lo / 2);
    uint4 v[n_vec];
    int sum = 0;
#pragma unroll
    for (int k = 0; k < n_vec; ++k) {
        v[k] = h4[k];
        sum += (v[k].x & 0xffff) + (v[k].x >> 16) + (v[k].y & 0xffff) + (v[k].y >> 16) + (v[k].z & 0xffff) +
               (v[k].z >> 16) + (v[k].w & 0xffff) + (v[k].w >> 16);
    }
    int total = 0;
    int c = cta_scan(sum, &total, sw);
    if (tid == 0) {
        s.total = total;
        if (total < rank) {
            s.bin = -1;
        }
    }
    if (c < rank && rank <= c + sum) {
        // the owner reads its run again rather than keep 16 registers live across the scan
#pragma unroll
        for (int k = 0; k < n_vec; ++k) {
            v[k] = h4[k];
        }
#pragma unroll
        for (int k = bins_per_thread / 2 - 1; k >= 0; --k) {
            const uint32_t w = word_of(v[k >> 2], k & 3);
            const int hi = static_cast<int>(w >> 16);
            const int lw = static_cast<int>(w & 0xffff);
            if (c < rank && rank <= c + hi) {
                s.bin = lo + 2 * k + 1;
                s.rank = rank - c;
                s.cnt = hi;
            }
            c += hi;
            if (c < rank && rank <= c + lw) {
                s.bin = lo + 2 * k;
                s.rank = rank - c;
                s.cnt = lw;
            }
            c += lw;
        }
    }
    __syncthreads();
}

// find_top for nb <= 1,024 32-bit counts at s.hist[0 .. nb - 1], a bin a thread. Ends with a barrier.
__device__ void find_small(sel_smem & s, const int nb, const int rank, int * sw) {
    const int tid = threadIdx.x;
    const int bin = nb - 1 - tid;
    const int h = tid < nb ? static_cast<int>(s.u.hist[bin]) : 0;
    int total = 0;
    const int c = cta_scan(h, &total, sw);
    if (tid == 0) {
        s.total = total;
        if (total < rank) {
            s.bin = -1;
        }
    }
    if (h > 0 && c < rank && rank <= c + h) {
        s.bin = bin;
        s.rank = rank - c;
        s.cnt = h;
    }
    __syncthreads();
}

// Row t's 512 blocks. Each tile lists its best two blocks. T1 is the lower edge of the top-digit bin that holds the
// 512th listed block, so at most the true 512th: a tile whose second best is below T1 has no other block that can be
// taken, and the rest fail. The candidates C (the listed blocks of passing tiles and every block of failing tiles)
// hold the true top 512; their counts at or above T1's bin are the listed counts plus the failing tiles' unlisted
// blocks, so one more scan of the same histogram finds the bin of C's 512th, and one warp finishes inside it (a bin
// over fin_cap, which takes ties, is narrowed by 9-bit passes first). A thread owns tiles 2 tid and 2 tid + 1.
// PoC Stream E: TB true honours the tombstone mask tomb (select_tomb_kernel, select_lanes_tomb_kernel); TB false is
// the code from before the mask
template <bool TB = false>
__device__ void select_row(const select_kargs & a, const int t, sel_smem & s, const uint32_t * tomb = nullptr) {
    constexpr int NT = sel_threads;
    constexpr int TPT = tiles_per_thread;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int depth = *a.depth;
    const int q = depth + t;
    const int n_vis = (q + 1) / ratio;
    const int nt = (n_vis + tile_blocks - 1) / tile_blocks;
    const int tail_start = n_vis * ratio;
    const int n_t = q + 1 - tail_start;
    int n_sel = min(n_vis, top_blocks);
    bool big = n_vis > top_blocks;
    const int w0 = TPT * tid;
    const uint32_t * keys_row = a.keys + static_cast<int64_t>(t) * a.stride_blocks;
    uint32_t * fails_row = a.fails + static_cast<int64_t>(t) * a.stride_tiles;
    uint32_t * words_row = a.words != nullptr ? a.words + static_cast<int64_t>(t) * a.stride_tiles : nullptr;
    const auto put_fail = [&](int f, uint32_t info) {
        if (f < smem_fails) {
            s.fails[f] = info;
        } else {
            fails_row[f] = info;
        }
    };
    const auto get_fail = [&](int f) -> uint32_t {
        return f < smem_fails ? s.fails[f] : fails_row[f];
    };
    const auto put_word = [&](int w, uint32_t bits) {
        if constexpr (words_in_smem) {
            s.u.words[w] = bits;
        } else {
            words_row[w] = bits;
        }
    };
    const auto get_word = [&](int w) -> uint32_t {
        if constexpr (words_in_smem) {
            return s.u.words[w];
        } else {
            return words_row[w];
        }
    };
    int off = 0; // the row's word offset in the body: the rows before it, packed
    uint32_t tmask[TPT] = {}; // PoC Stream E: tiles w0 .. w0 + TPT - 1's evicted blocks
    if (!TB || tomb == nullptr) {
        for (int r = 0; r < t; ++r) {
            off += row_words_of(depth + r);
        }
    } else {
        // PoC Stream E: each row's K is min(n_live, 512). The evicted blocks below row 0's n_vis are counted over the
        // CTA (a thread its TPT mask words), and each later row's (at most two more blocks) by every thread alone, so
        // every row's CTA forms the same offsets with no communication between CTAs.
        const int nv0 = (depth + 1) / ratio;
        int part = 0;
#pragma unroll
        for (int i = 0; i < TPT; ++i) {
            const int w = w0 + i;
            if (w * tile_blocks < n_vis) {
                tmask[i] = __ldg(tomb + w);
                if (w * tile_blocks < nv0) {
                    const int nb = min(tile_blocks, nv0 - w * tile_blocks);
                    part += __popc(tmask[i] & (nb == 32 ? 0xffffffffu : (1u << nb) - 1u));
                }
            }
        }
        int dead0 = 0;
        (void) cta_scan(part, &dead0, s.s_w[0]);
        const auto live_of = [&](int nv) {
            int d = dead0;
            for (int b = nv0; b < nv; ++b) {
                d += static_cast<int>((__ldg(tomb + (b >> 5)) >> (b & 31)) & 1u);
            }
            return nv - d;
        };
        for (int r = 0; r < t; ++r) {
            const int qr = depth + r;
            const int nv = (qr + 1) / ratio;
            off += 2 + min(live_of(nv), top_blocks) + (qr + 1 - nv * ratio);
        }
        const int n_live = live_of(n_vis);
        n_sel = min(n_live, top_blocks);
        big = n_live > top_blocks;
    }
    uint32_t * out = a.body + off;

    // the tiles' lists first, so their L2 latency overlaps the writes below; eight tiles' entries are 16-byte aligned
    // (stride_tiles and w0 are multiples of 8). A tile at or past nt is not this row's: launch 1 may not have written
    // its list this time, so its entries are cleared.
    uint32_t k1[TPT] = {};
    uint32_t k2[TPT] = {};
    uint32_t ln[TPT / 2] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    if (big && w0 < nt) {
        const int64_t i = static_cast<int64_t>(t) * a.stride_tiles + w0;
        const uint4 a1 = __ldcg(reinterpret_cast<const uint4 *>(a.best1 + i));
        const uint4 b1 = __ldcg(reinterpret_cast<const uint4 *>(a.best1 + i + 4));
        const uint4 a2 = __ldcg(reinterpret_cast<const uint4 *>(a.best2 + i));
        const uint4 b2 = __ldcg(reinterpret_cast<const uint4 *>(a.best2 + i + 4));
        const uint4 lv = __ldcg(reinterpret_cast<const uint4 *>(a.lanes + i));
        k1[0] = a1.x; k1[1] = a1.y; k1[2] = a1.z; k1[3] = a1.w;
        k1[4] = b1.x; k1[5] = b1.y; k1[6] = b1.z; k1[7] = b1.w;
        k2[0] = a2.x; k2[1] = a2.y; k2[2] = a2.z; k2[3] = a2.w;
        k2[4] = b2.x; k2[5] = b2.y; k2[6] = b2.z; k2[7] = b2.w;
        ln[0] = lv.x; ln[1] = lv.y; ln[2] = lv.z; ln[3] = lv.w;
#pragma unroll
        for (int j = 0; j < TPT; ++j) {
            if (w0 + j >= nt) {
                k1[j] = 0u;
                k2[j] = 0u;
            }
        }
    }
    // the counts, the tail and the offsets do not depend on the selection
    if (tid == 0) {
        out[0] = static_cast<uint32_t>(n_sel);
        out[1] = static_cast<uint32_t>(n_t);
        a.offsets[t] = 4 * off;
        if (t == a.rows - 1) {
            a.offsets[a.rows] = 4 * (off + 2 + n_sel + n_t);
        }
    }
    if (tid < n_t) {
        out[2 + n_sel + tid] = static_cast<uint32_t>(tail_start + tid);
    }
    if (big) {
        uint4 * h4 = reinterpret_cast<uint4 *>(s.u.hist); // n_bins / 2 words, 16-byte aligned (first member)
        for (int i = tid; i < n_bins / 8; i += NT) {
            h4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid == 0) {
            s.n_fail = 0;
            s.n_fin = 0;
        }
    }
    __syncthreads();

    uint32_t word[TPT] = {};
    if (!big) {
        if (tid < n_stats) {
            a.stats[t * n_stats + tid] = 0;
        }
#pragma unroll
        for (int i = 0; i < TPT; ++i) {
            const int w = w0 + i;
            if (w < nt) {
                const int nb = min(tile_blocks, n_vis - w * tile_blocks);
                word[i] = (nb == 32 ? 0xffffffffu : (1u << nb) - 1u) & ~tmask[i]; // PoC Stream E: live blocks only
            }
        }
    } else {
        const auto tile_ln = [&](int j) -> uint32_t {
            return (ln[j >> 1] >> (16 * (j & 1))) & 0xffffu;
        };
        const auto eb = [&](int j, int e) -> int {
            return (w0 + j) * tile_blocks + static_cast<int>((tile_ln(j) >> (8 * e)) & 0xffu);
        };
#pragma unroll
        for (int j = 0; j < TPT; ++j) {
            if (k1[j] != 0) {
                const uint32_t d = k1[j] >> (32 - top_bits);
                atomicAdd(&s.u.hist[d >> 1], (d & 1) ? 0x10000u : 1u);
            }
            if (k2[j] != 0) {
                const uint32_t d = k2[j] >> (32 - top_bits);
                atomicAdd(&s.u.hist[d >> 1], (d & 1) ? 0x10000u : 1u);
            }
        }
        __syncthreads();
        find_top(s, top_blocks, s.s_w[0]);
        // T1's bin; fewer than 512 listed: every tile with more than two blocks fails
        const int b1 = max(s.bin, 0);
        const int listed = s.total;
        const int bin1 = s.bin;

        uint32_t fail_mask = 0u;
#pragma unroll
        for (int j = 0; j < TPT; ++j) {
            const int w = w0 + j;
            const int nb = w < nt ? min(tile_blocks, n_vis - w * tile_blocks) : 0;
            const uint32_t z = k2[j];
            if (nb > 2 && z != 0 && static_cast<int>(z >> (32 - top_bits)) >= b1) {
                fail_mask |= 1u << j;
                const int f = atomicAdd(&s.n_fail, 1);
                put_fail(f, static_cast<uint32_t>(w) | (tile_ln(j) << 16));
            }
        }
        __syncthreads();
        const int n_fail = s.n_fail;

        // a warp takes failing tiles warp, warp + 32, ..., lane = block: their keys, read once into registers
        uint32_t fk[fail_regs];
#pragma unroll
        for (int j = 0; j < fail_regs; ++j) {
            const int f = warp + 32 * j;
            fk[j] = 0u;
            if (f < n_fail) {
                const int blk = static_cast<int>(get_fail(f) & 0xffffu) * tile_blocks + lane;
                fk[j] = blk < n_vis ? __ldg(keys_row + blk) : 0u;
            }
        }
        // every candidate's order value, to f (the failing tiles past fail_regs a warp are read again each time)
        const auto visit = [&](auto && fn) {
#pragma unroll
            for (int j = 0; j < TPT; ++j) {
                if ((fail_mask & (1u << j)) == 0u) {
                    if (k1[j] != 0) {
                        fn(order_value(k1[j], eb(j, 0)));
                    }
                    if (k2[j] != 0) {
                        fn(order_value(k2[j], eb(j, 1)));
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < fail_regs; ++j) {
                const int f = warp + 32 * j;
                if (f < n_fail && fk[j] != 0) {
                    fn(order_value(fk[j], static_cast<int>(get_fail(f) & 0xffffu) * tile_blocks + lane));
                }
            }
            for (int f = warp + 32 * fail_regs; f < n_fail; f += 32) {
                const int blk = static_cast<int>(get_fail(f) & 0xffffu) * tile_blocks + lane;
                const uint32_t key = blk < n_vis ? __ldg(keys_row + blk) : 0u;
                if (key != 0) {
                    fn(order_value(key, blk));
                }
            }
        };

        // T2: the failing tiles' unlisted blocks at or above T1's bin join the counts
        const bool packed = n_fail <= fail_packed_max;
        if (packed) {
            const auto add = [&](uint32_t key, int f) {
                const uint32_t info = get_fail(f);
                const int l1 = static_cast<int>((info >> 16) & 0xff);
                const int l2 = static_cast<int>(info >> 24);
                const uint32_t d = key >> (32 - top_bits);
                if (key != 0 && lane != l1 && lane != l2 && static_cast<int>(d) >= b1) {
                    atomicAdd(&s.u.hist[d >> 1], (d & 1) ? 0x10000u : 1u);
                }
            };
#pragma unroll
            for (int j = 0; j < fail_regs; ++j) {
                if (warp + 32 * j < n_fail) {
                    add(fk[j], warp + 32 * j);
                }
            }
            for (int f = warp + 32 * fail_regs; f < n_fail; f += 32) {
                const int blk = static_cast<int>(get_fail(f) & 0xffffu) * tile_blocks + lane;
                add(blk < n_vis ? __ldg(keys_row + blk) : 0u, f);
            }
            __syncthreads();
            find_top(s, top_blocks, s.s_w[1]);
            if (s.bin < 0 && tid == 0) {
                *a.error = 2u; // cannot happen: C holds every block at or above T1, at least 512
            }
        }
        // the threshold bin: order values whose top order_bits - sh bits are prefix
        uint64_t prefix = packed ? static_cast<uint64_t>(max(s.bin, 0)) : 0u;
        int sh = packed ? order_bits - top_bits : order_bits;
        int rank = packed ? s.rank : top_blocks;
        int cnt = packed ? s.cnt : INT_MAX;
        const int cnt2 = cnt;
        int passes = 0;
        while (cnt > fin_cap && sh > 0) {
            ++passes;
            const int bits = min(fine_bits, sh);
            const int nb = 1 << bits;
            const int nsh = sh - bits;
            for (int i = tid; i < nb; i += NT) {
                s.u.hist[i] = 0u;
            }
            __syncthreads();
            visit([&](uint64_t v) {
                if ((v >> sh) == prefix) {
                    atomicAdd(&s.u.hist[static_cast<int>(v >> nsh) & (nb - 1)], 1u);
                }
            });
            __syncthreads();
            find_small(s, nb, rank, s.s_w[0]);
            prefix = (prefix << bits) | static_cast<uint64_t>(max(s.bin, 0));
            sh = nsh;
            rank = s.rank;
            cnt = s.cnt;
        }
        uint64_t tv = prefix; // sh == 0: the bin is one order value
        if (sh > 0) {
            visit([&](uint64_t v) {
                if ((v >> sh) == prefix) {
                    const int i = atomicAdd(&s.n_fin, 1);
                    if (i < fin_cap) {
                        s.fin[i] = v;
                    }
                }
            });
            __syncthreads();
            // one warp: the rank-th of the bin's m values is the one with rank - 1 values above it
            if (warp == 0) {
                const int m = min(s.n_fin, fin_cap);
                uint64_t mine[fin_cap / 32];
                int above[fin_cap / 32];
#pragma unroll
                for (int j = 0; j < fin_cap / 32; ++j) {
                    mine[j] = lane + 32 * j < m ? s.fin[lane + 32 * j] : 0u;
                    above[j] = 0;
                }
                const int nj = (m + 31) >> 5;
#pragma unroll 4
                for (int i = 0; i < m; ++i) {
                    const uint64_t o = s.fin[i];
#pragma unroll
                    for (int j = 0; j < fin_cap / 32; ++j) {
                        if (j < nj) {
                            above[j] += o > mine[j];
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < fin_cap / 32; ++j) {
                    if (lane + 32 * j < m && above[j] == rank - 1) {
                        s.tv = mine[j];
                    }
                }
                if (lane == 0 && s.n_fin != cnt) {
                    *a.error = 3u; // the gather missed the bin's count
                }
            }
            __syncthreads();
            tv = s.tv;
        }

        // the taken blocks: passing tiles from their two listed entries, failing tiles by their warp's ballot
        // s.u.hist is dead past this point (preceded by a barrier on every path), so s.u.words reuses it safely
#pragma unroll
        for (int j = 0; j < TPT; ++j) {
            if (w0 + j < nt && (fail_mask & (1u << j)) == 0u) {
                if (k1[j] != 0 && order_value(k1[j], eb(j, 0)) >= tv) {
                    word[j] |= 1u << (eb(j, 0) & 31);
                }
                if (k2[j] != 0 && order_value(k2[j], eb(j, 1)) >= tv) {
                    word[j] |= 1u << (eb(j, 1) & 31);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < fail_regs; ++j) {
            const int f = warp + 32 * j;
            if (f < n_fail) {
                const int w = static_cast<int>(get_fail(f) & 0xffffu);
                const uint32_t bits =
                    __ballot_sync(0xffffffffu, fk[j] != 0 && order_value(fk[j], w * tile_blocks + lane) >= tv);
                if (lane == 0) {
                    put_word(w, bits);
                }
            }
        }
        for (int f = warp + 32 * fail_regs; f < n_fail; f += 32) {
            const int w = static_cast<int>(get_fail(f) & 0xffffu);
            const int blk = w * tile_blocks + lane;
            const uint32_t key = blk < n_vis ? __ldg(keys_row + blk) : 0u;
            const uint32_t bits = __ballot_sync(0xffffffffu, key != 0 && order_value(key, blk) >= tv);
            if (lane == 0) {
                put_word(w, bits);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < TPT; ++j) {
            if ((fail_mask & (1u << j)) != 0u) {
                word[j] = get_word(w0 + j);
            }
        }
        if (tid == 0) {
            uint32_t * st = a.stats + t * n_stats;
            st[0] = listed;
            st[1] = static_cast<uint32_t>(bin1);
            st[2] = n_fail;
            st[3] = packed;
            st[4] = static_cast<uint32_t>(cnt2);
            st[5] = passes;
            st[6] = sh > 0 ? s.n_fin : 0;
            st[7] = 1;
        }
    }

    int pop = 0;
#pragma unroll
    for (int j = 0; j < TPT; ++j) {
        pop += __popc(word[j]);
    }
    int n_got = 0;
    int r = cta_scan(pop, &n_got, s.s_w[1]);
    if (tid == 0 && n_got != n_sel) {
        *a.error = 1u; // the selection's self-check
    }
    // the taken blocks into a list in ascending order, then into the body, coalesced; cta_scan synced after word[] reads
#pragma unroll
    for (int j = 0; j < TPT; ++j) {
        uint32_t bits = word[j];
        while (bits != 0) {
            if (r < top_blocks) {
                s.u.sel[r] = static_cast<uint32_t>((w0 + j) * tile_blocks + __ffs(bits) - 1);
            }
            bits &= bits - 1;
            ++r;
        }
    }
    __syncthreads();
    for (int j = tid; j < n_sel; j += NT) {
        out[2 + j] = s.u.sel[j];
    }
}

__global__ void __launch_bounds__(sel_threads, 1) select_kernel(const select_kargs a) {
    extern __shared__ uint4 dyn[];
    sel_smem & s = *reinterpret_cast<sel_smem *>(dyn); // the dynamic shared memory is one sel_smem
    const int depth = *a.depth;
    if (depth < 0 || depth > a.max_cells - a.rows) {
        if (threadIdx.x == 0) {
            *a.error = 4u; // a depth the runtime refuses (FC-RD1): nothing is selected
        }
        return;
    }
    select_row(a, blockIdx.x, s);
}

// PoC Stream E: select_kernel with the tombstone mask (a kernel of its own, see score_tomb_kernel)
__global__ void __launch_bounds__(sel_threads, 1) select_tomb_kernel(const select_kargs a, const uint32_t * tomb) {
    extern __shared__ uint4 dyn[];
    sel_smem & s = *reinterpret_cast<sel_smem *>(dyn);
    const int depth = *a.depth;
    if (depth < 0 || depth > a.max_cells - a.rows) {
        if (threadIdx.x == 0) {
            *a.error = 4u;
        }
        return;
    }
    select_row<true>(a, blockIdx.x, s, tomb);
}

// FMS2 (build item 3, W3): the joint verify round's lanes in one launch, blockIdx.y the lane: select_kernel's CTA
struct select_lanes_kargs {
    select_kargs a[fn::xchg::max_lanes];
};

__global__ void __launch_bounds__(sel_threads, 1) select_lanes_kernel(const FNFL_GRID_CONSTANT select_lanes_kargs p) {
    extern __shared__ uint4 dyn[];
    sel_smem & s = *reinterpret_cast<sel_smem *>(dyn);
    const select_kargs & a = p.a[blockIdx.y];
    const int depth = *a.depth;
    if (depth < 0 || depth > a.max_cells - a.rows) {
        if (threadIdx.x == 0) {
            *a.error = 4u;
        }
        return;
    }
    select_row(a, blockIdx.x, s);
}

// PoC Stream E: select_lanes_kernel with each lane's tombstone mask
__global__ void __launch_bounds__(sel_threads, 1)
select_lanes_tomb_kernel(const FNFL_GRID_CONSTANT select_lanes_kargs p, const FNFL_GRID_CONSTANT lanes_tomb t) {
    extern __shared__ uint4 dyn[];
    sel_smem & s = *reinterpret_cast<sel_smem *>(dyn);
    const select_kargs & a = p.a[blockIdx.y];
    const int depth = *a.depth;
    if (depth < 0 || depth > a.max_cells - a.rows) {
        if (threadIdx.x == 0) {
            *a.error = 4u;
        }
        return;
    }
    select_row<true>(a, blockIdx.x, s, t.w[blockIdx.y]);
}

// ---- test support ----

__global__ void oracle_kernel(const int op, const float * x, const float * y, float * out, const int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float a = x[i];
    const float b = y[i];
    float r = 0.0f;
    switch (op) {
        case 0:
            r = rsqrtf(a);
            break;
        case 1:
            r = a / b;
            break;
        case 2:
            r = powf(a, b);
            break;
        case 3:
            r = cosf(a);
            break;
        case 4:
            r = sinf(a);
            break;
        default:
            break;
    }
    out[i] = r;
}

bool aligned16(const void * p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

template <int B, int D, int QA>
bool launch_score(const score_grid & g, const score_kargs & k, const uint32_t * tomb, cudaStream_t st) {
    if (tomb != nullptr) {
        score_tomb_kernel<B, D, QA><<<g.ctas, g.warps * 32, 0, st>>>(k, tomb);
    } else {
        score_kernel<B, D, QA><<<g.ctas, g.warps * 32, 0, st>>>(k);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

template <int B, int QA = 0>
bool launch_score_b(const score_grid & g, const score_kargs & k, const uint32_t * tomb, cudaStream_t st) {
    switch (g.depth) {
        case 4:
            return launch_score<B, 4, QA>(g, k, tomb, st);
        case 8:
            return launch_score<B, 8, QA>(g, k, tomb, st);
        case 16:
            return launch_score<B, 16, QA>(g, k, tomb, st);
        default:
            return false;
    }
}

} // namespace

rope_params model_rope() {
    // ggml_cuda_op_rope / qsa_pool_rope: theta_scale = powf(freq_base, -2.0f / n_dims) on the host
    return {std::pow(rope_freq_base, -2.0f / static_cast<float>(n_rot)), 1.0f, 1.0f};
}

int32_t blocks_complete(int32_t n_cells) {
    return n_cells / ratio;
}

int32_t row_words(int32_t q) {
    return row_words_of(q);
}

int32_t body_offset(int32_t depth, int32_t t) {
    int32_t off = 0;
    for (int32_t r = 0; r < t; ++r) {
        off += 4 * row_words_of(depth + r);
    }
    return off;
}

int32_t body_words(int32_t depth, int32_t rows) {
    return body_offset(depth, rows) / 4;
}

size_t summary_bytes(int32_t n_blocks) {
    const size_t tiles = (static_cast<size_t>(n_blocks) + tile_blocks - 1) / tile_blocks;
    return tiles * static_cast<size_t>(tile_u4) * 16;
}

void invalidate_from(summary_index & idx, int32_t first) {
    if (first < idx.n_valid) {
        idx.n_valid = first < 0 ? 0 : first;
    }
}

bool mark_updated(summary_index & idx, int32_t first, int32_t count) {
    if (first < 0 || count < 1 || first > idx.n_valid || first + count > max_blocks) {
        return false;
    }
    idx.n_valid = std::max(idx.n_valid, first + count);
    return true;
}

bool summary_update(const update_args & a, void * stream) {
    if (stream == nullptr || a.keys == nullptr || a.k_norm == nullptr || a.summaries == nullptr || a.first < 0 ||
        a.count < 1 || a.first + a.count > max_blocks || !aligned16(a.summaries)) {
        return false;
    }
    const update_kargs k = {a.keys,  a.k_norm,    a.summaries, a.first, a.count,  1.0f / static_cast<float>(ratio),
                            0.0f,    fn::rms_eps, head_dim,    a.rope,  nullptr,  nullptr,
                            0,       0,           nullptr,     0,       nullptr,  nullptr,
                            a.rope_off, a.planes};
    const int warps = 4;
    summary_update_kernel<<<(a.count + warps - 1) / warps, warps * 32, 0, static_cast<cudaStream_t>(stream)>>>(k);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool summary_update(const round_update_args & a, void * stream) {
    if (stream == nullptr || a.keys == nullptr || a.k_norm == nullptr || a.summaries == nullptr ||
        !aligned16(a.summaries) || a.ik == nullptr || a.depth == nullptr || a.rows < 1 || a.rows > max_rows ||
        a.max_cells < a.rows || a.max_cells > max_cells) {
        return false;
    }
    const update_kargs k = {a.keys, a.k_norm,    a.summaries, 0,      0,           1.0f / static_cast<float>(ratio),
                            0.0f,   fn::rms_eps, head_dim,    a.rope, a.ik,        a.keys,
                            0,      a.rows,      a.depth,     a.max_cells, a.shift, a.rope_off,
                            0,      nullptr};
    // the most warps any depth needs: the blocks rows cells can complete (one for rows <= 4, SP2: two at 5) pooled and
    // rows cells written
    const int warps = 4;
    const int n = (a.rows + ratio - 1) / ratio + a.rows;
    summary_update_kernel<<<(n + warps - 1) / warps, warps * 32, 0, static_cast<cudaStream_t>(stream)>>>(k);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool summary_update_lanes(int32_t lanes, const round_update_args * a, const int32_t * const * rows, void * stream) {
    if (a == nullptr || lanes < 2 || lanes > fn::xchg::max_lanes || stream == nullptr) {
        return false;
    }
    update_lanes_kargs p = {};
    for (int32_t u = 0; u < lanes; ++u) {
        const round_update_args & x = a[u];
        if ((rows != nullptr && rows[u] == nullptr) || x.keys == nullptr || x.k_norm == nullptr ||
            x.summaries == nullptr || !aligned16(x.summaries) || x.ik == nullptr || x.depth == nullptr || x.rows < 1 ||
            x.rows > max_rows || (rows != nullptr && x.rows != max_rows) || x.max_cells < x.rows ||
            x.max_cells > max_cells || x.shift != nullptr) {
            return false;
        }
        p.a[u] = {x.keys,   x.k_norm, x.summaries, 0,      0, 1.0f / static_cast<float>(ratio), 0.0f,    fn::rms_eps,
                  head_dim, x.rope,   x.ik,        x.keys, 0, rows == nullptr ? x.rows : 0,     x.depth, x.max_cells,
                  nullptr,  x.rope_off, 0, nullptr};
        p.rows[u] = rows == nullptr ? nullptr : rows[u];
    }
    const int warps = 4;
    const int n = (max_rows + ratio - 1) / ratio + max_rows; // summary_update's grid at its most rows
    summary_update_lanes_kernel<<<dim3((n + warps - 1) / warps, static_cast<uint32_t>(lanes)), warps * 32, 0,
                                  static_cast<cudaStream_t>(stream)>>>(p);
    return cudaPeekAtLastError() == cudaSuccess;
}

int32_t stride_tiles_of(int32_t cap_cells) {
    const int32_t c = std::clamp(cap_cells, ratio, max_cells);
    const int32_t blocks = c / ratio;
    const int32_t tiles = std::max<int32_t>(1, (blocks + tile_blocks - 1) / tile_blocks);
    const int32_t rem = tiles % tiles_per_thread;
    return rem == 0 ? tiles : tiles + (tiles_per_thread - rem);
}

size_t workspace_bytes(int32_t cap_cells) {
    const int32_t st = stride_tiles_of(cap_cells);
    const int32_t sb = st * tile_blocks;
    const size_t rb = static_cast<size_t>(max_rows) * sb * 4;
    const size_t rt = static_cast<size_t>(max_rows) * st;
    const size_t fw = rt * 4 + (words_in_smem ? 0 : rt * 4);
    return rb + rt * 4 * 2 + rt * 2 + fw + 64 + static_cast<size_t>(max_rows) * n_stats * 4;
}

workspace carve(void * base, int32_t cap_cells) {
    const int32_t st = stride_tiles_of(cap_cells);
    const int32_t sb = st * tile_blocks;
    uint8_t * p = static_cast<uint8_t *>(base);
    const size_t rt = static_cast<size_t>(max_rows) * st;
    workspace w = {};
    w.stride_blocks = sb;
    w.stride_tiles = st;
    w.keys = reinterpret_cast<uint32_t *>(p);
    p += static_cast<size_t>(max_rows) * sb * 4;
    w.best1 = reinterpret_cast<uint32_t *>(p);
    p += rt * 4;
    w.best2 = reinterpret_cast<uint32_t *>(p);
    p += rt * 4;
    w.lanes = reinterpret_cast<uint16_t *>(p);
    p += rt * 2;
    w.fails = reinterpret_cast<uint32_t *>(p);
    p += rt * 4;
    if constexpr (!words_in_smem) {
        w.words = reinterpret_cast<uint32_t *>(p);
        p += rt * 4;
    }
    w.error = reinterpret_cast<uint32_t *>(p);
    p += 64;
    w.stats = reinterpret_cast<uint32_t *>(p);
    return w;
}

score_grid grid_of(int32_t rows, int32_t depth) {
    score_grid g = {};
    const int32_t n_vis_max = (depth + rows) / ratio;
    g.tiles = (n_vis_max + tile_blocks - 1) / tile_blocks;
    const int32_t tps = std::max((g.tiles + n_sm - 1) / n_sm, 1);
    // the shallowest stream depth whose loads in flight through the FMAs (a tile warp holds D chunks of 512 bytes)
    // cover flight_bytes an SM, and tiles a CTA
    for (const int32_t d : {4, 8, 16}) {
        g.depth = d;
        g.tpc = std::min(tps, score_threads_of(d) / 32);
        if (g.tpc * d * tile_blocks * 16 >= flight_bytes) {
            break;
        }
    }
    // extra warps take the queries' norm and rope when a CTA owns fewer tiles than there are query vectors
    g.warps = std::max(g.tpc, std::min(rows * n_idx_head, score_threads_of(g.depth) / 32));
    g.ctas = std::min(n_sm, (g.tiles + g.tpc - 1) / g.tpc);
    return g;
}

int32_t select_launches(int32_t rows, int32_t depth) {
    return (depth + rows) / ratio > top_blocks ? 2 : 1;
}

bool select(int32_t rows, const select_args & a, void * stream) {
    if (rows < 1 || rows > max_rows || (a.q_ahead != 0 && (a.q_ahead != 1 || rows != 1)) || stream == nullptr ||
        a.summaries == nullptr || a.q == nullptr || a.q_norm == nullptr || a.body == nullptr || a.offsets == nullptr ||
        a.ws.keys == nullptr || a.ws.fails == nullptr || (!words_in_smem && a.ws.words == nullptr) ||
        a.ws.stride_tiles <= 0 || a.ws.stride_tiles > max_tiles || a.ws.stride_tiles % tiles_per_thread != 0 ||
        a.ws.stride_blocks != a.ws.stride_tiles * tile_blocks || a.depth == nullptr || a.max_cells < rows ||
        a.max_cells > max_cells || a.max_cells > a.ws.stride_blocks * ratio || !aligned16(a.summaries) ||
        !aligned16(a.q) || !aligned16(a.body) || !aligned16(a.offsets)) {
        return false;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    // launch 1 at the grid of the deepest depth the launch may see; at a shallower depth its CTAs past the depth's tiles
    // exit, and with no row past 512 blocks every CTA returns at once
    const score_grid g = grid_of(rows, a.max_cells - rows);
    const score_kargs sk = {reinterpret_cast<const uint4 *>(a.summaries),
                            a.q,
                            a.q_norm,
                            a.rope,
                            fn::rms_eps,
                            head_dim,
                            a.depth,
                            a.max_cells,
                            g.tpc,
                            a.ws.keys,
                            a.ws.best1,
                            a.ws.best2,
                            a.ws.lanes,
                            a.ws.stride_blocks,
                            a.ws.stride_tiles,
                            0u,
                            a.rope_off};
    const uint32_t * tb_bits = a.tombstone_bits; // PoC Stream E (null: the kernels from before the mask)
    bool ok = false;
    switch (rows) {
        case 1:
            ok = a.q_ahead != 0 ? launch_score_b<1, 1>(g, sk, tb_bits, st) : launch_score_b<1>(g, sk, tb_bits, st);
            break;
        case 2:
            ok = launch_score_b<2>(g, sk, tb_bits, st);
            break;
        case 3:
            ok = launch_score_b<3>(g, sk, tb_bits, st);
            break;
        case 4:
            ok = launch_score_b<4>(g, sk, tb_bits, st);
            break;
        case 5:
            ok = launch_score_b<5>(g, sk, tb_bits, st); // SP2
            break;
        case 6:
            ok = launch_score_b<6>(g, sk, tb_bits, st);
            break;
        case 7:
            ok = launch_score_b<7>(g, sk, tb_bits, st);
            break;
        case 8:
            ok = launch_score_b<8>(g, sk, tb_bits, st);
            break;
        default:
            break;
    }
    if (!ok) {
        return false;
    }
    const select_kargs k = {a.ws.keys,          a.ws.best1, a.ws.best2, a.ws.lanes,  a.ws.fails,
                            a.ws.words,         a.ws.error, a.ws.stats, a.body,      a.offsets,
                            a.depth,            a.max_cells, rows,      a.ws.stride_blocks, a.ws.stride_tiles};
    // more than 48 KB of dynamic shared memory needs the opt-in; cudaFuncSetAttribute sets it for the current device
    // only, so once a device (R14: a process that runs select on both cards)
    static std::atomic<uint32_t> smem_done[2] = {{0u}, {0u}}; // a kernel: no mask, mask (PoC Stream E)
    const bool tb = a.tombstone_bits != nullptr;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return false;
    }
    if constexpr (sel_opt_in) { // Pascal: sel_smem fits 48 KB, no opt-in (sm_6x has none above it)
        if ((smem_done[tb].load(std::memory_order_acquire) >> dev & 1u) == 0u) {
            if ((tb ? cudaFuncSetAttribute(select_tomb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(sizeof(sel_smem)))
                    : cudaFuncSetAttribute(select_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(sizeof(sel_smem)))) != cudaSuccess) {
                return false;
            }
            smem_done[tb].fetch_or(1u << dev, std::memory_order_release);
        }
    }
    if (tb) {
        select_tomb_kernel<<<rows, sel_threads, sizeof(sel_smem), st>>>(k, tb_bits);
    } else {
        select_kernel<<<rows, sel_threads, sizeof(sel_smem), st>>>(k);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

namespace {

template <int B, int D>
bool launch_score_lanes(const score_grid & g, int32_t lanes, const score_lanes_kargs & k, const lanes_tomb * tl,
                        cudaStream_t st) {
    if (tl != nullptr) { // PoC Stream E: some lane has a mask
        score_lanes_tomb_kernel<B, D><<<dim3(g.ctas, lanes), g.warps * 32, 0, st>>>(k, *tl);
    } else {
        score_lanes_kernel<B, D><<<dim3(g.ctas, lanes), g.warps * 32, 0, st>>>(k);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

// FMS13: the score launch at the round's rows B (2 .. max_rows) and depth D
template <int B>
bool launch_score_lanes_b(const score_grid & g, int32_t lanes, const score_lanes_kargs & k, const lanes_tomb * tl,
                          cudaStream_t st) {
    switch (g.depth) {
        case 4:
            return launch_score_lanes<B, 4>(g, lanes, k, tl, st);
        case 8:
            return launch_score_lanes<B, 8>(g, lanes, k, tl, st);
        case 16:
            return launch_score_lanes<B, 16>(g, lanes, k, tl, st);
        default:
            return false;
    }
}

bool select_args_ok(int32_t rows, const select_args & a) {
    return rows >= 1 && rows <= max_rows && (a.q_ahead == 0 || (a.q_ahead == 1 && rows == 1)) &&
           a.summaries != nullptr && a.q != nullptr && a.q_norm != nullptr && a.body != nullptr &&
           a.offsets != nullptr && a.ws.keys != nullptr && a.ws.fails != nullptr &&
           (words_in_smem || a.ws.words != nullptr) && a.ws.stride_tiles > 0 && a.ws.stride_tiles <= max_tiles &&
           a.ws.stride_tiles % tiles_per_thread == 0 && a.ws.stride_blocks == a.ws.stride_tiles * tile_blocks &&
           a.depth != nullptr && a.max_cells >= rows && a.max_cells <= max_cells &&
           a.max_cells <= a.ws.stride_blocks * ratio && aligned16(a.summaries) && aligned16(a.q) && aligned16(a.body) &&
           aligned16(a.offsets);
}

} // namespace

score_grid grid_lanes(int32_t rows, int32_t depth, int32_t lanes, int32_t test_depth) {
    score_grid g = {};
    const int32_t n_vis_max = (depth + rows) / ratio;
    g.tiles = (n_vis_max + tile_blocks - 1) / tile_blocks;
    // grid_of's choice over every lane's tiles: tiles a CTA when the lanes share the SMs
    const int32_t tps = std::max((lanes * g.tiles + n_sm - 1) / n_sm, 1);
    for (const int32_t d : {4, 8, 16}) {
        g.depth = d;
        g.tpc = std::min(tps, score_threads_of(d) / 32);
        if (test_depth == 0 ? g.tpc * d * tile_blocks * 16 >= flight_bytes : d == test_depth) {
            break;
        }
    }
    g.warps = std::max(g.tpc, std::min(rows * n_idx_head, score_threads_of(g.depth) / 32));
    // a lane's CTAs: its tiles' share of the SMs (one CTA an SM), at least one
    g.ctas = std::max(1, std::min(std::max(n_sm / std::max(lanes, 1), 1), (g.tiles + g.tpc - 1) / g.tpc));
    return g;
}

bool select_lanes(int32_t lanes, int32_t rows, const select_args * a, void * stream, int32_t test_depth) {
    if (a == nullptr || lanes < 2 || lanes > fn::xchg::max_lanes || rows < 2 || rows > fn::xchg::joint_max_rows || stream == nullptr ||
        (test_depth != 0 && test_depth != 4 && test_depth != 8 && test_depth != 16)) {
        return false;
    }
    int32_t deepest = 0;
    for (int32_t u = 0; u < lanes; ++u) {
        if (!select_args_ok(rows, a[u]) || a[u].q_ahead != 0) {
            return false;
        }
        deepest = std::max(deepest, a[u].max_cells - rows);
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const score_grid   g  = grid_lanes(rows, deepest, lanes, test_depth);
    score_lanes_kargs sk = {};
    select_lanes_kargs k = {};
    lanes_tomb tl = {}; // PoC Stream E: each lane's mask, and whether any lane has one
    bool tb = false;
    for (int32_t u = 0; u < lanes; ++u) {
        const select_args & x = a[u];
        sk.a[u] = {reinterpret_cast<const uint4 *>(x.summaries),
                   x.q,
                   x.q_norm,
                   x.rope,
                   fn::rms_eps,
                   head_dim,
                   x.depth,
                   x.max_cells,
                   g.tpc,
                   x.ws.keys,
                   x.ws.best1,
                   x.ws.best2,
                   x.ws.lanes,
                   x.ws.stride_blocks,
                   x.ws.stride_tiles,
                   0u,
                   x.rope_off};
        k.a[u]                = { x.ws.keys,  x.ws.best1, x.ws.best2, x.ws.lanes,  x.ws.fails,
                                  x.ws.words, x.ws.error, x.ws.stats, x.body,      x.offsets,
                                  x.depth,    x.max_cells, rows,      x.ws.stride_blocks, x.ws.stride_tiles };
        tl.w[u] = x.tombstone_bits;
        tb = tb || x.tombstone_bits != nullptr;
    }
    bool ok = false;
    switch (rows) {
        case 2:
            ok = launch_score_lanes_b<2>(g, lanes, sk, tb ? &tl : nullptr, st);
            break;
        case 3:
            ok = launch_score_lanes_b<3>(g, lanes, sk, tb ? &tl : nullptr, st);
            break;
        case 4:
            ok = launch_score_lanes_b<4>(g, lanes, sk, tb ? &tl : nullptr, st);
            break;
        default:
            ok = launch_score_lanes_b<fn::xchg::joint_max_rows>(g, lanes, sk, tb ? &tl : nullptr, st);
            break;
    }
    if (!ok) {
        return false;
    }
    static std::atomic<uint32_t> smem_done[2] = {{0u}, {0u}}; // select()'s opt-in, for this kernel (once a device)
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return false;
    }
    if constexpr (sel_opt_in) {
        if ((smem_done[tb].load(std::memory_order_acquire) >> dev & 1u) == 0u) {
            if ((tb ? cudaFuncSetAttribute(select_lanes_tomb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(sizeof(sel_smem)))
                    : cudaFuncSetAttribute(select_lanes_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(sizeof(sel_smem)))) != cudaSuccess) {
                return false;
            }
            smem_done[tb].fetch_or(1u << dev, std::memory_order_release);
        }
    }
    if (tb) {
        select_lanes_tomb_kernel<<<dim3(rows, lanes), sel_threads, sizeof(sel_smem), st>>>(k, tl);
    } else {
        select_lanes_kernel<<<dim3(rows, lanes), sel_threads, sizeof(sel_smem), st>>>(k);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool fast_math_oracle(int32_t op, const float * x, const float * y, float * out, int32_t n, void * stream) {
    if (op < 0 || op > 4 || x == nullptr || y == nullptr || out == nullptr || n < 1 || stream == nullptr) {
        return false;
    }
    oracle_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(op, x, y, out, n);
    return cudaPeekAtLastError() == cudaSuccess;
}

} // namespace fn::qsa

// ---- PB1: the index over prompt rows (qsa_prompt.h) ----
// New kernels only: the decode kernels above are unchanged; the prompt scorer repeats their per-row arithmetic
// (norm_rope, the heads' sum in order, select_key, the tile lists) with its products on tensor cores (PB3), and the
// selection is select_kernel.

namespace fn::qsa {
namespace {

// a warp a new cell: its 128 raw keys rounded to BF16 at cell pos0 + i (summary_update_kernel's store)
__global__ void __launch_bounds__(128) prompt_keys_kernel(int32_t       rows,
                                                          int32_t       pos0,
                                                          const float * ik,
                                                          uint16_t *    keys) {
    const int32_t lane = threadIdx.x & 31;
    const int32_t i    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= rows) {
        return;
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        keys[(static_cast<int64_t>(pos0) + i) * head_dim + m * 32 + lane] =
            bf16_rn(ik[int64_t(i) * head_dim + m * 32 + lane]);
    }
}

// a warp a query vector v = 4 row + head, at rotary position rope0 + row (MUP1: the row's cell plus the slot's
// offset; score_kernel's query preparation; VIS1: the row's planes [rows][4] when set, IMROPE's plane a pair), then
// (PB3) its
// FP16 copy for the tensor scorer: scaled by the power of two that brings its largest magnitude into [2^14, 2^15)
// (fn::tc::range_exp), rounded once; qs[v] the scale's inverse
__global__ void __launch_bounds__(256) prompt_queries_kernel(int32_t       rows,
                                                             int32_t       rope0,
                                                             const float * iq,
                                                             const float * q_norm,
                                                             rope_params   rope,
                                                             uint16_t *    q16,
                                                             float *       qs,
                                                             const int32_t * planes) {
    const int lane = threadIdx.x & 31;
    const int v    = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (v >= rows * n_idx_head) {
        return;
    }
    float x[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        x[m] = iq[int64_t(v) * head_dim + m * 32 + lane];
    }
    norm_rope(x, q_norm, fn::rms_eps, head_dim, prompt_rope_pos(planes, rope0, v / n_idx_head, lane), rope, lane);
    const int32_t e = fn::tc::range_exp(
        fn::tc::warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])))));
    const float sc = fn::tc::pow2(e);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        q16[int64_t(v) * head_dim + m * 32 + lane] = __half_as_ushort(__float2half_rn(x[m] * sc));
    }
    if (lane == 0) {
        qs[v] = fn::tc::pow2(-e);
    }
}

// ---- PB3: the prompt scorer on tensor cores (Amendment 2: FP16 operands, F32 accumulation) ----
// A CTA: 32 slab rows (row group blockIdx.x) and up to sc_tpc consecutive 32-block tiles (blockIdx.y). Warp w owns rows
// 4 w .. 4 w + 3 of the group, all four heads: its 16 query vectors (m = 4 row + head) are the A operand, held in
// registers for the whole K = 128 (m8n8k4: a lane holds row 8 (qp & 1) + ra of its quadpair, 4 values a k-step). Each
// tile's 32 summaries are read once (the tiled F32 layout: chunk c of block b at [c][b]), each block scaled by the
// power of two that brings its largest magnitude into [2^14, 2^15), rounded once to FP16 into shared memory as
// [block][dim] (B .col: a lane reads its column's 8 values of two k-steps, one LDS.128). S = Q K^T per head, then the
// F32 epilogue: dot = acc x qs x ks, the heads' relu sum in prompt_score_kernel's order (h0 + h1, + h2, + h3; a lane
// holds heads (lane & 1) and (lane & 1) + 2 of its row, the pair lane ^ 1 the other two), the key, and the tile's best
// two by (key, then the lower block) over the 8 lanes that hold the row. Rows that take every block, and tiles past a
// row's visibility, write nothing (select reads neither), as before.
constexpr int32_t sc_tpc    = 8;    // tiles a CTA
constexpr int32_t sc_rows   = 32;   // slab rows a CTA
constexpr int32_t sc_stride = 136;  // halves a shared block row (128 + 8: 272 bytes, LDS.128 aligned)

__device__ __forceinline__ bool sc_better(uint32_t a, uint32_t ia, uint32_t b, uint32_t ib) {
    return a > b || (a == b && ia < ib);
}

// (k1, i1) >= (k2, i2) a lane's best two; merge the candidate (k, i)
__device__ __forceinline__ void sc_push(uint32_t & k1, uint32_t & i1, uint32_t & k2, uint32_t & i2, uint32_t k, uint32_t i) {
    if (sc_better(k, i, k1, i1)) {
        k2 = k1;
        i2 = i1;
        k1 = k;
        i1 = i;
    } else if (sc_better(k, i, k2, i2)) {
        k2 = k;
        i2 = i;
    }
}

__device__ __forceinline__ void sc_merge(uint32_t & k1, uint32_t & i1, uint32_t & k2, uint32_t & i2, int off) {
    const uint32_t pk1 = __shfl_xor_sync(0xffffffffu, k1, off), pi1 = __shfl_xor_sync(0xffffffffu, i1, off);
    const uint32_t pk2 = __shfl_xor_sync(0xffffffffu, k2, off), pi2 = __shfl_xor_sync(0xffffffffu, i2, off);
    sc_push(k1, i1, k2, i2, pk1, pi1);
    sc_push(k1, i1, k2, i2, pk2, pi2);
}

#ifdef FNFL_HIP
__global__ void __launch_bounds__(256, 1) prompt_score_tc_kernel(int32_t          rows,
#else
__global__ void __launch_bounds__(256, 2) prompt_score_tc_kernel(int32_t          rows,
#endif
                                                                 int32_t          pos0,
                                                                 int32_t          tiles,
                                                                 int32_t          stride_blocks,
                                                                 int32_t          stride_tiles,
                                                                 const uint4 *    summaries,
                                                                 const uint16_t * q16,
                                                                 const float *    qs,
                                                                 uint32_t *       keys,
                                                                 uint32_t *       best1,
                                                                 uint32_t *       best2,
                                                                 uint16_t *       lanes) {
    __shared__ __align__(16) uint16_t kh[tile_blocks * sc_stride];
    __shared__ float                  bmax[8][tile_blocks];
    __shared__ float                  ks[tile_blocks];
    const int32_t tid = static_cast<int32_t>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int32_t qp = (lane >> 2) & 3;
    const int32_t ra = (lane & 3) | ((lane >> 2) & 4);  // the lane's A row / B column in its quadpair's 8
    const int32_t r_grp = blockIdx.x * sc_rows;
    const int32_t t0 = blockIdx.y * sc_tpc, t1 = min(tiles, t0 + sc_tpc);
    // the A operand: vector m_a = 8 (qp & 1) + ra of the warp's 16 (zero past the slab's rows)
    const int32_t m_a   = 8 * (qp & 1) + ra;
    const int32_t row_a = r_grp + 4 * warp + (m_a >> 2);
    uint4         af[16];
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        af[j] = row_a < rows ? __ldg(reinterpret_cast<const uint4 *>(
                                   q16 + (int64_t(row_a) * n_idx_head + (m_a & 3)) * head_dim + 8 * j)) :
                               make_uint4(0u, 0u, 0u, 0u);
    }
    // the epilogue's rows: vectors 8 (qp & 1) + lr + 2 rh, so heads (lane & 1) + 2 rh of row rsub
    const int32_t lr    = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int32_t rsub  = 2 * (qp & 1) + ((lane >> 4) & 1);
    const int32_t row   = r_grp + 4 * warp + rsub;
    const int32_t cc    = 2 * ((lane >> 1) & 1);
    const int32_t n_vis = (pos0 + row + 1) / ratio;
    float         qsc[2];
#pragma unroll
    for (int32_t rh = 0; rh < 2; ++rh) {
        const int32_t m = 8 * (qp & 1) + lr + 2 * rh;
        qsc[rh]         = row < rows ? qs[(int64_t(r_grp) + 4 * warp) * n_idx_head + m] : 0.0f;
    }
    const bool    row_on = row < rows && n_vis > top_blocks;
    // the staging role: block lb = lane of the tile, chunks 4 warp .. 4 warp + 3 (dims 16 warp .. + 15)
    float4        st[4];
    const auto    fetch = [&](int32_t tile) {
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            const uint4 u = __ldcs(summaries + int64_t(tile) * tile_u4 + (4 * warp + i) * chunk_u4 + lane);
            st[i]         = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z),
                                        __uint_as_float(u.w));
        }
    };
    if (t0 < t1) {
        fetch(t0);
    }
    for (int32_t tile = t0; tile < t1; ++tile) {
        float m = 0.0f;
#pragma unroll
        for (int32_t i = 0; i < 4; ++i) {
            m = fmaxf(m, fmaxf(fmaxf(fabsf(st[i].x), fabsf(st[i].y)), fmaxf(fabsf(st[i].z), fabsf(st[i].w))));
        }
        bmax[warp][lane] = m;
        __syncthreads();  // also: every warp's products of the previous tile are done with kh and ks
        float bm = bmax[0][lane];
#pragma unroll
        for (int32_t w = 1; w < 8; ++w) {
            bm = fmaxf(bm, bmax[w][lane]);
        }
        const int32_t e  = fn::tc::range_exp(bm);
        const float   sc = fn::tc::pow2(e);
        uint4         h[2];
        h[0] = make_uint4(fn::tc::pack2(st[0].x * sc, st[0].y * sc), fn::tc::pack2(st[0].z * sc, st[0].w * sc),
                          fn::tc::pack2(st[1].x * sc, st[1].y * sc), fn::tc::pack2(st[1].z * sc, st[1].w * sc));
        h[1] = make_uint4(fn::tc::pack2(st[2].x * sc, st[2].y * sc), fn::tc::pack2(st[2].z * sc, st[2].w * sc),
                          fn::tc::pack2(st[3].x * sc, st[3].y * sc), fn::tc::pack2(st[3].z * sc, st[3].w * sc));
        *reinterpret_cast<uint4 *>(kh + lane * sc_stride + 16 * warp)     = h[0];
        *reinterpret_cast<uint4 *>(kh + lane * sc_stride + 16 * warp + 8) = h[1];
        if (warp == 0) {
            ks[lane] = fn::tc::pow2(-e);
        }
        __syncthreads();
        if (tile + 1 < t1) {
            fetch(tile + 1);  // in flight under the products
        }
        float acc[2][8];
#pragma unroll
        for (int32_t ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int32_t i = 0; i < 8; ++i) {
                acc[ni][i] = 0.0f;
            }
        }
#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {  // k-steps 2 j, 2 j + 1
#ifdef FNFL_HIP
            const auto a0 = fnfl_hip_mma884_aprep(af[j].x, af[j].y);
            const auto a1 = fnfl_hip_mma884_aprep(af[j].z, af[j].w);
#endif
#pragma unroll
            for (int32_t ni = 0; ni < 2; ++ni) {
                const uint4 bf = *reinterpret_cast<const uint4 *>(kh + (16 * ni + 8 * (qp >> 1) + ra) * sc_stride + 8 * j);
#ifdef FNFL_HIP
                fnfl_hip_mma884_with_a(acc[ni], a0, bf.x, bf.y);
                fnfl_hip_mma884_with_a(acc[ni], a1, bf.z, bf.w);
#else
                fn::tc::detail::mma884(acc[ni], af[j].x, af[j].y, bf.x, bf.y);
                fn::tc::detail::mma884(acc[ni], af[j].z, af[j].w, bf.z, bf.w);
#endif
            }
        }
        // the epilogue: columns 16 ni + 8 (qp >> 1) + cc + {0, 1, 4, 5}
        const bool on = row_on && tile * tile_blocks < n_vis;
        uint32_t   k1 = 0u, i1 = 0xffu, k2 = 0u, i2 = 0xffu;
#pragma unroll
        for (int32_t ni = 0; ni < 2; ++ni) {
#pragma unroll
            for (int32_t c = 0; c < 4; ++c) {
                const int32_t i   = (c & 1) | ((c & 2) << 1);  // accumulators 0, 1, 4, 5 (rh 0); + 2: rh 1
                const int32_t col = 16 * ni + 8 * (qp >> 1) + cc + i;
                const float   kb  = ks[col];
                const float   r0  = relu((acc[ni][i] * qsc[0]) * kb);
                const float   r2  = relu((acc[ni][i + 2] * qsc[1]) * kb);
                const float   p0  = __shfl_xor_sync(0xffffffffu, r0, 1);
                const float   p2  = __shfl_xor_sync(0xffffffffu, r2, 1);
                const float   s   = (lane & 1) ? ((p0 + r0) + p2) + r2 : ((r0 + p0) + r2) + p2;
                const int32_t b   = tile * tile_blocks + col;
                const uint32_t key = b < n_vis ? select_key(s) : 0u;
#ifdef FNFL_HIP
                // Under -ffast-math, Clang can reassociate the even/odd lane branches of `s` differently by 1 ULP;
                // always store `keys[b]` from the even lane so `keys[b]` is bitwise identical to `best1`/`best2`.
                if (on && (lane & 1) == 0) {
                    keys[static_cast<int64_t>(row) * stride_blocks + b] = key;
                }
#else
                if (on && (lane & 1) == ni) {
                    keys[static_cast<int64_t>(row) * stride_blocks + b] = key;
                }
#endif
                sc_push(k1, i1, k2, i2, key == 0u ? 0u : key, key == 0u ? 0xffu : static_cast<uint32_t>(col));
            }
        }
        // the row's 32 blocks sit in the 8 lanes that differ in bits 0, 1 and 3 (bit 0: the same values)
        sc_merge(k1, i1, k2, i2, 2);
        sc_merge(k1, i1, k2, i2, 8);
        if (on && (lane & 11) == 0) {
            best1[static_cast<int64_t>(row) * stride_tiles + tile] = k1;
            best2[static_cast<int64_t>(row) * stride_tiles + tile] = k2;
            lanes[static_cast<int64_t>(row) * stride_tiles + tile] =
                static_cast<uint16_t>((k1 != 0u ? i1 : 0xffu) | ((k2 != 0u ? i2 : 0xffu) << 8));
        }
    }
}

__global__ void set_int_kernel(int32_t * p, int32_t v) {
    *p = v;
}

std::atomic<uint32_t> prompt_select_smem{ 0u };

}  // namespace

size_t prompt_ws_bytes(int32_t cap_cells) {
    const int32_t st = stride_tiles_of(cap_cells);
    const int32_t sb = st * tile_blocks;
    const size_t rt = static_cast<size_t>(prompt_slab) * st;
    const size_t fw = rt * 4 + (words_in_smem ? 0 : rt * 4);
    return static_cast<size_t>(prompt_slab) * sb * 4 + rt * 4 * 2 + rt * 2 + fw +
           static_cast<size_t>(prompt_slab) * n_idx_head * head_dim * 2 + static_cast<size_t>(prompt_slab) * n_idx_head * 4 +
           256 + static_cast<size_t>(prompt_slab) * n_stats * 4 + 256;
}

prompt_ws prompt_carve(void * base, int32_t cap_cells) {
    const int32_t st = stride_tiles_of(cap_cells);
    const int32_t sb = st * tile_blocks;
    uint8_t *    p  = static_cast<uint8_t *>(base);
    const size_t rt = static_cast<size_t>(prompt_slab) * st;
    prompt_ws    w;
    w.stride_blocks = sb;
    w.stride_tiles  = st;
    w.keys = reinterpret_cast<uint32_t *>(p);
    p += static_cast<size_t>(prompt_slab) * sb * 4;
    w.best1 = reinterpret_cast<uint32_t *>(p);
    p += rt * 4;
    w.best2 = reinterpret_cast<uint32_t *>(p);
    p += rt * 4;
    w.lanes = reinterpret_cast<uint16_t *>(p);
    p += rt * 2;
    w.fails = reinterpret_cast<uint32_t *>(p);
    p += rt * 4;
    if constexpr (!words_in_smem) {
        w.words = reinterpret_cast<uint32_t *>(p);
        p += rt * 4;
    }
    w.q16 = reinterpret_cast<uint16_t *>(p);
    p += static_cast<size_t>(prompt_slab) * n_idx_head * head_dim * 2;
    w.qs = reinterpret_cast<float *>(p);
    p += static_cast<size_t>(prompt_slab) * n_idx_head * 4;
    w.depth = reinterpret_cast<int32_t *>(p);
    p += 256;
    w.stats = reinterpret_cast<uint32_t *>(p);
    p += static_cast<size_t>(prompt_slab) * n_stats * 4;
    w.error = reinterpret_cast<uint32_t *>(p);
    return w;
}

bool qsp_keys(int32_t rows, int32_t pos0, const float * ik, uint16_t * keys, int32_t max_cells, void * stream) {
    if (rows < 1 || rows > prompt_max_rows || pos0 < 0 || pos0 + rows > max_cells || max_cells > fn::qsa::max_cells ||
        ik == nullptr || keys == nullptr || stream == nullptr) {
        return false;
    }
    prompt_keys_kernel<<<(rows + 3) / 4, 128, 0, static_cast<cudaStream_t>(stream)>>>(rows, pos0, ik, keys);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool qsp_select(const qsp_index_args & a, void * stream) {
    if (a.rows < 1 || a.rows > prompt_max_rows || a.pos0 < 0 || a.pos0 + a.rows > a.max_cells ||
        a.max_cells > max_cells || stream == nullptr || a.summaries == nullptr || a.iq == nullptr ||
        a.q_norm == nullptr || a.body == nullptr || a.offsets == nullptr || a.ws.keys == nullptr ||
        a.ws.fails == nullptr || (!words_in_smem && a.ws.words == nullptr) || a.ws.stride_tiles <= 0 ||
        a.ws.stride_tiles > max_tiles || a.ws.stride_tiles % tiles_per_thread != 0 ||
        a.ws.stride_blocks != a.ws.stride_tiles * tile_blocks || a.max_cells > a.ws.stride_blocks * ratio ||
        !aligned16(a.summaries) || !aligned16(a.body)) {
        return false;
    }
    cudaStream_t st  = static_cast<cudaStream_t>(stream);
    int          dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return false;
    }
    if constexpr (sel_opt_in) {
        if ((prompt_select_smem.load(std::memory_order_acquire) >> dev & 1u) == 0u) {
            if (cudaFuncSetAttribute(select_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(sizeof(sel_smem))) != cudaSuccess) {
                return false;
            }
            prompt_select_smem.fetch_or(1u << dev, std::memory_order_release);
        }
    }
    for (int32_t s = 0; s * prompt_slab < a.rows; ++s) {
        const int32_t r0 = s * prompt_slab, n = std::min(prompt_slab, a.rows - r0), pos = a.pos0 + r0;
        const int32_t tiles = ((pos + n) / ratio + tile_blocks - 1) / tile_blocks;
        prompt_queries_kernel<<<(n * n_idx_head + 7) / 8, 256, 0, st>>>(
            n, pos + a.rope_off, a.iq + int64_t(r0) * n_idx_head * head_dim, a.q_norm, a.rope, a.ws.q16, a.ws.qs,
            a.planes != nullptr ? a.planes + int64_t(r0) * 4 : nullptr);
        if ((pos + n) / ratio > top_blocks && tiles > 0) {
            const dim3 grid((n + sc_rows - 1) / sc_rows, (tiles + sc_tpc - 1) / sc_tpc);
            prompt_score_tc_kernel<<<grid, 256, 0, st>>>(n, pos, tiles, a.ws.stride_blocks, a.ws.stride_tiles,
                                                         reinterpret_cast<const uint4 *>(a.summaries), a.ws.q16,
                                                         a.ws.qs, a.ws.keys, a.ws.best1, a.ws.best2, a.ws.lanes);
        }
        set_int_kernel<<<1, 1, 0, st>>>(a.ws.depth + s, pos);
        const select_kargs k = { a.ws.keys,
                                 a.ws.best1,
                                 a.ws.best2,
                                 a.ws.lanes,
                                 a.ws.fails,
                                 a.ws.words,
                                 a.ws.error,
                                 a.ws.stats,
                                 a.body + int64_t(s) * prompt_slab_words,
                                 a.offsets + s * (prompt_slab + 1),
                                 a.ws.depth + s,
                                 a.max_cells,
                                 n,
                                 a.ws.stride_blocks,
                                 a.ws.stride_tiles };
        select_kernel<<<n, sel_threads, sizeof(sel_smem), st>>>(k);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

}  // namespace fn::qsa
