#pragma once

// Internal shared descriptors and per-variant kernel dispatchers for fn/kernels/dense (split across TUs so
// template instantiations compile in parallel).
#include "fn/kernels/dense/dense.h"
#include "fn/kernels/dense/dense_dec.cuh"
#include "fn/kernels/dense/dense_steps.h"
#include "fn/xchg/xchg.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fn::dense::detail {

constexpr int32_t n_sm = dense_n_sm; // one block per SM (72 on V100) or CU (80 on RDNA2 HIP)
constexpr int32_t n_threads = 512; // 16 warps an SM
constexpr int32_t n_warps = n_threads / 32;
constexpr int32_t n_grid_warps = n_sm * n_warps;
constexpr int32_t tile_bf = 4;    // rows of a BF16 or F32 tile (32 lanes a row)
constexpr int32_t part_slot = 32; // floats a unit's partial sums take: [8 rows][4 B]
constexpr int32_t part4_slot = part_slot; // DF2: a unit's rows 4..7 partial sums: [8 rows][4]
constexpr int32_t iq3s_grid_bytes = 2048;
constexpr float route_floor = 6.103515625e-5f; // the weights' sum is clamped below at F16's smallest normal (ggml)

constexpr int32_t route_cand = 64; // candidates a row ranks; a row with more takes the narrower pass
constexpr int32_t route_experts_max = route_experts_draft > route_experts ? route_experts_draft : route_experts;
constexpr int32_t route_row_bytes = route_experts_max * 4 + route_cand * 8; // a row's e values, then its candidates
constexpr int32_t q8f_block = 34;
constexpr int32_t max_k_b5 = 3072;

inline int32_t n_steps(int32_t k) {
    return (k + step_k - 1) / step_k;
}

inline size_t route_smem(int32_t rows) {
    return size_t(rows) * route_row_bytes;
}

// TTTS6: the formats an instance compiles: all (the shared kernels), Q8_0 only, or Q8_0 and BF16 (UD-Q4_K_XL's sites,
// product_args::q8). A format outside the set has no code in the instance; the paths it keeps are the shared ones.
enum class fset : int32_t { all, q8, q8_bf16 };

template <fset S> __host__ __device__ constexpr bool has_fmt(fmt f) {
    return S == fset::all || f == fmt::q8_0 || (S == fset::q8_bf16 && f == fmt::bf16);
}

// TTTS6 item 2: the instances other than fset::all stage only block b's K steps [lo[b], hi[b]) (dense.h stage_steps)
static_assert(sizeof(stage_steps::lo) == n_sm && sizeof(stage_steps::hi) == n_sm, "stage_steps: a byte a block");
constexpr int32_t runs_step = step_k / 32;  // staged runs of 32 values a step

struct mat_desc {
    const uint8_t * w;
    float * out;
    const float * scale;
    int32_t m, f, e, pair, split;
    int32_t tiles;     // row tiles
    int32_t unit_base; // first unit
    int32_t steps;     // steps of a row (the last may be partial)
    int32_t sp;        // steps a K part
    int32_t part_off;  // floats into the partials (SP2: row 4's at part_off / 4 into L.part4)
    int32_t cnt_off;   // counters (glu_up: its gate's)
};

struct launch_desc {
    mat_desc mats[max_mats];
    int32_t n_mats, k, n_units;
    int32_t need_xq, need_grid, need_kv;
    const int8_t * xc;
    const float2 * xs;
    const float * xf;
    const uint8_t * grids;
    int8_t * glu_codes;
    float * glu_scales;
    float * glu_f32;
    float * part;
    uint32_t * cnt;
    // the router: its two matrices, the blocks' arrival counter (after the others), the outputs
    int32_t route_logits, route_gate;
    uint32_t * route_cnt;
    int32_t * ids;
    float * wts;
    float * sg;
    int32_t smem_route; // byte offset of the route epilogue's shared memory
    // the GDN convolution epilogue (epi conv_silu): taps, history (fn::gdn layouts) and the committed slot (SR1)
    const float * conv_w;
    float * conv_hist;
    const uint32_t * conv_cur;
    // HC3: X-HMIX's acquire (dense.h); hmix null: none
    const float * hmix;
    uint32_t * err;
    int32_t hmix_peer, need_xf;
    float * part4; // SP2: row 4's partials (B = 5 launches; work_layout::part4_floats), last so the fields above keep
                   // their places
    int32_t route_norm_k; // Eq. 4: the router's weights over the top route_norm_k mass (dense.h; 0: plain)
    uint32_t * peer;      // fused lone X-A peer half send (null: none)
    int32_t peer_half;
};


struct joint_desc {
    launch_desc L; // the matrices; activations, outputs and per-row buffers of row 0, rows contiguous; lane 0's X-HMIX
    int32_t lanes;
    int32_t hmix_lane;               // floats from lane u's X-HMIX slot to lane u + 1's
    float * hist[max_lanes];         // conv_silu: lane u's history
    const uint32_t * cur[max_lanes]; // and its committed slot's word
    float * out[max_lane_mats][max_lanes]; // joint_args::out: lane u's rows of matrix i (null: md.out's rows)
    const float * xf[max_lanes];           // joint_args::x_f32: lane u's F32 activation rows (null: L.xf's rows)
    uint32_t * peer;                       // joint_args::peer (FMS2 item 6): matrix 0's peer half, or null
    int32_t peer_half;
    uint32_t * x16_err; // joint_args::x16_err (FMS2 item 7): non-null, the send is 16-bit
    uint32_t * rtc_cnt; // FMS5 (joint_args::router_tc): the row groups' arrival counters, or null
    float * rtc_part;   // and the slices' partial sums [slice][rtc_cols][rtc_row_slots]
};
static_assert(fn::xchg::words_half % tile_q == 0 && fn::xchg::words_half % tile_bf == 0,
              "a tile's rows lie in one half");

constexpr int32_t joint_slot = tile_q * max_joint_rows; // floats a unit's partial sums take

constexpr int32_t rtc_k = fn::n_embd;                                      // the target's hidden size
constexpr int32_t rtc_slices = 8;                                          // K slices
constexpr int32_t rtc_slice = rtc_k / rtc_slices;                          // 256
constexpr int32_t rtc_half = rtc_slice / 2;                                // a warp's K (128)
constexpr int32_t rtc_groups = route_experts / 64 + 1;                     // row groups (5)
constexpr int32_t rtc_blocks = rtc_groups * rtc_slices;                    // 40 blocks
constexpr int32_t rtc_cols = 24;                                           // activation rows padded to 8s at U = 4
constexpr int32_t rtc_row_slots = rtc_groups * 64;                         // partial rows: 256 logits, the gate's 64
constexpr int32_t rtc_part_floats = rtc_slices * rtc_cols * rtc_row_slots;
constexpr int32_t rtc_cnt_words = 16;
constexpr int32_t rtc_hi_bytes = rtc_slice * 2;                            // a staged row's hi halves: 512
constexpr int32_t rtc_stage = 2 * rtc_hi_bytes + 32; // a staged row: hi, lo, 32 bytes so a step's reads miss no bank
#ifdef FNFL_PASCAL
// Pascal: 30 SMs, fewer than the router's 40 blocks. Its blocks wait on nothing of each other (the row groups' and the
// router's last-arriver counters; X-HMIX's poll waits on the peer card's writes), so the blocks past the SMs run as
// blocks retire: the outputs are the same, only the one-wave timing is lost
static_assert(route_experts == (rtc_groups - 1) * 64 && rtc_half % 32 == 0 && rtc_cols >= lane_rows * max_lanes &&
                  fn::xchg::words_hmix % rtc_slice == 0 && fn::xchg::hmix_layout::width == rtc_k,
              "the tensor-core router's layout");
#else
static_assert(rtc_blocks <= n_sm && route_experts == (rtc_groups - 1) * 64 &&
                  rtc_half % 32 == 0 && rtc_cols >= lane_rows * max_lanes && fn::xchg::words_hmix % rtc_slice == 0 &&
                  fn::xchg::hmix_layout::width == rtc_k,
              "the tensor-core router's layout");
#endif


bool reject(const char * why, int32_t i);

// Per-TU kernel launch dispatchers
bool launch_prod_lo(int32_t rows, launch_desc & L, fset fs, const stage_steps * M, cudaStream_t st);
bool launch_prod_hi(int32_t rows, launch_desc & L, fset fs, const stage_steps * M, cudaStream_t st);
bool launch_prod_gated(const launch_desc & L, fset fs, const int32_t * gate, int32_t at, const stage_steps * M,
                       size_t smem, cudaStream_t st);

bool launch_joint_u2(const joint_desc & J, int32_t rows, bool f16, fset fs, const stage_steps * M, cudaStream_t st);
bool launch_joint_u3_lo(const joint_desc & J, int32_t rows, bool f16, fset fs, const stage_steps * M, cudaStream_t st);
bool launch_joint_u3_hi(const joint_desc & J, int32_t rows, bool f16, fset fs, const stage_steps * M, cudaStream_t st);
bool launch_joint_u4_lo(const joint_desc & J, int32_t rows, bool f16, fset fs, const stage_steps * M, cudaStream_t st);
bool launch_joint_u4_hi_i(const joint_desc & J, int32_t rows, fset fs, const stage_steps * M, cudaStream_t st);
bool launch_joint_u4_hi_f(const joint_desc & J, int32_t rows, fset fs, const stage_steps * M, cudaStream_t st);

bool launch_router_tc_dispatch(int32_t lanes, int32_t rows, const joint_desc & J, cudaStream_t st);
bool launch_joint_q8f_dispatch(int32_t lanes, int32_t rows, const joint_desc & J, cudaStream_t st);

} // namespace fn::dense::detail
