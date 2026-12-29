// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "fn/nemochonk/nemochonk.h"
#include "fn/nemochonk/nemochonk_iq_moe.cuh"
#include "fn/nemochonk/nemochonk_kernels.cuh"
#include "fn/nemochonk/nemochonk_prefill.cuh"
#include "fn/nemochonk/nemochonk_mtp.cuh"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/quant/decode.h"
#include "fn/runtime/expert_policy.h"
#include "fn/runtime/graph_launch.h"
#include "fn/runtime/mem_admission.h"
#include <cublas_v2.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fn::nemochonk {

namespace {

// ---- Allocation-failure tracking -------------------------------------------------------------------
// CardContext::alloc() used to return nullptr silently on cudaMalloc failure, so an oversized max_ctx
// loaded "successfully", ran kernels on null buffers and produced <unk> garbage. Record failures here
// and make load()/load_mtp() fail with a clear message instead.
struct AllocFailState {
    int    count = 0;
    int    dev = -1;
    size_t bytes = 0;
    size_t free_b = 0;
    size_t total_b = 0;
    bool   is_host = false;
    bool   is_host_map = false;
};
AllocFailState g_alloc_fail;

void note_alloc_failure(size_t bytes) {
    cudaError_t sticky = cudaGetLastError(); // clear the sticky error
    (void) sticky;
    if (g_alloc_fail.count++ == 0) {
        cudaGetDevice(&g_alloc_fail.dev);
        g_alloc_fail.bytes = bytes;
        cudaMemGetInfo(&g_alloc_fail.free_b, &g_alloc_fail.total_b);
        g_alloc_fail.is_host = false;
        g_alloc_fail.is_host_map = false;
    }
}

void note_host_alloc_failure(size_t bytes, bool is_map_err) {
    cudaError_t sticky = cudaGetLastError(); // clear the sticky error
    (void) sticky;
    if (g_alloc_fail.count++ == 0) {
        cudaGetDevice(&g_alloc_fail.dev);
        g_alloc_fail.bytes = bytes;
        g_alloc_fail.free_b = 0;
        g_alloc_fail.total_b = 0;
        g_alloc_fail.is_host = true;
        g_alloc_fail.is_host_map = is_map_err;
    }
}

bool check_alloc_failures(const char * what, int max_ctx, std::string & err) {
    if (g_alloc_fail.count == 0) return true;
    char buf[640];
    if (g_alloc_fail.is_host) {
        std::snprintf(buf, sizeof(buf),
                      "%s failed: %s for pinned/mapped host memory (%zu bytes on GPU device %d; %d allocation(s) failed). "
                      "Check available host RAM, RLIMIT_MEMLOCK, and on ROCm amdgpu.gttsize / ttm.pages_limit.",
                      what,
                      g_alloc_fail.is_host_map ? "failed to map pinned host pointer onto GPU" : "out of pinned/GTT host memory",
                      g_alloc_fail.bytes, g_alloc_fail.dev, g_alloc_fail.count);
    } else {
        std::snprintf(buf, sizeof(buf),
                      "%s failed: out of GPU memory for max_ctx=%d (first failed GPU allocation: %zu bytes on GPU device %d, "
                      "%.2f GiB free of %.2f GiB; %d allocation(s) failed). Reduce max_ctx or offload the KV cache with --kv-gpu.",
                      what, max_ctx, g_alloc_fail.bytes, g_alloc_fail.dev,
                      g_alloc_fail.free_b / 1073741824.0, g_alloc_fail.total_b / 1073741824.0, g_alloc_fail.count);
    }
    err = buf;
    std::fprintf(stderr, "[nemochonk] %s\n", err.c_str());
    return false;
}

#ifdef FNFL_HIP
bool check_hip_gtt_budget(const int devs[2], int n_cards, size_t need_bytes, std::string & err) {
    for (int r = 0; r < n_cards; ++r) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, devs[r]) != hipSuccess) continue;
        char p_tot[128], p_used[128];
        std::snprintf(p_tot,  sizeof(p_tot),  "/sys/bus/pci/devices/%04x:%02x:%02x.0/mem_info_gtt_total",
                      prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        std::snprintf(p_used, sizeof(p_used), "/sys/bus/pci/devices/%04x:%02x:%02x.0/mem_info_gtt_used",
                      prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        FILE * ft = std::fopen(p_tot, "r");
        FILE * fu = std::fopen(p_used, "r");
        unsigned long long gtt_tot = 0, gtt_used = 0;
        const bool ok = ft && fu && (std::fscanf(ft, "%llu", &gtt_tot) == 1) && (std::fscanf(fu, "%llu", &gtt_used) == 1);
        if (ft) std::fclose(ft);
        if (fu) std::fclose(fu);
        if (!ok || gtt_tot == 0) continue;
        const size_t gtt_free = (gtt_tot > gtt_used) ? (size_t)(gtt_tot - gtt_used) : 0u;
        if (need_bytes > gtt_free) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "engine load preflight failed: mapped host buffers require %.2f GiB of ROCm GTT "
                          "on GPU %d, but only %.2f GiB of %.2f GiB GTT is free. Increase amdgpu.gttsize / "
                          "ttm.pages_limit or free existing GPU/GTT allocations.",
                          need_bytes / 1073741824.0, devs[r],
                          gtt_free / 1073741824.0, gtt_tot / 1073741824.0);
            err = buf;
            std::fprintf(stderr, "[nemochonk] %s\n", err.c_str());
            return false;
        }
    }
    return true;
}
#endif

bool query_effective_vram(const int devs[2], int n_cards, int32_t device_cap_mib, size_t & min_free_b, size_t & min_total_b, std::string & err) {
    min_free_b = SIZE_MAX;
    min_total_b = SIZE_MAX;
    const bool has_cap = (device_cap_mib > 0);
    const size_t cap_b = has_cap ? ((size_t) device_cap_mib << 20) : 0u;
    for (int r = 0; r < n_cards; ++r) {
        size_t free_b = 0, total_b = 0;
        cudaError_t e = cudaSetDevice(devs[r]);
        if (e == cudaSuccess) e = cudaMemGetInfo(&free_b, &total_b);
        if (e != cudaSuccess) {
            err = std::string("CUDA error querying VRAM on device ") + std::to_string(devs[r]) + ": " + cudaGetErrorString(e);
            return false;
        }
        const size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0u;
        const size_t eff_free = has_cap ? ((cap_b > used_b) ? std::min(free_b, cap_b - used_b) : 0u) : free_b;
        const size_t eff_total = has_cap ? std::min(total_b, cap_b) : total_b;
        min_free_b = std::min(min_free_b, eff_free);
        min_total_b = std::min(min_total_b, eff_total);
    }
    return true;
}

#define ENGINE_CUDA_CHECK(call)                                                               \
    do {                                                                                      \
        cudaError_t _e = (call);                                                              \
        if (_e != cudaSuccess) {                                                              \
            err = std::string("CUDA error at ") + __FILE__ + ":" + std::to_string(__LINE__) + \
                  ": " + cudaGetErrorString(_e);                                              \
            return false;                                                                     \
        }                                                                                     \
    } while (0)


struct RepackedQ8_0 {
    uint4 * qs2 = nullptr;     // [n_blocks * 2] (32B per block, 16B aligned -> 2x LDG.128!)
    uint16_t * d = nullptr;    // [n_blocks]     (2B per block, ZERO extra VRAM!)
};

struct LayerWeights {
    LayerKind kind = LayerKind::GDP_ONLY;

    // Static HC (replicated on both cards, tiny F32)
    float * hc_attn_read = nullptr;
    float * hc_attn_write = nullptr;
    float * hc_attn_mix = nullptr;
    float * hc_ffn_read = nullptr;
    float * hc_ffn_write = nullptr;
    float * hc_ffn_mix = nullptr;
    float * hc_moe_read = nullptr;
    float * attn_norm = nullptr;
    float * ffn_norm = nullptr;
    float * ffn_pre_exp_norm = nullptr;
    float * ffn_routed_norm = nullptr;

    // Fused GDP input projection [9264, 3072] = Q(1536)+K(4608)+V(2304)+G(768)+alpha(12)+beta(36)
    RepackedQ8_0 gdp_w_qkvgab;
    RepackedQ8_0 gdp_wo;        // [3072, 768]
    float * gdp_conv_w = nullptr;        // [8448, 4]
    float * gdp_a = nullptr;             // [12]
    float * gdp_dt_b = nullptr;          // [12]
    float * gdp_norm = nullptr;          // [768]

    // Fused DSA input projection [2688, 3072] = Q(2048)+K(256)+V(256)+idx_k(128)
    RepackedQ8_0 mqa_w_qkvi;
    RepackedQ8_0 mqa_wo;        // [3072, 2048]
    RepackedQ8_0 idx_q_b;       // [512, 3072]
    float * idx_proj = nullptr;          // [4, 3072]
    float * idx_q_norm_w = nullptr;      // [3072]
    float * idx_q_norm_b = nullptr;      // [3072]
    float * idx_k_norm_w = nullptr;      // [128]
    float * idx_k_norm_b = nullptr;      // [128]

    // Dense FFN (TP=2 split: 6144/card)
    RepackedQ8_0 ffn_up;        // [6144, 3072]
    RepackedQ8_0 ffn_down;      // [3072, 6144]

    // LatentMoE (TP=2 split: F_exp_local=2048/card; shared expert 2048/card; FP16 router!)
    half * moe_gate_inp_f16 = nullptr;   // [512, 3072] FP16 (2x faster, -88 MB/card!)
    float * moe_exp_bias = nullptr;      // [512]
    RepackedQ8_0 moe_lat_down;  // [768, 3072]
    RepackedQ8_0 moe_lat_up;    // [3072, 768]
    ExpertFmt moe_up_fmt = ExpertFmt::MXFP4;
    ExpertFmt moe_dn_fmt = ExpertFmt::MXFP4;
    bool      moe_is_repacked_mxfp4 = true;
    size_t    moe_dn_off = 0;            // byte offset of down weights inside packed expert slab
    uint4 * moe_up_qs = nullptr;         // [512, 2048, 24] (contiguous MXFP4 resident path)
    uint8_t * moe_up_e = nullptr;        // [512, 2048, 24]
    uint4 * moe_dn_qs = nullptr;         // [512, 768, 64]
    uint8_t * moe_dn_e = nullptr;        // [512, 768, 64]
    const uint8_t * moe_raw_up = nullptr; // contiguous IQ2/IQ3/IQ4_XS/Q4_K/Q6_K resident path
    const uint8_t * moe_raw_dn = nullptr; // contiguous IQ2/IQ3/IQ4_XS/Q4_K/Q6_K resident path
    const uint8_t * const * moe_exp_ptrs = nullptr; // [512] per-expert device/mapped pointers (offload path)
    RepackedQ8_0 moe_sh_up;     // [2048, 3072]
    RepackedQ8_0 moe_sh_down;   // [3072, 2048]
};

struct LayerState {
    float * conv_state = nullptr;        // [8448, 3]
    float * ssm_state = nullptr;         // [12, 64, 128]
    half * k_cache = nullptr;            // [max_ctx, 256]
    half * v_cache = nullptr;            // [max_ctx, 256]
    half * idx_k_cache = nullptr;        // [max_ctx, 128]
};

struct MtpWeights {
    float * enorm = nullptr;
    float * hnorm = nullptr;
    float * shared_head_norm = nullptr;
    RepackedQ8_0 eh_proj;
    LayerWeights lw;
};

struct CardContext {
    struct SlotState {
        std::vector<LayerState> states;
        LayerState mtp_state;
        float * d_mtp_pending_h = nullptr;
        cudaGraph_t     graph_dense = nullptr;
        cudaGraphExec_t graph_exec_dense = nullptr;
        cudaGraph_t     graph_sparse = nullptr;
        cudaGraphExec_t graph_exec_sparse = nullptr;
        cudaGraph_t     graph_mtp_dense_tok = nullptr;
        cudaGraphExec_t graph_exec_mtp_dense_tok = nullptr;
        cudaGraph_t     graph_mtp_sparse_tok = nullptr;
        cudaGraphExec_t graph_exec_mtp_sparse_tok = nullptr;
        cudaGraph_t     graph_mtp_dense_kv = nullptr;
        cudaGraphExec_t graph_exec_mtp_dense_kv = nullptr;
        cudaGraph_t     graph_mtp_sparse_kv = nullptr;
        cudaGraphExec_t graph_exec_mtp_sparse_kv = nullptr;
        cudaGraph_t     graph_v4_dense = nullptr;
        cudaGraphExec_t graph_exec_v4_dense = nullptr;
        cudaGraph_t     graph_v4_sparse = nullptr;
        cudaGraphExec_t graph_exec_v4_sparse = nullptr;
    };

    int dev_id = 0;
    int rank = 0;
    cudaStream_t stream = nullptr;
    cudaStream_t stream_side = nullptr;   // allreduce-overlap: routed-expert chain
    cudaEvent_t ev_side_start = nullptr;
    cudaEvent_t ev_side_done = nullptr;

    BlockQ8_0 * tok_embd = nullptr;
    RepackedQ8_0 output_local;
    float * output_norm = nullptr;
    float * hc_head_read = nullptr;

    std::vector<LayerWeights> layers;
    std::vector<SlotState> slot_states;
    int active_slot = 0;
    SlotState & slot() { return slot_states[(size_t) active_slot]; }
    const SlotState & slot() const { return slot_states[(size_t) active_slot]; }
    SlotState & slot(int s) { return slot_states[(size_t) s]; }

    // Device step args for CUDA Graph capture: [0]=token_id, [1]=pos
    int32_t * d_step_args = nullptr;

    // Scratch buffers
    float * d_streams = nullptr;         // [3, 3072]
    float * d_cur = nullptr;             // [3072]
    float * d_shortcut = nullptr;        // [3072]
    // Contiguous fused MoE allreduce buffer [3840]: [0..768)=d_moe_lat_out, [768..3840)=d_sub_out
    float * d_moe_ar_buf = nullptr;
    float * d_moe_lat_out = nullptr;     // alias d_moe_ar_buf
    float * d_sub_out = nullptr;         // alias d_moe_ar_buf + 768

    // Contiguous fused GDP projection output [9264]: QKV(8448)+G(768)+alpha(12)+beta(36)
    float * d_gdp_proj = nullptr;
    float * d_mixed = nullptr;           // [8448]
    float * d_gdp_out = nullptr;         // [768]

    // Contiguous fused DSA projection output [2688]: Q(2048)+K(256)+V(256)+idx_k_raw(128)
    float * d_dsa_proj = nullptr;
    float * d_mqa_out = nullptr;         // [2048]
    float * d_idx_q_in = nullptr;        // [3072]
    float * d_idx_q = nullptr;           // [512]
    float * d_idx_k = nullptr;           // [128]
    float * d_idx_proj = nullptr;        // [4]
    float * d_idx_scores = nullptr;      // [max_ctx]
    uint32_t * d_topk_scratch = nullptr; // [INDEXER_TOPK_MBLK_SCRATCH_U32]
    float * d_splitkv_partial = nullptr; // [16 * (16 + 8*256)]
    int32_t * d_idx_top = nullptr;       // [2048]

    float * d_ffn_hid = nullptr;         // [6144]
    float * d_moe_logits = nullptr;      // [512]
    int32_t * d_moe_ids = nullptr;       // [10]
    float * d_moe_w = nullptr;           // [10]
    float * d_moe_lat = nullptr;         // [768]
    BlockQ8_1 * d_moe_qh = nullptr;      // [10, 64]
    float * d_moe_partials = nullptr;    // [10, 768]
    // Private routed-expert scratch for the allreduce-overlap side stream: the
    // DSA indexer projection reuses d_moe_ids/d_moe_w as scratch during attention.
    float * d_ov_logits = nullptr;
    int32_t * d_ov_ids = nullptr;
    float * d_ov_w = nullptr;
    float * d_ov_lat = nullptr;
    BlockQ8_1 * d_ov_qh = nullptr;
    float * d_ov_partials = nullptr;
    float * d_moe_sh_hid = nullptr;      // [2048]

    float * d_arg_bvals = nullptr;       // [512]
    int32_t * d_arg_bids = nullptr;      // [512]
    float * d_arg_val = nullptr;         // [1]
    int32_t * d_arg_id = nullptr;        // [1]
    float   * d_logits_half = nullptr;   // [n_vocab / 2] for stochastic sampling

    // 4-slot rotating A3 sentinel P2P receive ring (4 * 3840 words; 68 allreduces/tok -> 68 % 4 == 0!)
    uint32_t * d_p2p_ring = nullptr;
    uint32_t * d_p2p_greedy = nullptr;   // [2] words

    // Phase 3A: Batched Tensor-Core prefill handle & scratch (sized to runtime pf_max_b: 2048 resident / 512 offload)
    static constexpr int PF_MAX_B_DEFAULT = 2048;
    int pf_max_b = PF_MAX_B_DEFAULT;
    cublasHandle_t cublas = nullptr;
    cudaStream_t stream_pf_moe = nullptr; // low-priority side stream for prefill Attn/AR||MoE overlap
    cublasHandle_t cublas_pf_moe = nullptr;
    cudaEvent_t ev_pf_moe_start = nullptr;
    cudaEvent_t ev_pf_moe_done = nullptr;
    int32_t * d_pf_tokens = nullptr;      // [256]
    half * d_pf_w_f16 = nullptr;          // [9264 * 3072] (~57 MB reusable)
    half * d_pf_x_f16 = nullptr;          // [256 * 6144]
    half * d_pf_w_f16_moe = nullptr;      // [768 * 3072] (~4.7 MB for side-stream moe_lat_down)
    half * d_pf_x_f16_moe = nullptr;      // [PF_MAX_B * 3072] (~12.6 MB for side-stream shortcut)
    float * d_pf_ar_attn = nullptr;       // [PF_MAX_B * 3072] (~25.2 MB dedicated attn AR buf)
    float * d_pf_streams = nullptr;       // [256 * 3 * 3072]
    float * d_pf_cur = nullptr;           // [256 * 3072]
    float * d_pf_shortcut = nullptr;      // [256 * 3072]
    float * d_pf_ar_buf = nullptr;        // [256 * 3840] (lat[B,768] + sub[B,3072] contiguous!)
    float * d_pf_gdp_proj = nullptr;      // [256 * 9264]
    float * d_pf_mixed = nullptr;         // [256 * 8448]
    float * d_pf_gdp_out = nullptr;       // [256 * 768]
    float * d_pf_dsa_proj = nullptr;      // [256 * 2688]
    float * d_pf_mqa_out = nullptr;       // [256 * 2048]
    float * d_pf_idx_k = nullptr;         // [256 * 128]
    float * d_pf_idx_q_in = nullptr;      // [256 * 3072]
    float * d_pf_idx_q = nullptr;         // [256 * 512]
    float * d_pf_idx_proj = nullptr;      // [256 * 4]
    float * d_pf_ffn_hid = nullptr;       // [256 * 6144]
    float * d_pf_moe_logits = nullptr;    // [256 * 512]
    int32_t * d_pf_moe_ids = nullptr;     // [256 * 10]
    float * d_pf_moe_w = nullptr;         // [256 * 10]
    float * d_pf_moe_lat = nullptr;       // [256 * 768]
    BlockQ8_1 * d_pf_moe_qx = nullptr;    // [256 * 24]
    BlockQ8_1 * d_pf_moe_qh = nullptr;
    half      * d_pf_moe_h_f16 = nullptr;    // [256 * 10 * 64]
    int32_t * d_pf_exp_off = nullptr;     // [513]
    int32_t * d_pf_sort_tok = nullptr;    // [256 * 10]
    int32_t * d_pf_sort_slot = nullptr;   // [256 * 10]
    float   * d_pf_moe_partials = nullptr;// [256 * 10 * 768]
    float   * d_pf_idx_scores = nullptr;  // [256 * max_ctx]
    int32_t * d_pf_idx_topk = nullptr;    // [256 * 2048]
    float * d_pf_sort_w = nullptr;        // [256 * 10]
    int32_t * d_pf_act_exps = nullptr;    // [512]
    int32_t * d_pf_n_act = nullptr;       // [1]
    float * d_pf_sh_hid = nullptr;        // [256 * 2048]
    float * d_pf_p2p_stage = nullptr;     // [PF_MAX_B * 3840] slot 0
    float * d_pf_p2p_stage2 = nullptr;    // [PF_MAX_B * 3840] slot 1 (double-buffered P2P)
    half  * d_pf_p2p_send_f16 = nullptr;  // [PF_MAX_B * 3840] FP16 pack buffer for P2P
    uint32_t * d_pf_p2p_flag = nullptr;   // [1]

    // Phase 3B: MTP draft head (blk.40) + B=4 Verify buffers
    bool has_mtp = false;
    MtpWeights mtp;
    int32_t * d_mtp_args = nullptr;
    float   * d_mtp_h_in = nullptr;
    float   * d_mtp_eh = nullptr;
    float   * d_mtp_x = nullptr;
    float   * d_mtp_h_out = nullptr;
    float   * d_pf_mtp_eh = nullptr;
    float   * d_pf_mtp_x = nullptr;
    float   * d_pf_mtp_res = nullptr;

    int32_t   * d_v4_args = nullptr;
    BlockQ8_1 * d_v4_qx = nullptr;
    float     * d_v4_h_out = nullptr;
    float     * d_v4_arg_bvals = nullptr;
    int32_t   * d_v4_arg_bids = nullptr;
    float     * d_v4_arg_vals = nullptr;
    int32_t   * d_v4_arg_ids = nullptr;
    uint32_t  * d_v4_p2p_ring = nullptr;
    uint32_t  * d_v4_p2p_greedy = nullptr;
    std::vector<float *> v4_conv_snaps;
    std::vector<float *> v4_ssm_snaps;

    std::vector<void *> allocs;
    std::vector<void *> host_allocs;

    // Phase 2a/2b: Host-RAM expert offload + hot-VRAM expert slot pool + IQ lookup grids
    uint8_t * hot_exp_pool = nullptr;           // [hot_pool_bytes] in VRAM
    int       hot_n_slots  = 0;
    size_t    hot_pool_bytes = 0;
    NemochonkIqGrids iq_grids;                  // uploaded on demand when any MoE layer uses IQ/K-quants
    std::vector<uint8_t *> host_exp_slab;       // [n_moe_layers] host pointer to packed expert slab
    std::vector<uint8_t *> host_exp_dev_base;   // [n_moe_layers] GPU device-visible mapped pointer
    const uint8_t ** h_exp_ptrs_pinned = nullptr; // [n_moe_layers * n_expert] pinned host mirror
    int32_t * d_route_trace = nullptr;          // [n_moe_layers * 4 * top_k] (card 0 only)
    int32_t * d_pf_exp_counts = nullptr;        // [n_moe_layers * n_expert] accumulated across prefill chunks (card 0 only)

    // Phase 5: Opt-in 3-stream Hyper-Connection directional ablation buffers (managed separately
    // from allocs so load_ablation()/clear_ablation() can swap or release cleanly).
    float * d_ablate_dirs = nullptr;
    std::vector<const float *> ablate_dir_layer; // [n_layer], nullptr when layer is not ablated

    void * alloc_host_readonly(size_t bytes, void ** out_dev_ptr) {
        void * p = nullptr;
        if (bytes == 0) bytes = 256;
#ifdef FNFL_HIP
        hipError_t e = hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocNonCoherent | hipHostMallocPortable);
        if (e != hipSuccess || p == nullptr) {
            (void) hipGetLastError();
            e = hipHostMalloc(&p, bytes, hipHostMallocMapped | hipHostMallocPortable);
        }
        if (e != hipSuccess || p == nullptr) {
            note_host_alloc_failure(bytes, false);
            return nullptr;
        }
#else
        cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (e != cudaSuccess || p == nullptr) {
            note_host_alloc_failure(bytes, false);
            return nullptr;
        }
#endif
        host_allocs.push_back(p);
        if (out_dev_ptr != nullptr) {
            void * dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, p, 0) != cudaSuccess || dp == nullptr) {
                note_host_alloc_failure(bytes, true);
                return nullptr;
            }
            *out_dev_ptr = dp;
        }
        return p;
    }

    template <typename T>
    T * alloc(size_t count) {
        T * p = nullptr;
        if (count == 0) count = 1;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess || p == nullptr) {
            note_alloc_failure(count * sizeof(T));
            return nullptr;
        }
        allocs.push_back(p);
        return p;
    }

    // Coherent P2P buffer allocator: uncached VRAM on HIP direct-P2P (prevents stale RDNA2 L2/Infinity Cache
    // reads across PCIe BAR writes), coherent mapped pinned host RAM when falling back without direct P2P,
    // and standard cudaMalloc on CUDA direct-P2P.
    template <typename T>
    T * alloc_p2p(size_t count, bool host_mapped) {
        T * p = nullptr;
        if (count == 0) count = 1;
        const size_t bytes = count * sizeof(T);
        if (host_mapped) {
            cudaError_t e = cudaHostAlloc(reinterpret_cast<void **>(&p), bytes,
                                          cudaHostAllocMapped | cudaHostAllocPortable);
            if (e != cudaSuccess || p == nullptr) {
                note_alloc_failure(bytes);
                return nullptr;
            }
            host_allocs.push_back(p);
            return p;
        }
#ifdef FNFL_HIP
        hipError_t e = hipExtMallocWithFlags(reinterpret_cast<void **>(&p), bytes, hipDeviceMallocUncached);
        if (e != hipSuccess || p == nullptr) {
            note_alloc_failure(bytes);
            return nullptr;
        }
        allocs.push_back(p);
        return p;
#else
        return alloc<T>(count);
#endif
    }

    RepackedQ8_0 alloc_q8(size_t n_blocks) {
        RepackedQ8_0 r;
        r.qs2 = alloc<uint4>(n_blocks * 2);
        r.d   = alloc<uint16_t>(n_blocks);
        return r;
    }

    void free_all() {
        if (dev_id >= 0) cudaSetDevice(dev_id);
        for (auto & ss : slot_states) {
            if (ss.graph_exec_dense)          { cudaGraphExecDestroy(ss.graph_exec_dense);          ss.graph_exec_dense = nullptr; }
            if (ss.graph_dense)               { cudaGraphDestroy(ss.graph_dense);                   ss.graph_dense = nullptr; }
            if (ss.graph_exec_sparse)         { cudaGraphExecDestroy(ss.graph_exec_sparse);         ss.graph_exec_sparse = nullptr; }
            if (ss.graph_sparse)              { cudaGraphDestroy(ss.graph_sparse);                  ss.graph_sparse = nullptr; }
            if (ss.graph_exec_mtp_dense_tok)  { cudaGraphExecDestroy(ss.graph_exec_mtp_dense_tok);  ss.graph_exec_mtp_dense_tok = nullptr; }
            if (ss.graph_mtp_dense_tok)       { cudaGraphDestroy(ss.graph_mtp_dense_tok);           ss.graph_mtp_dense_tok = nullptr; }
            if (ss.graph_exec_mtp_sparse_tok) { cudaGraphExecDestroy(ss.graph_exec_mtp_sparse_tok); ss.graph_exec_mtp_sparse_tok = nullptr; }
            if (ss.graph_mtp_sparse_tok)      { cudaGraphDestroy(ss.graph_mtp_sparse_tok);          ss.graph_mtp_sparse_tok = nullptr; }
            if (ss.graph_exec_mtp_dense_kv)   { cudaGraphExecDestroy(ss.graph_exec_mtp_dense_kv);   ss.graph_exec_mtp_dense_kv = nullptr; }
            if (ss.graph_mtp_dense_kv)        { cudaGraphDestroy(ss.graph_mtp_dense_kv);            ss.graph_mtp_dense_kv = nullptr; }
            if (ss.graph_exec_mtp_sparse_kv)  { cudaGraphExecDestroy(ss.graph_exec_mtp_sparse_kv);  ss.graph_exec_mtp_sparse_kv = nullptr; }
            if (ss.graph_mtp_sparse_kv)       { cudaGraphDestroy(ss.graph_mtp_sparse_kv);           ss.graph_mtp_sparse_kv = nullptr; }
            if (ss.graph_exec_v4_dense)       { cudaGraphExecDestroy(ss.graph_exec_v4_dense);       ss.graph_exec_v4_dense = nullptr; }
            if (ss.graph_v4_dense)            { cudaGraphDestroy(ss.graph_v4_dense);                ss.graph_v4_dense = nullptr; }
            if (ss.graph_exec_v4_sparse)      { cudaGraphExecDestroy(ss.graph_exec_v4_sparse);      ss.graph_exec_v4_sparse = nullptr; }
            if (ss.graph_v4_sparse)           { cudaGraphDestroy(ss.graph_v4_sparse);               ss.graph_v4_sparse = nullptr; }
        }
        slot_states.clear();
        if (d_ablate_dirs) { cudaFree(d_ablate_dirs); d_ablate_dirs = nullptr; }
        ablate_dir_layer.clear();
        for (void * p : allocs) cudaFree(p);
        allocs.clear();
        for (void * p : host_allocs) cudaFreeHost(p);
        host_allocs.clear();
        if (cublas_pf_moe) { cublasDestroy(cublas_pf_moe); cublas_pf_moe = nullptr; }
        if (ev_pf_moe_start) { cudaEventDestroy(ev_pf_moe_start); ev_pf_moe_start = nullptr; }
        if (ev_pf_moe_done) { cudaEventDestroy(ev_pf_moe_done); ev_pf_moe_done = nullptr; }
        if (stream_pf_moe) { cudaStreamDestroy(stream_pf_moe); stream_pf_moe = nullptr; }
        if (ev_side_start) { cudaEventDestroy(ev_side_start); ev_side_start = nullptr; }
        if (ev_side_done) { cudaEventDestroy(ev_side_done); ev_side_done = nullptr; }
        if (stream_side) { cudaStreamDestroy(stream_side); stream_side = nullptr; }
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct ScopedMmap {
    void * ptr  = nullptr;
    size_t size = 0;
    ~ScopedMmap() {
        if (ptr != nullptr && ptr != MAP_FAILED) {
            ::munmap(ptr, size);
        }
    }
};

void release_mmap_range(const uint8_t * base, uint64_t offset, uint64_t bytes) {
    if (!base || bytes == 0) return;
    static const size_t page_sz = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const uintptr_t p0 = reinterpret_cast<uintptr_t>(base + offset);
    const uintptr_t p1 = reinterpret_cast<uintptr_t>(base + offset + bytes);
    const uintptr_t a0 = (p0 + page_sz - 1u) & ~(page_sz - 1u);
    const uintptr_t a1 = p1 & ~(page_sz - 1u);
    if (a1 > a0) {
        (void) ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_DONTNEED);
    }
}

// ---- Mixed-quant trunk decode -> Q8_0 helpers (Phase 2b) ------------------------------------------
// Native q8_0 tensors use the zero-copy fast path; K-quants, IQ quants, q4_0, f16, bf16, and f32
// trunk projections are decoded row-by-row and quantized to Q8_0 at load time so all fused trunk
// GEMV/GEMM kernels stay unchanged.

bool decode_q4_0_row(const uint8_t * src, float * dst, int64_t n) {
    if (n <= 0 || (n % 32) != 0) return false;
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t * p = src + (size_t) b * 18u;
        const uint16_t d16 = static_cast<uint16_t>(p[0] | (p[1] << 8));
        const float d = fn::quant::f16_to_f32(d16);
        float * y = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[2 + j];
            y[j]      = static_cast<float>(static_cast<int>(q & 0xFu) - 8) * d;
            y[j + 16] = static_cast<float>(static_cast<int>(q >> 4)   - 8) * d;
        }
    }
    return true;
}

bool decode_q4_1_row(const uint8_t * src, float * dst, int64_t n) {
    if (n <= 0 || (n % 32) != 0) return false;
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t * p = src + (size_t) b * 20u;
        const float d = fn::quant::f16_to_f32(static_cast<uint16_t>(p[0] | (p[1] << 8)));
        const float m = fn::quant::f16_to_f32(static_cast<uint16_t>(p[2] | (p[3] << 8)));
        float * y = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[4 + j];
            y[j]      = static_cast<float>(q & 0xFu) * d + m;
            y[j + 16] = static_cast<float>(q >> 4)   * d + m;
        }
    }
    return true;
}

bool decode_q2_k_row(const uint8_t * src, float * dst, int64_t n) {
    if (n <= 0 || (n % 256) != 0) return false;
    const int64_t nb = n / 256;
    for (int64_t sb = 0; sb < nb; ++sb) {
        const uint8_t * b = src + (size_t) sb * 84u;
        const float d    = fn::quant::f16_to_f32(static_cast<uint16_t>(b[80] | (b[81] << 8)));
        const float dmin = fn::quant::f16_to_f32(static_cast<uint16_t>(b[82] | (b[83] << 8)));
        float * y = dst + sb * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int half = ib >> 2, j = ib & 3;
            const uint8_t sc0 = b[8 * half + 2 * j + 0];
            const uint8_t sc1 = b[8 * half + 2 * j + 1];
            const float dl0 = d * static_cast<float>(sc0 & 0xFu), ml0 = dmin * static_cast<float>(sc0 >> 4);
            const float dl1 = d * static_cast<float>(sc1 & 0xFu), ml1 = dmin * static_cast<float>(sc1 >> 4);
            const uint8_t * qs = b + 16 + 32 * half;
            for (int l = 0; l < 16; ++l) {
                y[ib * 32 + l]      = dl0 * static_cast<float>((qs[l]      >> (2 * j)) & 3) - ml0;
                y[ib * 32 + l + 16] = dl1 * static_cast<float>((qs[l + 16] >> (2 * j)) & 3) - ml1;
            }
        }
    }
    return true;
}

bool decode_q3_k_row(const uint8_t * src, float * dst, int64_t n) {
    if (n <= 0 || (n % 256) != 0) return false;
    const int64_t nb = n / 256;
    auto q3k_sc = [](const uint8_t * sc, int is) -> int {
        const int lo = (is < 8) ? (sc[is] & 0xF) : (sc[is - 8] >> 4);
        const int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
        return (lo | (hi << 4)) - 32;
    };
    for (int64_t sb = 0; sb < nb; ++sb) {
        const uint8_t * b = src + (size_t) sb * 110u;
        const float d = fn::quant::f16_to_f32(static_cast<uint16_t>(b[108] | (b[109] << 8)));
        float * y = dst + sb * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int half = ib >> 2, j = ib & 3;
            const float dl0 = d * static_cast<float>(q3k_sc(b + 96, 8 * half + 2 * j + 0));
            const float dl1 = d * static_cast<float>(q3k_sc(b + 96, 8 * half + 2 * j + 1));
            const uint8_t * qs = b + 32 + 32 * half;
            for (int l = 0; l < 16; ++l) {
                const int c0 = ((qs[l]      >> (2 * j)) & 3) + (((b[l]      >> (4 * half + j)) & 1) << 2) - 4;
                const int c1 = ((qs[l + 16] >> (2 * j)) & 3) + (((b[l + 16] >> (4 * half + j)) & 1) << 2) - 4;
                y[ib * 32 + l]      = dl0 * static_cast<float>(c0);
                y[ib * 32 + l + 16] = dl1 * static_cast<float>(c1);
            }
        }
    }
    return true;
}

size_t trunk_row_bytes(const std::string & raw_type, int64_t K) {
    const std::string type_name = normalize_quant_name(raw_type);
    if (type_name == "q4_0") return (K > 0 && (K % 32)  == 0) ? (size_t)(K / 32)  * 18u  : 0u;
    if (type_name == "q4_1") return (K > 0 && (K % 32)  == 0) ? (size_t)(K / 32)  * 20u  : 0u;
    if (type_name == "q2_k") return (K > 0 && (K % 256) == 0) ? (size_t)(K / 256) * 84u  : 0u;
    if (type_name == "q3_k") return (K > 0 && (K % 256) == 0) ? (size_t)(K / 256) * 110u : 0u;
    fn::quant::wfmt wf{};
    if (!fn::quant::wfmt_of_name(type_name.c_str(), wf)) return 0u;
    return fn::quant::row_bytes(wf, K);
}

bool decode_trunk_row(const std::string & raw_type, const uint8_t * src, float * dst, int64_t K) {
    const std::string type_name = normalize_quant_name(raw_type);
    if (type_name == "q4_0") return decode_q4_0_row(src, dst, K);
    if (type_name == "q4_1") return decode_q4_1_row(src, dst, K);
    if (type_name == "q2_k") return decode_q2_k_row(src, dst, K);
    if (type_name == "q3_k") return decode_q3_k_row(src, dst, K);
    fn::quant::wfmt wf{};
    if (!fn::quant::wfmt_of_name(type_name.c_str(), wf)) return false;
    return fn::quant::decode_row(wf, src, dst, K);
}

bool quantize_f32_to_q8_0(const float * src, BlockQ8_0 * dst, int64_t K) {
    const int64_t nb = K / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float * x = src + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            if (!std::isfinite(x[j])) return false;
            amax = std::max(amax, std::fabs(x[j]));
        }
        const uint16_t d16 = fn::quant::f32_to_f16(amax / 127.0f);
        const float d = fn::quant::f16_to_f32(d16);
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d_f16 = d16;
        for (int j = 0; j < 32; ++j) {
            const float scaled = x[j] * id;
            if (!std::isfinite(scaled)) return false;
            const int q = std::clamp(static_cast<int>(std::nearbyint(scaled)), -127, 127);
            dst[b].qs[j] = static_cast<int8_t>(q);
        }
    }
    return true;
}

bool decode_rows_to_q8_0_host(const uint8_t * base, const NemochonkTensorEntry & ent,
                              int K, int row0, int n_rows, BlockQ8_0 * dst, std::string & err) {
    const size_t dst_nb = (size_t)(K / 32);
    if (ent.type_name == "q8_0") {
        const size_t row_bytes = dst_nb * sizeof(BlockQ8_0);
        std::memcpy(dst, base + ent.offset + (size_t) row0 * row_bytes, (size_t) n_rows * row_bytes);
        return true;
    }
    const size_t src_rb = trunk_row_bytes(ent.type_name, K);
    if (src_rb == 0) {
        err = "unsupported trunk quant type '" + ent.type_name + "' for tensor '" + ent.name + "'";
        return false;
    }
    const uint8_t * src_base = base + ent.offset + (size_t) row0 * src_rb;
    const int n_threads = (n_rows >= 4096) ? std::min<int>(8, std::max<int>(1, (int) std::thread::hardware_concurrency())) : 1;
    std::atomic<bool> ok{true};
    auto worker = [&](int r_begin, int r_end) {
        try {
            std::vector<float> fbuf((size_t) K);
            for (int r = r_begin; r < r_end; ++r) {
                if (!decode_trunk_row(ent.type_name, src_base + (size_t) r * src_rb, fbuf.data(), K) ||
                    !quantize_f32_to_q8_0(fbuf.data(), dst + (size_t) r * dst_nb, K)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        } catch (...) {
            ok.store(false, std::memory_order_relaxed);
        }
    };
    if (n_threads <= 1) {
        worker(0, n_rows);
    } else {
        std::vector<std::thread> ts;
        ts.reserve((size_t) n_threads);
        const int chunk = (n_rows + n_threads - 1) / n_threads;
        try {
            for (int t = 0; t < n_threads; ++t) {
                const int b = t * chunk;
                const int e = std::min(n_rows, b + chunk);
                if (b < e) ts.emplace_back(worker, b, e);
            }
        } catch (...) {
            ok.store(false, std::memory_order_relaxed);
        }
        for (auto & th : ts) {
            if (th.joinable()) th.join();
        }
    }
    if (!ok.load(std::memory_order_relaxed)) {
        err = "failed decoding trunk tensor '" + ent.name + "' (" + ent.type_name + ") to Q8_0";
        return false;
    }
    return true;
}

bool upload_q8_rows(const uint8_t * base, const NemochonkTensorEntry & ent, int K, int row0, int n_rows, BlockQ8_0 * dst, std::string & err) {
    const size_t row_bytes = (size_t)(K / 32) * sizeof(BlockQ8_0);
    if (ent.type_name == "q8_0") {
        const uint8_t * src = base + ent.offset + (size_t) row0 * row_bytes;
        ENGINE_CUDA_CHECK(cudaMemcpy(dst, src, (size_t) n_rows * row_bytes, cudaMemcpyHostToDevice));
        return true;
    }
    std::vector<BlockQ8_0> qbuf((size_t) n_rows * (size_t)(K / 32));
    if (!decode_rows_to_q8_0_host(base, ent, K, row0, n_rows, qbuf.data(), err)) return false;
    ENGINE_CUDA_CHECK(cudaMemcpy(dst, qbuf.data(), qbuf.size() * sizeof(BlockQ8_0), cudaMemcpyHostToDevice));
    return true;
}

bool upload_q8_rows_rep(const uint8_t * base, const NemochonkTensorEntry & ent, int K, int row0, int n_rows,
                        RepackedQ8_0 dst, size_t dst_row_off, std::string & err) {
    const size_t nb_row = (size_t)(K / 32);
    const size_t n_blks = (size_t) n_rows * nb_row;
    std::vector<uint4> qs2(n_blks * 2);
    std::vector<uint16_t> d(n_blks);
    if (ent.type_name == "q8_0") {
        const BlockQ8_0 * src = (const BlockQ8_0 *)(base + ent.offset) + (size_t) row0 * nb_row;
        repack_q8_0_host(src, qs2.data(), d.data(), n_blks);
    } else {
        std::vector<BlockQ8_0> qbuf(n_blks);
        if (!decode_rows_to_q8_0_host(base, ent, K, row0, n_rows, qbuf.data(), err)) return false;
        repack_q8_0_host(qbuf.data(), qs2.data(), d.data(), n_blks);
    }
    const size_t dst_blk = dst_row_off * nb_row;
    ENGINE_CUDA_CHECK(cudaMemcpy(dst.qs2 + dst_blk * 2, qs2.data(), qs2.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    ENGINE_CUDA_CHECK(cudaMemcpy(dst.d + dst_blk, d.data(), d.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return true;
}

bool upload_q8_cols_rep(const uint8_t * base, const NemochonkTensorEntry & ent, int N, int total_K, int col0, int n_cols,
                        RepackedQ8_0 dst, std::string & err) {
    const size_t src_nb = (size_t)(total_K / 32);
    const size_t dst_nb = (size_t)(n_cols / 32);
    const size_t col_blk = (size_t)(col0 / 32);
    const size_t total_blks = (size_t) N * dst_nb;
    std::vector<uint4> qs2(total_blks * 2);
    std::vector<uint16_t> d(total_blks);
    if (ent.type_name == "q8_0") {
        const BlockQ8_0 * src = (const BlockQ8_0 *)(base + ent.offset);
        for (int r = 0; r < N; ++r) {
            repack_q8_0_host(src + (size_t) r * src_nb + col_blk,
                             qs2.data() + (size_t) r * dst_nb * 2,
                             d.data() + (size_t) r * dst_nb, dst_nb);
        }
    } else {
        const size_t src_rb = trunk_row_bytes(ent.type_name, total_K);
        if (src_rb == 0) {
            err = "unsupported trunk quant type '" + ent.type_name + "' for tensor '" + ent.name + "'";
            return false;
        }
        std::vector<float> fbuf((size_t) total_K);
        std::vector<BlockQ8_0> qrow(dst_nb);
        for (int r = 0; r < N; ++r) {
            if (!decode_trunk_row(ent.type_name, base + ent.offset + (size_t) r * src_rb, fbuf.data(), total_K) ||
                !quantize_f32_to_q8_0(fbuf.data() + col0, qrow.data(), n_cols)) {
                err = "failed decoding trunk tensor '" + ent.name + "' (" + ent.type_name + ")";
                return false;
            }
            repack_q8_0_host(qrow.data(),
                             qs2.data() + (size_t) r * dst_nb * 2,
                             d.data() + (size_t) r * dst_nb, dst_nb);
        }
    }
    ENGINE_CUDA_CHECK(cudaMemcpy(dst.qs2, qs2.data(), qs2.size() * sizeof(uint4), cudaMemcpyHostToDevice));
    ENGINE_CUDA_CHECK(cudaMemcpy(dst.d, d.data(), d.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return true;
}

bool upload_router_f16(const uint8_t * base, const NemochonkTensorEntry & ent, int n_expert, int D,
                       half * dst, std::string & err) {
    const std::string tname = normalize_quant_name(ent.type_name);
    const size_t gn = (size_t) n_expert * (size_t) D;
    if (tname == "f16") {
        ENGINE_CUDA_CHECK(cudaMemcpy(dst, base + ent.offset, gn * sizeof(half), cudaMemcpyHostToDevice));
        return true;
    }
    std::vector<half> tmp_f16(gn);
    if (tname == "f32") {
        const float * gsrc = reinterpret_cast<const float *>(base + ent.offset);
        for (size_t i = 0; i < gn; ++i) tmp_f16[i] = __float2half(gsrc[i]);
    } else if (tname == "bf16") {
        const uint16_t * gsrc = reinterpret_cast<const uint16_t *>(base + ent.offset);
        for (size_t i = 0; i < gn; ++i) tmp_f16[i] = __float2half(fn::quant::bf16_to_f32(gsrc[i]));
    } else {
        err = "unsupported router type '" + ent.type_name + "' for tensor '" + ent.name + "'";
        return false;
    }
    ENGINE_CUDA_CHECK(cudaMemcpy(dst, tmp_f16.data(), gn * sizeof(half), cudaMemcpyHostToDevice));
    return true;
}

bool upload_f32_tensor(const uint8_t * base, const NemochonkTensorEntry & ent, size_t n_elems,
                       float * dst, std::string & err) {
    const std::string tname = normalize_quant_name(ent.type_name);
    if (tname == "f32") {
        ENGINE_CUDA_CHECK(cudaMemcpy(dst, base + ent.offset, n_elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    std::vector<float> tmp(n_elems);
    if (tname == "f16") {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(base + ent.offset);
        for (size_t i = 0; i < n_elems; ++i) tmp[i] = fn::quant::f16_to_f32(src[i]);
    } else if (tname == "bf16") {
        const uint16_t * src = reinterpret_cast<const uint16_t *>(base + ent.offset);
        for (size_t i = 0; i < n_elems; ++i) tmp[i] = fn::quant::bf16_to_f32(src[i]);
    } else if (ent.ne[0] > 0 && (n_elems % (size_t) ent.ne[0]) == 0) {
        const int64_t K = ent.ne[0];
        const size_t n_rows = n_elems / (size_t) K;
        const size_t src_rb = trunk_row_bytes(tname, K);
        if (src_rb == 0) {
            err = "unsupported float/quant tensor type '" + ent.type_name + "' for tensor '" + ent.name + "'";
            return false;
        }
        for (size_t r = 0; r < n_rows; ++r) {
            if (!decode_trunk_row(tname, base + ent.offset + r * src_rb, tmp.data() + r * (size_t) K, K)) {
                err = "failed decoding tensor '" + ent.name + "' (" + ent.type_name + ") to f32";
                return false;
            }
        }
    } else {
        err = "unsupported float tensor type '" + ent.type_name + "' for tensor '" + ent.name + "'";
        return false;
    }
    ENGINE_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice));
    return true;
}

// Copy raw TP=2 sharded expert weights (up or down) for any non-MXFP4 (or hybrid) ExpertFmt.
void copy_raw_expert_up_shard(const uint8_t * src_up, ExpertFmt fmt, int e, int r, int F_loc, int D_lat, uint8_t * dst) {
    const size_t rb = (size_t)(D_lat / expert_fmt_block_values(fmt)) * (size_t) expert_fmt_block_bytes(fmt);
    const size_t exp_bytes_local = (size_t) F_loc * rb;
    const uint8_t * esrc = src_up + ((size_t) e * 4096u + (size_t) r * (size_t) F_loc) * rb;
    std::memcpy(dst, esrc, exp_bytes_local);
}

void copy_raw_expert_dn_shard(const uint8_t * src_dn, ExpertFmt fmt, int e, int r, int F_loc, int D_lat, uint8_t * dst) {
    const size_t bv = (size_t) expert_fmt_block_values(fmt);
    const size_t bb = (size_t) expert_fmt_block_bytes(fmt);
    const size_t full_rb  = (4096u / bv) * bb;
    const size_t local_rb = ((size_t) F_loc / bv) * bb;
    const size_t col_off  = (size_t) r * local_rb;
    for (int row = 0; row < D_lat; ++row) {
        const uint8_t * rsrc = src_dn + ((size_t) e * (size_t) D_lat + (size_t) row) * full_rb + col_off;
        std::memcpy(dst + (size_t) row * local_rb, rsrc, local_rb);
    }
}

} // namespace


struct KvCardContext {
    struct KvSlotState {
        std::vector<half *> k_cache;
        std::vector<half *> v_cache;
        std::vector<half *> idx_k_cache;
        half * mtp_k_cache = nullptr;
        half * mtp_v_cache = nullptr;
        half * mtp_idx_k_cache = nullptr;
    };
    int dev_id = -1;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_kv_done = nullptr;
    cudaEvent_t ev_c_ready[2] = {nullptr, nullptr};
    int c_dev[2] = {-1, -1};
    std::vector<void *> allocs;

    std::vector<KvSlotState> slot_states;
    int active_slot = 0;
    KvSlotState & slot() { return slot_states[(size_t) active_slot]; }
    KvSlotState & slot(int s) { return slot_states[(size_t) s]; }

    float    * d_idx_scores    = nullptr;
    int32_t  * d_idx_top       = nullptr;
    float    * d_pf_idx_scores = nullptr;
    int32_t  * d_pf_idx_topk   = nullptr;
    uint32_t * d_topk_scratch  = nullptr;
    int32_t  * d_step_args     = nullptr;
    int32_t  * d_mtp_args      = nullptr;
    int32_t  * d_v4_args       = nullptr;

    float * d_pf_dsa_proj[2] = {nullptr, nullptr};
    float * d_pf_idx_k       = nullptr;
    float * d_pf_idx_q       = nullptr;
    float * d_pf_idx_proj    = nullptr;
    float * d_pf_mqa_out[2]  = {nullptr, nullptr};
    float * d_splitkv_partial[2] = {nullptr, nullptr};

    template<typename T>
    T * alloc(size_t count) {
        void * p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess || p == nullptr) {
            std::fprintf(stderr, "[kv_gpu %d] cudaMalloc(%zu B) failed: %s\n",
                         dev_id, count * sizeof(T), cudaGetErrorString(e));
            note_alloc_failure(count * sizeof(T));
            return nullptr;
        }
        allocs.push_back(p);
        return (T *) p;
    }

    void free_all() {
        if (dev_id < 0) return;
        cudaSetDevice(dev_id);
        for (void * p : allocs) cudaFree(p);
        allocs.clear();
        if (ev_kv_done) { cudaEventDestroy(ev_kv_done); ev_kv_done = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        for (int r = 0; r < 2; ++r) {
            if (ev_c_ready[r] && c_dev[r] >= 0) {
                cudaSetDevice(c_dev[r]);
                cudaEventDestroy(ev_c_ready[r]);
                ev_c_ready[r] = nullptr;
            }
        }
        dev_id = -1;
    }
};

// ---- GPU 0 boost keep-alive ------------------------------------------------------------------------------
// The KV/indexer card (GPU 0 in the 3-GPU layout) sits at the 1260 MHz base clock until GPU Boost ramps it to
// 1380 MHz. The faster prefill indexer leaves that card only ~25-31% busy, so at ~125K context the ramp has not
// started when prefill ends and decode runs ~9% slower on GPU 0 (~3% lower decode tok/s). Once boosted, the clock
// falls back to 1260 MHz after roughly 1.5 s of idle.
// Fix: a background host thread runs a short busy kernel on its own lowest-priority non-blocking stream on the KV
// card, using only a private buffer. Low priority lets the engine's own kernels preempt it, so prefill is barely
// affected. It runs during prefill so the card is at 1380 MHz when decode starts. Before a decode step, if the KV
// card has been idle for more than ~1 s (boost likely dropped) and the preceding prefill was too short to ramp it,
// a short warm-up runs first. The kernel never touches engine data, so outputs are unchanged.
// Env: NEMOCHONK_GPU0_BOOST=0 disables (default on). NEMOCHONK_GPU0_BOOST_LOG=1 prints decisions to stderr.
struct Gpu0BoostKeeper {
    bool enabled = false;
    bool log = false;
    int dev = -1;
    cudaStream_t stream = nullptr;
    float * buf = nullptr;
    static constexpr int BUF_N = 1 << 16;
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    bool run = false;       // background kernel loop active
    bool stop = false;
    bool in_kernel = false;
    long long iters = 20000;            // ~0.7 ms per launch at 1260-1380 MHz
    using clk = std::chrono::steady_clock;
    clk::time_point last_active{};      // end of last prefill/decode activity
    bool have_active = false;
    clk::time_point prefill_start{};
    bool idle_before_prefill = true;    // KV card idle > idle_ms when the current request's prefill began
    double prefill_busy_ms = 0.0;       // wall time spent in prefill since the last decode step
    double idle_ms = 1000.0;
    double warm_ms = 1000.0;
    double ramp_ms = 1500.0;            // prefill time with the keeper running that is enough to ramp the boost
    int gap_us = 2000;                  // idle gap between keeper launches (duty cycle)

    static double ms_between(clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
    void loop() {
        cudaSetDevice(dev);
        std::unique_lock<std::mutex> lk(mu);
        while (!stop) {
            cv.wait(lk, [&] { return run || stop; });
            if (stop) break;
            in_kernel = true;
            lk.unlock();
            launch_gpu0_boost_keepalive(buf, BUF_N, iters, stream);
            cudaStreamSynchronize(stream);
            if (gap_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
            lk.lock();
            in_kernel = false;
            cv.notify_all();
        }
    }
    void init(int kv_dev) {
        const char * e = std::getenv("NEMOCHONK_GPU0_BOOST");
        enabled = !(e && std::atoi(e) == 0);
        const char * l = std::getenv("NEMOCHONK_GPU0_BOOST_LOG");
        log = l && std::atoi(l) != 0;
        if (const char * t = std::getenv("NEMOCHONK_GPU0_BOOST_IDLE_MS")) idle_ms = std::atof(t);
        if (const char * t = std::getenv("NEMOCHONK_GPU0_BOOST_WARM_MS")) warm_ms = std::atof(t);
        if (const char * t = std::getenv("NEMOCHONK_GPU0_BOOST_GAP_US")) gap_us = std::atoi(t);
        if (const char * t = std::getenv("NEMOCHONK_GPU0_BOOST_ITERS")) iters = std::atoll(t);
        if (!enabled) return;
        dev = kv_dev;
        int save = 0;
        cudaGetDevice(&save);
        cudaSetDevice(dev);
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        cudaError_t e1 = cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, lo);
        cudaError_t e2 = cudaMalloc(&buf, (size_t) BUF_N * sizeof(float));
        cudaSetDevice(save);
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            std::fprintf(stderr, "[GPU0_BOOST] disabled: setup failed (%s / %s)\n", cudaGetErrorString(e1), cudaGetErrorString(e2));
            enabled = false;
            cudaGetLastError();
            return;
        }
        th = std::thread([this] { loop(); });
        if (log) std::fprintf(stderr, "[GPU0_BOOST] enabled on CUDA device %d (low-priority stream, priority %d)\n", dev, lo);
    }
    void shutdown() {
        if (!th.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            run = false;
        }
        cv.notify_all();
        th.join();
        int save = 0;
        cudaGetDevice(&save);
        cudaSetDevice(dev);
        if (stream) cudaStreamDestroy(stream);
        if (buf) cudaFree(buf);
        cudaSetDevice(save);
    }
    void start() {
        if (!enabled) return;
        std::lock_guard<std::mutex> lk(mu);
        run = true;
        cv.notify_all();
    }
    void pause() {
        if (!enabled) return;
        std::unique_lock<std::mutex> lk(mu);
        run = false;
        cv.wait(lk, [&] { return !in_kernel; });
    }
    void on_prefill_begin() {
        if (!enabled) return;
        const auto now = clk::now();
        if (prefill_busy_ms == 0.0) {
            idle_before_prefill = !have_active || ms_between(last_active, now) > idle_ms;
        }
        prefill_start = now;
        start();
    }
    void on_prefill_end() {
        if (!enabled) return;
        const auto now = clk::now();
        pause();
        prefill_busy_ms += ms_between(prefill_start, now);
        last_active = now;
        have_active = true;
    }
    void warm(double ms) {
        int save = 0;
        cudaGetDevice(&save);
        cudaSetDevice(dev);
        const auto t0 = clk::now();
        while (ms_between(t0, clk::now()) < ms) {
            launch_gpu0_boost_keepalive(buf, BUF_N, iters, stream);
            cudaStreamSynchronize(stream);
        }
        cudaSetDevice(save);
    }
    void on_decode_begin() {
        if (!enabled) return;
        pause();
        const auto now = clk::now();
        const bool idle_now = !have_active || ms_between(last_active, now) > idle_ms;
        // Warm up only if the card went idle long enough to drop the boost and the prefill since then was too
        // short (even with the keeper) to ramp it back up.
        const bool need = (idle_now || idle_before_prefill) && prefill_busy_ms < ramp_ms;
        if (need) {
            if (log) std::fprintf(stderr, "[GPU0_BOOST] idle gap: warm-up %.0f ms (prefill %.1f ms)\n", warm_ms, prefill_busy_ms);
            warm(warm_ms);
        }
        prefill_busy_ms = 0.0;
        idle_before_prefill = false;
    }
    void on_decode_end() {
        if (!enabled) return;
        last_active = clk::now();
        have_active = true;
    }
};

struct Gpu0DecodeBoostScope {
    Gpu0BoostKeeper * k;
    explicit Gpu0DecodeBoostScope(Gpu0BoostKeeper & kk) : k(&kk) { k->on_decode_begin(); }
    ~Gpu0DecodeBoostScope() { k->on_decode_end(); }
};

struct Gpu0PrefillBoostScope {
    Gpu0BoostKeeper * k;
    explicit Gpu0PrefillBoostScope(Gpu0BoostKeeper & kk) : k(&kk) { k->on_prefill_begin(); }
    ~Gpu0PrefillBoostScope() { k->on_prefill_end(); }
};

// Simple 2-thread parallel launcher used when concurrent per-card submission is needed:
// - ROCm HIP: hipGraphLaunch on large P2P graphs can block the AQL ring before card 1 submits.
// - Blocking launch modes (HIP_LAUNCH_BLOCKING / CUDA_LAUNCH_BLOCKING / compute-sanitizer):
//   sequential P2P barriers deadlock before card 1 is submitted.
// On normal async CUDA runs, no worker threads are spawned (zero host-sync overhead).
struct TpPool {
    int n = 0;
    int dev_ids[2] = {-1, -1};
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::function<void(int)> task;
    uint64_t gen = 0;
    int rem = 0;
    bool stop = false;

    ~TpPool() { shutdown(); }

    void init(int n_cards, const int * devices) {
        shutdown();
        n = n_cards;
        for (int c = 0; c < std::min(n_cards, 2); ++c) dev_ids[c] = devices[c];
        if (n <= 1) return;
        bool want_workers = fn::runtime::parallel_graph_launch_needed();
#ifdef FNFL_HIP
        want_workers = true;
#endif
        if (!want_workers) return;
        stop = false;
        threads.reserve(static_cast<size_t>(n));
        for (int c = 0; c < n; ++c) {
            const int dev = devices[c];
            threads.emplace_back([this, c, dev]() {
                (void) cudaSetDevice(dev);
                uint64_t my_gen = 0;
                for (;;) {
                    std::function<void(int)> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        fn = task;
                    }
                    fn(c);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--rem == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    void run(const std::function<void(int)> & fn) {
        if (n <= 1 || threads.empty()) {
            const int cnt = std::max(1, n);
            for (int c = 0; c < cnt; ++c) {
                if (c < 2 && dev_ids[c] >= 0) (void) cudaSetDevice(dev_ids[c]);
                fn(c);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            task = fn;
            rem = n;
            ++gen;
        }
        cv_go.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return rem == 0; });
    }

    void shutdown() {
        if (!threads.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_go.notify_all();
            for (auto & t : threads) {
                if (t.joinable()) t.join();
            }
            threads.clear();
        }
        gen = 0;
        rem = 0;
        task = nullptr;
        stop = false;
        n = 0;
        dev_ids[0] = dev_ids[1] = -1;
    }
};

struct NemochonkEngine::Impl {
    NemochonkConfig cfg;
    int n_cards = 2; // 1 (TP=1 single-card) or 2 (TP=2 dual-card)
    int max_ctx = 4096;
    bool has_direct_p2p = false;
    bool has_mapped_p2p = false;
    bool use_p2p = false;
    bool use_cuda_graph = true;
    bool overlap_ar = false;

    int gdp_h_loc()     const { return 24 / n_cards; }                  // 12 (TP=2) or 24 (TP=1)
    int gdp_channels()  const { return gdp_h_loc() * 704; }             // 8448 or 16896
    int gdp_proj_rows() const { return gdp_h_loc() * 772; }             // 9264 or 18528
    int gdp_gate_off()  const { return gdp_channels(); }                // 8448 or 16896
    int gdp_alpha_off() const { return gdp_h_loc() * 768; }             // 9216 or 18432
    int gdp_beta_off()  const { return gdp_h_loc() * 769; }             // 9228 or 18456
    int gdp_out_dim()   const { return gdp_h_loc() * 64; }              // 768 or 1536
    int mqa_h_loc()     const { return 16 / n_cards; }                  // 8 or 16
    int dsa_q_rows()    const { return mqa_h_loc() * 256; }             // 2048 or 4096
    int dsa_proj_rows() const { return dsa_q_rows() + 640; }            // 2688 or 4736
    int ffn_dense_loc() const { return 12288 / n_cards; }               // 6144 or 12288
    int moe_f_loc()     const { return 4096 / n_cards; }                // 2048 or 4096
    int moe_sh_loc()    const { return 4096 / n_cards; }                // 2048 or 4096
    int v_loc()         const { return cfg.n_vocab / n_cards; }         // V/2 or V
    bool can_graph_mtp() const { return n_cards == 1 || use_p2p; }
    CardContext cards[2];
    TpPool tp_pool;
    KvCardContext kv;
    bool use_kv_gpu = false;
    bool offload_mode = false;
    bool use_host_embd = false;
    int pf_max_b = CardContext::PF_MAX_B_DEFAULT;
    std::vector<ExpertSlabLayout> moe_layouts; // [n_moe_layers] per-layer expert layout (MXFP4 or IQ2/IQ3/K-quant)
    std::vector<size_t> slot_byte_off;         // [hot_n_slots] byte offset of each VRAM pool slot
    std::vector<size_t> slot_bytes;            // [hot_n_slots] byte capacity of each VRAM pool slot
    std::vector<void *> shared_host_allocs;
    std::vector<int> moe_layer_idx;
    std::vector<int> layer_to_moel;
    std::vector<int32_t> slot_of;       // [n_moe_layers * n_expert], -1 if host-only
    std::vector<float> exp_usage;       // [n_moe_layers * n_expert]
    std::vector<double> exp_heat;       // [n_moe_layers * n_expert]
    std::vector<int32_t> h_route_trace;   // [n_moe_layers * 4 * top_k]
    std::vector<int32_t> h_pf_exp_counts; // [n_moe_layers * n_expert]
    int adapt_step_cnt = 0;
    int adapt_every = 4;
    int adapt_max_swaps = 16;
    bool adapt_max_swaps_explicit = false;
    int64_t hot_hits = 0, hot_misses = 0, hot_swaps = 0;
    size_t host_expert_bytes_total = 0;
    Gpu0BoostKeeper gpu0_boost;
    int p2p_slot = 0;
    int p2p_v4_slot = 0;
    MtpStats mstats;
    uint32_t pf_epoch = 0;

    struct RecurrentCheckpoint {
        int pos = 0;
        std::vector<float> data;
    };
    struct SlotHostState {
        bool dense_graph_failed = false;
        bool sparse_graph_failed = false;
        bool mtp_graph_failed[4] = {false, false, false, false};
        bool v4_graph_failed[2] = {false, false};
        int adapt_k = 3;          // current draft depth, 1..3
        int adapt_probe = 0;      // countdown to a forced full-depth probe
        std::vector<int32_t> tok_hist;        // tokens fed at positions [0, size)
        std::vector<int32_t> cached_tokens;
        std::vector<RecurrentCheckpoint> checkpoints;
        std::vector<int32_t> pf_exp_counts_acc;
        int first_image_pos = -1; // earliest prompt pos containing an image overlay in this slot
    };
    int n_slots = 1;
    int cur_slot_id = 0;
    int max_checkpoints_per_slot = 8;
    std::vector<SlotHostState> host_slots;

    // Phase 5: Opt-in 3-stream Hyper-Connection residual directional ablation
    bool  ablate_loaded    = false;
    bool  ablate_active    = false; // ablate_loaded && ablate_scale != 0.0f
    bool  ablate_per_layer = false;
    int   ablate_mode      = 0;     // 0: per-stream [D], 1: joint wide residual [3*D]
    float ablate_scale     = 0.0f;
    int   ablate_l0        = 0;
    int   ablate_l1        = -1;

    void destroy_all_slot_graphs() {
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            if (cc.dev_id < 0) continue;
            cudaSetDevice(cc.dev_id);
            if (cc.stream) cudaStreamSynchronize(cc.stream);
            for (auto & ss : cc.slot_states) {
                if (ss.graph_exec_dense)          { cudaGraphExecDestroy(ss.graph_exec_dense);          ss.graph_exec_dense = nullptr; }
                if (ss.graph_dense)               { cudaGraphDestroy(ss.graph_dense);                   ss.graph_dense = nullptr; }
                if (ss.graph_exec_sparse)         { cudaGraphExecDestroy(ss.graph_exec_sparse);         ss.graph_exec_sparse = nullptr; }
                if (ss.graph_sparse)              { cudaGraphDestroy(ss.graph_sparse);                  ss.graph_sparse = nullptr; }
                if (ss.graph_exec_mtp_dense_tok)  { cudaGraphExecDestroy(ss.graph_exec_mtp_dense_tok);  ss.graph_exec_mtp_dense_tok = nullptr; }
                if (ss.graph_mtp_dense_tok)       { cudaGraphDestroy(ss.graph_mtp_dense_tok);           ss.graph_mtp_dense_tok = nullptr; }
                if (ss.graph_exec_mtp_sparse_tok) { cudaGraphExecDestroy(ss.graph_exec_mtp_sparse_tok); ss.graph_exec_mtp_sparse_tok = nullptr; }
                if (ss.graph_mtp_sparse_tok)      { cudaGraphDestroy(ss.graph_mtp_sparse_tok);          ss.graph_mtp_sparse_tok = nullptr; }
                if (ss.graph_exec_mtp_dense_kv)   { cudaGraphExecDestroy(ss.graph_exec_mtp_dense_kv);   ss.graph_exec_mtp_dense_kv = nullptr; }
                if (ss.graph_mtp_dense_kv)        { cudaGraphDestroy(ss.graph_mtp_dense_kv);            ss.graph_mtp_dense_kv = nullptr; }
                if (ss.graph_exec_mtp_sparse_kv)  { cudaGraphExecDestroy(ss.graph_exec_mtp_sparse_kv);  ss.graph_exec_mtp_sparse_kv = nullptr; }
                if (ss.graph_mtp_sparse_kv)       { cudaGraphDestroy(ss.graph_mtp_sparse_kv);           ss.graph_mtp_sparse_kv = nullptr; }
                if (ss.graph_exec_v4_dense)       { cudaGraphExecDestroy(ss.graph_exec_v4_dense);       ss.graph_exec_v4_dense = nullptr; }
                if (ss.graph_v4_dense)            { cudaGraphDestroy(ss.graph_v4_dense);                ss.graph_v4_dense = nullptr; }
                if (ss.graph_exec_v4_sparse)      { cudaGraphExecDestroy(ss.graph_exec_v4_sparse);      ss.graph_exec_v4_sparse = nullptr; }
                if (ss.graph_v4_sparse)           { cudaGraphDestroy(ss.graph_v4_sparse);               ss.graph_v4_sparse = nullptr; }
            }
        }
        for (auto & hs : host_slots) {
            hs.dense_graph_failed = false;
            hs.sparse_graph_failed = false;
            for (int i = 0; i < 4; ++i) hs.mtp_graph_failed[i] = false;
            for (int i = 0; i < 2; ++i) hs.v4_graph_failed[i] = false;
        }
    }
    SlotHostState & hslot() { return host_slots[(size_t) cur_slot_id]; }
    const SlotHostState & hslot() const { return host_slots[(size_t) cur_slot_id]; }
    SlotHostState & hslot(int s) { return host_slots[(size_t) s]; }

    void select_slot(int s) {
        if (s < 0 || s >= n_slots) {
            std::fprintf(stderr, "[nemochonk] FATAL: invalid slot_id %d (n_slots=%d)\n", s, n_slots);
            std::abort();
        }
        cur_slot_id = s;
        cards[0].active_slot = s;
        cards[1].active_slot = s;
        kv.active_slot = s;
    }

    bool prefix_cache_enabled = false;
    bool adapt_on = false;
    bool pld_on = false;
    int  pld_max_ngram = 16;
    long pld_hits = 0;
    void hist_record(int32_t tok, int pos) {
        auto & th = hslot().tok_hist;
        if ((int) th.size() == pos) th.push_back(tok);
        else if (pos < (int) th.size()) { th.resize((size_t) pos); th.push_back(tok); }
        else th.clear();
    }
    int  cp_stride = 4096;

    size_t checkpoint_floats_per_card() const {
        size_t n_gdp = 0;
        for (int il = 0; il < cfg.n_layer; ++il) {
            if (cfg.layer_kind[il] != LayerKind::DSA_MOE) n_gdp++;
        }
        return n_gdp * ((size_t) gdp_channels() * 3u + (size_t) gdp_h_loc() * 64u * 128u) + (size_t) cfg.n_embd;
    }

    void save_checkpoint(int pos) {
        const size_t per_card = checkpoint_floats_per_card();
        const size_t conv_floats = (size_t) gdp_channels() * 3u;
        const size_t ssm_floats  = (size_t) gdp_h_loc() * 64u * 128u;
        RecurrentCheckpoint cp;
        cp.pos = pos;
        cp.data.resize((size_t) n_cards * per_card);
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            auto & ss = cc.slot();
            cudaSetDevice(cc.dev_id);
            float * dst = cp.data.data() + (size_t) r * per_card;
            for (int il = 0; il < cfg.n_layer; ++il) {
                if (cfg.layer_kind[il] != LayerKind::DSA_MOE) {
                    auto & ls = ss.states[il];
                    cudaMemcpyAsync(dst, ls.conv_state, conv_floats * sizeof(float), cudaMemcpyDeviceToHost, cc.stream);
                    dst += conv_floats;
                    cudaMemcpyAsync(dst, ls.ssm_state, ssm_floats * sizeof(float), cudaMemcpyDeviceToHost, cc.stream);
                    dst += ssm_floats;
                }
            }
            if (cc.has_mtp && ss.d_mtp_pending_h) {
                cudaMemcpyAsync(dst, ss.d_mtp_pending_h, (size_t) cfg.n_embd * sizeof(float), cudaMemcpyDeviceToHost, cc.stream);
            } else {
                std::memset(dst, 0, (size_t) cfg.n_embd * sizeof(float));
            }
        }
        for (int r = 0; r < n_cards; ++r) {
            cudaSetDevice(cards[r].dev_id);
            cudaStreamSynchronize(cards[r].stream);
        }
        auto & cps = hslot().checkpoints;
        if (pos % cp_stride != 0) {
            while (!cps.empty() && cps.back().pos % cp_stride != 0) {
                cps.pop_back();
            }
        }
        if (!cps.empty() && cps.back().pos == pos) {
            cps.back() = std::move(cp);
        } else {
            if (max_checkpoints_per_slot > 0 && (int) cps.size() >= max_checkpoints_per_slot) {
                // Evict oldest interior checkpoint so both earliest reusable prefix and recent points survive.
                cps.erase(cps.begin() + (cps.size() >= 2 ? 1 : 0));
            }
            cps.push_back(std::move(cp));
        }
    }

    void restore_checkpoint(const RecurrentCheckpoint & cp) {
        const size_t per_card = checkpoint_floats_per_card();
        const size_t conv_floats = (size_t) gdp_channels() * 3u;
        const size_t ssm_floats  = (size_t) gdp_h_loc() * 64u * 128u;
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            auto & ss = cc.slot();
            cudaSetDevice(cc.dev_id);
            const float * src = cp.data.data() + (size_t) r * per_card;
            for (int il = 0; il < cfg.n_layer; ++il) {
                if (cfg.layer_kind[il] != LayerKind::DSA_MOE) {
                    auto & ls = ss.states[il];
                    cudaMemcpyAsync(ls.conv_state, src, conv_floats * sizeof(float), cudaMemcpyHostToDevice, cc.stream);
                    src += conv_floats;
                    cudaMemcpyAsync(ls.ssm_state, src, ssm_floats * sizeof(float), cudaMemcpyHostToDevice, cc.stream);
                    src += ssm_floats;
                }
            }
            if (cc.has_mtp && ss.d_mtp_pending_h) {
                cudaMemcpyAsync(ss.d_mtp_pending_h, src, (size_t) cfg.n_embd * sizeof(float), cudaMemcpyHostToDevice, cc.stream);
            }
        }
        for (int r = 0; r < n_cards; ++r) {
            cudaSetDevice(cards[r].dev_id);
            cudaStreamSynchronize(cards[r].stream);
        }
    }

    std::vector<float> h_buf0, h_buf1;
    bool prof_on = false;
    int prof_steps = 0;
    double ms_embed = 0, ms_gdp_proj = 0, ms_gdp_state = 0, ms_dsa_proj = 0, ms_dsa_attn = 0;
    double ms_dense_ffn = 0, ms_moe_route_lat = 0, ms_moe_mxfp4 = 0, ms_moe_shared = 0;
    double ms_allreduce = 0, ms_lm_head = 0;
    cudaEvent_t ev_a = nullptr, ev_b = nullptr;

    ~Impl() {
        tp_pool.shutdown();
        if (ev_a) { cudaSetDevice(cards[0].dev_id); cudaEventDestroy(ev_a); cudaEventDestroy(ev_b); }
        kv.free_all();
        cards[0].free_all();
        if (n_cards > 1) cards[1].free_all();
        for (void * p : shared_host_allocs) cudaFreeHost(p);
        shared_host_allocs.clear();
    }

    void apply_expert_swaps(const std::vector<fn::runtime::policy::swap> & swaps) {
        if (swaps.empty() || !offload_mode || cards[0].hot_n_slots <= 0) return;
        const int E = cfg.n_expert;
        const int n_moe = (int) moe_layer_idx.size();
        std::vector<uint8_t> dirty((size_t) n_moe, 0);

        for (const auto & sw : swaps) {
            if (sw.layer < 0 || sw.layer >= n_moe || sw.in < 0 || sw.in >= E || sw.out < 0 || sw.out >= E) continue;
            const size_t stride = moe_layouts[(size_t) sw.layer].total_bytes;
            const size_t k_out = (size_t) sw.layer * (size_t) E + (size_t) sw.out;
            const size_t k_in  = (size_t) sw.layer * (size_t) E + (size_t) sw.in;
            const int32_t slot = slot_of[k_out];
            if (slot < 0 || (size_t) slot >= slot_byte_off.size() ||
                (size_t) slot >= slot_bytes.size() || slot_bytes[(size_t) slot] != stride ||
                slot_of[k_in] >= 0) continue;
            const size_t dst_off = slot_byte_off[(size_t) slot];

            bool copy_ok = true;
            cudaError_t err_r[2] = {cudaSuccess, cudaSuccess};
            for (int r = 0; r < n_cards; ++r) {
                auto & cc = cards[r];
                err_r[r] = cudaSetDevice(cc.dev_id);
                if (err_r[r] == cudaSuccess) {
                    uint8_t * dst_slot = cc.hot_exp_pool + dst_off;
                    const uint8_t * src_host = cc.host_exp_slab[(size_t) sw.layer] + (size_t) sw.in * stride;
                    err_r[r] = cudaMemcpyAsync(dst_slot, src_host, stride, cudaMemcpyHostToDevice, cc.stream);
                }
                if (err_r[r] != cudaSuccess) {
                    copy_ok = false;
                    (void) cudaGetLastError();
                }
            }

            if (!copy_ok) {
                // Quarantine the slot so neither expert can point to partially copied VRAM weights.
                std::fprintf(stderr,
                             "[nemochonk] WARNING: expert swap H2D copy failed (layer=%d out=%d in=%d slot=%d "
                             "err0=%s err1=%s); pointing both experts to mapped host RAM and retiring slot\n",
                             sw.layer, sw.out, sw.in, slot,
                             cudaGetErrorString(err_r[0]), cudaGetErrorString(err_r[1]));
                slot_of[k_out] = -1;
                dirty[(size_t) sw.layer] = 1;
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const uint8_t ** tab = cc.h_exp_ptrs_pinned + (size_t) sw.layer * (size_t) E;
                    tab[sw.out] = cc.host_exp_dev_base[(size_t) sw.layer] + (size_t) sw.out * stride;
                    tab[sw.in]  = cc.host_exp_dev_base[(size_t) sw.layer] + (size_t) sw.in * stride;
                }
                continue;
            }

            slot_of[k_out] = -1;
            slot_of[k_in]  = slot;
            dirty[(size_t) sw.layer] = 1;
            hot_swaps++;

            for (int r = 0; r < n_cards; ++r) {
                auto & cc = cards[r];
                uint8_t * dst_slot = cc.hot_exp_pool + dst_off;
                const uint8_t ** tab = cc.h_exp_ptrs_pinned + (size_t) sw.layer * (size_t) E;
                tab[sw.out] = cc.host_exp_dev_base[(size_t) sw.layer] + (size_t) sw.out * stride;
                tab[sw.in]  = dst_slot;
            }
        }
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            cudaError_t e = cudaSetDevice(cc.dev_id);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[nemochonk] FATAL: cudaSetDevice(%d) failed before pointer-table upload: %s\n",
                             cc.dev_id, cudaGetErrorString(e));
                std::abort();
            }
            for (int ml = 0; ml < n_moe; ++ml) {
                if (!dirty[(size_t) ml]) continue;
                const int il = moe_layer_idx[(size_t) ml];
                const uint8_t ** tab = cc.h_exp_ptrs_pinned + (size_t) ml * (size_t) E;
                e = cudaMemcpyAsync(const_cast<const uint8_t **>(cc.layers[il].moe_exp_ptrs),
                                    tab, (size_t) E * sizeof(uint8_t *), cudaMemcpyHostToDevice, cc.stream);
                if (e != cudaSuccess) {
                    std::fprintf(stderr, "[nemochonk] FATAL: expert pointer-table upload failed on rank %d layer %d: %s\n",
                                 r, il, cudaGetErrorString(e));
                    std::abort();
                }
            }
        }
    }

    // Called ONLY after both cards' streams have synchronized (between decode/verify4 steps).
    void record_and_adapt_experts(int n_tokens_routed, int trace_stride_tokens) {
        if (adapt_every <= 0 || !offload_mode || cards[0].hot_n_slots <= 0 || !cards[0].d_route_trace) return;
        const int n_moe = (int) moe_layer_idx.size();
        const int E = cfg.n_expert;
        const int K = cfg.n_expert_used;
        const int row_elems = trace_stride_tokens * K;
        const size_t total_elems = (size_t) n_moe * (size_t) row_elems;
        if (h_route_trace.size() < total_elems) h_route_trace.resize(total_elems);

        cudaSetDevice(cards[0].dev_id);
        if (cudaMemcpy(h_route_trace.data(), cards[0].d_route_trace,
                       total_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        const int take = std::min(n_tokens_routed, trace_stride_tokens);
        for (int ml = 0; ml < n_moe; ++ml) {
            const int32_t * row = h_route_trace.data() + (size_t) ml * (size_t) row_elems;
            const size_t base = (size_t) ml * (size_t) E;
            for (int t = 0; t < take; ++t) {
                for (int k = 0; k < K; ++k) {
                    const int32_t e = row[t * K + k];
                    if (e >= 0 && e < E) {
                        exp_usage[base + (size_t) e] += 1.0f;
                        if (slot_of[base + (size_t) e] >= 0) hot_hits++;
                        else hot_misses++;
                    }
                }
            }
        }
        if (++adapt_step_cnt < adapt_every) return;
        adapt_step_cnt = 0;

        fn::runtime::policy::adapt_options ao;
        ao.min_use   = 1.5f;
        ao.min_gain  = 1.0f;
        ao.decay     = 0.75f;
        ao.max_swaps = adapt_max_swaps;
        auto swaps = fn::runtime::policy::choose_swaps(n_moe, exp_usage.data(), slot_of.data(), ao, E);
        fn::runtime::policy::decay_usage(exp_usage, exp_heat, ao.decay);
        apply_expert_swaps(swaps);
    }

    // Accumulate routing counts from the just-completed prefill chunk into this slot's host accumulator.
    void accumulate_pf_exp_counts() {
        if (!offload_mode || cards[0].hot_n_slots <= 0 || !cards[0].d_pf_exp_counts || adapt_every <= 0) return;
        const int n_moe = (int) moe_layer_idx.size();
        const int E = cfg.n_expert;
        const size_t total_elems = (size_t) n_moe * (size_t) E;
        if (h_pf_exp_counts.size() < total_elems) h_pf_exp_counts.resize(total_elems);
        auto & acc = hslot().pf_exp_counts_acc;
        if (acc.size() < total_elems) acc.assign(total_elems, 0);

        cudaSetDevice(cards[0].dev_id);
        if (cudaMemcpy(h_pf_exp_counts.data(), cards[0].d_pf_exp_counts,
                       total_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        for (size_t i = 0; i < total_elems; ++i) {
            acc[i] += h_pf_exp_counts[i];
        }
    }

    // Called right after the final prefill chunk synchronizes to warm the hot-expert VRAM pool from all chunks.
    void warmup_experts_from_prefill() {
        if (!offload_mode || cards[0].hot_n_slots <= 0 || !cards[0].d_pf_exp_counts || adapt_every <= 0) return;
        const int n_moe = (int) moe_layer_idx.size();
        const int E = cfg.n_expert;
        const size_t total_elems = (size_t) n_moe * (size_t) E;
        auto & acc = hslot().pf_exp_counts_acc;
        if (acc.size() < total_elems) return;

        for (int ml = 0; ml < n_moe; ++ml) {
            const int32_t * cnts = acc.data() + (size_t) ml * (size_t) E;
            const size_t base = (size_t) ml * (size_t) E;
            for (int e = 0; e < E; ++e) {
                if (cnts[e] > 0) exp_usage[base + (size_t) e] += (float) cnts[e];
            }
        }
        std::fill(acc.begin(), acc.end(), 0);
        fn::runtime::policy::adapt_options ao;
        ao.min_use   = 2.0f;
        ao.min_gain  = 1.0f;
        ao.decay     = 0.5f;
        ao.max_swaps = adapt_max_swaps_explicit ? adapt_max_swaps : std::min(128, cards[0].hot_n_slots / 8 + 16);
        auto swaps = fn::runtime::policy::choose_swaps(n_moe, exp_usage.data(), slot_of.data(), ao, E);
        fn::runtime::policy::decay_usage(exp_usage, exp_heat, ao.decay);
        apply_expert_swaps(swaps);
    }

    void prof_mark(double & acc) {
        if (!prof_on) return;
        cudaSetDevice(cards[0].dev_id);
        cudaEventRecord(ev_b, cards[0].stream);
        cudaEventSynchronize(ev_b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev_a, ev_b);
        acc += ms;
        cudaEventRecord(ev_a, cards[0].stream);
    }


    // Volta Tensor-Core batched Q8_0 linear: Y[B, N] = beta*Y + X[B, K] @ W[N, K]^T
    // Pads B to a multiple of 8 for cuBLAS Tensor Core alignment when within pf_max_b (all prefill buffers are pf_max_b-sized).
    void gemm_q8_tc_ex(cublasHandle_t handle, half * w_f16_buf, half * x_f16_buf, cudaStream_t stream,
                       RepackedQ8_0 W, const float * d_X, float * d_Y,
                       int B, int N, int K, float beta = 0.0f, bool convert_x = true) {
        const int B_pad = ((B + 7) & ~7);
        const int B_eff = (B_pad <= pf_max_b && beta == 0.0f) ? B_pad : B;
        launch_dequant_q8_0_repacked_to_f16(W.qs2, W.d, w_f16_buf, N, K, stream);
        if (convert_x) {
            launch_f32_to_f16_batch(d_X, x_f16_buf, (int64_t) B * K, stream);
            if (B_eff > B) {
                cudaMemsetAsync(x_f16_buf + (size_t) B * K, 0, (size_t)(B_eff - B) * K * sizeof(half), stream);
            }
        }
        const float alpha = 1.0f;
        const cublasStatus_t bst = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                     N, B_eff, K,
                     &alpha,
                     w_f16_buf, CUDA_R_16F, K,
                     x_f16_buf, CUDA_R_16F, K,
                     &beta,
                     d_Y, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (bst != CUBLAS_STATUS_SUCCESS) {
            blas_failed = true;
            std::fprintf(stderr, "[nemochonk] gemm_q8_tc_ex BLAS failure: status=%d (B=%d N=%d K=%d)\n",
                         (int) bst, B_eff, N, K);
        }
    }

    void gemm_q8_tc(CardContext & cc, RepackedQ8_0 W, const float * d_X, float * d_Y,
                    int B, int N, int K, float beta = 0.0f) {
        gemm_q8_tc_ex(cc.cublas, cc.d_pf_w_f16, cc.d_pf_x_f16, cc.stream, W, d_X, d_Y, B, N, K, beta, true);
    }

    // Volta Tensor-Core batched FP16 linear: Y[B, N] = X[B, K] @ W_f16[N, K]^T
    void gemm_f16_tc_ex(cublasHandle_t handle, half * x_f16_buf, cudaStream_t stream,
                        const half * W_f16, const float * d_X, float * d_Y,
                        int B, int N, int K, bool convert_x = true) {
        const int B_pad = ((B + 7) & ~7);
        const int B_eff = (B_pad <= pf_max_b) ? B_pad : B;
        if (convert_x) {
            launch_f32_to_f16_batch(d_X, x_f16_buf, (int64_t) B * K, stream);
            if (B_eff > B) {
                cudaMemsetAsync(x_f16_buf + (size_t) B * K, 0, (size_t)(B_eff - B) * K * sizeof(half), stream);
            }
        }
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t bst = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                     N, B_eff, K,
                     &alpha,
                     W_f16, CUDA_R_16F, K,
                     x_f16_buf, CUDA_R_16F, K,
                     &beta,
                     d_Y, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (bst != CUBLAS_STATUS_SUCCESS) {
            blas_failed = true;
            std::fprintf(stderr, "[nemochonk] gemm_f16_tc_ex BLAS failure: status=%d (B=%d N=%d K=%d)\n",
                         (int) bst, B_eff, N, K);
        }
    }

    bool capturing_graphs = false;
    bool blas_failed = false;

    template<typename Fn>
    void run_p2p_pair(Fn && fn) {
        if (n_cards == 1) {
            cudaSetDevice(cards[0].dev_id);
            fn(0);
            return;
        }
        if (!capturing_graphs && fn::runtime::parallel_graph_launch_needed()) {
            tp_pool.run(std::forward<Fn>(fn));
        } else {
            for (int r = 0; r < 2; ++r) {
                cudaSetDevice(cards[r].dev_id);
                fn(r);
            }
        }
    }

    bool launch_graph_checked(const char * what, cudaGraphExec_t ge0, cudaGraphExec_t ge1,
                              const void * step_args_src = nullptr, size_t step_args_bytes = 0) {
        if (!ge0 || (n_cards > 1 && !ge1)) return false;
        // Stage inputs and validate devices on all ranks before submitting any graph.
        // Any failure here leaves GPUs idle so callers can safely fall back to eager execution.
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            cudaError_t e = cudaSetDevice(cc.dev_id);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[nemochonk] %s graph pre-launch cudaSetDevice(rank=%d) failed: %s\n",
                             what, r, cudaGetErrorString(e));
                return false;
            }
            if (step_args_src && step_args_bytes > 0) {
                e = cudaMemcpyAsync(cc.d_step_args, step_args_src, step_args_bytes, cudaMemcpyHostToDevice, cc.stream);
                if (e != cudaSuccess) {
                    std::fprintf(stderr, "[nemochonk] %s graph pre-launch args copy(rank=%d) failed: %s\n",
                                 what, r, cudaGetErrorString(e));
                    return false;
                }
            }
        }
        if (n_cards == 1) {
            cudaError_t e0 = cudaSetDevice(cards[0].dev_id);
            if (e0 == cudaSuccess) e0 = cudaGraphLaunch(ge0, cards[0].stream);
            if (e0 != cudaSuccess) {
                std::fprintf(stderr, "[nemochonk] %s graph launch failed on rank 0: %s\n",
                             what, cudaGetErrorString(e0));
                return false;
            }
            return true;
        }
        cudaGraphExec_t ges[2] = {ge0, ge1};
        if (!tp_pool.threads.empty()) {
            // Concurrent worker submission: if one worker fails while its peer blocks inside
            // cudaGraphLaunch waiting on P2P, returning to tp_pool.run's barrier would deadlock.
            // Abort immediately from the failing worker thread.
            tp_pool.run([&](int r) {
                auto & cc = cards[r];
                cudaError_t e = cudaSetDevice(cc.dev_id);
                if (e == cudaSuccess) e = cudaGraphLaunch(ges[r], cc.stream);
                if (e != cudaSuccess) {
                    std::fprintf(stderr, "[nemochonk] FATAL: %s graph launch failed on rank %d: %s; aborting to prevent P2P deadlock\n",
                                 what, r, cudaGetErrorString(e));
                    std::fflush(stderr);
                    std::abort();
                }
            });
            return true;
        }
        // Single-threaded async CUDA path: if rank 0 fails, neither graph was submitted and
        // callers may safely fall back; if rank 1 fails after rank 0 submitted, abort immediately.
        cudaError_t e0 = cudaSetDevice(cards[0].dev_id);
        if (e0 == cudaSuccess) e0 = cudaGraphLaunch(ges[0], cards[0].stream);
        if (e0 != cudaSuccess) {
            std::fprintf(stderr, "[nemochonk] %s graph launch failed on rank 0: %s\n",
                         what, cudaGetErrorString(e0));
            return false;
        }
        cudaError_t e1 = cudaSetDevice(cards[1].dev_id);
        if (e1 == cudaSuccess) e1 = cudaGraphLaunch(ges[1], cards[1].stream);
        if (e1 != cudaSuccess) {
            std::fprintf(stderr, "[nemochonk] FATAL: unilateral %s graph launch failure on rank 1 (%s) after rank 0 submitted; aborting to prevent P2P deadlock\n",
                         what, cudaGetErrorString(e1));
            std::fflush(stderr);
            std::abort();
        }
        return true;
    }

    void gemm_f16_tc(CardContext & cc, const half * W_f16, const float * d_X, float * d_Y,
                     int B, int N, int K) {
        gemm_f16_tc_ex(cc.cublas, cc.d_pf_x_f16, cc.stream, W_f16, d_X, d_Y, B, N, K, true);
    }

    void allreduce_batch_f32(float * d0, float * d1, int64_t N) {
        if (n_cards == 1) return;
        if (use_p2p) {
            // FP16 P2P all-reduce is opt-in (NEMOCHONK_PF_AR_FP16=1): it halves the PCIe payload
            // but is not bit-exact vs the FP32 reduction and can flip near-tied top-1 tokens.
            // The double-buffered single-barrier path measured no gain for FP32, so by default it
            // is used only together with FP16. Both toggles stay overridable.
            static const bool use_ar_fp16 = std::getenv("NEMOCHONK_PF_AR_FP16") && std::strcmp(std::getenv("NEMOCHONK_PF_AR_FP16"), "1") == 0;
            static const bool use_ar_db   = std::getenv("NEMOCHONK_PF_AR_DB")
                ? std::strcmp(std::getenv("NEMOCHONK_PF_AR_DB"), "0") != 0
                : use_ar_fp16;
            const int d0_dev = has_direct_p2p ? cards[0].dev_id : -1;
            const int d1_dev = has_direct_p2p ? cards[1].dev_id : -1;
            if (use_ar_db) {
                const int slot = (int)(pf_epoch & 1u);
                const uint32_t ep = ++pf_epoch;
                float * st0 = slot ? cards[0].d_pf_p2p_stage2 : cards[0].d_pf_p2p_stage;
                float * st1 = slot ? cards[1].d_pf_p2p_stage2 : cards[1].d_pf_p2p_stage;
                if (use_ar_fp16) {
                    run_p2p_pair([&](int r) {
                        if (r == 0) {
                            launch_p2p_allreduce_batch_f16_db(d0, cards[0].d_pf_p2p_send_f16,
                                                              reinterpret_cast<half *>(st1), reinterpret_cast<half *>(st0),
                                                              cards[1].d_pf_p2p_flag, cards[0].d_pf_p2p_flag, ep, N, cards[0].stream,
                                                              d1_dev, d0_dev);
                        } else {
                            launch_p2p_allreduce_batch_f16_db(d1, cards[1].d_pf_p2p_send_f16,
                                                              reinterpret_cast<half *>(st0), reinterpret_cast<half *>(st1),
                                                              cards[0].d_pf_p2p_flag, cards[1].d_pf_p2p_flag, ep, N, cards[1].stream,
                                                              d0_dev, d1_dev);
                        }
                    });
                } else {
                    run_p2p_pair([&](int r) {
                        if (r == 0) {
                            launch_p2p_allreduce_batch_f32_db(d0, st1, st0,
                                                              cards[1].d_pf_p2p_flag, cards[0].d_pf_p2p_flag, ep, N, cards[0].stream,
                                                              d1_dev, d0_dev);
                        } else {
                            launch_p2p_allreduce_batch_f32_db(d1, st0, st1,
                                                              cards[0].d_pf_p2p_flag, cards[1].d_pf_p2p_flag, ep, N, cards[1].stream,
                                                              d0_dev, d1_dev);
                        }
                    });
                }
            } else {
                pf_epoch += 2;
                uint32_t ep = pf_epoch - 1;
                run_p2p_pair([&](int r) {
                    if (r == 0) {
                        launch_p2p_allreduce_batch_f32(d0, cards[1].d_pf_p2p_stage, cards[0].d_pf_p2p_stage,
                                                       cards[1].d_pf_p2p_flag, cards[0].d_pf_p2p_flag, ep, N, cards[0].stream,
                                                       d1_dev, d0_dev);
                    } else {
                        launch_p2p_allreduce_batch_f32(d1, cards[0].d_pf_p2p_stage, cards[1].d_pf_p2p_stage,
                                                       cards[0].d_pf_p2p_flag, cards[1].d_pf_p2p_flag, ep, N, cards[1].stream,
                                                       d0_dev, d1_dev);
                    }
                });
            }
        } else {
            h_buf0.resize((size_t) N);
            h_buf1.resize((size_t) N);
            cudaSetDevice(cards[0].dev_id);
            cudaMemcpyAsync(h_buf0.data(), d0, (size_t) N * 4, cudaMemcpyDeviceToHost, cards[0].stream);
            cudaSetDevice(cards[1].dev_id);
            cudaMemcpyAsync(h_buf1.data(), d1, (size_t) N * 4, cudaMemcpyDeviceToHost, cards[1].stream);
            cudaSetDevice(cards[0].dev_id); cudaStreamSynchronize(cards[0].stream);
            cudaSetDevice(cards[1].dev_id); cudaStreamSynchronize(cards[1].stream);
            for (int64_t i = 0; i < N; ++i) h_buf0[(size_t) i] += h_buf1[(size_t) i];
            cudaSetDevice(cards[0].dev_id);
            cudaMemcpyAsync(d0, h_buf0.data(), (size_t) N * 4, cudaMemcpyHostToDevice, cards[0].stream);
            cudaSetDevice(cards[1].dev_id);
            cudaMemcpyAsync(d1, h_buf0.data(), (size_t) N * 4, cudaMemcpyHostToDevice, cards[1].stream);
        }
    }

    void allreduce_f32(float * d0, float * d1, int N) {
        if (n_cards == 1) return;
        if (use_p2p) {
            int s = p2p_slot;
            p2p_slot = (p2p_slot + 1) & 3; // 4-slot ring; 68 % 4 == 0!
            uint32_t * r0 = cards[0].d_p2p_ring + s * 3840;
            uint32_t * r1 = cards[1].d_p2p_ring + s * 3840;
            run_p2p_pair([&](int r) {
                if (r == 0) launch_p2p_allreduce_sum_f32(d0, r1, r0, N, cards[0].stream);
                else        launch_p2p_allreduce_sum_f32(d1, r0, r1, N, cards[1].stream);
            });
        } else {
            h_buf0.resize(N);
            h_buf1.resize(N);
            cudaSetDevice(cards[0].dev_id);
            cudaMemcpyAsync(h_buf0.data(), d0, N * sizeof(float), cudaMemcpyDeviceToHost, cards[0].stream);
            cudaSetDevice(cards[1].dev_id);
            cudaMemcpyAsync(h_buf1.data(), d1, N * sizeof(float), cudaMemcpyDeviceToHost, cards[1].stream);
            cudaSetDevice(cards[0].dev_id); cudaStreamSynchronize(cards[0].stream);
            cudaSetDevice(cards[1].dev_id); cudaStreamSynchronize(cards[1].stream);
            for (int i = 0; i < N; ++i) h_buf0[i] += h_buf1[i];
            cudaSetDevice(cards[0].dev_id);
            cudaMemcpyAsync(d0, h_buf0.data(), N * sizeof(float), cudaMemcpyHostToDevice, cards[0].stream);
            cudaSetDevice(cards[1].dev_id);
            cudaMemcpyAsync(d1, h_buf0.data(), N * sizeof(float), cudaMemcpyHostToDevice, cards[1].stream);
        }
    }

    // Emit the entire 40-layer forward pass onto cards[0..n_cards-1].stream.
    // When graph_mode=true, uses *_dev launchers reading d_step_args[0..1].
    void enqueue_step_body(int32_t token_id, int pos, bool graph_mode) {
        const auto & c = cfg;
        const int D = c.n_embd; // 3072
        const int H_gdp = gdp_h_loc();
        const int gdp_rows = gdp_proj_rows();
        const int gdp_g_off = gdp_gate_off();
        const int gdp_a_off = gdp_alpha_off();
        const int gdp_b_off = gdp_beta_off();
        const int H_mqa = mqa_h_loc();
        const int dsa_q = dsa_q_rows();
        const int dsa_rows = dsa_proj_rows();
        const int F_dense = ffn_dense_loc();
        const int F_exp = moe_f_loc();
        const int F_sh = moe_sh_loc();
        const int V_loc = v_loc();

        if (prof_on) {
            prof_steps++;
            cudaSetDevice(cards[0].dev_id);
            cudaEventRecord(ev_a, cards[0].stream);
        }

        // 1. Token embedding + 3-stream static HC init
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            cudaSetDevice(cc.dev_id);
            if (graph_mode) launch_q8_0_embed_lookup_dev(cc.tok_embd, cc.d_step_args, cc.d_cur, D, cc.stream);
            else            launch_q8_0_embed_lookup(cc.tok_embd, token_id, cc.d_cur, D, cc.stream);
            launch_hc_init_streams(cc.d_cur, cc.d_streams, D, cc.stream);
        }
        prof_mark(ms_embed);

        // 2. 40 trunk layers (TP=1 or TP=2)
        for (int il = 0; il < c.n_layer; ++il) {
            const LayerKind kind = c.layer_kind[il];
            const bool is_gdp = (kind != LayerKind::DSA_MOE);
            const bool is_moe = (kind == LayerKind::DSA_MOE || kind == LayerKind::GDP_MOE);

            for (int r = 0; r < n_cards; ++r) {
                auto & cc = cards[r];
                const auto & lw = cc.layers[il];
                auto & ls = cc.slot().states[il];
                cudaSetDevice(cc.dev_id);

                launch_hc_read_rmsnorm(cc.d_streams, lw.hc_attn_read, lw.attn_norm, cc.d_cur, D, c.rms_eps, cc.stream);
                if (is_moe) {
                    launch_hc_read_rmsnorm(cc.d_streams, lw.hc_moe_read, lw.ffn_pre_exp_norm, cc.d_shortcut, D, c.rms_eps, cc.stream);
                }
                const bool ov = overlap_ar && is_moe && !graph_mode && !prof_on;
                if (ov) {
                    // Routed-expert chain depends only on d_shortcut (pre-attention),
                    // and writes d_moe_lat_out = d_moe_ar_buf[0..768), disjoint from
                    // the attention output d_sub_out = d_moe_ar_buf[768..3840). Run it
                    // on a side stream alongside attention + its allreduce.
                    const int D_lat0 = c.moe_latent_size;
                    cudaEventRecord(cc.ev_side_start, cc.stream);
                    cudaStreamWaitEvent(cc.stream_side, cc.ev_side_start, 0);
                    launch_moe_route_f16(lw.moe_gate_inp_f16, cc.d_shortcut, lw.moe_exp_bias, cc.d_ov_logits,
                                         cc.d_ov_ids, cc.d_ov_w, D, c.n_expert, c.n_expert_used,
                                         c.expert_weights_scale, c.router_bias_on_logits, cc.stream_side);
                    if (r == 0 && cc.d_route_trace && layer_to_moel[il] >= 0) {
                        cudaMemcpyAsync(cc.d_route_trace + (size_t) layer_to_moel[il] * c.n_expert_used,
                                        cc.d_ov_ids, (size_t) c.n_expert_used * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, cc.stream_side);
                    }
                    launch_q8_0_repacked_gemv_f32(lw.moe_lat_down.qs2, lw.moe_lat_down.d, cc.d_shortcut, cc.d_ov_lat, D_lat0, D, 0.0f, false, cc.stream_side);
                    if (lw.moe_is_repacked_mxfp4) {
                        launch_mxfp4_repacked_moe_up_q8(lw.moe_up_qs, lw.moe_up_e, cc.d_ov_lat, cc.d_ov_ids,
                                                        cc.d_ov_qh, cc.d_moe_lat_out, c.n_expert_used, F_exp, c.relu_clamp, cc.stream_side, lw.moe_exp_ptrs);
                        launch_mxfp4_repacked_moe_down_accum(lw.moe_dn_qs, lw.moe_dn_e, cc.d_ov_qh, cc.d_ov_ids,
                                                             cc.d_ov_w, cc.d_ov_partials, cc.d_moe_lat_out, c.n_expert_used, D_lat0, F_exp, cc.stream_side, lw.moe_exp_ptrs);
                    } else {
                        launch_iq_moe_up(lw.moe_up_fmt, lw.moe_raw_up, cc.d_ov_lat, cc.d_ov_ids, cc.d_ov_qh,
                                         cc.iq_grids, c.n_expert_used, D_lat0, F_exp, c.relu_clamp, cc.stream_side, lw.moe_exp_ptrs);
                        launch_iq_moe_down_accum(lw.moe_dn_fmt, lw.moe_raw_dn, cc.d_ov_qh, cc.d_ov_ids, cc.d_ov_w,
                                                 cc.d_ov_partials, cc.d_moe_lat_out, cc.iq_grids, c.n_expert_used, D_lat0, F_exp, lw.moe_dn_off, cc.stream_side, lw.moe_exp_ptrs);
                    }
                    cudaEventRecord(cc.ev_side_done, cc.stream_side);
                }

                if (is_gdp) {
                    launch_q8_0_repacked_gemv_f32(lw.gdp_w_qkvgab.qs2, lw.gdp_w_qkvgab.d, cc.d_cur, cc.d_gdp_proj, gdp_rows, D, 0.0f, false, cc.stream);
                    if (r == 0) prof_mark(ms_gdp_proj);
                    launch_gdp_decode_f32(cc.d_gdp_proj, ls.conv_state, lw.gdp_conv_w, cc.d_mixed,
                                          cc.d_gdp_proj + gdp_a_off, lw.gdp_dt_b, lw.gdp_a, cc.d_gdp_proj + gdp_b_off,
                                          cc.d_gdp_proj + gdp_g_off, lw.gdp_norm, ls.ssm_state, cc.d_gdp_out,
                                          H_gdp, c.rms_eps, cc.stream);
                    if (r == 0) prof_mark(ms_gdp_state);
                    launch_q8_0_repacked_gemv_f32(lw.gdp_wo.qs2, lw.gdp_wo.d, cc.d_gdp_out, cc.d_sub_out, D, H_gdp * 64, 0.0f, false, cc.stream);
                } else {
                    if (!use_kv_gpu) {
                    launch_q8_0_repacked_gemv_f32(lw.mqa_w_qkvi.qs2, lw.mqa_w_qkvi.d, cc.d_cur, cc.d_dsa_proj, dsa_rows, D, 0.0f, false, cc.stream);
                    if (r == 0) prof_mark(ms_dsa_proj);

                    float * d_q = cc.d_dsa_proj;
                    float * d_k = cc.d_dsa_proj + dsa_q;
                    float * d_v = cc.d_dsa_proj + dsa_q + 256;
                    float * d_ik_raw = cc.d_dsa_proj + dsa_q + 512;

                    launch_layernorm_f32(d_ik_raw, lw.idx_k_norm_w, lw.idx_k_norm_b, cc.d_idx_k, 128, c.ln_eps, cc.stream);
                    if (graph_mode) {
                        launch_kv_cache_append_f16_dev(d_k, d_v, cc.d_idx_k, ls.k_cache, ls.v_cache, ls.idx_k_cache,
                                                       cc.d_step_args, 256, 128, cc.stream);
                    } else {
                        launch_kv_cache_append_f16(d_k, d_v, cc.d_idx_k, ls.k_cache, ls.v_cache, ls.idx_k_cache, pos, 256, 128, cc.stream);
                    }
                    const int n_kv = pos + 1;
                    if (n_kv <= c.indexer_top_k) {
                        if (graph_mode) {
                            launch_nope_mqa_decode_dev(d_q, ls.k_cache, ls.v_cache, cc.d_step_args, cc.d_mqa_out, H_mqa, 256, cc.stream);
                        } else {
                            launch_nope_mqa_decode_splitkv(d_q, ls.k_cache, ls.v_cache, nullptr, cc.d_mqa_out, cc.d_splitkv_partial, H_mqa, n_kv, cc.stream);
                        }
                    } else {
                        launch_layernorm_f32(cc.d_cur, lw.idx_q_norm_w, lw.idx_q_norm_b, cc.d_idx_q_in, D, c.ln_eps, cc.stream);
                        launch_q8_0_repacked_gemv_f32(lw.idx_q_b.qs2, lw.idx_q_b.d, cc.d_idx_q_in, cc.d_idx_q, 512, D, 0.0f, false, cc.stream);
                        launch_moe_route_f32(lw.idx_proj, cc.d_cur, nullptr, cc.d_idx_proj, cc.d_moe_ids, cc.d_moe_w, D, 4, 1, 1.0f, false, cc.stream);
                        if (graph_mode) {
                            launch_lightning_indexer_scores_dev(cc.d_idx_q, ls.idx_k_cache, cc.d_idx_proj, cc.d_idx_scores, cc.d_step_args, max_ctx, 4, 128, cc.stream);
                            launch_indexer_topk_mblk_dev(cc.d_idx_scores, cc.d_idx_top, cc.d_step_args, cc.d_topk_scratch, 1, max_ctx, c.indexer_top_k, 1, 1, cc.stream);
                        } else {
                            launch_lightning_indexer_scores(cc.d_idx_q, ls.idx_k_cache, cc.d_idx_proj, cc.d_idx_scores, n_kv, 4, 128, cc.stream);
                            launch_indexer_topk(cc.d_idx_scores, cc.d_idx_top, n_kv, c.indexer_top_k, cc.stream);
                        }
                        launch_nope_mqa_decode_splitkv(d_q, ls.k_cache, ls.v_cache, cc.d_idx_top, cc.d_mqa_out, cc.d_splitkv_partial, H_mqa, c.indexer_top_k, cc.stream);
                    }
                    if (r == 0) prof_mark(ms_dsa_attn);
                    launch_q8_0_repacked_gemv_f32(lw.mqa_wo.qs2, lw.mqa_wo.d, cc.d_mqa_out, cc.d_sub_out, D, H_mqa * 256, 0.0f, false, cc.stream);
                    } else {
                        launch_q8_0_repacked_gemv_f32(lw.mqa_w_qkvi.qs2, lw.mqa_w_qkvi.d, cc.d_cur, cc.d_dsa_proj, dsa_rows, D, 0.0f, false, cc.stream);
                        if (r == 0) {
                            launch_layernorm_f32(cc.d_dsa_proj + dsa_q + 512, lw.idx_k_norm_w, lw.idx_k_norm_b, cc.d_idx_k, 128, c.ln_eps, cc.stream);
                            if (pos + 1 > c.indexer_top_k) {
                                launch_layernorm_f32(cc.d_cur, lw.idx_q_norm_w, lw.idx_q_norm_b, cc.d_idx_q_in, D, c.ln_eps, cc.stream);
                                launch_q8_0_repacked_gemv_f32(lw.idx_q_b.qs2, lw.idx_q_b.d, cc.d_idx_q_in, cc.d_idx_q, 512, D, 0.0f, false, cc.stream);
                                launch_moe_route_f32(lw.idx_proj, cc.d_cur, nullptr, cc.d_idx_proj, cc.d_moe_ids, cc.d_moe_w, D, 4, 1, 1.0f, false, cc.stream);
                            }
                        }
                        cudaEventRecord(kv.ev_c_ready[r], cc.stream);
                    }
                }
            }
            if (!is_gdp && use_kv_gpu) {
                const int n_kv = pos + 1;
                cudaSetDevice(kv.dev_id);
                for (int r = 0; r < n_cards; ++r) cudaStreamWaitEvent(kv.stream, kv.ev_c_ready[r], 0);
                cudaMemcpyPeerAsync(kv.d_pf_dsa_proj[0], kv.dev_id, cards[0].d_dsa_proj, cards[0].dev_id, (size_t) dsa_rows * sizeof(float), kv.stream);
                if (n_cards > 1) {
                    cudaMemcpyPeerAsync(kv.d_pf_dsa_proj[1], kv.dev_id, cards[1].d_dsa_proj, cards[1].dev_id, (size_t) dsa_q * sizeof(float), kv.stream);
                }
                cudaMemcpyPeerAsync(kv.d_pf_idx_k, kv.dev_id, cards[0].d_idx_k, cards[0].dev_id, 128 * sizeof(float), kv.stream);
                auto & kvs = kv.slot();
                launch_kv_cache_append_f16(kv.d_pf_dsa_proj[0] + dsa_q, kv.d_pf_dsa_proj[0] + dsa_q + 256, kv.d_pf_idx_k,
                                           kvs.k_cache[il], kvs.v_cache[il], kvs.idx_k_cache[il], pos, 256, 128, kv.stream);
                if (n_kv <= c.indexer_top_k) {
                    for (int r = 0; r < n_cards; ++r) {
                        launch_nope_mqa_decode_splitkv(kv.d_pf_dsa_proj[r], kvs.k_cache[il], kvs.v_cache[il], nullptr, kv.d_pf_mqa_out[r], kv.d_splitkv_partial[r], H_mqa, n_kv, kv.stream);
                    }
                } else {
                    cudaMemcpyPeerAsync(kv.d_pf_idx_q, kv.dev_id, cards[0].d_idx_q, cards[0].dev_id, 512 * sizeof(float), kv.stream);
                    cudaMemcpyPeerAsync(kv.d_pf_idx_proj, kv.dev_id, cards[0].d_idx_proj, cards[0].dev_id, 4 * sizeof(float), kv.stream);
                    launch_lightning_indexer_scores(kv.d_pf_idx_q, kvs.idx_k_cache[il], kv.d_pf_idx_proj, kv.d_idx_scores, n_kv, 4, 128, kv.stream);
                    launch_indexer_topk_mblk_dev(kv.d_idx_scores, kv.d_idx_top, kv.d_step_args, kv.d_topk_scratch, 1, max_ctx, c.indexer_top_k, 1, 1, kv.stream);
                    for (int r = 0; r < n_cards; ++r) {
                        launch_nope_mqa_decode_splitkv(kv.d_pf_dsa_proj[r], kvs.k_cache[il], kvs.v_cache[il], kv.d_idx_top, kv.d_pf_mqa_out[r], kv.d_splitkv_partial[r], H_mqa, c.indexer_top_k, kv.stream);
                    }
                }
                for (int r = 0; r < n_cards; ++r) {
                    cudaMemcpyPeerAsync(cards[r].d_mqa_out, cards[r].dev_id, kv.d_pf_mqa_out[r], kv.dev_id, (size_t) dsa_q * sizeof(float), kv.stream);
                }
                cudaEventRecord(kv.ev_kv_done, kv.stream);
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    cudaStreamWaitEvent(cc.stream, kv.ev_kv_done, 0);
                    launch_q8_0_repacked_gemv_f32(lw.mqa_wo.qs2, lw.mqa_wo.d, cc.d_mqa_out, cc.d_sub_out, D, H_mqa * 256, 0.0f, false, cc.stream);
                }
            }

            prof_mark(is_gdp ? ms_gdp_proj : ms_dsa_proj);
            allreduce_f32(cards[0].d_sub_out, cards[1].d_sub_out, D);
            for (int r = 0; r < n_cards; ++r) {
                auto & cc = cards[r];
                const auto & lw = cc.layers[il];
                cudaSetDevice(cc.dev_id);
                launch_hc_write(cc.d_streams, lw.hc_attn_mix, lw.hc_attn_write, cc.d_sub_out, D, cc.stream);
                if (ablate_active && cc.ablate_dir_layer[il] != nullptr) {
                    launch_hc_ablate_streams_batch(cc.d_streams, cc.ablate_dir_layer[il], 1, D,
                                                   ablate_scale, ablate_mode, cc.stream);
                }
            }
            prof_mark(ms_allreduce);

            if (kind == LayerKind::GDP_ONLY) continue;

            if (kind == LayerKind::GDP_DENSE) {
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    launch_hc_read_rmsnorm(cc.d_streams, lw.hc_ffn_read, lw.ffn_norm, cc.d_cur, D, c.rms_eps, cc.stream);
                    launch_q8_0_repacked_gemv_f32(lw.ffn_up.qs2, lw.ffn_up.d,   cc.d_cur,     cc.d_ffn_hid, F_dense, D,       c.relu_clamp, false, cc.stream);
                    launch_q8_0_repacked_gemv_f32(lw.ffn_down.qs2, lw.ffn_down.d, cc.d_ffn_hid, cc.d_sub_out, D,       F_dense, 0.0f,         false, cc.stream);
                }
                prof_mark(ms_dense_ffn);
                allreduce_f32(cards[0].d_sub_out, cards[1].d_sub_out, D);
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    launch_hc_write(cc.d_streams, lw.hc_ffn_mix, lw.hc_ffn_write, cc.d_sub_out, D, cc.stream);
                    if (ablate_active && cc.ablate_dir_layer[il] != nullptr) {
                        launch_hc_ablate_streams_batch(cc.d_streams, cc.ablate_dir_layer[il], 1, D,
                                                       ablate_scale, ablate_mode, cc.stream);
                    }
                }
                prof_mark(ms_allreduce);
            } else {
                const int D_lat = c.moe_latent_size; // 768
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    launch_hc_read_rmsnorm(cc.d_streams, lw.hc_ffn_read, lw.ffn_norm, cc.d_cur, D, c.rms_eps, cc.stream);

                    // FP16 vectorized router + latent_down
                    const bool ov2 = overlap_ar && !graph_mode && !prof_on;
                    if (!ov2) {
                    launch_moe_route_f16(lw.moe_gate_inp_f16, cc.d_shortcut, lw.moe_exp_bias, cc.d_moe_logits,
                                         cc.d_moe_ids, cc.d_moe_w, D, c.n_expert, c.n_expert_used,
                                         c.expert_weights_scale, c.router_bias_on_logits, cc.stream);
                    if (r == 0 && cc.d_route_trace && layer_to_moel[il] >= 0) {
                        cudaMemcpyAsync(cc.d_route_trace + (size_t) layer_to_moel[il] * c.n_expert_used,
                                        cc.d_moe_ids, (size_t) c.n_expert_used * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, cc.stream);
                    }
                    launch_q8_0_repacked_gemv_f32(lw.moe_lat_down.qs2, lw.moe_lat_down.d, cc.d_shortcut, cc.d_moe_lat, D_lat, D, 0.0f, false, cc.stream);
                    if (r == 0) prof_mark(ms_moe_route_lat);

                    // Routed experts (fast Volta repacked MXFP4 or IQ2/IQ3/IQ4_XS/Q2_K..Q6_K)
                    if (lw.moe_is_repacked_mxfp4) {
                        launch_mxfp4_repacked_moe_up_q8(lw.moe_up_qs, lw.moe_up_e, cc.d_moe_lat, cc.d_moe_ids,
                                                        cc.d_moe_qh, cc.d_moe_lat_out, c.n_expert_used, F_exp, c.relu_clamp, cc.stream, lw.moe_exp_ptrs);
                        launch_mxfp4_repacked_moe_down_accum(lw.moe_dn_qs, lw.moe_dn_e, cc.d_moe_qh, cc.d_moe_ids,
                                                             cc.d_moe_w, cc.d_moe_partials, cc.d_moe_lat_out, c.n_expert_used, D_lat, F_exp, cc.stream, lw.moe_exp_ptrs);
                    } else {
                        launch_iq_moe_up(lw.moe_up_fmt, lw.moe_raw_up, cc.d_moe_lat, cc.d_moe_ids, cc.d_moe_qh,
                                         cc.iq_grids, c.n_expert_used, D_lat, F_exp, c.relu_clamp, cc.stream, lw.moe_exp_ptrs);
                        launch_iq_moe_down_accum(lw.moe_dn_fmt, lw.moe_raw_dn, cc.d_moe_qh, cc.d_moe_ids, cc.d_moe_w,
                                                 cc.d_moe_partials, cc.d_moe_lat_out, cc.iq_grids, c.n_expert_used, D_lat, F_exp, lw.moe_dn_off, cc.stream, lw.moe_exp_ptrs);
                    }
                    if (r == 0) prof_mark(ms_moe_mxfp4);
                    }

                    // Shared expert partial (writes into d_sub_out = d_moe_ar_buf + 768)
                    launch_q8_0_repacked_gemv_f32(lw.moe_sh_up.qs2, lw.moe_sh_up.d,   cc.d_cur,        cc.d_moe_sh_hid, F_sh, D,    c.relu_clamp, false, cc.stream);
                    launch_q8_0_repacked_gemv_f32(lw.moe_sh_down.qs2, lw.moe_sh_down.d, cc.d_moe_sh_hid, cc.d_sub_out,    D,    F_sh, 0.0f,         false, cc.stream);
                }

                prof_mark(ms_moe_shared);
                if (overlap_ar && !graph_mode && !prof_on) {
                    for (int r = 0; r < n_cards; ++r) {
                        auto & cc = cards[r];
                        cudaSetDevice(cc.dev_id);
                        cudaStreamWaitEvent(cc.stream, cc.ev_side_done, 0);
                    }
                }
                // SINGLE FUSED 15 KB P2P ALLREDUCE for both d_moe_lat_out[768] + d_sub_out[3072]!
                allreduce_f32(cards[0].d_moe_ar_buf, cards[1].d_moe_ar_buf, D_lat + D);

                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    if (r == 0) prof_mark(ms_allreduce);
                    launch_rmsnorm_f32(cc.d_moe_lat_out, lw.ffn_routed_norm, cc.d_moe_lat, D_lat, c.rms_eps, cc.stream);
                    launch_q8_0_repacked_gemv_f32(lw.moe_lat_up.qs2, lw.moe_lat_up.d, cc.d_moe_lat, cc.d_sub_out, D, D_lat, 0.0f, true, cc.stream);
                    launch_hc_write(cc.d_streams, lw.hc_ffn_mix, lw.hc_ffn_write, cc.d_sub_out, D, cc.stream);
                    if (ablate_active && cc.ablate_dir_layer[il] != nullptr) {
                        launch_hc_ablate_streams_batch(cc.d_streams, cc.ablate_dir_layer[il], 1, D,
                                                       ablate_scale, ablate_mode, cc.stream);
                    }
                }
                prof_mark(ms_moe_shared);
            }
        }

        // 3. Final HC head read + output_norm + LM head argmax (+ P2P sync in TP=2)
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            cudaSetDevice(cc.dev_id);
            launch_hc_read_rmsnorm(cc.d_streams, cc.hc_head_read, cc.output_norm, cc.d_cur, D, c.rms_eps, cc.stream);
            launch_q8_0_repacked_vocab_argmax(cc.output_local.qs2, cc.output_local.d, cc.d_cur, cc.d_arg_bvals, cc.d_arg_bids,
                                     cc.d_arg_val, cc.d_arg_id, V_loc, D, r * V_loc, cc.stream);
        }
        if (n_cards > 1 && use_p2p) {
            run_p2p_pair([&](int r) {
                if (r == 0) launch_p2p_greedy_sync(cards[0].d_arg_val, cards[0].d_arg_id, cards[1].d_p2p_greedy, cards[0].d_p2p_greedy, cards[0].stream);
                else        launch_p2p_greedy_sync(cards[1].d_arg_val, cards[1].d_arg_id, cards[0].d_p2p_greedy, cards[1].d_p2p_greedy, cards[1].stream);
            });
        }
    }

    int32_t read_greedy_result(bool * out_error = nullptr) {
        if (out_error) *out_error = false;
        auto check = [&](int r, cudaError_t e) -> bool {
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[nemochonk] read_greedy_result failed on rank %d: %s\n",
                             r, cudaGetErrorString(e));
                if (out_error) *out_error = true;
                return false;
            }
            return true;
        };
        if (n_cards == 1) {
            int32_t tok = 0;
            if (!check(0, cudaSetDevice(cards[0].dev_id))) return -1;
            if (!check(0, cudaMemcpyAsync(&tok, cards[0].d_arg_id, sizeof(int32_t), cudaMemcpyDeviceToHost, cards[0].stream))) return -1;
            if (!check(0, cudaStreamSynchronize(cards[0].stream))) return -1;
            prof_mark(ms_lm_head);
            return tok;
        }
        if (use_p2p) {
            int32_t tok = 0;
            if (!check(0, cudaSetDevice(cards[0].dev_id))) return -1;
            if (!check(0, cudaMemcpyAsync(&tok, cards[0].d_arg_id, sizeof(int32_t), cudaMemcpyDeviceToHost, cards[0].stream))) return -1;
            if (!check(0, cudaStreamSynchronize(cards[0].stream))) return -1;
            if (!check(1, cudaSetDevice(cards[1].dev_id))) return -1;
            if (!check(1, cudaStreamSynchronize(cards[1].stream))) return -1;
            prof_mark(ms_lm_head);
            return tok;
        } else {
            float v0 = -1e38f, v1 = -1e38f;
            int32_t id0 = 0, id1 = 0;
            if (!check(0, cudaSetDevice(cards[0].dev_id))) return -1;
            if (!check(0, cudaMemcpyAsync(&v0, cards[0].d_arg_val, sizeof(float), cudaMemcpyDeviceToHost, cards[0].stream))) return -1;
            if (!check(0, cudaMemcpyAsync(&id0, cards[0].d_arg_id, sizeof(int32_t), cudaMemcpyDeviceToHost, cards[0].stream))) return -1;
            if (!check(1, cudaSetDevice(cards[1].dev_id))) return -1;
            if (!check(1, cudaMemcpyAsync(&v1, cards[1].d_arg_val, sizeof(float), cudaMemcpyDeviceToHost, cards[1].stream))) return -1;
            if (!check(1, cudaMemcpyAsync(&id1, cards[1].d_arg_id, sizeof(int32_t), cudaMemcpyDeviceToHost, cards[1].stream))) return -1;
            if (!check(0, cudaSetDevice(cards[0].dev_id))) return -1;
            if (!check(0, cudaStreamSynchronize(cards[0].stream))) return -1;
            if (!check(1, cudaSetDevice(cards[1].dev_id))) return -1;
            if (!check(1, cudaStreamSynchronize(cards[1].stream))) return -1;
            prof_mark(ms_lm_head);
            return (v1 > v0 || (v1 == v0 && id1 < id0)) ? id1 : id0;
        }
    }

    static void destroy_graph_pair(int dev0, int dev1,
                                   cudaGraph_t & g0, cudaGraph_t & g1,
                                   cudaGraphExec_t & ge0, cudaGraphExec_t & ge1) {
        auto clean = [](int dev, cudaGraph_t & g, cudaGraphExec_t & ge) {
            if (dev < 0) return;
            cudaSetDevice(dev);
            if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
            if (g)  { cudaGraphDestroy(g); g = nullptr; }
        };
        clean(dev0, g0, ge0);
        clean(dev1, g1, ge1);
    }

    template<typename EnqueueFn>
    bool capture_graph_pair(const char * name, bool & failed_latch,
                            cudaGraph_t & g0, cudaGraph_t & g1,
                            cudaGraphExec_t & ge0, cudaGraphExec_t & ge1,
                            EnqueueFn && enqueue_fn) {
        if (failed_latch) return false;
        if (ge0 && (n_cards == 1 || ge1)) return true;
        const int dev1 = (n_cards > 1) ? cards[1].dev_id : -1;
        destroy_graph_pair(cards[0].dev_id, dev1, g0, g1, ge0, ge1);
        cudaSetDevice(cards[0].dev_id);
        cudaError_t b0 = cudaStreamBeginCapture(cards[0].stream, cudaStreamCaptureModeThreadLocal);
        if (b0 != cudaSuccess) {
            failed_latch = true;
            std::fprintf(stderr, "[%s] BeginCapture(0) failed: %s\n", name, cudaGetErrorString(b0));
            return false;
        }
        if (n_cards > 1) {
            cudaSetDevice(cards[1].dev_id);
            cudaError_t b1 = cudaStreamBeginCapture(cards[1].stream, cudaStreamCaptureModeThreadLocal);
            if (b1 != cudaSuccess) {
                cudaSetDevice(cards[0].dev_id);
                cudaGraph_t tmp = nullptr;
                cudaStreamEndCapture(cards[0].stream, &tmp);
                if (tmp) cudaGraphDestroy(tmp);
                failed_latch = true;
                std::fprintf(stderr, "[%s] BeginCapture(1) failed: %s\n", name, cudaGetErrorString(b1));
                return false;
            }
        }
        capturing_graphs = true;
        enqueue_fn();
        capturing_graphs = false;
        cudaSetDevice(cards[0].dev_id);
        cudaError_t e0 = cudaStreamEndCapture(cards[0].stream, &g0);
        cudaError_t e1 = cudaSuccess;
        if (n_cards > 1) {
            cudaSetDevice(cards[1].dev_id);
            e1 = cudaStreamEndCapture(cards[1].stream, &g1);
        }
        if (e0 != cudaSuccess || e1 != cudaSuccess || !g0 || (n_cards > 1 && !g1)) {
            destroy_graph_pair(cards[0].dev_id, dev1, g0, g1, ge0, ge1);
            failed_latch = true;
            std::fprintf(stderr, "[%s] EndCapture failed: %s / %s\n", name, cudaGetErrorString(e0), cudaGetErrorString(e1));
            return false;
        }
        cudaSetDevice(cards[0].dev_id);
        e0 = cudaGraphInstantiate(&ge0, g0, nullptr, nullptr, 0);
        if (n_cards > 1) {
            cudaSetDevice(cards[1].dev_id);
            e1 = cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0);
        }
        if (e0 != cudaSuccess || e1 != cudaSuccess || !ge0 || (n_cards > 1 && !ge1)) {
            destroy_graph_pair(cards[0].dev_id, dev1, g0, g1, ge0, ge1);
            failed_latch = true;
            std::fprintf(stderr, "[%s] Instantiate failed: %s / %s\n", name, cudaGetErrorString(e0), cudaGetErrorString(e1));
            return false;
        }
        return true;
    }

    bool ensure_sparse_graph() {
        return capture_graph_pair("sparse_graph", hslot().sparse_graph_failed,
                                  cards[0].slot().graph_sparse, cards[1].slot().graph_sparse,
                                  cards[0].slot().graph_exec_sparse, cards[1].slot().graph_exec_sparse,
                                  [&]() {
                                      p2p_slot = 0;
                                      enqueue_step_body(0, cfg.indexer_top_k, true);
                                  });
    }

    bool ensure_dense_graph() {
        return capture_graph_pair("dense_graph", hslot().dense_graph_failed,
                                  cards[0].slot().graph_dense, cards[1].slot().graph_dense,
                                  cards[0].slot().graph_exec_dense, cards[1].slot().graph_exec_dense,
                                  [&]() {
                                      p2p_slot = 0;
                                      enqueue_step_body(0, 0, true);
                                  });
    }
    void allreduce_v4_f32(float * d0, float * d1, int n_floats) {
        if (n_cards == 1) return;
        const int slot = p2p_v4_slot;
        p2p_v4_slot = (p2p_v4_slot + 1) & 3;
        const size_t off = (size_t) slot * (4 * 3840);
        run_p2p_pair([&](int r) {
            if (r == 0) launch_p2p_allreduce_sum_f32(d0, cards[1].d_v4_p2p_ring + off, cards[0].d_v4_p2p_ring + off, n_floats, cards[0].stream);
            else        launch_p2p_allreduce_sum_f32(d1, cards[0].d_v4_p2p_ring + off, cards[1].d_v4_p2p_ring + off, n_floats, cards[1].stream);
        });
    }

    void enqueue_mtp_step_body(bool sparse, bool need_tok) {
        const auto & c = cfg;
        const int D = c.n_embd;
        const int D_lat = c.moe_latent_size;
        const int H_mqa = mqa_h_loc();
        const int dsa_q = dsa_q_rows();
        const int dsa_rows = dsa_proj_rows();
        const int F_exp = moe_f_loc();
        const int F_sh = moe_sh_loc();
        const int V_loc = v_loc();

        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            const auto & mw = cc.mtp;
            const auto & lw = mw.lw;
            auto & ls = cc.slot().mtp_state;
            cudaSetDevice(cc.dev_id);

            launch_mtp_enorm_hnorm_concat_dev(cc.tok_embd, cc.d_mtp_args, cc.d_mtp_h_in,
                                              mw.enorm, mw.hnorm, cc.d_mtp_eh, D, c.rms_eps, cc.stream);
            launch_q8_0_repacked_gemv_f32(mw.eh_proj.qs2, mw.eh_proj.d, cc.d_mtp_eh, cc.d_mtp_x, D, 2 * D, 0.0f, false, cc.stream);

            launch_rmsnorm_f32(cc.d_mtp_x, lw.attn_norm, cc.d_cur, D, c.rms_eps, cc.stream);
            launch_q8_0_repacked_gemv_f32(lw.mqa_w_qkvi.qs2, lw.mqa_w_qkvi.d, cc.d_cur, cc.d_dsa_proj, dsa_rows, D, 0.0f, false, cc.stream);
            float * d_q = cc.d_dsa_proj;
            float * d_k = cc.d_dsa_proj + dsa_q;
            float * d_v = cc.d_dsa_proj + dsa_q + 256;
            float * d_ik = cc.d_dsa_proj + dsa_q + 512;
            if (!use_kv_gpu) {
                launch_layernorm_f32(d_ik, lw.idx_k_norm_w, lw.idx_k_norm_b, cc.d_idx_k, 128, c.ln_eps, cc.stream);
                launch_kv_cache_append_f16_dev(d_k, d_v, cc.d_idx_k, ls.k_cache, ls.v_cache, ls.idx_k_cache, cc.d_mtp_args, 256, 128, cc.stream);
                if (!need_tok) continue;
                if (!sparse) {
                    launch_nope_mqa_decode_dev(d_q, ls.k_cache, ls.v_cache, cc.d_mtp_args, cc.d_mqa_out, H_mqa, 256, cc.stream);
                } else {
                    launch_layernorm_f32(cc.d_cur, lw.idx_q_norm_w, lw.idx_q_norm_b, cc.d_idx_q_in, D, c.ln_eps, cc.stream);
                    launch_q8_0_repacked_gemv_f32(lw.idx_q_b.qs2, lw.idx_q_b.d, cc.d_idx_q_in, cc.d_idx_q, 512, D, 0.0f, false, cc.stream);
                    launch_moe_route_f32(lw.idx_proj, cc.d_cur, nullptr, cc.d_idx_proj, cc.d_moe_ids, cc.d_moe_w, D, 4, 1, 1.0f, false, cc.stream);
                    launch_lightning_indexer_scores_dev(cc.d_idx_q, ls.idx_k_cache, cc.d_idx_proj, cc.d_idx_scores, cc.d_mtp_args, max_ctx, 4, 128, cc.stream);
                    launch_indexer_topk_mblk_dev(cc.d_idx_scores, cc.d_idx_top, cc.d_mtp_args, cc.d_topk_scratch, 1, max_ctx, c.indexer_top_k, 1, 1, cc.stream);
                    launch_nope_mqa_decode_splitkv(d_q, ls.k_cache, ls.v_cache, cc.d_idx_top, cc.d_mqa_out, cc.d_splitkv_partial, H_mqa, c.indexer_top_k, cc.stream);
                }
                launch_q8_0_repacked_gemv_f32(lw.mqa_wo.qs2, lw.mqa_wo.d, cc.d_mqa_out, cc.d_sub_out, D, dsa_q, 0.0f, false, cc.stream);
            } else {
                if (r == 0) {
                    launch_layernorm_f32(d_ik, lw.idx_k_norm_w, lw.idx_k_norm_b, cc.d_idx_k, 128, c.ln_eps, cc.stream);
                    if (need_tok && sparse) {
                        launch_layernorm_f32(cc.d_cur, lw.idx_q_norm_w, lw.idx_q_norm_b, cc.d_idx_q_in, D, c.ln_eps, cc.stream);
                        launch_q8_0_repacked_gemv_f32(lw.idx_q_b.qs2, lw.idx_q_b.d, cc.d_idx_q_in, cc.d_idx_q, 512, D, 0.0f, false, cc.stream);
                        launch_moe_route_f32(lw.idx_proj, cc.d_cur, nullptr, cc.d_idx_proj, cc.d_moe_ids, cc.d_moe_w, D, 4, 1, 1.0f, false, cc.stream);
                    }
                }
                cudaEventRecord(kv.ev_c_ready[r], cc.stream);
            }
        }
        if (use_kv_gpu) {
            cudaSetDevice(kv.dev_id);
            cudaStreamWaitEvent(kv.stream, kv.ev_c_ready[0], 0);
            if (need_tok && n_cards > 1) cudaStreamWaitEvent(kv.stream, kv.ev_c_ready[1], 0);
            cudaMemcpyPeerAsync(kv.d_pf_dsa_proj[0], kv.dev_id, cards[0].d_dsa_proj, cards[0].dev_id, (size_t) dsa_rows * sizeof(float), kv.stream);
            cudaMemcpyPeerAsync(kv.d_pf_idx_k, kv.dev_id, cards[0].d_idx_k, cards[0].dev_id, 128 * sizeof(float), kv.stream);
            auto & kvs = kv.slot();
            launch_kv_cache_append_f16_dev(kv.d_pf_dsa_proj[0] + dsa_q, kv.d_pf_dsa_proj[0] + dsa_q + 256, kv.d_pf_idx_k,
                                           kvs.mtp_k_cache, kvs.mtp_v_cache, kvs.mtp_idx_k_cache, kv.d_mtp_args, 256, 128, kv.stream);
            if (!need_tok) {
                cudaEventRecord(kv.ev_kv_done, kv.stream);
                cudaSetDevice(cards[0].dev_id);
                cudaStreamWaitEvent(cards[0].stream, kv.ev_kv_done, 0);
                return;
            }
            if (n_cards > 1) {
                cudaMemcpyPeerAsync(kv.d_pf_dsa_proj[1], kv.dev_id, cards[1].d_dsa_proj, cards[1].dev_id, (size_t) dsa_q * sizeof(float), kv.stream);
            }
            if (!sparse) {
                for (int r = 0; r < n_cards; ++r) {
                    launch_nope_mqa_decode_dev(kv.d_pf_dsa_proj[r], kvs.mtp_k_cache, kvs.mtp_v_cache, kv.d_mtp_args, kv.d_pf_mqa_out[r], H_mqa, 256, kv.stream);
                }
            } else {
                cudaMemcpyPeerAsync(kv.d_pf_idx_q, kv.dev_id, cards[0].d_idx_q, cards[0].dev_id, 512 * sizeof(float), kv.stream);
                cudaMemcpyPeerAsync(kv.d_pf_idx_proj, kv.dev_id, cards[0].d_idx_proj, cards[0].dev_id, 4 * sizeof(float), kv.stream);
                launch_lightning_indexer_scores_dev(kv.d_pf_idx_q, kvs.mtp_idx_k_cache, kv.d_pf_idx_proj, kv.d_idx_scores, kv.d_mtp_args, max_ctx, 4, 128, kv.stream);
                launch_indexer_topk_mblk_dev(kv.d_idx_scores, kv.d_idx_top, kv.d_mtp_args, kv.d_topk_scratch, 1, max_ctx, c.indexer_top_k, 1, 1, kv.stream);
                for (int r = 0; r < n_cards; ++r) {
                    launch_nope_mqa_decode_splitkv(kv.d_pf_dsa_proj[r], kvs.mtp_k_cache, kvs.mtp_v_cache, kv.d_idx_top, kv.d_pf_mqa_out[r], kv.d_splitkv_partial[r], H_mqa, c.indexer_top_k, kv.stream);
                }
            }
            for (int r = 0; r < n_cards; ++r) {
                cudaMemcpyPeerAsync(cards[r].d_mqa_out, cards[r].dev_id, kv.d_pf_mqa_out[r], kv.dev_id, (size_t) dsa_q * sizeof(float), kv.stream);
            }
            cudaEventRecord(kv.ev_kv_done, kv.stream);
            for (int r = 0; r < n_cards; ++r) {
                auto & cc = cards[r];
                const auto & lw = cc.mtp.lw;
                cudaSetDevice(cc.dev_id);
                cudaStreamWaitEvent(cc.stream, kv.ev_kv_done, 0);
                launch_q8_0_repacked_gemv_f32(lw.mqa_wo.qs2, lw.mqa_wo.d, cc.d_mqa_out, cc.d_sub_out, D, dsa_q, 0.0f, false, cc.stream);
            }
        }
        if (!need_tok) return;
        allreduce_f32(cards[0].d_sub_out, cards[1].d_sub_out, D);

        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            const auto & lw = cc.mtp.lw;
            cudaSetDevice(cc.dev_id);
            launch_vec_add2_f32(cc.d_mtp_x, cc.d_sub_out, cc.d_mtp_x, D, cc.stream);

            launch_rmsnorm_f32(cc.d_mtp_x, lw.ffn_norm, cc.d_cur, D, c.rms_eps, cc.stream);
            launch_moe_route_f16(lw.moe_gate_inp_f16, cc.d_cur, lw.moe_exp_bias, cc.d_moe_logits,
                                 cc.d_moe_ids, cc.d_moe_w, D, c.n_expert, c.n_expert_used,
                                 c.expert_weights_scale, c.router_bias_on_logits, cc.stream);
            launch_q8_0_repacked_gemv_f32(lw.moe_lat_down.qs2, lw.moe_lat_down.d, cc.d_cur, cc.d_moe_lat, D_lat, D, 0.0f, false, cc.stream);
            if (lw.moe_is_repacked_mxfp4) {
                launch_mxfp4_repacked_moe_up_q8(lw.moe_up_qs, lw.moe_up_e, cc.d_moe_lat, cc.d_moe_ids,
                                                cc.d_moe_qh, cc.d_moe_lat_out, c.n_expert_used, F_exp, c.relu_clamp, cc.stream);
                launch_mxfp4_repacked_moe_down_accum(lw.moe_dn_qs, lw.moe_dn_e, cc.d_moe_qh, cc.d_moe_ids,
                                                     cc.d_moe_w, cc.d_moe_partials, cc.d_moe_lat_out, c.n_expert_used, D_lat, F_exp, cc.stream);
            } else {
                launch_iq_moe_up(lw.moe_up_fmt, lw.moe_raw_up, cc.d_moe_lat, cc.d_moe_ids, cc.d_moe_qh,
                                 cc.iq_grids, c.n_expert_used, D_lat, F_exp, c.relu_clamp, cc.stream);
                launch_iq_moe_down_accum(lw.moe_dn_fmt, lw.moe_raw_dn, cc.d_moe_qh, cc.d_moe_ids, cc.d_moe_w,
                                         cc.d_moe_partials, cc.d_moe_lat_out, cc.iq_grids, c.n_expert_used, D_lat, F_exp, lw.moe_dn_off, cc.stream);
            }
            launch_q8_0_repacked_gemv_f32(lw.moe_sh_up.qs2, lw.moe_sh_up.d, cc.d_cur, cc.d_moe_sh_hid, F_sh, D, c.relu_clamp, false, cc.stream);
            launch_q8_0_repacked_gemv_f32(lw.moe_sh_down.qs2, lw.moe_sh_down.d, cc.d_moe_sh_hid, cc.d_sub_out, D, F_sh, 0.0f, false, cc.stream);
        }
        allreduce_f32(cards[0].d_moe_ar_buf, cards[1].d_moe_ar_buf, D_lat + D);

        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            const auto & mw = cc.mtp;
            const auto & lw = mw.lw;
            cudaSetDevice(cc.dev_id);
            launch_rmsnorm_f32(cc.d_moe_lat_out, lw.ffn_routed_norm, cc.d_moe_lat, D_lat, c.rms_eps, cc.stream);
            launch_q8_0_repacked_gemv_f32(lw.moe_lat_up.qs2, lw.moe_lat_up.d, cc.d_moe_lat, cc.d_sub_out, D, D_lat, 0.0f, true, cc.stream);
            launch_vec_add2_f32(cc.d_mtp_x, cc.d_sub_out, cc.d_mtp_x, D, cc.stream);
            launch_rmsnorm_f32(cc.d_mtp_x, mw.shared_head_norm, cc.d_mtp_h_out, D, c.rms_eps, cc.stream);
            if (need_tok) {
                launch_q8_0_repacked_vocab_argmax(cc.output_local.qs2, cc.output_local.d, cc.d_mtp_h_out,
                                                  cc.d_arg_bvals, cc.d_arg_bids, cc.d_arg_val, cc.d_arg_id,
                                                  V_loc, D, r * V_loc, cc.stream);
            }
        }
        if (need_tok && n_cards > 1 && use_p2p) {
            run_p2p_pair([&](int r) {
                if (r == 0) launch_p2p_greedy_sync(cards[0].d_arg_val, cards[0].d_arg_id, cards[1].d_p2p_greedy, cards[0].d_p2p_greedy, cards[0].stream);
                else        launch_p2p_greedy_sync(cards[1].d_arg_val, cards[1].d_arg_id, cards[0].d_p2p_greedy, cards[1].d_p2p_greedy, cards[1].stream);
            });
        }
    }

    bool ensure_mtp_graph(bool sparse, bool need_tok) {
        const int idx = (sparse ? 2 : 0) + (need_tok ? 1 : 0);
        auto & s0 = cards[0].slot();
        auto & s1 = cards[1].slot();
        auto & g0  = sparse ? (need_tok ? s0.graph_mtp_sparse_tok      : s0.graph_mtp_sparse_kv)
                            : (need_tok ? s0.graph_mtp_dense_tok       : s0.graph_mtp_dense_kv);
        auto & g1  = sparse ? (need_tok ? s1.graph_mtp_sparse_tok      : s1.graph_mtp_sparse_kv)
                            : (need_tok ? s1.graph_mtp_dense_tok       : s1.graph_mtp_dense_kv);
        auto & ge0 = sparse ? (need_tok ? s0.graph_exec_mtp_sparse_tok : s0.graph_exec_mtp_sparse_kv)
                            : (need_tok ? s0.graph_exec_mtp_dense_tok  : s0.graph_exec_mtp_dense_kv);
        auto & ge1 = sparse ? (need_tok ? s1.graph_exec_mtp_sparse_tok : s1.graph_exec_mtp_sparse_kv)
                            : (need_tok ? s1.graph_exec_mtp_dense_tok  : s1.graph_exec_mtp_dense_kv);
        return capture_graph_pair("mtp_graph", hslot().mtp_graph_failed[idx], g0, g1, ge0, ge1, [&]() {
            p2p_slot = 0;
            enqueue_mtp_step_body(sparse, need_tok);
        });
    }

    int32_t run_mtp_step(int32_t tok, const float * h0, const float * h1, int pos, bool need_tok) {
        const int D = cfg.n_embd;
        const int32_t h_args[2] = {tok, pos};
        const bool sparse = (pos >= cfg.indexer_top_k);
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            cudaSetDevice(cc.dev_id);
            cudaMemcpyAsync(cc.d_mtp_args, h_args, sizeof(h_args), cudaMemcpyHostToDevice, cc.stream);
            cudaMemcpyAsync(cc.d_mtp_h_in, r == 0 ? h0 : h1, (size_t) D * sizeof(float), cudaMemcpyDeviceToDevice, cc.stream);
        }
        if (use_kv_gpu) {
            cudaSetDevice(kv.dev_id);
            cudaMemcpyAsync(kv.d_mtp_args, h_args, sizeof(h_args), cudaMemcpyHostToDevice, kv.stream);
        }
        if (use_cuda_graph && can_graph_mtp() && ensure_mtp_graph(sparse, need_tok)) {
            auto & s0 = cards[0].slot();
            auto & s1 = cards[1].slot();
            auto ge0 = sparse ? (need_tok ? s0.graph_exec_mtp_sparse_tok : s0.graph_exec_mtp_sparse_kv)
                              : (need_tok ? s0.graph_exec_mtp_dense_tok  : s0.graph_exec_mtp_dense_kv);
            auto ge1 = sparse ? (need_tok ? s1.graph_exec_mtp_sparse_tok : s1.graph_exec_mtp_sparse_kv)
                              : (need_tok ? s1.graph_exec_mtp_dense_tok  : s1.graph_exec_mtp_dense_kv);
            if (!launch_graph_checked("mtp", ge0, ge1)) {
                p2p_slot = 0;
                enqueue_mtp_step_body(sparse, need_tok);
            }
        } else {
            p2p_slot = 0;
            enqueue_mtp_step_body(sparse, need_tok);
        }
        return need_tok ? read_greedy_result() : 0;
    }

    void enqueue_verify4_body(bool sparse) {
        auto gemm4 = [](CardContext & cc, const RepackedQ8_0 & W, const float * x, float * y, int N, int K, float clamp = 0.0f, bool accum = false) {
            launch_quant_q8_1_batch4(x, cc.d_v4_qx, K, cc.stream);
            launch_q8_0_repacked_gemm4_preq_f32(W.qs2, W.d, cc.d_v4_qx, y, N, K, clamp, accum, cc.stream);
        };
        const auto & c = cfg;
        const int D = c.n_embd;
        const int D_lat = c.moe_latent_size;
        const int H_gdp = gdp_h_loc();
        const int gdp_rows = gdp_proj_rows();
        const int gdp_out = gdp_out_dim();
        const int H_mqa = mqa_h_loc();
        const int dsa_q = dsa_q_rows();
        const int dsa_rows = dsa_proj_rows();
        const int F_dense = ffn_dense_loc();
        const int F_exp = moe_f_loc();
        const int F_sh = moe_sh_loc();
        const int V_loc = v_loc();
        constexpr int B = 4;

        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            cudaSetDevice(cc.dev_id);
            launch_q8_0_embed_lookup4_dev(cc.tok_embd, cc.d_v4_args, cc.d_pf_cur, D, cc.stream);
            launch_hc_init_streams_batch(cc.d_pf_cur, cc.d_pf_streams, B, D, cc.stream);
        }

        for (int il = 0; il < c.n_layer; ++il) {
            const LayerKind kind = c.layer_kind[il];
            const bool is_gdp = (kind != LayerKind::DSA_MOE);

            for (int r = 0; r < n_cards; ++r) {
                auto & cc = cards[r];
                const auto & lw = cc.layers[il];
                auto & ls = cc.slot().states[il];
                cudaSetDevice(cc.dev_id);

                launch_hc_read_rmsnorm_batch(cc.d_pf_streams, lw.hc_attn_read, lw.attn_norm, cc.d_pf_cur, B, D, c.rms_eps, cc.stream);
                if (lw.hc_moe_read) {
                    launch_hc_read_rmsnorm_batch(cc.d_pf_streams, lw.hc_moe_read, lw.ffn_pre_exp_norm, cc.d_pf_shortcut, B, D, c.rms_eps, cc.stream);
                }

                if (is_gdp) {
                    gemm4(cc, lw.gdp_w_qkvgab, cc.d_pf_cur, cc.d_pf_gdp_proj, gdp_rows, D);
                    launch_gdp_verify4_f32(cc.d_pf_gdp_proj, ls.conv_state, cc.v4_conv_snaps[il], lw.gdp_conv_w, cc.d_pf_mixed,
                                           lw.gdp_dt_b, lw.gdp_a, lw.gdp_norm,
                                           ls.ssm_state, cc.v4_ssm_snaps[il], cc.d_pf_gdp_out, H_gdp, c.rms_eps, cc.stream);
                    gemm4(cc, lw.gdp_wo, cc.d_pf_gdp_out, cc.d_pf_ar_buf, D, gdp_out);
                } else if (!use_kv_gpu) {
                    gemm4(cc, lw.mqa_w_qkvi, cc.d_pf_cur, cc.d_pf_dsa_proj, dsa_rows, D);
                    launch_layernorm_strided_batch(cc.d_pf_dsa_proj, dsa_rows, dsa_q + 512,
                                                   lw.idx_k_norm_w, lw.idx_k_norm_b, cc.d_pf_idx_k, B, 128, c.ln_eps, cc.stream);
                    launch_kv_cache_append4_f16_dev(cc.d_pf_dsa_proj, cc.d_pf_idx_k,
                                                    ls.k_cache, ls.v_cache, ls.idx_k_cache, cc.d_v4_args, 256, 128, cc.stream, H_mqa);
                    if (!sparse) {
                        launch_nope_mqa_verify4_dense_dev(cc.d_pf_dsa_proj, ls.k_cache, ls.v_cache, cc.d_v4_args, cc.d_pf_mqa_out, H_mqa, 256, cc.stream);
                    } else {
                        launch_layernorm_batch(cc.d_pf_cur, lw.idx_q_norm_w, lw.idx_q_norm_b, cc.d_pf_idx_q_in, B, D, c.ln_eps, cc.stream);
                        gemm4(cc, lw.idx_q_b, cc.d_pf_idx_q_in, cc.d_pf_idx_q, 512, D);
                        for (int b = 0; b < B; ++b) {
                            launch_moe_route_f32(lw.idx_proj, cc.d_pf_cur + (size_t) b * D, nullptr,
                                                 cc.d_pf_idx_proj + (size_t) b * 4, cc.d_moe_ids, cc.d_moe_w, D, 4, 1, 1.0f, false, cc.stream);
                        }
                        launch_dsa_verify4_sparse_dev(cc.d_pf_dsa_proj, cc.d_pf_idx_q, cc.d_pf_idx_proj,
                                                      ls.k_cache, ls.v_cache, ls.idx_k_cache,
                                                      cc.d_pf_idx_scores, cc.d_pf_idx_topk, cc.d_topk_scratch, cc.d_v4_args,
                                                      cc.d_pf_mqa_out, H_mqa, 256, 4, 128, c.indexer_top_k, max_ctx, cc.stream);
                    }
                    gemm4(cc, lw.mqa_wo, cc.d_pf_mqa_out, cc.d_pf_ar_buf, D, dsa_q);
                } else {
                    gemm4(cc, lw.mqa_w_qkvi, cc.d_pf_cur, cc.d_pf_dsa_proj, dsa_rows, D);
                    if (r == 0) {
                        launch_layernorm_strided_batch(cc.d_pf_dsa_proj, dsa_rows, dsa_q + 512,
                                                       lw.idx_k_norm_w, lw.idx_k_norm_b, cc.d_pf_idx_k, B, 128, c.ln_eps, cc.stream);
                        if (sparse) {
                            launch_layernorm_batch(cc.d_pf_cur, lw.idx_q_norm_w, lw.idx_q_norm_b, cc.d_pf_idx_q_in, B, D, c.ln_eps, cc.stream);
                            gemm4(cc, lw.idx_q_b, cc.d_pf_idx_q_in, cc.d_pf_idx_q, 512, D);
                            for (int b = 0; b < B; ++b) {
                                launch_moe_route_f32(lw.idx_proj, cc.d_pf_cur + (size_t) b * D, nullptr,
                                                     cc.d_pf_idx_proj + (size_t) b * 4, cc.d_moe_ids, cc.d_moe_w, D, 4, 1, 1.0f, false, cc.stream);
                            }
                        }
                    }
                    cudaEventRecord(kv.ev_c_ready[r], cc.stream);
                }
            }
            if (!is_gdp && use_kv_gpu) {
                cudaSetDevice(kv.dev_id);
                for (int r = 0; r < n_cards; ++r) cudaStreamWaitEvent(kv.stream, kv.ev_c_ready[r], 0);
                for (int r = 0; r < n_cards; ++r) {
                    cudaMemcpyPeerAsync(kv.d_pf_dsa_proj[r], kv.dev_id, cards[r].d_pf_dsa_proj, cards[r].dev_id, (size_t) B * dsa_rows * sizeof(float), kv.stream);
                }
                cudaMemcpyPeerAsync(kv.d_pf_idx_k, kv.dev_id, cards[0].d_pf_idx_k, cards[0].dev_id, (size_t) B * 128 * sizeof(float), kv.stream);
                auto & kvs = kv.slot();
                launch_kv_cache_append4_f16_dev(kv.d_pf_dsa_proj[0], kv.d_pf_idx_k,
                                                kvs.k_cache[il], kvs.v_cache[il], kvs.idx_k_cache[il], kv.d_v4_args, 256, 128, kv.stream, H_mqa);
                if (!sparse) {
                    for (int r = 0; r < n_cards; ++r) {
                        launch_nope_mqa_verify4_dense_dev(kv.d_pf_dsa_proj[r], kvs.k_cache[il], kvs.v_cache[il], kv.d_v4_args, kv.d_pf_mqa_out[r], H_mqa, 256, kv.stream);
                    }
                } else {
                    cudaMemcpyPeerAsync(kv.d_pf_idx_q, kv.dev_id, cards[0].d_pf_idx_q, cards[0].dev_id, (size_t) B * 512 * sizeof(float), kv.stream);
                    cudaMemcpyPeerAsync(kv.d_pf_idx_proj, kv.dev_id, cards[0].d_pf_idx_proj, cards[0].dev_id, (size_t) B * 4 * sizeof(float), kv.stream);
                    launch_idx_scores_topk4_dev(kv.d_pf_idx_q, kv.d_pf_idx_proj,
                                                kvs.idx_k_cache[il], kv.d_pf_idx_scores, kv.d_pf_idx_topk,
                                                kv.d_topk_scratch, kv.d_v4_args, 4, 128, c.indexer_top_k, max_ctx, kv.stream);
                    for (int r = 0; r < n_cards; ++r) {
                        launch_nope_mqa_verify4_sparse_dev(kv.d_pf_dsa_proj[r], kvs.k_cache[il], kvs.v_cache[il],
                                                           kv.d_pf_idx_topk, kv.d_v4_args, kv.d_pf_mqa_out[r], H_mqa, 256, c.indexer_top_k, kv.stream);
                    }
                }
                for (int r = 0; r < n_cards; ++r) {
                    cudaMemcpyPeerAsync(cards[r].d_pf_mqa_out, cards[r].dev_id, kv.d_pf_mqa_out[r], kv.dev_id, (size_t) B * dsa_q * sizeof(float), kv.stream);
                }
                cudaEventRecord(kv.ev_kv_done, kv.stream);
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    cudaStreamWaitEvent(cc.stream, kv.ev_kv_done, 0);
                    gemm4(cc, lw.mqa_wo, cc.d_pf_mqa_out, cc.d_pf_ar_buf, D, dsa_q);
                }
            }

            allreduce_v4_f32(cards[0].d_pf_ar_buf, cards[1].d_pf_ar_buf, B * D);
            for (int r = 0; r < n_cards; ++r) {
                auto & cc = cards[r];
                const auto & lw = cc.layers[il];
                cudaSetDevice(cc.dev_id);
                launch_hc_write_batch(cc.d_pf_streams, lw.hc_attn_mix, lw.hc_attn_write, cc.d_pf_ar_buf, B, D, cc.stream);
                if (ablate_active && cc.ablate_dir_layer[il] != nullptr) {
                    launch_hc_ablate_streams_batch(cc.d_pf_streams, cc.ablate_dir_layer[il], B, D,
                                                   ablate_scale, ablate_mode, cc.stream);
                }
            }

            if (kind == LayerKind::GDP_ONLY) {
                continue;
            }

            if (kind == LayerKind::GDP_DENSE) {
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    launch_hc_read_rmsnorm_batch(cc.d_pf_streams, lw.hc_ffn_read, lw.ffn_norm, cc.d_pf_cur, B, D, c.rms_eps, cc.stream);
                    gemm4(cc, lw.ffn_up, cc.d_pf_cur, cc.d_pf_ffn_hid, F_dense, D, c.relu_clamp);
                    gemm4(cc, lw.ffn_down, cc.d_pf_ffn_hid, cc.d_pf_ar_buf, D, F_dense);
                }
                allreduce_v4_f32(cards[0].d_pf_ar_buf, cards[1].d_pf_ar_buf, B * D);
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    launch_hc_write_batch(cc.d_pf_streams, lw.hc_ffn_mix, lw.hc_ffn_write, cc.d_pf_ar_buf, B, D, cc.stream);
                    if (ablate_active && cc.ablate_dir_layer[il] != nullptr) {
                        launch_hc_ablate_streams_batch(cc.d_pf_streams, cc.ablate_dir_layer[il], B, D,
                                                       ablate_scale, ablate_mode, cc.stream);
                    }
                }
            } else {
                const size_t lat_elems = (size_t) B * D_lat;
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    launch_hc_read_rmsnorm_batch(cc.d_pf_streams, lw.hc_ffn_read, lw.ffn_norm, cc.d_pf_cur, B, D, c.rms_eps, cc.stream);

                    launch_moe_route4_f16(lw.moe_gate_inp_f16, cc.d_pf_shortcut, lw.moe_exp_bias,
                                          cc.d_pf_moe_logits, cc.d_pf_moe_ids, cc.d_pf_moe_w,
                                          D, c.n_expert, c.n_expert_used, c.expert_weights_scale, c.router_bias_on_logits, cc.stream);
                    if (r == 0 && cc.d_route_trace && layer_to_moel[il] >= 0) {
                        cudaMemcpyAsync(cc.d_route_trace + (size_t) layer_to_moel[il] * 4 * c.n_expert_used,
                                        cc.d_pf_moe_ids, (size_t) 4 * c.n_expert_used * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, cc.stream);
                    }
                    launch_moe_group_by_expert(cc.d_pf_moe_ids, cc.d_pf_moe_w, cc.d_pf_exp_off, cc.d_pf_sort_tok,
                                               cc.d_pf_sort_slot, cc.d_pf_sort_w, cc.d_pf_act_exps, cc.d_pf_n_act,
                                               B, c.n_expert_used, c.n_expert, cc.stream);

                    gemm4(cc, lw.moe_lat_down, cc.d_pf_shortcut, cc.d_pf_moe_lat, D_lat, D);
                    if (lw.moe_is_repacked_mxfp4) {
                        launch_mxfp4_grouped_moe_verify4(lw.moe_up_qs, lw.moe_up_e, lw.moe_dn_qs, lw.moe_dn_e,
                                                         cc.d_pf_moe_lat, cc.d_pf_exp_off, cc.d_pf_sort_tok, cc.d_pf_sort_slot,
                                                         cc.d_pf_sort_w, cc.d_pf_moe_qx, cc.d_pf_moe_qh,
                                                         cc.d_pf_moe_partials, cc.d_pf_ar_buf,
                                                         c.n_expert_used, c.n_expert, D_lat, F_exp, c.relu_clamp, cc.stream, lw.moe_exp_ptrs);
                    } else {
                        launch_iq_grouped_moe_verify4(lw.moe_up_fmt, lw.moe_dn_fmt, lw.moe_raw_up, lw.moe_raw_dn,
                                                      cc.d_pf_moe_lat, cc.d_pf_exp_off, cc.d_pf_sort_tok, cc.d_pf_sort_slot,
                                                      cc.d_pf_sort_w, cc.d_pf_moe_qx, cc.d_pf_moe_qh,
                                                      cc.d_pf_moe_partials, cc.d_pf_ar_buf, cc.iq_grids,
                                                      c.n_expert_used, c.n_expert, D_lat, F_exp, lw.moe_dn_off, c.relu_clamp, cc.stream, lw.moe_exp_ptrs);
                    }

                    gemm4(cc, lw.moe_sh_up, cc.d_pf_cur, cc.d_pf_sh_hid, F_sh, D, c.relu_clamp);
                    gemm4(cc, lw.moe_sh_down, cc.d_pf_sh_hid, cc.d_pf_ar_buf + lat_elems, D, F_sh);
                }

                allreduce_v4_f32(cards[0].d_pf_ar_buf, cards[1].d_pf_ar_buf, B * (D_lat + D));
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    launch_rmsnorm_batch(cc.d_pf_ar_buf, lw.ffn_routed_norm, cc.d_pf_moe_lat, B, D_lat, c.rms_eps, cc.stream);
                    gemm4(cc, lw.moe_lat_up, cc.d_pf_moe_lat, cc.d_pf_ar_buf + lat_elems, D, D_lat, 0.0f, true);
                    launch_hc_write_batch(cc.d_pf_streams, lw.hc_ffn_mix, lw.hc_ffn_write, cc.d_pf_ar_buf + lat_elems, B, D, cc.stream);
                    if (ablate_active && cc.ablate_dir_layer[il] != nullptr) {
                        launch_hc_ablate_streams_batch(cc.d_pf_streams, cc.ablate_dir_layer[il], B, D,
                                                       ablate_scale, ablate_mode, cc.stream);
                    }
                }
            }
        }

        for (int r = 0; r < n_cards; ++r) {
            auto & cc = cards[r];
            cudaSetDevice(cc.dev_id);
            launch_hc_read_rmsnorm_batch(cc.d_pf_streams, cc.hc_head_read, cc.output_norm, cc.d_v4_h_out, B, D, c.rms_eps, cc.stream);
            launch_quant_q8_1_batch4(cc.d_v4_h_out, cc.d_v4_qx, D, cc.stream);
            launch_q8_0_repacked_vocab_argmax4_preq(cc.output_local.qs2, cc.output_local.d, cc.d_v4_qx,
                                                    cc.d_v4_arg_bvals, cc.d_v4_arg_bids, cc.d_v4_arg_vals, cc.d_v4_arg_ids,
                                                    V_loc, D, r * V_loc, cc.stream);
        }
        if (n_cards > 1) {
            run_p2p_pair([&](int r) {
                if (r == 0) launch_p2p_greedy_sync4(cards[0].d_v4_arg_vals, cards[0].d_v4_arg_ids, cards[1].d_v4_p2p_greedy, cards[0].d_v4_p2p_greedy, cards[0].stream);
                else        launch_p2p_greedy_sync4(cards[1].d_v4_arg_vals, cards[1].d_v4_arg_ids, cards[0].d_v4_p2p_greedy, cards[1].d_v4_p2p_greedy, cards[1].stream);
            });
        }
    }

    bool ensure_v4_graph(bool sparse) {
        auto & s0 = cards[0].slot();
        auto & s1 = cards[1].slot();
        auto & g0  = sparse ? s0.graph_v4_sparse      : s0.graph_v4_dense;
        auto & g1  = sparse ? s1.graph_v4_sparse      : s1.graph_v4_dense;
        auto & ge0 = sparse ? s0.graph_exec_v4_sparse : s0.graph_exec_v4_dense;
        auto & ge1 = sparse ? s1.graph_exec_v4_sparse : s1.graph_exec_v4_dense;
        return capture_graph_pair("v4_graph", hslot().v4_graph_failed[sparse ? 1 : 0], g0, g1, ge0, ge1, [&]() {
            p2p_v4_slot = 0;
            enqueue_verify4_body(sparse);
        });
    }

};

NemochonkEngine::NemochonkEngine() : impl_(std::make_unique<Impl>()) {}
NemochonkEngine::~NemochonkEngine() { if (impl_) impl_->gpu0_boost.shutdown(); }
const NemochonkConfig & NemochonkEngine::config() const { return impl_->cfg; }
int NemochonkEngine::num_cards() const { return impl_->n_cards; }
bool NemochonkEngine::mtp_eligible() const { return impl_->can_graph_mtp(); }
bool NemochonkEngine::p2p_enabled() const { return impl_->use_p2p; }
const char * NemochonkEngine::p2p_mode_name() const {
    if (impl_->n_cards == 1) return "single-card";
    if (impl_->has_direct_p2p) return "direct";
    if (impl_->has_mapped_p2p) return "mapped-host";
    return "off";
}
bool NemochonkEngine::offload_enabled() const { return impl_->offload_mode; }

std::string NemochonkEngine::residency_summary() const {
    char buf[320];
    if (!impl_->offload_mode) {
        std::snprintf(buf, sizeof(buf), "offload=OFF (100%% VRAM resident, host_embd=%s, pf_max_b=%d)",
                      impl_->use_host_embd ? "ON" : "OFF", impl_->pf_max_b);
    } else {
        const size_t total_exps = impl_->moe_layer_idx.size() * (size_t) impl_->cfg.n_expert;
        const int hot = impl_->cards[0].hot_n_slots;
        const double pct = total_exps ? (100.0 * (double) hot / (double) total_exps) : 0.0;
        const double hot_gib = (double) impl_->cards[0].hot_pool_bytes / 1073741824.0;
        const double host_gib = (double) impl_->host_expert_bytes_total / 1073741824.0;
        const int64_t tot_rt = impl_->hot_hits + impl_->hot_misses;
        const char * unit = (impl_->n_cards > 1) ? "GiB/card" : "GiB";
        if (tot_rt > 0 || impl_->hot_swaps > 0) {
            const double hit_pct = tot_rt > 0 ? (100.0 * (double) impl_->hot_hits / (double) tot_rt) : 0.0;
            std::snprintf(buf, sizeof(buf),
                          "offload=ON hot_cache=%d/%zu (%.1f%%, %.2f %s) host_experts=%.2f GiB host_embd=%s "
                          "pf_max_b=%d hits=%.1f%% (%lld/%lld) swaps=%lld",
                          hot, total_exps, pct, hot_gib, unit, host_gib,
                          impl_->use_host_embd ? "ON" : "OFF", impl_->pf_max_b,
                          hit_pct, (long long) impl_->hot_hits, (long long) tot_rt, (long long) impl_->hot_swaps);
        } else {
            std::snprintf(buf, sizeof(buf),
                          "offload=ON hot_cache=%d/%zu (%.1f%%, %.2f %s) host_experts=%.2f GiB host_embd=%s pf_max_b=%d",
                          hot, total_exps, pct, hot_gib, unit, host_gib,
                          impl_->use_host_embd ? "ON" : "OFF", impl_->pf_max_b);
        }
    }
    return buf;
}

void NemochonkEngine::enable_cuda_graph(bool on) { impl_->use_cuda_graph = on && !impl_->use_kv_gpu; }

void NemochonkEngine::enable_profile(bool on) {
    impl_->prof_on = on;
    if (on && !impl_->ev_a) {
        cudaSetDevice(impl_->cards[0].dev_id);
        cudaEventCreate(&impl_->ev_a);
        cudaEventCreate(&impl_->ev_b);
    }
}

void NemochonkEngine::reset_profile() {
    impl_->prof_steps = 0;
    impl_->ms_embed = impl_->ms_gdp_proj = impl_->ms_gdp_state = impl_->ms_dsa_proj = impl_->ms_dsa_attn = 0;
    impl_->ms_dense_ffn = impl_->ms_moe_route_lat = impl_->ms_moe_mxfp4 = impl_->ms_moe_shared = 0;
    impl_->ms_allreduce = impl_->ms_lm_head = 0;
}

std::string NemochonkEngine::profile_summary() const {
    if (impl_->prof_steps <= 0) return "(no profiled steps)";
    double n = (double) impl_->prof_steps;
    double tot = (impl_->ms_embed + impl_->ms_gdp_proj + impl_->ms_gdp_state + impl_->ms_dsa_proj +
                  impl_->ms_dsa_attn + impl_->ms_dense_ffn + impl_->ms_moe_route_lat +
                  impl_->ms_moe_mxfp4 + impl_->ms_moe_shared + impl_->ms_allreduce + impl_->ms_lm_head) / n;
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
        "Per-token GPU 0 breakdown (%d steps, TP=%d, GPU-sum=%.2f ms/tok):\n"
        "  embed+HC_init : %6.3f ms (%4.1f%%)\n"
        "  GDP Q8_0 proj : %6.3f ms (%4.1f%%)  [32 layers, fused %dx3072]\n"
        "  GDP state/conv: %6.3f ms (%4.1f%%)  [32 layers]\n"
        "  DSA Q8_0 proj : %6.3f ms (%4.1f%%)  [ 8 layers, fused %dx3072]\n"
        "  DSA MQA+idx   : %6.3f ms (%4.1f%%)  [ 8 layers]\n"
        "  Dense FFN     : %6.3f ms (%4.1f%%)  [ 4 layers]\n"
        "  MoE route+lat : %6.3f ms (%4.1f%%)  [28 layers, FP16 router]\n"
        "  MoE MXFP4     : %6.3f ms (%4.1f%%)  [28 layers]\n"
        "  MoE shared+HC : %6.3f ms (%4.1f%%)  [28 layers]\n"
        "  P2P allreduce : %6.3f ms (%4.1f%%)  [%s]\n"
        "  LM head+sync  : %6.3f ms (%4.1f%%)  [%dk Q8_0]",
        impl_->prof_steps, impl_->n_cards, tot,
        impl_->ms_embed/n, 100*impl_->ms_embed/n/tot,
        impl_->ms_gdp_proj/n, 100*impl_->ms_gdp_proj/n/tot, impl_->gdp_proj_rows(),
        impl_->ms_gdp_state/n, 100*impl_->ms_gdp_state/n/tot,
        impl_->ms_dsa_proj/n, 100*impl_->ms_dsa_proj/n/tot, impl_->dsa_proj_rows(),
        impl_->ms_dsa_attn/n, 100*impl_->ms_dsa_attn/n/tot,
        impl_->ms_dense_ffn/n, 100*impl_->ms_dense_ffn/n/tot,
        impl_->ms_moe_route_lat/n, 100*impl_->ms_moe_route_lat/n/tot,
        impl_->ms_moe_mxfp4/n, 100*impl_->ms_moe_mxfp4/n/tot,
        impl_->ms_moe_shared/n, 100*impl_->ms_moe_shared/n/tot,
        impl_->ms_allreduce/n, 100*impl_->ms_allreduce/n/tot,
        (impl_->n_cards > 1) ? "68 calls, fused 15KB MoE" : "disabled (TP=1)",
        impl_->ms_lm_head/n, 100*impl_->ms_lm_head/n/tot, impl_->v_loc() / 1024);
    return buf;
}

bool NemochonkEngine::load(const std::string & gguf_path, int gpu0, int gpu1, int max_ctx,
                           const NemochonkLoadOptions & opt_in, std::string & err) {
    NemochonkLoadOptions opt = opt_in;
    const int kv_gpu = opt.kv_gpu;

    auto env_ll = [](const char * name, long long def) -> long long {
        const char * v = std::getenv(name);
        if (!v || !v[0]) return def;
        char * end = nullptr;
        long long r = std::strtoll(v, &end, 10);
        return (end != v && *end == '\0') ? r : def;
    };
    if (const char * v = std::getenv("CHINOOK_NEMOCHONK_OFFLOAD"); v && std::strcmp(v, "1") == 0) {
        opt.force_offload = true;
    }
    if (opt.expert_cache_mib < 0) {
        const long long ev = env_ll("CHINOOK_NEMOCHONK_EXPERT_CACHE_MIB", -1);
        if (ev >= 0) opt.expert_cache_mib = (int64_t) ev;
    }
    if (opt.pf_max_b <= 0) {
        const long long ev = env_ll("CHINOOK_NEMOCHONK_PF_MAX_B", 0);
        if (ev > 0) opt.pf_max_b = (int) ev;
    }
    if (const char * v = std::getenv("CHINOOK_HOST_EMBD"); v && std::strcmp(v, "1") == 0) {
        opt.host_embd = true;
    }
    const bool host_embd_forced_off =
        (std::getenv("CHINOOK_HOST_EMBD") && std::strcmp(std::getenv("CHINOOK_HOST_EMBD"), "0") == 0);
    impl_->adapt_every = (int) env_ll("CHINOOK_NEMOCHONK_ADAPT_EVERY", 4);
    const char * env_max_swaps = std::getenv("CHINOOK_NEMOCHONK_ADAPT_MAX_SWAPS");
    impl_->adapt_max_swaps_explicit = (env_max_swaps && env_max_swaps[0] != '\0');
    impl_->adapt_max_swaps = std::max(1, (int) env_ll("CHINOOK_NEMOCHONK_ADAPT_MAX_SWAPS", 16));
    if (opt.n_slots < 1 || opt.n_slots > 4) {
        err = "nemochonk: invalid n_slots=" + std::to_string(opt.n_slots) + " (supported: 1..4)";
        return false;
    }
    // Keep -np 1 checkpoints unlimited by default (preserving pre-multi-slot behavior);
    // bound host RAM per slot to 8 when n_slots > 1. CHINOOK_NEMOCHONK_MAX_CP=0 explicitly disables the cap.
    const long long default_max_cp = (opt.n_slots > 1) ? 8 : 0;
    impl_->max_checkpoints_per_slot = std::max(0, (int) env_ll("CHINOOK_NEMOCHONK_MAX_CP", default_max_cp));
    impl_->n_slots = opt.n_slots;
    impl_->host_slots.assign((size_t) opt.n_slots, Impl::SlotHostState{});
    impl_->cards[0].slot_states.assign((size_t) opt.n_slots, CardContext::SlotState{});
    impl_->cards[1].slot_states.assign((size_t) opt.n_slots, CardContext::SlotState{});
    impl_->kv.slot_states.assign((size_t) opt.n_slots, KvCardContext::KvSlotState{});
    impl_->select_slot(0);

    impl_->n_cards = (gpu1 < 0 || gpu1 == gpu0) ? 1 : 2;
    const int n_cards = impl_->n_cards;
    const int F_exp_loc = impl_->moe_f_loc();
    const int F_sh_loc  = impl_->moe_sh_loc();
    const int F_dense_loc = impl_->ffn_dense_loc();
    const int H_gdp_loc = impl_->gdp_h_loc();
    const int gdp_ch    = impl_->gdp_channels();
    const int gdp_rows  = impl_->gdp_proj_rows();
    const int H_mqa_loc = impl_->mqa_h_loc();
    const int dsa_q     = impl_->dsa_q_rows();
    const int dsa_rows  = impl_->dsa_proj_rows();

    NemochonkManifest m;
    if (!load_manifest(gguf_path, m, err)) return false;
    if (m.cfg.is_mtp) { err = "NemochonkEngine::load expects trunk GGUF, got MTP-only GGUF"; return false; }
    // If the GGUF bundles the MTP block (upstream llama.cpp default export), keep trunk execution on layers 0..n_trunk_layers-1.
    // Compute exact blk.40 MTP expert VRAM footprint before truncating bundled MTP layer metadata.
    // An explicit external opt.mtp_path_hint takes precedence over bundled MTP (matching nemochonk_fnfl.cpp / parity tool).
    size_t mtp_exp_bytes_per_card = (size_t) m.cfg.n_expert *
        expert_slab_layout(ExpertFmt::MXFP4, ExpertFmt::MXFP4, F_exp_loc, m.cfg.moe_latent_size).total_bytes;
    bool mtp_exp_bytes_known = false;
    if (m.cfg.has_bundled_mtp && m.cfg.n_trunk_layers > 0 && m.cfg.n_trunk_layers < m.cfg.n_layer) {
        const int mtp_il = m.cfg.n_layer - 1;
        mtp_exp_bytes_per_card = (size_t) m.cfg.n_expert *
            expert_slab_layout(m.cfg.moe_up_fmt[mtp_il], m.cfg.moe_dn_fmt[mtp_il], F_exp_loc, m.cfg.moe_latent_size).total_bytes;
        mtp_exp_bytes_known = true;
        m.cfg.n_layer = m.cfg.n_trunk_layers;
        m.cfg.n_ff.resize(m.cfg.n_layer);
        m.cfg.n_ff_exp.resize(m.cfg.n_layer);
        m.cfg.n_head_kv.resize(m.cfg.n_layer);
        m.cfg.layer_kind.resize(m.cfg.n_layer);
        m.cfg.moe_up_fmt.resize(m.cfg.n_layer);
        m.cfg.moe_dn_fmt.resize(m.cfg.n_layer);
    }
    if (opt.reserve_for_mtp && !opt.mtp_path_hint.empty() && opt.mtp_path_hint != gguf_path) {
        NemochonkManifest mm;
        std::string merr;
        if (load_manifest(opt.mtp_path_hint, mm, merr) && (mm.cfg.is_mtp || mm.cfg.has_bundled_mtp) && mm.cfg.n_layer > 0) {
            const int mtp_il = mm.cfg.n_layer - 1;
            mtp_exp_bytes_per_card = (size_t) mm.cfg.n_expert *
                expert_slab_layout(mm.cfg.moe_up_fmt[mtp_il], mm.cfg.moe_dn_fmt[mtp_il], F_exp_loc, mm.cfg.moe_latent_size).total_bytes;
            mtp_exp_bytes_known = true;
        }
    }
    impl_->cfg = m.cfg;
    impl_->max_ctx = max_ctx;
    g_alloc_fail = AllocFailState{};
    if (max_ctx <= 0) { err = "max_ctx must be > 0 (got " + std::to_string(max_ctx) + ")"; return false; }

    impl_->moe_layer_idx.clear();
    impl_->moe_layouts.clear();
    impl_->layer_to_moel.assign(m.cfg.n_layer, -1);
    bool any_iq_moe = false;
    size_t max_trunk_layer_exp_bytes = 0;
    for (int il = 0; il < m.cfg.n_layer; ++il) {
        const LayerKind lk = m.cfg.layer_kind[il];
        if (lk == LayerKind::DSA_MOE || lk == LayerKind::GDP_MOE) {
            impl_->layer_to_moel[il] = (int) impl_->moe_layer_idx.size();
            impl_->moe_layer_idx.push_back(il);
            const ExpertSlabLayout lay = expert_slab_layout(m.cfg.moe_up_fmt[il], m.cfg.moe_dn_fmt[il], F_exp_loc, m.cfg.moe_latent_size);
            if (!lay.is_repacked_mxfp4) any_iq_moe = true;
            max_trunk_layer_exp_bytes = std::max(max_trunk_layer_exp_bytes, (size_t) m.cfg.n_expert * lay.total_bytes);
            impl_->moe_layouts.push_back(lay);
        }
    }
    if (!mtp_exp_bytes_known && max_trunk_layer_exp_bytes > mtp_exp_bytes_per_card) {
        mtp_exp_bytes_per_card = max_trunk_layer_exp_bytes;
    }

    std::unordered_map<std::string, const NemochonkTensorEntry *> tmap;
    for (const auto & t : m.tensors) tmap[t.name] = &t;

    int fd = ::open(gguf_path.c_str(), O_RDONLY);
    if (fd < 0) { err = "failed to open GGUF: " + gguf_path; return false; }
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); err = "fstat failed"; return false; }
    const size_t file_size = (size_t) st.st_size;
    ScopedMmap mmap_guard{::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0), file_size};
    ::close(fd);
    if (mmap_guard.ptr == MAP_FAILED) { err = "mmap failed"; return false; }
    const uint8_t * base = (const uint8_t *) mmap_guard.ptr;

    int devs[2] = {gpu0, n_cards > 1 ? gpu1 : -1};

    // Probe P2P transport in TP=2 so the memory planner knows whether MTP speculative decoding is eligible.
    impl_->has_direct_p2p = false;
    impl_->has_mapped_p2p = false;
    if (n_cards > 1) {
        const char * p2p_env = std::getenv("CHINOOK_NEMOCHONK_P2P");
        const bool force_p2p_off    = p2p_env && (std::strcmp(p2p_env, "off") == 0 || std::strcmp(p2p_env, "0") == 0);
        const bool force_p2p_mapped = p2p_env && std::strcmp(p2p_env, "mapped") == 0;
        const bool force_p2p_direct = p2p_env && std::strcmp(p2p_env, "direct") == 0;

        if (!force_p2p_off && !force_p2p_mapped) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, gpu0, gpu1);
            cudaDeviceCanAccessPeer(&can10, gpu1, gpu0);
            impl_->has_direct_p2p = (can01 && can10);
            if (impl_->has_direct_p2p) {
                cudaSetDevice(gpu0);
                cudaError_t e0 = cudaDeviceEnablePeerAccess(gpu1, 0);
                if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) impl_->has_direct_p2p = false;
                cudaSetDevice(gpu1);
                cudaError_t e1 = cudaDeviceEnablePeerAccess(gpu0, 0);
                if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) impl_->has_direct_p2p = false;
                cudaGetLastError();
            }
        }
        if (!force_p2p_off && !force_p2p_direct && !impl_->has_direct_p2p) {
            // Probe coherent mapped pinned host memory with unified device address across both GPUs.
            void * probe = nullptr;
            if (cudaHostAlloc(&probe, 64, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess && probe != nullptr) {
                void * dp0 = nullptr;
                void * dp1 = nullptr;
                cudaSetDevice(gpu0);
                const bool ok0 = (cudaHostGetDevicePointer(&dp0, probe, 0) == cudaSuccess && dp0 == probe);
                cudaSetDevice(gpu1);
                const bool ok1 = (cudaHostGetDevicePointer(&dp1, probe, 0) == cudaSuccess && dp1 == probe);
                cudaFreeHost(probe);
                if (ok0 && ok1) impl_->has_mapped_p2p = true;
            }
            cudaGetLastError();
        }
    }
    impl_->use_p2p = impl_->has_direct_p2p || impl_->has_mapped_p2p;
    const bool plan_mtp = opt.reserve_for_mtp && impl_->can_graph_mtp();
    const int n_slots = impl_->n_slots;
    auto est_mtp_vram = [&](int pfb) -> size_t {
        if (!plan_mtp) return 0u;
        // blk.40 non-expert weights + 3-slot GDP snapshots + v4/misc (~134 MiB TP=2, ~216 MiB TP=1),
        // plus actual blk.40 routed experts + MTP prefill scratch (pfb * 4 * D * 4 B) + MTP KV (n_slots * max_ctx * 1280 B).
        const size_t mtp_fixed = (n_cards == 1 ? 216ull : 134ull) << 20;
        return mtp_exp_bytes_per_card + mtp_fixed +
               (size_t) pfb * 4u * (size_t) impl_->cfg.n_embd * sizeof(float) +
               (kv_gpu < 0 ? (size_t) n_slots * (size_t) max_ctx * 1280u : 0u);
    };

    // Memory planner: decide 100%-VRAM resident path vs host-RAM expert offload + hot-VRAM pool,
    // size pf_max_b & host_embd, and admit VRAM, host RAM, and (on ROCm) GTT before GPU allocations.
    {
        const auto & pc = impl_->cfg;
        const size_t D_sz = (size_t) pc.n_embd;
        const size_t D_lat_sz = (size_t) pc.moe_latent_size;
        const size_t q8_b = 34u;
        const size_t embd_bytes = (size_t) pc.n_vocab * (D_sz / 32u) * q8_b;
        size_t non_exp_bytes = (size_t) impl_->v_loc() * (D_sz / 32u) * q8_b; // output_local
        size_t kv_bytes = 0;
        size_t exp_bytes_per_card = 0;
        for (int il = 0; il < pc.n_layer; ++il) {
            const LayerKind lk = pc.layer_kind[il];
            if (lk != LayerKind::DSA_MOE) {
                non_exp_bytes += ((size_t) gdp_rows * (D_sz / 32u) + D_sz * ((size_t) impl_->gdp_out_dim() / 32u)) * q8_b;
                non_exp_bytes += (size_t) n_slots * ((size_t) gdp_ch * 3u + (size_t) H_gdp_loc * 64u * 128u) * 4u;
            } else {
                non_exp_bytes += (((size_t) dsa_rows + 512u) * (D_sz / 32u) + D_sz * ((size_t) dsa_q / 32u)) * q8_b;
                if (kv_gpu < 0) kv_bytes += (size_t) n_slots * (size_t) max_ctx * (256u + 256u + 128u) * 2u;
            }
            if (lk == LayerKind::GDP_DENSE) {
                non_exp_bytes += ((size_t) F_dense_loc * (D_sz / 32u) + D_sz * ((size_t) F_dense_loc / 32u)) * q8_b;
            } else if (lk != LayerKind::GDP_ONLY) {
                const int ml = impl_->layer_to_moel[il];
                exp_bytes_per_card += (size_t) pc.n_expert * impl_->moe_layouts[(size_t) ml].total_bytes;
                non_exp_bytes += ((D_lat_sz + (size_t) F_sh_loc) * (D_sz / 32u) + D_sz * ((D_lat_sz + (size_t) F_sh_loc) / 32u)) * q8_b;
                non_exp_bytes += (size_t) pc.n_expert * D_sz * 2u; // FP16 router
            }
        }
        const size_t extra_slot_graph_bytes = (n_slots > 1) ? ((size_t)(n_slots - 1) * (16ull << 20)) : 0u;
        non_exp_bytes += extra_slot_graph_bytes;
        auto est_scratch = [&](int pfb) -> size_t {
            // Prefill scratch: ~450 KiB/tok + 72 MiB (TP=2), or ~568 KiB/tok + 128 MiB HIP / 228 MiB CUDA (TP=1)
            const size_t per_tok = (n_cards == 1) ? (568u * 1024u) : (450u * 1024u);
#ifdef FNFL_HIP
            const size_t fixed   = (n_cards == 1) ? (128u * 1024u * 1024u) : (72u * 1024u * 1024u);
#else
            const size_t fixed   = (n_cards == 1) ? (228u * 1024u * 1024u) : (72u * 1024u * 1024u);
#endif
            size_t s = (size_t) pfb * per_tok + fixed;
            if (kv_gpu < 0) s += (size_t)(PF_IDX_CHUNK + 1) * (size_t) max_ctx * 4u;
            return s;
        };

        size_t min_free_b = 0, min_total_b = 0;
        if (!query_effective_vram(devs, n_cards, opt.device_cap_mib, min_free_b, min_total_b, err)) return false;

        // Clamp user-requested pf_max_b before planning so values > 2048 cannot falsely force offload.
        const int req_pfb = (opt.pf_max_b > 0)
            ? std::clamp((opt.pf_max_b / 64) * 64, 64, CardContext::PF_MAX_B_DEFAULT)
            : 0;
        const int resident_pf = (req_pfb > 0) ? req_pfb : CardContext::PF_MAX_B_DEFAULT;
        // Include MTP + ~704 MiB CUDA/cuBLAS/graph overhead so 352K stays 100%-resident on 2x V100
        // while oversized contexts cleanly switch to offload instead of OOMing inside load_mtp().
        const size_t resident_need = non_exp_bytes + (opt.host_embd ? 0u : embd_bytes) + kv_bytes +
                                     exp_bytes_per_card + est_scratch(resident_pf) + est_mtp_vram(resident_pf) +
                                     (704ull << 20);
        const bool can_resident = !opt.force_offload && opt.expert_cache_mib < 0 &&
                                  (exp_bytes_per_card == 0 || resident_need <= min_free_b);

        impl_->offload_mode = !can_resident && (exp_bytes_per_card > 0);
        impl_->use_host_embd = opt.host_embd || (impl_->offload_mode && !host_embd_forced_off);

        int chosen_pfb = (req_pfb > 0) ? req_pfb
                                       : (impl_->offload_mode ? (min_total_b <= (12ull << 30) ? 256 : 512)
                                                              : CardContext::PF_MAX_B_DEFAULT);
        chosen_pfb = std::clamp((chosen_pfb / 64) * 64, 64, CardContext::PF_MAX_B_DEFAULT);
        impl_->pf_max_b = chosen_pfb;

        const size_t floor_vram = non_exp_bytes + (impl_->use_host_embd ? 0u : embd_bytes) + kv_bytes +
                                  est_scratch(chosen_pfb) + est_mtp_vram(chosen_pfb) + (192u << 20);
        if (floor_vram > min_free_b) {
            char buf[512];
            std::snprintf(buf, sizeof(buf),
                          "engine load preflight failed: non-expert weights + KV + scratch%s require at least %.2f GiB per GPU "
                          "(TP=%d, max_ctx=%d, pf_max_b=%d, host_embd=%s), but smallest free GPU has %.2f GiB effective free of %.2f GiB.",
                          plan_mtp ? " + MTP" : "",
                          floor_vram / 1073741824.0, n_cards, max_ctx, chosen_pfb,
                          impl_->use_host_embd ? "ON" : "OFF",
                          min_free_b / 1073741824.0, min_total_b / 1073741824.0);
            err = buf;
            std::fprintf(stderr, "[nemochonk] %s\n", err.c_str());
            return false;
        }

        if (impl_->offload_mode || impl_->use_host_embd) {
            const size_t host_bytes = (impl_->offload_mode ? ((size_t) n_cards * exp_bytes_per_card) : 0u) +
                                      (impl_->use_host_embd ? embd_bytes : 0u);
            const int64_t host_mib = (int64_t)((host_bytes + (1u << 20) - 1u) >> 20);
            int64_t avail_mib = -1;
            std::string hmsg;
            if (!fn::admission::check_host_budget(host_mib, "nemochonk offloaded experts/embd", avail_mib, hmsg)) {
                err = "engine load preflight failed: " + hmsg;
                std::fprintf(stderr, "[nemochonk] %s\n", err.c_str());
                return false;
            }
#ifdef FNFL_HIP
            if (!check_hip_gtt_budget(devs, n_cards, host_bytes, err)) return false;
#endif
        }
    }

    if (n_cards > 1) {
        impl_->tp_pool.init(n_cards, devs);
    }

    if (kv_gpu >= 0) {
        if (kv_gpu == gpu0 || (n_cards > 1 && kv_gpu == gpu1)) {
            err = "kv_gpu must be distinct from compute GPU(s)";
            return false;
        }
        auto can_p2p = [](int a, int b) {
            int ok = 0;
            cudaDeviceCanAccessPeer(&ok, a, b);
            return ok != 0;
        };
        for (int r = 0; r < n_cards; ++r) {
            if (!can_p2p(devs[r], kv_gpu) || !can_p2p(kv_gpu, devs[r])) {
                err = "kv_gpu P2P not supported between kv_gpu and compute GPU(s)";
                return false;
            }
        }
        auto en_p2p = [](int a, int b) {
            cudaSetDevice(a);
            cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
            if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) return false;
            cudaGetLastError();
            return true;
        };
        for (int r = 0; r < n_cards; ++r) {
            if (!en_p2p(devs[r], kv_gpu) || !en_p2p(kv_gpu, devs[r])) {
                err = "failed to enable P2P with kv_gpu";
                return false;
            }
        }
        impl_->use_kv_gpu = true;
        impl_->use_cuda_graph = false;
        auto & kv = impl_->kv;
        kv.dev_id = kv_gpu;
        kv.c_dev[0] = gpu0;
        kv.c_dev[1] = (n_cards > 1) ? gpu1 : -1;
        ENGINE_CUDA_CHECK(cudaSetDevice(kv.dev_id));
        ENGINE_CUDA_CHECK(cudaStreamCreate(&kv.stream));
        ENGINE_CUDA_CHECK(cudaEventCreateWithFlags(&kv.ev_kv_done, cudaEventDisableTiming));
        for (int r = 0; r < n_cards; ++r) {
            ENGINE_CUDA_CHECK(cudaSetDevice(devs[r]));
            ENGINE_CUDA_CHECK(cudaEventCreateWithFlags(&kv.ev_c_ready[r], cudaEventDisableTiming));
        }
        ENGINE_CUDA_CHECK(cudaSetDevice(kv.dev_id));
        for (int s = 0; s < n_slots; ++s) {
            auto & kvs = kv.slot(s);
            kvs.k_cache.assign(impl_->cfg.n_layer, nullptr);
            kvs.v_cache.assign(impl_->cfg.n_layer, nullptr);
            kvs.idx_k_cache.assign(impl_->cfg.n_layer, nullptr);
            for (int il = 0; il < impl_->cfg.n_layer; ++il) {
                if (impl_->cfg.layer_kind[il] == LayerKind::DSA_MOE) {
                    kvs.k_cache[il]     = kv.alloc<half>((size_t) max_ctx * 256);
                    kvs.v_cache[il]     = kv.alloc<half>((size_t) max_ctx * 256);
                    kvs.idx_k_cache[il] = kv.alloc<half>((size_t) max_ctx * 128);
                }
            }
        }
        kv.d_idx_scores    = kv.alloc<float>(max_ctx);
        kv.d_idx_top       = kv.alloc<int32_t>(impl_->cfg.indexer_top_k);
        kv.d_pf_idx_scores = kv.alloc<float>((size_t) PF_IDX_CHUNK * max_ctx);
        kv.d_pf_idx_topk   = kv.alloc<int32_t>((size_t) impl_->pf_max_b * impl_->cfg.indexer_top_k);
        kv.d_topk_scratch  = kv.alloc<uint32_t>(INDEXER_TOPK_MBLK_SCRATCH_U32);
        kv.d_step_args     = kv.alloc<int32_t>(2);
        kv.d_mtp_args      = kv.alloc<int32_t>(2);
        kv.d_v4_args       = kv.alloc<int32_t>(5);
        for (int r = 0; r < n_cards; ++r) {
            kv.d_pf_dsa_proj[r]     = kv.alloc<float>((size_t) impl_->pf_max_b * dsa_rows);
            kv.d_pf_mqa_out[r]      = kv.alloc<float>((size_t) impl_->pf_max_b * dsa_q);
            kv.d_splitkv_partial[r] = kv.alloc<float>((size_t) 16 * (16 + 8 * 256));
        }
        kv.d_pf_idx_k      = kv.alloc<float>((size_t) impl_->pf_max_b * 128);
        kv.d_pf_idx_q      = kv.alloc<float>((size_t) impl_->pf_max_b * 512);
        kv.d_pf_idx_proj   = kv.alloc<float>((size_t) impl_->pf_max_b * 4);
    }

    const auto & c = impl_->cfg;
    const int D = c.n_embd; // 3072
    const int V_loc = impl_->v_loc();
    const int pfb = impl_->pf_max_b;

    BlockQ8_0 * shared_embd_dev[2] = {nullptr, nullptr};
    if (impl_->use_host_embd) {
        const size_t embd_bytes = (size_t) c.n_vocab * (size_t)(D / 32) * sizeof(BlockQ8_0);
        void * h_embd = nullptr;
        ENGINE_CUDA_CHECK(cudaSetDevice(devs[0]));
#ifdef FNFL_HIP
        hipError_t he = hipHostMalloc(&h_embd, embd_bytes, hipHostMallocMapped | hipHostMallocNonCoherent | hipHostMallocPortable);
        if (he != hipSuccess || h_embd == nullptr) {
            (void) hipGetLastError();
            he = hipHostMalloc(&h_embd, embd_bytes, hipHostMallocMapped | hipHostMallocPortable);
        }
        if (he != hipSuccess || h_embd == nullptr) {
            err = "nemochonk: failed to allocate mapped host token_embd (" + std::to_string(embd_bytes >> 20) + " MiB)";
            return false;
        }
#else
        if (cudaHostAlloc(&h_embd, embd_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess || h_embd == nullptr) {
            err = "nemochonk: failed to allocate mapped host token_embd (" + std::to_string(embd_bytes >> 20) + " MiB)";
            return false;
        }
#endif
        impl_->shared_host_allocs.push_back(h_embd);
        const auto & embd_ent = *tmap.at("token_embd.weight");
        if (!decode_rows_to_q8_0_host(base, embd_ent, D, 0, c.n_vocab, static_cast<BlockQ8_0 *>(h_embd), err)) {
            return false;
        }
        release_mmap_range(base, embd_ent.offset, embd_ent.bytes);
        for (int r = 0; r < n_cards; ++r) {
            void * dp = nullptr;
            ENGINE_CUDA_CHECK(cudaSetDevice(devs[r]));
            ENGINE_CUDA_CHECK(cudaHostGetDevicePointer(&dp, h_embd, 0));
            shared_embd_dev[r] = static_cast<BlockQ8_0 *>(dp);
        }
    }

    for (int r = 0; r < n_cards; ++r) {
        auto & cc = impl_->cards[r];
        cc.dev_id = devs[r];
        cc.rank = r;
        cc.pf_max_b = pfb;
        ENGINE_CUDA_CHECK(cudaSetDevice(cc.dev_id));
        ENGINE_CUDA_CHECK(cudaStreamCreate(&cc.stream));
        ENGINE_CUDA_CHECK(cudaStreamCreateWithFlags(&cc.stream_side, cudaStreamNonBlocking));
        ENGINE_CUDA_CHECK(cudaEventCreateWithFlags(&cc.ev_side_start, cudaEventDisableTiming));
        ENGINE_CUDA_CHECK(cudaEventCreateWithFlags(&cc.ev_side_done, cudaEventDisableTiming));

        if (impl_->use_host_embd) {
            cc.tok_embd = shared_embd_dev[r];
        } else {
            cc.tok_embd = cc.alloc<BlockQ8_0>((size_t) c.n_vocab * (D / 32));
        }
        cc.output_local = cc.alloc_q8((size_t) V_loc * (D / 32));
        cc.output_norm  = cc.alloc<float>(D);
        cc.hc_head_read = cc.alloc<float>(3);
        cc.d_step_args  = cc.alloc<int32_t>(2);
        if (!check_alloc_failures("engine load (embeddings)", max_ctx, err)) return false;

        if (!impl_->use_host_embd) {
            if (!upload_q8_rows(base, *tmap.at("token_embd.weight"), D, 0, c.n_vocab, cc.tok_embd, err)) return false;
        }
        if (!upload_q8_rows_rep(base, *tmap.at("output.weight"), D, r * V_loc, V_loc, cc.output_local, 0, err)) return false;
        ENGINE_CUDA_CHECK(cudaMemcpy(cc.output_norm,  base + tmap["output_norm.weight"]->offset, D * sizeof(float), cudaMemcpyHostToDevice));
        ENGINE_CUDA_CHECK(cudaMemcpy(cc.hc_head_read, base + tmap["hc_head_read.weight"]->offset, 3 * sizeof(float), cudaMemcpyHostToDevice));
        if (any_iq_moe) {
            if (!upload_iq_grids(cc.iq_grids, cc.allocs)) {
                err = "engine load failed: could not upload IQ lookup grids on GPU device " + std::to_string(cc.dev_id);
                return false;
            }
        }

        // Scratch & (for TP=2) 4-slot P2P ring
        cc.d_streams     = cc.alloc<float>(3 * D);
        cc.d_cur         = cc.alloc<float>(D);
        cc.d_shortcut    = cc.alloc<float>(D);
        cc.d_moe_ar_buf  = cc.alloc<float>(c.moe_latent_size + D); // 3840 contiguous!
        cc.d_moe_lat_out = cc.d_moe_ar_buf;
        cc.d_sub_out     = cc.d_moe_ar_buf + c.moe_latent_size;

        cc.d_gdp_proj    = cc.alloc<float>(gdp_rows);
        cc.d_mixed       = cc.alloc<float>(gdp_ch);
        cc.d_gdp_out     = cc.alloc<float>(impl_->gdp_out_dim());
        cc.d_dsa_proj    = cc.alloc<float>(dsa_rows);
        cc.d_mqa_out     = cc.alloc<float>(dsa_q);
        cc.d_idx_q_in    = cc.alloc<float>(D);
        cc.d_idx_q       = cc.alloc<float>(512);
        cc.d_idx_k       = cc.alloc<float>(128);
        cc.d_idx_proj    = cc.alloc<float>(4);
        if (!impl_->use_kv_gpu) {
            cc.d_idx_scores  = cc.alloc<float>(max_ctx);
            cc.d_topk_scratch = cc.alloc<uint32_t>(INDEXER_TOPK_MBLK_SCRATCH_U32);
        }
        cc.d_idx_top     = cc.alloc<int32_t>(c.indexer_top_k);
        cc.d_ffn_hid     = cc.alloc<float>(F_dense_loc);
        cc.d_moe_logits  = cc.alloc<float>(c.n_expert);
        cc.d_moe_ids     = cc.alloc<int32_t>(c.n_expert_used);
        cc.d_moe_w       = cc.alloc<float>(c.n_expert_used);
        cc.d_moe_lat     = cc.alloc<float>(c.moe_latent_size);
        cc.d_moe_qh      = cc.alloc<BlockQ8_1>((size_t) c.n_expert_used * (F_exp_loc / 32));
        cc.d_moe_partials= cc.alloc<float>((size_t) c.n_expert_used * c.moe_latent_size);
        cc.d_ov_logits   = cc.alloc<float>(c.n_expert);
        cc.d_ov_ids      = cc.alloc<int32_t>(c.n_expert_used);
        cc.d_ov_w        = cc.alloc<float>(c.n_expert_used);
        cc.d_ov_lat      = cc.alloc<float>(c.moe_latent_size);
        cc.d_ov_qh       = cc.alloc<BlockQ8_1>((size_t) c.n_expert_used * (F_exp_loc / 32));
        cc.d_ov_partials = cc.alloc<float>((size_t) c.n_expert_used * c.moe_latent_size);
        cc.d_moe_sh_hid  = cc.alloc<float>(F_sh_loc);
        cc.d_arg_bvals   = cc.alloc<float>(512);
        cc.d_arg_bids    = cc.alloc<int32_t>(512);
        cc.d_arg_val     = cc.alloc<float>(1);
        cc.d_arg_id      = cc.alloc<int32_t>(1);
        cc.d_logits_half = cc.alloc<float>(V_loc);
        const bool p2p_host = impl_->has_mapped_p2p && !impl_->has_direct_p2p;
        if (n_cards > 1) {
            cc.d_p2p_ring    = cc.alloc_p2p<uint32_t>(4 * 3840, p2p_host);
            cc.d_p2p_greedy  = cc.alloc_p2p<uint32_t>(2, p2p_host);
            if (!check_alloc_failures("engine load (P2P ring)", max_ctx, err)) return false;
            launch_p2p_sentinel_init(cc.d_p2p_ring, 4 * 3840, cc.stream);
            launch_p2p_sentinel_init(cc.d_p2p_greedy, 2, cc.stream);
        } else {
            if (!check_alloc_failures("engine load (decode scratch)", max_ctx, err)) return false;
        }
        cublasCreate(&cc.cublas);
        cublasSetStream(cc.cublas, cc.stream);
        cublasSetMathMode(cc.cublas, CUBLAS_TENSOR_OP_MATH);
        {
            int prio_lo = 0, prio_hi = 0;
            cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
            cudaStreamCreateWithPriority(&cc.stream_pf_moe, cudaStreamNonBlocking, prio_lo);
            cudaEventCreateWithFlags(&cc.ev_pf_moe_start, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&cc.ev_pf_moe_done, cudaEventDisableTiming);
            cublasCreate(&cc.cublas_pf_moe);
            cublasSetStream(cc.cublas_pf_moe, cc.stream_pf_moe);
            cublasSetMathMode(cc.cublas_pf_moe, CUBLAS_TENSOR_OP_MATH);
        }
        cc.d_pf_tokens     = cc.alloc<int32_t>(pfb);
        cc.d_pf_w_f16      = cc.alloc<half>((size_t) std::max(gdp_rows, F_dense_loc) * D);
        cc.d_pf_x_f16      = cc.alloc<half>((size_t) pfb * F_dense_loc);
        cc.d_pf_w_f16_moe  = cc.alloc<half>((size_t) c.moe_latent_size * D);
        cc.d_pf_x_f16_moe  = cc.alloc<half>((size_t) pfb * D);
        cc.d_pf_ar_attn    = cc.alloc<float>((size_t) pfb * D);
        cc.d_pf_streams    = cc.alloc<float>((size_t) pfb * 3 * D);
        cc.d_pf_cur        = cc.alloc<float>((size_t) pfb * D);
        cc.d_pf_shortcut   = cc.alloc<float>((size_t) pfb * D);
        cc.d_pf_ar_buf     = cc.alloc<float>((size_t) pfb * (c.moe_latent_size + D));
        cc.d_pf_gdp_proj   = cc.alloc<float>((size_t) pfb * gdp_rows);
        cc.d_pf_mixed      = cc.alloc<float>((size_t) pfb * gdp_ch);
        cc.d_pf_gdp_out    = cc.alloc<float>((size_t) pfb * impl_->gdp_out_dim());
        cc.d_pf_dsa_proj   = cc.alloc<float>((size_t) pfb * dsa_rows);
        cc.d_pf_mqa_out    = cc.alloc<float>((size_t) pfb * dsa_q);
        cc.d_pf_idx_k      = cc.alloc<float>((size_t) pfb * 128);
        cc.d_pf_idx_q_in   = cc.alloc<float>((size_t) pfb * D);
        cc.d_pf_idx_q      = cc.alloc<float>((size_t) pfb * 512);
        cc.d_pf_idx_proj   = cc.alloc<float>((size_t) pfb * 4);
        cc.d_pf_ffn_hid    = cc.alloc<float>((size_t) pfb * F_dense_loc);
        cc.d_pf_moe_logits = cc.alloc<float>((size_t) pfb * c.n_expert);
        cc.d_pf_moe_ids    = cc.alloc<int32_t>((size_t) pfb * c.n_expert_used);
        cc.d_pf_moe_w      = cc.alloc<float>((size_t) pfb * c.n_expert_used);
        cc.d_pf_moe_lat    = cc.alloc<float>((size_t) pfb * c.moe_latent_size);
        cc.d_pf_moe_qx     = cc.alloc<BlockQ8_1>((size_t) pfb * (c.moe_latent_size / 32));
        cc.d_pf_moe_qh     = cc.alloc<BlockQ8_1>((size_t) pfb * c.n_expert_used * (F_exp_loc / 32));
        cc.d_pf_moe_h_f16  = cc.alloc<half>((size_t) pfb * c.n_expert_used * F_exp_loc);
        cc.d_pf_exp_off    = cc.alloc<int32_t>(c.n_expert + 1);
        cc.d_pf_sort_tok     = cc.alloc<int32_t>((size_t) pfb * c.n_expert_used);
        cc.d_pf_sort_slot    = cc.alloc<int32_t>((size_t) pfb * c.n_expert_used);
        cc.d_pf_moe_partials = cc.alloc<float>((size_t) pfb * c.n_expert_used * c.moe_latent_size);
        if (!impl_->use_kv_gpu) {
            cc.d_pf_idx_scores   = cc.alloc<float>((size_t) PF_IDX_CHUNK * max_ctx);
        }
        cc.d_pf_idx_topk     = cc.alloc<int32_t>((size_t) pfb * c.indexer_top_k);
        cc.d_splitkv_partial = cc.alloc<float>((size_t) 16 * (16 + 8 * 256));
        cc.d_pf_sort_w     = cc.alloc<float>((size_t) pfb * c.n_expert_used);
        cc.d_pf_act_exps   = cc.alloc<int32_t>(c.n_expert);
        cc.d_pf_n_act      = cc.alloc<int32_t>(1);
        cc.d_pf_sh_hid     = cc.alloc<float>((size_t) pfb * F_sh_loc);
        if (n_cards > 1) {
            cc.d_pf_p2p_stage    = cc.alloc_p2p<float>((size_t) pfb * (c.moe_latent_size + D), p2p_host);
            cc.d_pf_p2p_stage2   = cc.alloc_p2p<float>((size_t) pfb * (c.moe_latent_size + D), p2p_host);
            cc.d_pf_p2p_send_f16 = cc.alloc<half>((size_t) pfb * (c.moe_latent_size + D));
            cc.d_pf_p2p_flag     = cc.alloc_p2p<uint32_t>(1, p2p_host);
        }
        if (impl_->offload_mode && r == 0 && !impl_->moe_layer_idx.empty()) {
            const size_t n_moe = impl_->moe_layer_idx.size();
            cc.d_route_trace = cc.alloc<int32_t>(n_moe * 4u * (size_t) c.n_expert_used);
            cc.d_pf_exp_counts = cc.alloc<int32_t>(n_moe * (size_t) c.n_expert);
        }
        if (!check_alloc_failures("engine load (prefill scratch)", max_ctx, err)) return false;
        if (cc.d_pf_p2p_flag) cudaMemsetAsync(cc.d_pf_p2p_flag, 0, sizeof(uint32_t), cc.stream);
        if (!prealloc_prefill_scratch(pfb, c.n_expert_used, c.n_expert, c.moe_latent_size, H_gdp_loc)) {
            err = "engine load failed: out of GPU memory preallocating prefill scratch on GPU device " +
                  std::to_string(cc.dev_id) + " (pf_max_b=" + std::to_string(pfb) + ").";
            std::fprintf(stderr, "[nemochonk] %s\n", err.c_str());
            return false;
        }


        cc.layers.resize(c.n_layer);
        cc.ablate_dir_layer.assign(c.n_layer, nullptr);
        for (int s = 0; s < n_slots; ++s) {
            cc.slot(s).states.resize(c.n_layer);
        }

        auto get_ent = [&](int il, const char * suf) -> const NemochonkTensorEntry & {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "blk.%d.%s", il, suf);
            return *tmap.at(buf);
        };
        auto get_off = [&](int il, const char * suf) -> uint64_t {
            return get_ent(il, suf).offset;
        };

        std::vector<uint4> tmp_qs;
        std::vector<uint8_t> tmp_e;
        std::vector<uint8_t> tmp_raw;

        for (int il = 0; il < c.n_layer; ++il) {
            auto & lw = cc.layers[il];
            lw.kind = c.layer_kind[il];

            lw.hc_attn_read  = cc.alloc<float>(3);
            lw.hc_attn_write = cc.alloc<float>(3);
            lw.hc_attn_mix   = cc.alloc<float>(9);
            lw.attn_norm     = cc.alloc<float>(D);
            if (!check_alloc_failures("engine load (layer attn norm)", max_ctx, err)) return false;
            ENGINE_CUDA_CHECK(cudaMemcpy(lw.hc_attn_read,  base + get_off(il, "hc_attn_read.weight"),  3 * 4, cudaMemcpyHostToDevice));
            ENGINE_CUDA_CHECK(cudaMemcpy(lw.hc_attn_write, base + get_off(il, "hc_attn_write.weight"), 3 * 4, cudaMemcpyHostToDevice));
            if (!upload_f32_tensor(base, get_ent(il, "hc_attn_mix.weight"), 9, lw.hc_attn_mix, err)) return false;
            ENGINE_CUDA_CHECK(cudaMemcpy(lw.attn_norm,     base + get_off(il, "attn_norm.weight"),     D * 4, cudaMemcpyHostToDevice));

            const bool is_gdp = (lw.kind != LayerKind::DSA_MOE);
            if (is_gdp) {
                const int H = 24, H_loc = H_gdp_loc, h0 = r * H_loc;
                const size_t blk_per_row = (size_t)(D / 32);
                // Pack Q + K + V + G + alpha + beta = gdp_rows contiguous Q8_0 rows!
                lw.gdp_w_qkvgab = cc.alloc_q8((size_t) gdp_rows * blk_per_row);
                lw.gdp_wo       = cc.alloc_q8((size_t) D * (H_loc * 64 / 32));
                lw.gdp_conv_w   = cc.alloc<float>((size_t) gdp_ch * 4);
                lw.gdp_a        = cc.alloc<float>(H_loc);
                lw.gdp_dt_b     = cc.alloc<float>(H_loc);
                lw.gdp_norm     = cc.alloc<float>(H_loc * 64);
                if (!check_alloc_failures("engine load (GDP weights)", max_ctx, err)) return false;

                size_t dst_row = 0;
                if (!upload_q8_rows_rep(base, get_ent(il, "attn_q.weight"), D, h0 * 128, H_loc * 128, lw.gdp_w_qkvgab, dst_row, err)) return false;
                dst_row += H_loc * 128;
                for (int step = 0; step < 3; ++step) {
                    if (!upload_q8_rows_rep(base, get_ent(il, "attn_k.weight"), D, (step * H + h0) * 128, H_loc * 128, lw.gdp_w_qkvgab, dst_row, err)) return false;
                    dst_row += H_loc * 128;
                }
                for (int step = 0; step < 3; ++step) {
                    if (!upload_q8_rows_rep(base, get_ent(il, "attn_v.weight"), D, (step * H + h0) * 64, H_loc * 64, lw.gdp_w_qkvgab, dst_row, err)) return false;
                    dst_row += H_loc * 64;
                }
                if (!upload_q8_rows_rep(base, get_ent(il, "attn_gate.weight"), D, h0 * 64, H_loc * 64, lw.gdp_w_qkvgab, dst_row, err)) return false;
                dst_row += H_loc * 64;
                if (!upload_q8_rows_rep(base, get_ent(il, "ssm_alpha.weight"), D, h0, H_loc, lw.gdp_w_qkvgab, dst_row, err)) return false;
                dst_row += H_loc;
                for (int step = 0; step < 3; ++step) {
                    if (!upload_q8_rows_rep(base, get_ent(il, "ssm_beta.weight"), D, step * H + h0, H_loc, lw.gdp_w_qkvgab, dst_row, err)) return false;
                    dst_row += H_loc;
                }
                if (!upload_q8_cols_rep(base, get_ent(il, "attn_output.weight"), D, H * 64, h0 * 64, H_loc * 64, lw.gdp_wo, err)) return false;

                const float * cw_src = (const float *)(base + get_off(il, "ssm_conv1d.weight"));
                std::vector<float> cw_loc((size_t) gdp_ch * 4);
                size_t dst_c = 0;
                std::memcpy(cw_loc.data() + dst_c * 4, cw_src + (size_t) h0 * 128 * 4, H_loc * 128 * 4 * sizeof(float));
                dst_c += H_loc * 128;
                for (int step = 0; step < 3; ++step) {
                    size_t src_c = H * 128 + (step * H + h0) * 128;
                    std::memcpy(cw_loc.data() + dst_c * 4, cw_src + src_c * 4, H_loc * 128 * 4 * sizeof(float));
                    dst_c += H_loc * 128;
                }
                for (int step = 0; step < 3; ++step) {
                    size_t src_c = H * 128 * 4 + (step * H + h0) * 64;
                    std::memcpy(cw_loc.data() + dst_c * 4, cw_src + src_c * 4, H_loc * 64 * 4 * sizeof(float));
                    dst_c += H_loc * 64;
                }
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.gdp_conv_w, cw_loc.data(), cw_loc.size() * sizeof(float), cudaMemcpyHostToDevice));
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.gdp_a,    base + get_off(il, "ssm_a.weight") + h0 * 4, H_loc * 4, cudaMemcpyHostToDevice));
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.gdp_dt_b, base + get_off(il, "ssm_dt.bias") + h0 * 4,  H_loc * 4, cudaMemcpyHostToDevice));
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.gdp_norm, base + get_off(il, "ssm_norm.weight") + h0 * 64 * 4, H_loc * 64 * 4, cudaMemcpyHostToDevice));

                for (int s = 0; s < n_slots; ++s) {
                    cc.slot(s).states[il].conv_state = cc.alloc<float>((size_t) gdp_ch * 3);
                    cc.slot(s).states[il].ssm_state  = cc.alloc<float>((size_t) H_loc * 64 * 128);
                }
            } else {
                const int H_loc = H_mqa_loc, h0 = r * H_loc;
                const size_t blk_per_row = (size_t)(D / 32);
                // Pack Q(dsa_q)+K(256)+V(256)+idx_k(128) = dsa_rows contiguous Q8_0 rows!
                lw.mqa_w_qkvi = cc.alloc_q8((size_t) dsa_rows * blk_per_row);
                lw.mqa_wo     = cc.alloc_q8((size_t) D * (H_loc * 256 / 32));
                lw.idx_q_b    = cc.alloc_q8((size_t) 512 * blk_per_row);
                lw.idx_proj   = cc.alloc<float>(4 * D);
                lw.idx_q_norm_w = cc.alloc<float>(D);
                lw.idx_q_norm_b = cc.alloc<float>(D);
                lw.idx_k_norm_w = cc.alloc<float>(128);
                lw.idx_k_norm_b = cc.alloc<float>(128);
                if (!check_alloc_failures("engine load (DSA weights)", max_ctx, err)) return false;

                if (!upload_q8_rows_rep(base, get_ent(il, "attn_q.weight"),         D, h0 * 256, H_loc * 256, lw.mqa_w_qkvi, 0, err)) return false;
                if (!upload_q8_rows_rep(base, get_ent(il, "attn_k.weight"),         D, 0,        256,         lw.mqa_w_qkvi, dsa_q, err)) return false;
                if (!upload_q8_rows_rep(base, get_ent(il, "attn_v.weight"),         D, 0,        256,         lw.mqa_w_qkvi, dsa_q + 256, err)) return false;
                if (!upload_q8_rows_rep(base, get_ent(il, "indexer.attn_k.weight"), D, 0,        128,         lw.mqa_w_qkvi, dsa_q + 512, err)) return false;
                if (!upload_q8_cols_rep(base, get_ent(il, "attn_output.weight"),    D, 16 * 256, h0 * 256, H_loc * 256, lw.mqa_wo, err)) return false;
                if (!upload_q8_rows_rep(base, get_ent(il, "indexer.attn_q_b.weight"), D, 0, 512, lw.idx_q_b, 0, err)) return false;
                if (!upload_f32_tensor(base, get_ent(il, "indexer.proj.weight"), (size_t) 4 * (size_t) D, lw.idx_proj, err)) return false;
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.idx_q_norm_w, base + get_off(il, "indexer.q_norm.weight"), D * 4,     cudaMemcpyHostToDevice));
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.idx_q_norm_b, base + get_off(il, "indexer.q_norm.bias"),   D * 4,     cudaMemcpyHostToDevice));
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.idx_k_norm_w, base + get_off(il, "indexer.k_norm.weight"), 128 * 4,   cudaMemcpyHostToDevice));
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.idx_k_norm_b, base + get_off(il, "indexer.k_norm.bias"),   128 * 4,   cudaMemcpyHostToDevice));

                if (!impl_->use_kv_gpu) {
                    for (int s = 0; s < n_slots; ++s) {
                        auto & sls = cc.slot(s).states[il];
                        sls.k_cache     = cc.alloc<half>((size_t) max_ctx * 256);
                        sls.v_cache     = cc.alloc<half>((size_t) max_ctx * 256);
                        sls.idx_k_cache = cc.alloc<half>((size_t) max_ctx * 128);
                    }
                }
            }

            if (lw.kind == LayerKind::GDP_ONLY) continue;

            lw.ffn_norm     = cc.alloc<float>(D);
            lw.hc_ffn_read  = cc.alloc<float>(3);
            lw.hc_ffn_write = cc.alloc<float>(3);
            lw.hc_ffn_mix   = cc.alloc<float>(9);
            if (!check_alloc_failures("engine load (FFN norm)", max_ctx, err)) return false;
            ENGINE_CUDA_CHECK(cudaMemcpy(lw.ffn_norm,     base + get_off(il, "ffn_norm.weight"),     D * 4, cudaMemcpyHostToDevice));
            ENGINE_CUDA_CHECK(cudaMemcpy(lw.hc_ffn_read,  base + get_off(il, "hc_ffn_read.weight"),  3 * 4, cudaMemcpyHostToDevice));
            ENGINE_CUDA_CHECK(cudaMemcpy(lw.hc_ffn_write, base + get_off(il, "hc_ffn_write.weight"), 3 * 4, cudaMemcpyHostToDevice));
            if (!upload_f32_tensor(base, get_ent(il, "hc_ffn_mix.weight"), 9, lw.hc_ffn_mix, err)) return false;

            if (lw.kind == LayerKind::GDP_DENSE) {
                const int F_loc = F_dense_loc;
                lw.ffn_up   = cc.alloc_q8((size_t) F_loc * (D / 32));
                lw.ffn_down = cc.alloc_q8((size_t) D * (F_loc / 32));
                if (!check_alloc_failures("engine load (dense FFN)", max_ctx, err)) return false;
                if (!upload_q8_rows_rep(base, get_ent(il, "ffn_up.weight"),   D, r * F_loc, F_loc, lw.ffn_up, 0, err)) return false;
                if (!upload_q8_cols_rep(base, get_ent(il, "ffn_down.weight"), D, 12288, r * F_loc, F_loc, lw.ffn_down, err)) return false;
            } else {
                const int D_lat = c.moe_latent_size; // 768
                const int F_loc = F_exp_loc;
                const int ml = impl_->layer_to_moel[il];
                const ExpertSlabLayout & lay = impl_->moe_layouts[(size_t) ml];
                lw.moe_up_fmt = lay.up_fmt;
                lw.moe_dn_fmt = lay.dn_fmt;
                lw.moe_is_repacked_mxfp4 = lay.is_repacked_mxfp4;
                lw.moe_dn_off = lay.off_dn;

                lw.hc_moe_read      = cc.alloc<float>(3);
                lw.ffn_pre_exp_norm = cc.alloc<float>(D);
                lw.ffn_routed_norm  = cc.alloc<float>(D_lat);
                lw.moe_gate_inp_f16 = cc.alloc<half>((size_t) c.n_expert * D);
                lw.moe_exp_bias     = cc.alloc<float>(c.n_expert);
                lw.moe_lat_down     = cc.alloc_q8((size_t) D_lat * (D / 32));
                lw.moe_lat_up       = cc.alloc_q8((size_t) D * (D_lat / 32));
                lw.moe_sh_up        = cc.alloc_q8((size_t) F_sh_loc * (D / 32));
                lw.moe_sh_down      = cc.alloc_q8((size_t) D * (F_sh_loc / 32));
                if (!check_alloc_failures("engine load (MoE shared/lat)", max_ctx, err)) return false;

                ENGINE_CUDA_CHECK(cudaMemcpy(lw.hc_moe_read,      base + get_off(il, "hc_moe_read.weight"),      3 * 4, cudaMemcpyHostToDevice));
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.ffn_pre_exp_norm, base + get_off(il, "ffn_pre_exp_norm.weight"), D * 4, cudaMemcpyHostToDevice));
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.ffn_routed_norm,  base + get_off(il, "ffn_routed_norm.weight"),  D_lat * 4, cudaMemcpyHostToDevice));
                ENGINE_CUDA_CHECK(cudaMemcpy(lw.moe_exp_bias,     base + get_off(il, "exp_probs_b.bias"),        c.n_expert * 4, cudaMemcpyHostToDevice));

                if (!upload_router_f16(base, get_ent(il, "ffn_gate_inp.weight"), c.n_expert, D, lw.moe_gate_inp_f16, err)) return false;
                if (!upload_q8_rows_rep(base, get_ent(il, "ffn_latent_down.weight"), D, 0, D_lat, lw.moe_lat_down, 0, err)) return false;
                if (!upload_q8_rows_rep(base, get_ent(il, "ffn_latent_up.weight"),   D_lat, 0, D, lw.moe_lat_up, 0, err)) return false;
                if (!upload_q8_rows_rep(base, get_ent(il, "ffn_up_shexp.weight"),    D, r * F_sh_loc, F_sh_loc, lw.moe_sh_up, 0, err)) return false;
                if (!upload_q8_cols_rep(base, get_ent(il, "ffn_down_shexp.weight"),  D, 4096, r * F_sh_loc, F_sh_loc, lw.moe_sh_down, err)) return false;

                if (!impl_->offload_mode) {
                    if (lay.is_repacked_mxfp4) {
                        const size_t up_blks_per_exp = (size_t) F_loc * (D_lat / 32);
                        const size_t dn_blks_per_exp = (size_t) D_lat * (F_loc / 32);
                        lw.moe_up_qs = cc.alloc<uint4>((size_t) c.n_expert * up_blks_per_exp);
                        lw.moe_up_e  = cc.alloc<uint8_t>((size_t) c.n_expert * up_blks_per_exp);
                        lw.moe_dn_qs = cc.alloc<uint4>((size_t) c.n_expert * dn_blks_per_exp);
                        lw.moe_dn_e  = cc.alloc<uint8_t>((size_t) c.n_expert * dn_blks_per_exp);
                        if (!check_alloc_failures("engine load (MoE experts)", max_ctx, err)) return false;

                        const BlockMxfp4 * up_src = (const BlockMxfp4 *)(base + get_off(il, "ffn_up_exps.weight"));
                        tmp_qs.resize((size_t) c.n_expert * up_blks_per_exp);
                        tmp_e.resize((size_t) c.n_expert * up_blks_per_exp);
                        for (int e = 0; e < c.n_expert; ++e) {
                            const BlockMxfp4 * esrc = up_src + ((size_t) e * 4096 + r * F_loc) * (D_lat / 32);
                            repack_mxfp4_host(esrc, tmp_qs.data() + (size_t) e * up_blks_per_exp,
                                              tmp_e.data() + (size_t) e * up_blks_per_exp, up_blks_per_exp);
                        }
                        ENGINE_CUDA_CHECK(cudaMemcpy(lw.moe_up_qs, tmp_qs.data(), tmp_qs.size() * sizeof(uint4), cudaMemcpyHostToDevice));
                        ENGINE_CUDA_CHECK(cudaMemcpy(lw.moe_up_e,  tmp_e.data(),  tmp_e.size(), cudaMemcpyHostToDevice));

                        const BlockMxfp4 * dn_src = (const BlockMxfp4 *)(base + get_off(il, "ffn_down_exps.weight"));
                        tmp_qs.resize((size_t) c.n_expert * dn_blks_per_exp);
                        tmp_e.resize((size_t) c.n_expert * dn_blks_per_exp);
                        for (int e = 0; e < c.n_expert; ++e) {
                            for (int row = 0; row < D_lat; ++row) {
                                const BlockMxfp4 * rsrc = dn_src + ((size_t) e * D_lat + row) * (4096 / 32) + (size_t) r * (F_loc / 32);
                                size_t dst_off = ((size_t) e * D_lat + row) * (F_loc / 32);
                                repack_mxfp4_host(rsrc, tmp_qs.data() + dst_off, tmp_e.data() + dst_off, F_loc / 32);
                            }
                        }
                        ENGINE_CUDA_CHECK(cudaMemcpy(lw.moe_dn_qs, tmp_qs.data(), tmp_qs.size() * sizeof(uint4), cudaMemcpyHostToDevice));
                        ENGINE_CUDA_CHECK(cudaMemcpy(lw.moe_dn_e,  tmp_e.data(),  tmp_e.size(), cudaMemcpyHostToDevice));
                    } else {
                        uint8_t * d_up = cc.alloc<uint8_t>((size_t) c.n_expert * lay.up_bytes);
                        uint8_t * d_dn = cc.alloc<uint8_t>((size_t) c.n_expert * lay.dn_bytes);
                        if (!check_alloc_failures("engine load (MoE IQ/K experts)", max_ctx, err)) return false;
                        lw.moe_raw_up = d_up;
                        lw.moe_raw_dn = d_dn;

                        const uint8_t * up_src = base + get_off(il, "ffn_up_exps.weight");
                        tmp_raw.resize((size_t) c.n_expert * lay.up_bytes);
                        for (int e = 0; e < c.n_expert; ++e) {
                            copy_raw_expert_up_shard(up_src, lay.up_fmt, e, r, F_loc, D_lat, tmp_raw.data() + (size_t) e * lay.up_bytes);
                        }
                        ENGINE_CUDA_CHECK(cudaMemcpy(d_up, tmp_raw.data(), tmp_raw.size(), cudaMemcpyHostToDevice));

                        const uint8_t * dn_src = base + get_off(il, "ffn_down_exps.weight");
                        tmp_raw.resize((size_t) c.n_expert * lay.dn_bytes);
                        for (int e = 0; e < c.n_expert; ++e) {
                            copy_raw_expert_dn_shard(dn_src, lay.dn_fmt, e, r, F_loc, D_lat, tmp_raw.data() + (size_t) e * lay.dn_bytes);
                        }
                        ENGINE_CUDA_CHECK(cudaMemcpy(d_dn, tmp_raw.data(), tmp_raw.size(), cudaMemcpyHostToDevice));
                    }
                } else {
                    lw.moe_exp_ptrs = cc.alloc<const uint8_t *>((size_t) c.n_expert);
                    if (!check_alloc_failures("engine load (MoE ptr table)", max_ctx, err)) return false;
                }
            }
        }
        ENGINE_CUDA_CHECK(cudaStreamSynchronize(cc.stream));
    }

    // Phase 2a/2b: Load offloaded experts (MXFP4 or IQ2/IQ3/IQ4_XS/Q2_K..Q6_K) layer-outer/card-inner
    // into non-coherent mapped host slabs with immediate madvise(MADV_DONTNEED) on consumed GGUF ranges,
    // then allocate & boot-fill the hot-expert VRAM pool with exact per-layer slot byte offsets.
    if (impl_->offload_mode && !impl_->moe_layer_idx.empty()) {
        const int n_moe = (int) impl_->moe_layer_idx.size();
        const int E = c.n_expert;
        const int D_lat = c.moe_latent_size;
        const int F_loc = F_exp_loc;

        for (int r = 0; r < n_cards; ++r) {
            auto & cc = impl_->cards[r];
            ENGINE_CUDA_CHECK(cudaSetDevice(cc.dev_id));
            cc.host_exp_slab.assign((size_t) n_moe, nullptr);
            cc.host_exp_dev_base.assign((size_t) n_moe, nullptr);
            void * ptab = nullptr;
            ENGINE_CUDA_CHECK(cudaHostAlloc(&ptab, (size_t) n_moe * (size_t) E * sizeof(uint8_t *), cudaHostAllocPortable));
            cc.host_allocs.push_back(ptab);
            cc.h_exp_ptrs_pinned = static_cast<const uint8_t **>(ptab);
        }

        auto get_entry = [&](int il, const char * suf) -> const NemochonkTensorEntry * {
            char buf[128];
            std::snprintf(buf, sizeof(buf), "blk.%d.%s", il, suf);
            return tmap.at(buf);
        };

        impl_->host_expert_bytes_total = 0;
        for (int ml = 0; ml < n_moe; ++ml) {
            const int il = impl_->moe_layer_idx[(size_t) ml];
            const ExpertSlabLayout & lay = impl_->moe_layouts[(size_t) ml];
            const size_t layer_slab_bytes = (size_t) E * lay.total_bytes;
            const auto * up_ent = get_entry(il, "ffn_up_exps.weight");
            const auto * dn_ent = get_entry(il, "ffn_down_exps.weight");
            const uint8_t * up_src_raw = base + up_ent->offset;
            const uint8_t * dn_src_raw = base + dn_ent->offset;

            for (int r = 0; r < n_cards; ++r) {
                auto & cc = impl_->cards[r];
                ENGINE_CUDA_CHECK(cudaSetDevice(cc.dev_id));
                void * dp = nullptr;
                uint8_t * h_slab = static_cast<uint8_t *>(cc.alloc_host_readonly(layer_slab_bytes, &dp));
                if (!check_alloc_failures("engine load (host experts)", max_ctx, err)) return false;
                cc.host_exp_slab[(size_t) ml]     = h_slab;
                cc.host_exp_dev_base[(size_t) ml] = static_cast<uint8_t *>(dp);
                impl_->host_expert_bytes_total += layer_slab_bytes;

                if (lay.is_repacked_mxfp4) {
                    const Mxfp4ExpertLayout ml4 = mxfp4_expert_layout(F_loc, D_lat);
                    const BlockMxfp4 * up_src = reinterpret_cast<const BlockMxfp4 *>(up_src_raw);
                    const BlockMxfp4 * dn_src = reinterpret_cast<const BlockMxfp4 *>(dn_src_raw);
                    for (int e = 0; e < E; ++e) {
                        uint8_t * edst = h_slab + (size_t) e * lay.total_bytes;
                        const BlockMxfp4 * esrc_up = up_src + ((size_t) e * 4096 + (size_t) r * F_loc) * (size_t)(D_lat / 32);
                        repack_mxfp4_host(esrc_up,
                                          reinterpret_cast<uint4 *>(edst + ml4.off_up_qs),
                                          edst + ml4.off_up_e,
                                          ml4.up_blks);
                        uint4 * dn_qs_dst = reinterpret_cast<uint4 *>(edst + ml4.off_dn_qs);
                        uint8_t * dn_e_dst = edst + ml4.off_dn_e;
                        for (int row = 0; row < D_lat; ++row) {
                            const BlockMxfp4 * rsrc = dn_src + ((size_t) e * D_lat + (size_t) row) * (4096u / 32u) +
                                                      (size_t) r * (size_t)(F_loc / 32);
                            const size_t roff = (size_t) row * (size_t)(F_loc / 32);
                            repack_mxfp4_host(rsrc, dn_qs_dst + roff, dn_e_dst + roff, (size_t)(F_loc / 32));
                        }
                        cc.h_exp_ptrs_pinned[(size_t) ml * (size_t) E + (size_t) e] =
                            cc.host_exp_dev_base[(size_t) ml] + (size_t) e * lay.total_bytes;
                    }
                } else {
                    for (int e = 0; e < E; ++e) {
                        uint8_t * edst = h_slab + (size_t) e * lay.total_bytes;
                        copy_raw_expert_up_shard(up_src_raw, lay.up_fmt, e, r, F_loc, D_lat, edst + lay.off_up);
                        copy_raw_expert_dn_shard(dn_src_raw, lay.dn_fmt, e, r, F_loc, D_lat, edst + lay.off_dn);
                        cc.h_exp_ptrs_pinned[(size_t) ml * (size_t) E + (size_t) e] =
                            cc.host_exp_dev_base[(size_t) ml] + (size_t) e * lay.total_bytes;
                    }
                }
            }
            // Release raw GGUF pages immediately after all cards finish repacking this layer.
            release_mmap_range(base, up_ent->offset, up_ent->bytes);
            release_mmap_range(base, dn_ent->offset, dn_ent->bytes);
        }

        // Measure actual free VRAM on compute card(s) (respecting device_cap_mib) after non-expert weights, KV, and scratch.
        size_t min_free_vram = 0, min_total_vram = 0;
        if (!query_effective_vram(devs, n_cards, opt.device_cap_mib, min_free_vram, min_total_vram, err)) return false;
        (void) min_total_vram;
        // Reserve VRAM for pinned blk.40 MTP (only when eligible) + graph/driver headroom + extra multi-slot graphs.
        const size_t mtp_kv_est = est_mtp_vram(impl_->pf_max_b);
        const size_t extra_slot_graph_bytes = (n_slots > 1) ? ((size_t)(n_slots - 1) * (16ull << 20)) : 0u;
        const size_t reserve_b = mtp_kv_est + (420ull << 20) + extra_slot_graph_bytes;
        size_t budget_b = (min_free_vram > reserve_b) ? (min_free_vram - reserve_b) : 0u;
        if (opt.expert_cache_mib >= 0) {
            const size_t cap_b = (size_t) opt.expert_cache_mib << 20;
            budget_b = std::min(budget_b, cap_b);
        }
        const size_t total_exps = (size_t) n_moe * (size_t) E;

        // Build round-robin boot placement plan supporting heterogeneous per-layer expert byte sizes.
        struct PlannedSlot { int ml; int e; size_t off; size_t bytes; };
        auto build_plan = [&](size_t cap_bytes, std::vector<PlannedSlot> & plan, size_t & out_bytes) {
            plan.clear();
            out_bytes = 0;
            for (int e = 0; e < E; ++e) {
                bool any_fit = false;
                for (int ml = 0; ml < n_moe; ++ml) {
                    const size_t eb = impl_->moe_layouts[(size_t) ml].total_bytes;
                    if (out_bytes + eb <= cap_bytes) {
                        plan.push_back({ml, e, out_bytes, eb});
                        out_bytes += eb;
                        any_fit = true;
                    }
                }
                if (!any_fit) break;
            }
        };

        std::vector<PlannedSlot> plan;
        size_t pool_bytes = 0;
        size_t try_budget = budget_b;
        while (try_budget > 0) {
            build_plan(try_budget, plan, pool_bytes);
            if (plan.empty() || pool_bytes == 0) break;
            void * p0 = nullptr;
            void * p1 = nullptr;
            cudaSetDevice(devs[0]);
            const bool ok0 = (cudaMalloc(&p0, pool_bytes) == cudaSuccess && p0 != nullptr);
            if (!ok0) (void) cudaGetLastError();
            bool ok1 = ok0;
            if (ok0 && n_cards > 1) {
                cudaSetDevice(devs[1]);
                ok1 = (cudaMalloc(&p1, pool_bytes) == cudaSuccess && p1 != nullptr);
            }
            if (!ok1) {
                (void) cudaGetLastError();
                if (p0) { cudaSetDevice(devs[0]); cudaFree(p0); }
                if (p1) { cudaSetDevice(devs[1]); cudaFree(p1); }
                try_budget = (pool_bytes * 9) / 10;
                if (plan.size() < 28) { plan.clear(); pool_bytes = 0; break; }
                continue;
            }
            impl_->cards[0].hot_exp_pool   = static_cast<uint8_t *>(p0);
            impl_->cards[0].hot_n_slots    = (int) plan.size();
            impl_->cards[0].hot_pool_bytes = pool_bytes;
            impl_->cards[0].allocs.push_back(p0);
            if (n_cards > 1) {
                impl_->cards[1].hot_exp_pool   = static_cast<uint8_t *>(p1);
                impl_->cards[1].hot_n_slots    = (int) plan.size();
                impl_->cards[1].hot_pool_bytes = pool_bytes;
                impl_->cards[1].allocs.push_back(p1);
            }
            break;
        }

        impl_->slot_of.assign(total_exps, -1);
        impl_->slot_byte_off.resize(plan.size());
        impl_->slot_bytes.resize(plan.size());
        impl_->exp_usage.assign(total_exps, 0.0f);
        impl_->exp_heat.assign(total_exps, 0.0);
        impl_->hot_hits = impl_->hot_misses = impl_->hot_swaps = 0;
        impl_->adapt_step_cnt = 0;

        for (size_t s = 0; s < plan.size(); ++s) {
            const auto & ps = plan[s];
            const size_t key = (size_t) ps.ml * (size_t) E + (size_t) ps.e;
            impl_->slot_of[key] = (int32_t) s;
            impl_->slot_byte_off[s] = ps.off;
            impl_->slot_bytes[s] = ps.bytes;
            for (int r = 0; r < n_cards; ++r) {
                auto & cc = impl_->cards[r];
                ENGINE_CUDA_CHECK(cudaSetDevice(cc.dev_id));
                uint8_t * dst_slot = cc.hot_exp_pool + ps.off;
                const uint8_t * src_h = cc.host_exp_slab[(size_t) ps.ml] + (size_t) ps.e * ps.bytes;
                ENGINE_CUDA_CHECK(cudaMemcpyAsync(dst_slot, src_h, ps.bytes, cudaMemcpyHostToDevice, cc.stream));
                cc.h_exp_ptrs_pinned[key] = dst_slot;
            }
        }

        // Upload initial per-layer expert pointer tables to VRAM and synchronize all compute cards.
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = impl_->cards[r];
            ENGINE_CUDA_CHECK(cudaSetDevice(cc.dev_id));
            for (int ml = 0; ml < n_moe; ++ml) {
                const int il = impl_->moe_layer_idx[(size_t) ml];
                const uint8_t ** tab = cc.h_exp_ptrs_pinned + (size_t) ml * (size_t) E;
                ENGINE_CUDA_CHECK(cudaMemcpyAsync(const_cast<const uint8_t **>(cc.layers[il].moe_exp_ptrs),
                                                  tab, (size_t) E * sizeof(uint8_t *), cudaMemcpyHostToDevice, cc.stream));
            }
            ENGINE_CUDA_CHECK(cudaStreamSynchronize(cc.stream));
        }
        std::fprintf(stderr, "[nemochonk] %s\n", residency_summary().c_str());
    }

    if (!check_alloc_failures("engine load", max_ctx, err)) return false;
    if (impl_->use_kv_gpu) impl_->gpu0_boost.init(kv_gpu);
    for (int s = 0; s < n_slots; ++s) reset_slot(s);
    set_active_slot(0);
    return true;
}

int NemochonkEngine::num_slots() const { return impl_->n_slots; }
int NemochonkEngine::active_slot() const { return impl_->cur_slot_id; }
void NemochonkEngine::set_active_slot(int slot_id) { impl_->select_slot(slot_id); }
int NemochonkEngine::prefill_chunk_size() const { return impl_->pf_max_b; }

void NemochonkEngine::reset_slot(int slot_id) {
    if (slot_id < 0 || slot_id >= impl_->n_slots) {
        std::fprintf(stderr, "[nemochonk] FATAL: reset_slot invalid slot_id %d (n_slots=%d)\n", slot_id, impl_->n_slots);
        std::abort();
    }
    const size_t conv_floats = (size_t) impl_->gdp_channels() * 3u;
    const size_t ssm_floats  = (size_t) impl_->gdp_h_loc() * 64u * 128u;
    for (int r = 0; r < impl_->n_cards; ++r) {
        auto & cc = impl_->cards[r];
        auto & ss = cc.slot(slot_id);
        cudaSetDevice(cc.dev_id);
        for (int il = 0; il < impl_->cfg.n_layer; ++il) {
            auto & ls = ss.states[il];
            if (ls.conv_state) cudaMemsetAsync(ls.conv_state, 0, conv_floats * sizeof(float), cc.stream);
            if (ls.ssm_state)  cudaMemsetAsync(ls.ssm_state,  0, ssm_floats * sizeof(float), cc.stream);
        }
        if (cc.has_mtp && ss.d_mtp_pending_h) {
            cudaMemsetAsync(ss.d_mtp_pending_h, 0, (size_t) impl_->cfg.n_embd * sizeof(float), cc.stream);
        }
        cudaStreamSynchronize(cc.stream);
    }
    auto & hs = impl_->hslot(slot_id);
    hs.cached_tokens.clear();
    hs.checkpoints.clear();
    hs.tok_hist.clear();
    hs.pf_exp_counts_acc.clear();
    hs.first_image_pos = -1;
    hs.adapt_k = 3;
    hs.adapt_probe = 0;
}

void NemochonkEngine::reset() {
    impl_->p2p_slot = 0;
    impl_->p2p_v4_slot = 0;
    reset_slot(impl_->cur_slot_id);
}

int32_t NemochonkEngine::step_greedy(int32_t token_id, int pos) {
    Gpu0DecodeBoostScope gpu0_boost_scope(impl_->gpu0_boost);
    impl_->hist_record(token_id, pos);
    if (impl_->use_cuda_graph && impl_->can_graph_mtp() && !impl_->prof_on) {
        const bool want_sparse = (pos >= impl_->cfg.indexer_top_k);
        if (want_sparse ? impl_->ensure_sparse_graph() : impl_->ensure_dense_graph()) {
            int32_t h_args[2] = {token_id, pos};
            auto & s0 = impl_->cards[0].slot();
            auto & s1 = impl_->cards[1].slot();
            auto ge0 = want_sparse ? s0.graph_exec_sparse : s0.graph_exec_dense;
            auto ge1 = want_sparse ? s1.graph_exec_sparse : s1.graph_exec_dense;
            if (impl_->launch_graph_checked(want_sparse ? "sparse" : "dense", ge0, ge1, h_args, sizeof(h_args))) {
                const int32_t tok = impl_->read_greedy_result();
                impl_->record_and_adapt_experts(1, 1);
                return tok;
            }
        }
    }
    if (impl_->use_kv_gpu) {
        int32_t h_args[2] = {token_id, pos};
        cudaSetDevice(impl_->kv.dev_id);
        cudaMemcpyAsync(impl_->kv.d_step_args, h_args, sizeof(h_args), cudaMemcpyHostToDevice, impl_->kv.stream);
    }
    impl_->enqueue_step_body(token_id, pos, false);
    const int32_t tok = impl_->read_greedy_result();
    impl_->record_and_adapt_experts(1, 1);
    return tok;
}

void NemochonkEngine::compute_last_logits(std::vector<float> & out_logits) {
    const auto & c = impl_->cfg;
    const int D = c.n_embd;
    const int V_loc = impl_->v_loc();
    out_logits.resize((size_t) c.n_vocab);
    for (int r = 0; r < impl_->n_cards; ++r) {
        auto & cc = impl_->cards[r];
        cudaSetDevice(cc.dev_id);
        launch_q8_0_repacked_gemv_f32(cc.output_local.qs2, cc.output_local.d, cc.d_cur, cc.d_logits_half,
                                      V_loc, D, 0.0f, false, cc.stream);
        cudaMemcpyAsync(out_logits.data() + (size_t) r * V_loc, cc.d_logits_half,
                        (size_t) V_loc * sizeof(float), cudaMemcpyDeviceToHost, cc.stream);
    }
    for (int r = 0; r < impl_->n_cards; ++r) {
        cudaSetDevice(impl_->cards[r].dev_id);
        cudaStreamSynchronize(impl_->cards[r].stream);
    }
}


int32_t NemochonkEngine::prefill_chunk(const int32_t * tokens, int B, int cur_pos0, bool is_final,
                                       bool * out_error, bool save_cp_if_full,
                                       const ImageEmbedSpan * images, int n_images) {
    if (out_error) *out_error = false;
    if (B <= 0) return 0;
    if (B > impl_->pf_max_b) {
        if (out_error) *out_error = true;
        return -1;
    }
    bool has_img_overlap = false;
    if (images != nullptr && n_images > 0) {
        const int chunk_end = cur_pos0 + B;
        for (int k = 0; k < n_images; ++k) {
            if (images[k].embeds != nullptr && images[k].n_tokens > 0 &&
                images[k].offset < chunk_end && (images[k].offset + images[k].n_tokens) > cur_pos0) {
                has_img_overlap = true;
                break;
            }
        }
    }
    auto & th = impl_->hslot().tok_hist;
    if (cur_pos0 <= (int) th.size()) {
        th.resize((size_t) cur_pos0);
        th.insert(th.end(), tokens, tokens + B);
    }
    const int n_cards = impl_->n_cards;
    if (B == 1 && cur_pos0 == 0 && is_final && !has_img_overlap) {
        int32_t nxt = step_greedy(tokens[0], cur_pos0);
        if (nxt < 0) {
            if (out_error) *out_error = true;
            return -1;
        }
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = impl_->cards[r];
            cudaError_t e = cudaSetDevice(cc.dev_id);
            if (e == cudaSuccess && cc.has_mtp) {
                const int D = impl_->cfg.n_embd;
                e = cudaMemcpyAsync(cc.slot().d_mtp_pending_h, cc.d_cur, (size_t) D * sizeof(float), cudaMemcpyDeviceToDevice, cc.stream);
            }
            if (e == cudaSuccess) e = cudaStreamSynchronize(cc.stream);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[nemochonk] prefill_chunk B=1 sync failed on rank %d: %s\n", r, cudaGetErrorString(e));
                if (out_error) *out_error = true;
                return -1;
            }
        }
        return nxt;
    }

    Gpu0PrefillBoostScope gpu0_boost_scope(impl_->gpu0_boost);
    impl_->blas_failed = false;

    const auto & c = impl_->cfg;
    const int D = c.n_embd; // 3072
    const int D_lat = c.moe_latent_size; // 768
    const int H_gdp = impl_->gdp_h_loc();
    const int gdp_rows = impl_->gdp_proj_rows();
    const int gdp_out = impl_->gdp_out_dim();
    const int H_mqa = impl_->mqa_h_loc();
    const int dsa_q = impl_->dsa_q_rows();
    const int dsa_rows = impl_->dsa_proj_rows();
    const int F_dense = impl_->ffn_dense_loc();
    const int F_exp = impl_->moe_f_loc();
    const int F_sh = impl_->moe_sh_loc();
    const int V_loc = impl_->v_loc();

    if (impl_->offload_mode && impl_->cards[0].d_pf_exp_counts && !impl_->moe_layer_idx.empty()) {
        cudaSetDevice(impl_->cards[0].dev_id);
        cudaMemsetAsync(impl_->cards[0].d_pf_exp_counts, 0,
                        impl_->moe_layer_idx.size() * (size_t) c.n_expert * sizeof(int32_t),
                        impl_->cards[0].stream);
    }

    if (has_img_overlap) {
        auto & hs = impl_->hslot();
        for (int k = 0; k < n_images; ++k) {
            const auto & im = images[k];
            if (im.embeds == nullptr || im.n_tokens <= 0) continue;
            if (im.offset + im.n_tokens > cur_pos0 && im.offset < cur_pos0 + B) {
                if (hs.first_image_pos < 0 || im.offset < hs.first_image_pos) {
                    hs.first_image_pos = im.offset;
                }
            }
        }
    }

    auto overlay_images = [&](CardContext & cc, float * dst_f32, int pos_start, int count) -> bool {
        if (!has_img_overlap || count <= 0) return true;
        const int pos_end = pos_start + count;
        for (int k = 0; k < n_images; ++k) {
            const auto & im = images[k];
            if (im.embeds == nullptr || im.n_tokens <= 0) continue;
            const int ov0 = std::max(pos_start, im.offset);
            const int ov1 = std::min(pos_end, im.offset + im.n_tokens);
            if (ov0 >= ov1) continue;
            const float * src_ptr = im.embeds + (size_t)(ov0 - im.offset) * D;
            float *       dst_ptr = dst_f32 + (size_t)(ov0 - pos_start) * D;
            const size_t  nbytes  = (size_t)(ov1 - ov0) * (size_t) D * sizeof(float);
            cudaError_t e = cudaMemcpyAsync(dst_ptr, src_ptr, nbytes, cudaMemcpyHostToDevice, cc.stream);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[nemochonk] image embed H2D failed on rank %d: %s\n", cc.rank, cudaGetErrorString(e));
                return false;
            }
        }
        return true;
    };

    // 1. Upload tokens + batched embed + optional vision embedding overlay + 3-stream static HC init
    for (int r = 0; r < n_cards; ++r) {
        auto & cc = impl_->cards[r];
        cudaSetDevice(cc.dev_id);
        cudaMemcpyAsync(cc.d_pf_tokens, tokens, (size_t) B * sizeof(int32_t), cudaMemcpyHostToDevice, cc.stream);
        launch_q8_0_embed_lookup_batch(cc.tok_embd, cc.d_pf_tokens, cc.d_pf_cur, B, D, cc.stream);
        if (!overlay_images(cc, cc.d_pf_cur, cur_pos0, B)) {
            for (int r2 = 0; r2 < n_cards; ++r2) {
                cudaSetDevice(impl_->cards[r2].dev_id);
                cudaStreamSynchronize(impl_->cards[r2].stream);
            }
            if (out_error) *out_error = true;
            return -1;
        }
        launch_hc_init_streams_batch(cc.d_pf_cur, cc.d_pf_streams, B, D, cc.stream);
    }

    // 2. 40 trunk layers in batched Tensor-Core mode (TP=1 or TP=2)
    for (int il = 0; il < c.n_layer; ++il) {
            const LayerKind kind = c.layer_kind[il];
            const bool is_gdp = (kind != LayerKind::DSA_MOE);
            const bool is_moe = (kind == LayerKind::DSA_MOE || kind == LayerKind::GDP_MOE);

            static const bool use_pf_overlap = !(std::getenv("NEMOCHONK_PF_OVERLAP") && std::strcmp(std::getenv("NEMOCHONK_PF_OVERLAP"), "0") == 0);
            static const bool use_wmma_moe   = !(std::getenv("NEMOCHONK_MOE_WMMA")   && std::strcmp(std::getenv("NEMOCHONK_MOE_WMMA"),   "0") == 0);
            static const bool use_mma_moe    = !(std::getenv("NEMOCHONK_MOE_MMA")    && std::strcmp(std::getenv("NEMOCHONK_MOE_MMA"),    "0") == 0);
            const bool do_pf_overlap = use_pf_overlap && is_moe;

            for (int r = 0; r < n_cards; ++r) {
                auto & cc = impl_->cards[r];
                const auto & lw = cc.layers[il];
                auto & ls = cc.slot().states[il];
                cudaSetDevice(cc.dev_id);

                launch_hc_read_rmsnorm_batch(cc.d_pf_streams, lw.hc_attn_read, lw.attn_norm, cc.d_pf_cur, B, D, c.rms_eps, cc.stream);
                if (is_moe) {
                    launch_hc_read_rmsnorm_batch(cc.d_pf_streams, lw.hc_moe_read, lw.ffn_pre_exp_norm, cc.d_pf_shortcut, B, D, c.rms_eps, cc.stream);
                    if (do_pf_overlap) {
                        // Routed MoE depends ONLY on d_pf_shortcut (pre-attention residual): run concurrently with
                        // GDP/DSA attention, Attn P2P all-reduce, and shared expert on low-priority stream_pf_moe!
                        cudaEventRecord(cc.ev_pf_moe_start, cc.stream);
                        cudaStreamWaitEvent(cc.stream_pf_moe, cc.ev_pf_moe_start, 0);
                        impl_->gemm_f16_tc_ex(cc.cublas_pf_moe, cc.d_pf_x_f16_moe, cc.stream_pf_moe,
                                              lw.moe_gate_inp_f16, cc.d_pf_shortcut, cc.d_pf_moe_logits, B, c.n_expert, D, true);
                        launch_router_topk_batch(cc.d_pf_moe_logits, lw.moe_exp_bias, cc.d_pf_moe_ids, cc.d_pf_moe_w,
                                                 B, c.n_expert, c.n_expert_used, c.expert_weights_scale, c.router_bias_on_logits, cc.stream_pf_moe);
                        launch_moe_group_by_expert(cc.d_pf_moe_ids, cc.d_pf_moe_w, cc.d_pf_exp_off, cc.d_pf_sort_tok,
                                                   cc.d_pf_sort_slot, cc.d_pf_sort_w, cc.d_pf_act_exps, cc.d_pf_n_act,
                                                   B, c.n_expert_used, c.n_expert, cc.stream_pf_moe);
                        if (r == 0 && cc.d_pf_exp_counts && impl_->layer_to_moel[il] >= 0) {
                            launch_accum_pf_exp_counts(
                                cc.d_pf_exp_off,
                                cc.d_pf_exp_counts + (size_t) impl_->layer_to_moel[il] * (size_t) c.n_expert,
                                c.n_expert, cc.stream_pf_moe);
                        }
                        // Reuse d_pf_x_f16_moe already converted from d_pf_shortcut (convert_x=false)!
                        impl_->gemm_q8_tc_ex(cc.cublas_pf_moe, cc.d_pf_w_f16_moe, cc.d_pf_x_f16_moe, cc.stream_pf_moe,
                                             lw.moe_lat_down, cc.d_pf_shortcut, cc.d_pf_moe_lat, B, D_lat, D, 0.0f, false);
                        if (!lw.moe_is_repacked_mxfp4) {
                            launch_iq_grouped_moe_prefill(lw.moe_up_fmt, lw.moe_dn_fmt, lw.moe_raw_up, lw.moe_raw_dn,
                                                          cc.d_pf_moe_lat, cc.d_pf_exp_off, cc.d_pf_sort_tok, cc.d_pf_sort_slot,
                                                          cc.d_pf_sort_w, cc.d_pf_act_exps, cc.d_pf_moe_qx, cc.d_pf_moe_qh,
                                                          cc.d_pf_moe_partials, cc.d_pf_ar_buf, cc.iq_grids,
                                                          B, c.n_expert_used, c.n_expert, D_lat, F_exp, lw.moe_dn_off, c.relu_clamp, cc.stream_pf_moe, lw.moe_exp_ptrs);
                        } else if (use_wmma_moe && B >= 32) {
                            if (use_mma_moe) {
                                launch_mxfp4_grouped_moe_prefill_mma(lw.moe_up_qs, lw.moe_up_e, lw.moe_dn_qs, lw.moe_dn_e,
                                                                     cc.d_pf_moe_lat, cc.d_pf_exp_off, cc.d_pf_sort_tok, cc.d_pf_sort_slot,
                                                                     cc.d_pf_sort_w, cc.d_pf_moe_h_f16,
                                                                     cc.d_pf_moe_partials, cc.d_pf_ar_buf,
                                                                     B, c.n_expert_used, c.n_expert, D_lat, F_exp, c.relu_clamp, cc.stream_pf_moe, lw.moe_exp_ptrs);
                            } else {
                                launch_mxfp4_grouped_moe_prefill_wmma(lw.moe_up_qs, lw.moe_up_e, lw.moe_dn_qs, lw.moe_dn_e,
                                                                      cc.d_pf_moe_lat, cc.d_pf_exp_off, cc.d_pf_sort_tok, cc.d_pf_sort_slot,
                                                                      cc.d_pf_sort_w, cc.d_pf_moe_h_f16,
                                                                      cc.d_pf_moe_partials, cc.d_pf_ar_buf,
                                                                      B, c.n_expert_used, c.n_expert, D_lat, F_exp, c.relu_clamp, cc.stream_pf_moe, lw.moe_exp_ptrs);
                            }
                        } else {
                            launch_mxfp4_grouped_moe_prefill(lw.moe_up_qs, lw.moe_up_e, lw.moe_dn_qs, lw.moe_dn_e,
                                                             cc.d_pf_moe_lat, cc.d_pf_exp_off, cc.d_pf_sort_tok, cc.d_pf_sort_slot,
                                                             cc.d_pf_sort_w, cc.d_pf_act_exps, cc.d_pf_moe_qx, cc.d_pf_moe_qh,
                                                             cc.d_pf_moe_partials, cc.d_pf_ar_buf,
                                                             B, c.n_expert_used, c.n_expert, D_lat, F_exp, c.relu_clamp, cc.stream_pf_moe, lw.moe_exp_ptrs);
                        }
                        cudaEventRecord(cc.ev_pf_moe_done, cc.stream_pf_moe);
                    }
                }

                if (is_gdp) {
                    impl_->gemm_q8_tc(cc, lw.gdp_w_qkvgab, cc.d_pf_cur, cc.d_pf_gdp_proj, B, gdp_rows, D);
                    launch_gdp_prefill_f32(cc.d_pf_gdp_proj, ls.conv_state, lw.gdp_conv_w, cc.d_pf_mixed,
                                           lw.gdp_dt_b, lw.gdp_a, lw.gdp_norm, ls.ssm_state, cc.d_pf_gdp_out,
                                           B, H_gdp, c.rms_eps, cc.stream);
                    impl_->gemm_q8_tc(cc, lw.gdp_wo, cc.d_pf_gdp_out, cc.d_pf_ar_attn, B, D, gdp_out);
                } else {
                    impl_->gemm_q8_tc(cc, lw.mqa_w_qkvi, cc.d_pf_cur, cc.d_pf_dsa_proj, B, dsa_rows, D);
                    // Extract idx_k_raw (stride dsa_rows, offset dsa_q + 512) -> batched strided layernorm into d_pf_idx_k [B, 128]
                    launch_layernorm_strided_batch(cc.d_pf_dsa_proj, dsa_rows, dsa_q + 512,
                                                   lw.idx_k_norm_w, lw.idx_k_norm_b, cc.d_pf_idx_k, B, 128, c.ln_eps, cc.stream);
                    if (!impl_->use_kv_gpu) {
                        launch_kv_cache_append_f16_batch(cc.d_pf_dsa_proj, cc.d_pf_idx_k,
                                                         ls.k_cache, ls.v_cache, ls.idx_k_cache, cur_pos0, B, 256, 128, cc.stream, H_mqa);
                        if (cur_pos0 + B <= c.indexer_top_k) {
                            launch_nope_mqa_prefill_dense(cc.d_pf_dsa_proj, ls.k_cache, ls.v_cache, cc.d_pf_mqa_out, cur_pos0, B, H_mqa, 256, cc.stream);
                        } else {
                            launch_layernorm_batch(cc.d_pf_cur, lw.idx_q_norm_w, lw.idx_q_norm_b, cc.d_pf_idx_q_in, B, D, c.ln_eps, cc.stream);
                            impl_->gemm_q8_tc(cc, lw.idx_q_b, cc.d_pf_idx_q_in, cc.d_pf_idx_q, B, 512, D);
                            {
                                const float alpha = 1.0f, beta = 0.0f;
                                cublasSgemm(cc.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                            4, B, D, &alpha, lw.idx_proj, D, cc.d_pf_cur, D, &beta, cc.d_pf_idx_proj, 4);
                            }
                            launch_dsa_prefill_sparse(
                                cc.d_pf_dsa_proj, cc.d_pf_idx_q, cc.d_pf_idx_proj,
                                ls.k_cache, ls.v_cache, ls.idx_k_cache,
                                cc.d_pf_idx_scores, cc.d_pf_idx_topk, cc.d_pf_mqa_out,
                                cur_pos0, B, H_mqa, 256, dsa_rows,
                                4, 128, c.indexer_top_k, impl_->max_ctx, cc.stream);
                        }
                        impl_->gemm_q8_tc(cc, lw.mqa_wo, cc.d_pf_mqa_out, cc.d_pf_ar_attn, B, D, dsa_q);
                    } else {
                        if (r == 0 && cur_pos0 + B > c.indexer_top_k) {
                            launch_layernorm_batch(cc.d_pf_cur, lw.idx_q_norm_w, lw.idx_q_norm_b, cc.d_pf_idx_q_in, B, D, c.ln_eps, cc.stream);
                            impl_->gemm_q8_tc(cc, lw.idx_q_b, cc.d_pf_idx_q_in, cc.d_pf_idx_q, B, 512, D);
                            const float alpha = 1.0f, beta = 0.0f;
                            cublasSgemm(cc.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                        4, B, D, &alpha, lw.idx_proj, D, cc.d_pf_cur, D, &beta, cc.d_pf_idx_proj, 4);
                        }
                        cudaEventRecord(impl_->kv.ev_c_ready[r], cc.stream);
                    }
                }
            }
            if (!is_gdp && impl_->use_kv_gpu) {
                auto & kv = impl_->kv;
                auto & kvs = kv.slot();
                cudaSetDevice(kv.dev_id);
                for (int r = 0; r < n_cards; ++r) cudaStreamWaitEvent(kv.stream, kv.ev_c_ready[r], 0);
                for (int r = 0; r < n_cards; ++r) {
                    cudaMemcpyPeerAsync(kv.d_pf_dsa_proj[r], kv.dev_id, impl_->cards[r].d_pf_dsa_proj, impl_->cards[r].dev_id, (size_t) B * dsa_rows * sizeof(float), kv.stream);
                }
                cudaMemcpyPeerAsync(kv.d_pf_idx_k, kv.dev_id, impl_->cards[0].d_pf_idx_k, impl_->cards[0].dev_id, (size_t) B * 128 * sizeof(float), kv.stream);
                launch_kv_cache_append_f16_batch(kv.d_pf_dsa_proj[0], kv.d_pf_idx_k,
                                                 kvs.k_cache[il], kvs.v_cache[il], kvs.idx_k_cache[il], cur_pos0, B, 256, 128, kv.stream, H_mqa);
                if (cur_pos0 + B <= c.indexer_top_k) {
                    for (int r = 0; r < n_cards; ++r) {
                        launch_nope_mqa_prefill_dense(kv.d_pf_dsa_proj[r], kvs.k_cache[il], kvs.v_cache[il], kv.d_pf_mqa_out[r], cur_pos0, B, H_mqa, 256, kv.stream);
                    }
                } else {
                    cudaMemcpyPeerAsync(kv.d_pf_idx_q, kv.dev_id, impl_->cards[0].d_pf_idx_q, impl_->cards[0].dev_id, (size_t) B * 512 * sizeof(float), kv.stream);
                    cudaMemcpyPeerAsync(kv.d_pf_idx_proj, kv.dev_id, impl_->cards[0].d_pf_idx_proj, impl_->cards[0].dev_id, (size_t) B * 4 * sizeof(float), kv.stream);
                    launch_idx_scores_topk_prefill(kv.d_pf_idx_q, kv.d_pf_idx_proj, kvs.idx_k_cache[il],
                                                   kv.d_pf_idx_scores, kv.d_pf_idx_topk, cur_pos0, B, 4, 128, c.indexer_top_k, impl_->max_ctx, kv.stream);
                    for (int r = 0; r < n_cards; ++r) {
                        launch_nope_mqa_prefill_sparse(kv.d_pf_dsa_proj[r], kvs.k_cache[il], kvs.v_cache[il], kv.d_pf_idx_topk, kv.d_pf_mqa_out[r],
                                                       cur_pos0, B, H_mqa, 256, dsa_rows, c.indexer_top_k, kv.stream);
                    }
                }
                for (int r = 0; r < n_cards; ++r) {
                    cudaMemcpyPeerAsync(impl_->cards[r].d_pf_mqa_out, impl_->cards[r].dev_id, kv.d_pf_mqa_out[r], kv.dev_id, (size_t) B * dsa_q * sizeof(float), kv.stream);
                }
                cudaEventRecord(kv.ev_kv_done, kv.stream);
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = impl_->cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    cudaStreamWaitEvent(cc.stream, kv.ev_kv_done, 0);
                    impl_->gemm_q8_tc(cc, lw.mqa_wo, cc.d_pf_mqa_out, cc.d_pf_ar_attn, B, D, dsa_q);
                }
            }

            impl_->allreduce_batch_f32(impl_->cards[0].d_pf_ar_attn, impl_->cards[1].d_pf_ar_attn, (int64_t) B * D);
            for (int r = 0; r < n_cards; ++r) {
                auto & cc = impl_->cards[r];
                const auto & lw = cc.layers[il];
                cudaSetDevice(cc.dev_id);
                launch_hc_write_batch(cc.d_pf_streams, lw.hc_attn_mix, lw.hc_attn_write, cc.d_pf_ar_attn, B, D, cc.stream);
                if (impl_->ablate_active && cc.ablate_dir_layer[il] != nullptr) {
                    launch_hc_ablate_streams_batch(cc.d_pf_streams, cc.ablate_dir_layer[il], B, D,
                                                   impl_->ablate_scale, impl_->ablate_mode, cc.stream);
                }
            }

            if (kind == LayerKind::GDP_ONLY) continue;

            if (kind == LayerKind::GDP_DENSE) {
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = impl_->cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    launch_hc_read_rmsnorm_batch(cc.d_pf_streams, lw.hc_ffn_read, lw.ffn_norm, cc.d_pf_cur, B, D, c.rms_eps, cc.stream);
                    impl_->gemm_q8_tc(cc, lw.ffn_up, cc.d_pf_cur, cc.d_pf_ffn_hid, B, F_dense, D);
                    launch_soft_relu_sqr_inplace(cc.d_pf_ffn_hid, (int64_t) B * F_dense, c.relu_clamp, cc.stream);
                    impl_->gemm_q8_tc(cc, lw.ffn_down, cc.d_pf_ffn_hid, cc.d_pf_ar_buf, B, D, F_dense);
                }
                impl_->allreduce_batch_f32(impl_->cards[0].d_pf_ar_buf, impl_->cards[1].d_pf_ar_buf, (int64_t) B * D);
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = impl_->cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    launch_hc_write_batch(cc.d_pf_streams, lw.hc_ffn_mix, lw.hc_ffn_write, cc.d_pf_ar_buf, B, D, cc.stream);
                    if (impl_->ablate_active && cc.ablate_dir_layer[il] != nullptr) {
                        launch_hc_ablate_streams_batch(cc.d_pf_streams, cc.ablate_dir_layer[il], B, D,
                                                       impl_->ablate_scale, impl_->ablate_mode, cc.stream);
                    }
                }
            } else {
                // Batched LatentMoE: FP16 TC router + expert-grouped MXFP4/IQ/K + TC shared expert!
                const size_t lat_elems = (size_t) B * D_lat;
                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = impl_->cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);

                    launch_hc_read_rmsnorm_batch(cc.d_pf_streams, lw.hc_ffn_read, lw.ffn_norm, cc.d_pf_cur, B, D, c.rms_eps, cc.stream);

                    if (!do_pf_overlap) {
                        // 1. Batched FP16 TC Router + top-10 + counting-sort by expert
                        impl_->gemm_f16_tc(cc, lw.moe_gate_inp_f16, cc.d_pf_shortcut, cc.d_pf_moe_logits, B, c.n_expert, D);
                        launch_router_topk_batch(cc.d_pf_moe_logits, lw.moe_exp_bias, cc.d_pf_moe_ids, cc.d_pf_moe_w,
                                                 B, c.n_expert, c.n_expert_used, c.expert_weights_scale, c.router_bias_on_logits, cc.stream);
                        launch_moe_group_by_expert(cc.d_pf_moe_ids, cc.d_pf_moe_w, cc.d_pf_exp_off, cc.d_pf_sort_tok,
                                                   cc.d_pf_sort_slot, cc.d_pf_sort_w, cc.d_pf_act_exps, cc.d_pf_n_act,
                                                   B, c.n_expert_used, c.n_expert, cc.stream);
                        if (r == 0 && cc.d_pf_exp_counts && impl_->layer_to_moel[il] >= 0) {
                            launch_accum_pf_exp_counts(
                                cc.d_pf_exp_off,
                                cc.d_pf_exp_counts + (size_t) impl_->layer_to_moel[il] * (size_t) c.n_expert,
                                c.n_expert, cc.stream);
                        }

                        // 2. Batched latent_down (reuse d_pf_x_f16 from router!) + Expert-grouped routed experts
                        impl_->gemm_q8_tc_ex(cc.cublas, cc.d_pf_w_f16, cc.d_pf_x_f16, cc.stream,
                                             lw.moe_lat_down, cc.d_pf_shortcut, cc.d_pf_moe_lat, B, D_lat, D, 0.0f, false);
                        if (!lw.moe_is_repacked_mxfp4) {
                            launch_iq_grouped_moe_prefill(lw.moe_up_fmt, lw.moe_dn_fmt, lw.moe_raw_up, lw.moe_raw_dn,
                                                          cc.d_pf_moe_lat, cc.d_pf_exp_off, cc.d_pf_sort_tok, cc.d_pf_sort_slot,
                                                          cc.d_pf_sort_w, cc.d_pf_act_exps, cc.d_pf_moe_qx, cc.d_pf_moe_qh,
                                                          cc.d_pf_moe_partials, cc.d_pf_ar_buf, cc.iq_grids,
                                                          B, c.n_expert_used, c.n_expert, D_lat, F_exp, lw.moe_dn_off, c.relu_clamp, cc.stream, lw.moe_exp_ptrs);
                        } else if (use_wmma_moe && B >= 32) {
                            if (use_mma_moe) {
                                launch_mxfp4_grouped_moe_prefill_mma(lw.moe_up_qs, lw.moe_up_e, lw.moe_dn_qs, lw.moe_dn_e,
                                                                     cc.d_pf_moe_lat, cc.d_pf_exp_off, cc.d_pf_sort_tok, cc.d_pf_sort_slot,
                                                                     cc.d_pf_sort_w, cc.d_pf_moe_h_f16,
                                                                     cc.d_pf_moe_partials, cc.d_pf_ar_buf,
                                                                     B, c.n_expert_used, c.n_expert, D_lat, F_exp, c.relu_clamp, cc.stream, lw.moe_exp_ptrs);
                            } else {
                                launch_mxfp4_grouped_moe_prefill_wmma(lw.moe_up_qs, lw.moe_up_e, lw.moe_dn_qs, lw.moe_dn_e,
                                                                      cc.d_pf_moe_lat, cc.d_pf_exp_off, cc.d_pf_sort_tok, cc.d_pf_sort_slot,
                                                                      cc.d_pf_sort_w, cc.d_pf_moe_h_f16,
                                                                      cc.d_pf_moe_partials, cc.d_pf_ar_buf,
                                                                      B, c.n_expert_used, c.n_expert, D_lat, F_exp, c.relu_clamp, cc.stream, lw.moe_exp_ptrs);
                            }
                        } else {
                            launch_mxfp4_grouped_moe_prefill(lw.moe_up_qs, lw.moe_up_e, lw.moe_dn_qs, lw.moe_dn_e,
                                                             cc.d_pf_moe_lat, cc.d_pf_exp_off, cc.d_pf_sort_tok, cc.d_pf_sort_slot,
                                                             cc.d_pf_sort_w, cc.d_pf_act_exps, cc.d_pf_moe_qx, cc.d_pf_moe_qh,
                                                             cc.d_pf_moe_partials, cc.d_pf_ar_buf,
                                                             B, c.n_expert_used, c.n_expert, D_lat, F_exp, c.relu_clamp, cc.stream, lw.moe_exp_ptrs);
                        }
                    }

                    // 3. Batched TC shared expert -> d_pf_ar_buf[B*768 .. B*(768+3072))
                    impl_->gemm_q8_tc(cc, lw.moe_sh_up, cc.d_pf_cur, cc.d_pf_sh_hid, B, F_sh, D);
                    launch_soft_relu_sqr_inplace(cc.d_pf_sh_hid, (int64_t) B * F_sh, c.relu_clamp, cc.stream);
                    impl_->gemm_q8_tc(cc, lw.moe_sh_down, cc.d_pf_sh_hid, cc.d_pf_ar_buf + lat_elems, B, D, F_sh);
                    if (do_pf_overlap) {
                        cudaStreamWaitEvent(cc.stream, cc.ev_pf_moe_done, 0);
                    }
                }

                // Single fused batched P2P allreduce for BOTH routed latent_out[B,768] + shared[B,3072]!
                impl_->allreduce_batch_f32(impl_->cards[0].d_pf_ar_buf, impl_->cards[1].d_pf_ar_buf, (int64_t) B * (D_lat + D));

                for (int r = 0; r < n_cards; ++r) {
                    auto & cc = impl_->cards[r];
                    const auto & lw = cc.layers[il];
                    cudaSetDevice(cc.dev_id);
                    launch_rmsnorm_batch(cc.d_pf_ar_buf, lw.ffn_routed_norm, cc.d_pf_moe_lat, B, D_lat, c.rms_eps, cc.stream);
                    // Add latent_up * y_lat directly into d_pf_ar_buf + lat_elems (beta = 1.0f!)
                    impl_->gemm_q8_tc(cc, lw.moe_lat_up, cc.d_pf_moe_lat, cc.d_pf_ar_buf + lat_elems, B, D, D_lat, 1.0f);
                    launch_hc_write_batch(cc.d_pf_streams, lw.hc_ffn_mix, lw.hc_ffn_write, cc.d_pf_ar_buf + lat_elems, B, D, cc.stream);
                    if (impl_->ablate_active && cc.ablate_dir_layer[il] != nullptr) {
                        launch_hc_ablate_streams_batch(cc.d_pf_streams, cc.ablate_dir_layer[il], B, D,
                                                       impl_->ablate_scale, impl_->ablate_mode, cc.stream);
                    }
                }
            }
        }

        // 3. On the final chunk, compute LM head + T-GREEDY on the LAST token (index B - 1)!
        if (impl_->cards[0].has_mtp) {
            // Batched Tensor-Core MTP KV prefill (Chinook draft_prompt.cu pattern):
            // Only k_cache, v_cache, idx_k_cache are needed from blk.40 during prefill!
            const bool skip_bos = (cur_pos0 == 0);
            const int B_mtp = skip_bos ? (B - 1) : B;
            const int mtp_pos0 = skip_bos ? 0 : (cur_pos0 - 1);
            for (int r = 0; r < n_cards; ++r) {
                auto & cc = impl_->cards[r];
                const auto & mw = cc.mtp;
                const auto & lw = mw.lw;
                auto & ss = cc.slot();
                auto & ls = ss.mtp_state;
                cudaSetDevice(cc.dev_id);
                launch_hc_read_rmsnorm_batch(cc.d_pf_streams, cc.hc_head_read, cc.output_norm, cc.d_pf_cur, B, D, c.rms_eps, cc.stream);
                if (B_mtp > 0) {
                    const int32_t * toks_mtp = skip_bos ? (cc.d_pf_tokens + 1) : cc.d_pf_tokens;
                    const float * pend_h     = skip_bos ? cc.d_pf_cur : ss.d_mtp_pending_h;
                    const float * trunk_h    = skip_bos ? (cc.d_pf_cur + D) : cc.d_pf_cur;
                    const float * embd_mtp   = nullptr;
                    if (has_img_overlap) {
                        // Reuse d_pf_ar_attn ([PF_MAX_B, D], idle during MTP prefill) for overlaid F32 embeddings.
                        const int mtp_tok_pos0 = skip_bos ? (cur_pos0 + 1) : cur_pos0;
                        launch_q8_0_embed_lookup_batch(cc.tok_embd, toks_mtp, cc.d_pf_ar_attn, B_mtp, D, cc.stream);
                        if (!overlay_images(cc, cc.d_pf_ar_attn, mtp_tok_pos0, B_mtp)) {
                            for (int r2 = 0; r2 < n_cards; ++r2) {
                                cudaSetDevice(impl_->cards[r2].dev_id);
                                cudaStreamSynchronize(impl_->cards[r2].stream);
                            }
                            if (out_error) *out_error = true;
                            return -1;
                        }
                        embd_mtp = cc.d_pf_ar_attn;
                    }
                    launch_mtp_enorm_hnorm_concat_batch(cc.tok_embd, toks_mtp, pend_h, trunk_h,
                                                        mw.enorm, mw.hnorm, cc.d_pf_mtp_eh, B_mtp, D, c.rms_eps, cc.stream,
                                                        embd_mtp);
                    impl_->gemm_q8_tc(cc, mw.eh_proj, cc.d_pf_mtp_eh, cc.d_pf_mtp_x, B_mtp, D, 2 * D, 0.0f);
                    launch_rmsnorm_batch(cc.d_pf_mtp_x, lw.attn_norm, cc.d_pf_mtp_res, B_mtp, D, c.rms_eps, cc.stream);
                    impl_->gemm_q8_tc(cc, lw.mqa_w_qkvi, cc.d_pf_mtp_res, cc.d_pf_dsa_proj, B_mtp, dsa_rows, D, 0.0f);
                    launch_layernorm_strided_batch(cc.d_pf_dsa_proj, dsa_rows, dsa_q + 512,
                                                   lw.idx_k_norm_w, lw.idx_k_norm_b, cc.d_pf_idx_k, B_mtp, 128, c.ln_eps, cc.stream);
                    if (!impl_->use_kv_gpu) {
                        launch_kv_cache_append_f16_batch(cc.d_pf_dsa_proj, cc.d_pf_idx_k,
                                                         ls.k_cache, ls.v_cache, ls.idx_k_cache, mtp_pos0, B_mtp, 256, 128, cc.stream, H_mqa);
                    } else if (r == 0) {
                        auto & kv = impl_->kv;
                        auto & kvs = kv.slot();
                        cudaEventRecord(kv.ev_c_ready[0], cc.stream);
                        cudaSetDevice(kv.dev_id);
                        cudaStreamWaitEvent(kv.stream, kv.ev_c_ready[0], 0);
                        cudaMemcpyPeerAsync(kv.d_pf_dsa_proj[0], kv.dev_id, cc.d_pf_dsa_proj, cc.dev_id, (size_t) B_mtp * dsa_rows * sizeof(float), kv.stream);
                        cudaMemcpyPeerAsync(kv.d_pf_idx_k, kv.dev_id, cc.d_pf_idx_k, cc.dev_id, (size_t) B_mtp * 128 * sizeof(float), kv.stream);
                        launch_kv_cache_append_f16_batch(kv.d_pf_dsa_proj[0], kv.d_pf_idx_k,
                                                         kvs.mtp_k_cache, kvs.mtp_v_cache, kvs.mtp_idx_k_cache, mtp_pos0, B_mtp, 256, 128, kv.stream, H_mqa);
                        cudaEventRecord(kv.ev_kv_done, kv.stream);
                        cudaSetDevice(cc.dev_id);
                        cudaStreamWaitEvent(cc.stream, kv.ev_kv_done, 0);
                    }
                }
                cudaMemcpyAsync(ss.d_mtp_pending_h, cc.d_pf_cur + (size_t)(B - 1) * D,
                                (size_t) D * sizeof(float), cudaMemcpyDeviceToDevice, cc.stream);
            }
        }
        if (impl_->blas_failed) {
            for (int r = 0; r < n_cards; ++r) {
                cudaSetDevice(impl_->cards[r].dev_id);
                cudaStreamSynchronize(impl_->cards[r].stream);
            }
            if (out_error) *out_error = true;
            return -1;
        }
        if (impl_->prefix_cache_enabled && B == impl_->pf_max_b) {
            const int end_pos = cur_pos0 + B;
            const bool on_stride = (end_pos % impl_->cp_stride == 0);
            if (on_stride || save_cp_if_full || is_final) {
                impl_->save_checkpoint(end_pos);
            }
        }
        if (is_final) {
            for (int r = 0; r < n_cards; ++r) {
                auto & cc = impl_->cards[r];
                cudaSetDevice(cc.dev_id);
                const float * last_streams = cc.d_pf_streams + (size_t)(B - 1) * 3 * D;
                launch_hc_read_rmsnorm(last_streams, cc.hc_head_read, cc.output_norm, cc.d_cur, D, c.rms_eps, cc.stream);
                launch_q8_0_repacked_vocab_argmax(cc.output_local.qs2, cc.output_local.d, cc.d_cur,
                                                  cc.d_arg_bvals, cc.d_arg_bids, cc.d_arg_val, cc.d_arg_id,
                                                  V_loc, D, r * V_loc, cc.stream);
            }
            if (n_cards > 1 && impl_->use_p2p) {
                impl_->run_p2p_pair([&](int r) {
                    if (r == 0) launch_p2p_greedy_sync(impl_->cards[0].d_arg_val, impl_->cards[0].d_arg_id, impl_->cards[1].d_p2p_greedy, impl_->cards[0].d_p2p_greedy, impl_->cards[0].stream);
                    else        launch_p2p_greedy_sync(impl_->cards[1].d_arg_val, impl_->cards[1].d_arg_id, impl_->cards[0].d_p2p_greedy, impl_->cards[1].d_p2p_greedy, impl_->cards[1].stream);
                });
            }
            bool sync_err = false;
            const int32_t tok = impl_->read_greedy_result(&sync_err);
            if (sync_err) {
                if (out_error) *out_error = true;
                return -1;
            }
            impl_->accumulate_pf_exp_counts();
            impl_->warmup_experts_from_prefill();
            return tok;
        }
        for (int r = 0; r < n_cards; ++r) {
            cudaError_t e = cudaSetDevice(impl_->cards[r].dev_id);
            if (e == cudaSuccess) e = cudaStreamSynchronize(impl_->cards[r].stream);
            if (e != cudaSuccess) {
                std::fprintf(stderr, "[nemochonk] prefill_chunk sync failed on rank %d: %s\n", r, cudaGetErrorString(e));
                if (out_error) *out_error = true;
                return -1;
            }
        }
        impl_->accumulate_pf_exp_counts();
        return 0;
}

int32_t NemochonkEngine::prefill_batch(const int32_t * tokens, int n_tokens, int pos0,
                                       PrefillProgressFn progress, void * user,
                                       bool * out_cancelled, bool * out_error,
                                       const ImageEmbedSpan * images, int n_images) {
    if (out_cancelled) *out_cancelled = false;
    if (out_error) *out_error = false;
    if (n_tokens <= 0) return 0;
    impl_->hslot().pf_exp_counts_acc.clear();

    int done = 0;
    while (done < n_tokens) {
        const int B = std::min(impl_->pf_max_b, n_tokens - done);
        const int cur_pos0 = pos0 + done;
        const bool is_last_chunk = (done + B == n_tokens);
        const bool is_last_full = (done + B + impl_->pf_max_b > n_tokens);
        bool chunk_err = false;
        const int32_t tok = prefill_chunk(tokens + done, B, cur_pos0, is_last_chunk, &chunk_err, is_last_full,
                                          images, n_images);
        if (chunk_err) {
            if (out_error) *out_error = true;
            return -1;
        }
        if (is_last_chunk) {
            auto & ct = impl_->hslot().cached_tokens;
            if (impl_->prefix_cache_enabled && pos0 == (int) ct.size()) {
                ct.insert(ct.end(), tokens, tokens + n_tokens);
            }
            return tok;
        }
        done += B;
        if (progress && !progress(done, n_tokens, user)) {
            auto & ct = impl_->hslot().cached_tokens;
            if (impl_->prefix_cache_enabled && pos0 == (int) ct.size()) {
                ct.insert(ct.end(), tokens, tokens + done);
            }
            if (out_cancelled) *out_cancelled = true;
            return -1;
        }
    }
    return 0;
}

void NemochonkEngine::enable_prefix_cache(bool on, int checkpoint_stride) {
    impl_->prefix_cache_enabled = on;
    const int pfb = std::max(64, impl_->pf_max_b);
    int st = (checkpoint_stride / pfb) * pfb;
    if (st < pfb) st = pfb;
    impl_->cp_stride = st;
    if (!on) {
        for (auto & hs : impl_->host_slots) {
            hs.cached_tokens.clear();
            hs.checkpoints.clear();
            hs.first_image_pos = -1;
        }
    }
}

int NemochonkEngine::prepare_prefill_cached(const int32_t * tokens, int n_tokens, int max_reuse) {
    if (n_tokens <= 0) return 0;
    auto & hs = impl_->hslot();
    hs.pf_exp_counts_acc.clear();
    if (!impl_->prefix_cache_enabled) {
        reset();
        return 0;
    }

    int lcp = 0;
    int max_lcp = std::min(n_tokens, (int) hs.cached_tokens.size());
    if (max_reuse >= 0) {
        max_lcp = std::min(max_lcp, max_reuse);
    } else if (hs.first_image_pos >= 0) {
        // Without a caller-validated image-aware reuse bound, never reuse checkpoints at or past
        // a prior image overlay (prevents literal [IMG] text prompts from restoring image state).
        max_lcp = std::min(max_lcp, hs.first_image_pos);
    }
    while (lcp < max_lcp && hs.cached_tokens[(size_t) lcp] == tokens[lcp]) {
        ++lcp;
    }

    int best_idx = -1;
    for (int i = (int) hs.checkpoints.size() - 1; i >= 0; --i) {
        const int cp_pos = hs.checkpoints[(size_t) i].pos;
        if (cp_pos <= lcp && cp_pos < n_tokens) {
            best_idx = i;
            break;
        }
    }

    if (best_idx >= 0) {
        const int start_pos = hs.checkpoints[(size_t) best_idx].pos;
        impl_->restore_checkpoint(hs.checkpoints[(size_t) best_idx]);
        hs.checkpoints.resize((size_t) best_idx + 1);
        hs.cached_tokens.resize((size_t) start_pos);
        if (hs.first_image_pos >= 0 && start_pos <= hs.first_image_pos) {
            hs.first_image_pos = -1;
        }
        return start_pos;
    }
    reset();
    return 0;
}

void NemochonkEngine::commit_prefill_tokens(const int32_t * tokens, int n_tokens) {
    if (!impl_->prefix_cache_enabled || tokens == nullptr || n_tokens <= 0) return;
    impl_->hslot().cached_tokens.assign(tokens, tokens + n_tokens);
}

void NemochonkEngine::abort_prefill_cache() {
    auto & hs = impl_->hslot();
    hs.cached_tokens.clear();
    hs.checkpoints.clear();
    hs.pf_exp_counts_acc.clear();
    hs.first_image_pos = -1;
}

int32_t NemochonkEngine::prefill_cached(const int32_t * tokens, int n_tokens, int * out_reused_tokens,
                                        PrefillProgressFn progress, void * user,
                                        bool * out_cancelled, bool * out_error,
                                        const ImageEmbedSpan * images, int n_images,
                                        int max_reuse) {
    if (out_reused_tokens) *out_reused_tokens = 0;
    if (out_cancelled) *out_cancelled = false;
    if (out_error) *out_error = false;
    if (n_tokens <= 0) return 0;

    // Require an explicit validated reuse bound when image spans are supplied so direct callers
    // cannot accidentally reuse token-only checkpoints across different image contents.
    const int eff_max_reuse = (images != nullptr && n_images > 0 && max_reuse < 0) ? 0 : max_reuse;
    const int start_pos = prepare_prefill_cached(tokens, n_tokens, eff_max_reuse);
    if (out_reused_tokens) *out_reused_tokens = start_pos;
    bool cancelled = false;
    bool batch_err = false;
    int32_t next_tok = prefill_batch(tokens + start_pos, n_tokens - start_pos, start_pos,
                                     progress, user, &cancelled, &batch_err, images, n_images);
    if (batch_err) {
        if (out_error) *out_error = true;
        abort_prefill_cache();
        return -1;
    }
    if (cancelled) {
        if (out_cancelled) *out_cancelled = true;
        // Completed chunks and their checkpoints up to cached_tokens.size() remain valid for retry.
        return -1;
    }
    commit_prefill_tokens(tokens, n_tokens);
    return next_tok;
}


bool NemochonkEngine::load_mtp(const std::string & mtp_gguf_path, std::string & err) {
    NemochonkManifest m;
    if (!load_manifest(mtp_gguf_path, m, err)) return false;
    if ((!m.cfg.is_mtp && !m.cfg.has_bundled_mtp) || m.cfg.n_layer_nextn != 1) {
        err = "GGUF does not contain a supported single-layer MTP block: " + mtp_gguf_path;
        return false;
    }
    const auto & tc = impl_->cfg;
    if (m.cfg.n_embd != tc.n_embd || m.cfg.n_vocab != tc.n_vocab ||
        m.cfg.n_head != tc.n_head || m.cfg.d_head != tc.d_head ||
        m.cfg.n_expert != tc.n_expert || m.cfg.moe_latent_size != tc.moe_latent_size ||
        m.cfg.indexer_top_k != tc.indexer_top_k) {
        err = "MTP GGUF configuration does not match loaded trunk: " + mtp_gguf_path;
        return false;
    }
    g_alloc_fail = AllocFailState{};

    int fd = ::open(mtp_gguf_path.c_str(), O_RDONLY);
    if (fd < 0) { err = "Failed to open MTP GGUF: " + mtp_gguf_path; return false; }
    struct stat st{};
    if (::fstat(fd, &st) != 0) { ::close(fd); err = "fstat failed"; return false; }
    const size_t file_size = (size_t) st.st_size;
    ScopedMmap mmap_guard{::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0), file_size};
    ::close(fd);
    if (mmap_guard.ptr == MAP_FAILED) { err = "mmap failed for MTP GGUF"; return false; }

    const uint8_t * base = (const uint8_t *) mmap_guard.ptr;
    std::unordered_map<std::string, const NemochonkTensorEntry *> tmap;
    for (const auto & t : m.tensors) tmap[t.name] = &t;

    const auto & c = impl_->cfg;
    const int D = c.n_embd;
    const int D_lat = c.moe_latent_size;
    const int il = m.cfg.n_layer - 1;

    auto get_ent = [&](const char * suf) -> const NemochonkTensorEntry & {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "blk.%d.%s", il, suf);
        return *tmap.at(buf);
    };
    auto get_off = [&](const char * suf) -> uint64_t {
        return get_ent(suf).offset;
    };

    const int n_cards = impl_->n_cards;
    const int H_mqa_loc = impl_->mqa_h_loc();
    const int dsa_q = impl_->dsa_q_rows();
    const int dsa_rows = impl_->dsa_proj_rows();
    const int F_loc = impl_->moe_f_loc();
    const int F_sh_loc = impl_->moe_sh_loc();
    const int F_dense_loc = impl_->ffn_dense_loc();
    const size_t conv_floats = (size_t) impl_->gdp_channels() * 3u;
    const size_t ssm_floats  = (size_t) impl_->gdp_h_loc() * 64u * 128u;

    const ExpertSlabLayout mtp_lay = expert_slab_layout(m.cfg.moe_up_fmt[il], m.cfg.moe_dn_fmt[il], F_loc, D_lat);

    std::vector<uint4> tmp_qs;
    std::vector<uint8_t> tmp_e;
    std::vector<uint8_t> tmp_raw;

    for (int r = 0; r < n_cards; ++r) {
        auto & cc = impl_->cards[r];
        cudaSetDevice(cc.dev_id);
        if (!mtp_lay.is_repacked_mxfp4 && !upload_iq_grids(cc.iq_grids, cc.allocs)) {
            err = "MTP load failed: could not upload IQ lookup grids on GPU device " + std::to_string(cc.dev_id);
            return false;
        }

        auto & mw = cc.mtp;
        auto & lw = mw.lw;
        const int n_slots = impl_->n_slots;
        lw.kind = LayerKind::MTP_DSA_MOE;
        lw.moe_up_fmt = mtp_lay.up_fmt;
        lw.moe_dn_fmt = mtp_lay.dn_fmt;
        lw.moe_is_repacked_mxfp4 = mtp_lay.is_repacked_mxfp4;
        lw.moe_dn_off = mtp_lay.off_dn;

        mw.enorm            = cc.alloc<float>(D);
        mw.hnorm            = cc.alloc<float>(D);
        mw.shared_head_norm = cc.alloc<float>(D);
        mw.eh_proj          = cc.alloc_q8((size_t) D * (2 * D / 32));
        lw.attn_norm        = cc.alloc<float>(D);
        lw.ffn_norm         = cc.alloc<float>(D);
        if (!check_alloc_failures("MTP load (norms/eh_proj)", impl_->max_ctx, err)) return false;
        ENGINE_CUDA_CHECK(cudaMemcpy(mw.enorm,            base + get_off("nextn.enorm.weight"),            D * 4, cudaMemcpyHostToDevice));
        ENGINE_CUDA_CHECK(cudaMemcpy(mw.hnorm,            base + get_off("nextn.hnorm.weight"),            D * 4, cudaMemcpyHostToDevice));
        ENGINE_CUDA_CHECK(cudaMemcpy(mw.shared_head_norm, base + get_off("nextn.shared_head_norm.weight"), D * 4, cudaMemcpyHostToDevice));
        if (!upload_q8_rows_rep(base, get_ent("nextn.eh_proj.weight"), 2 * D, 0, D, mw.eh_proj, 0, err)) return false;
        ENGINE_CUDA_CHECK(cudaMemcpy(lw.attn_norm, base + get_off("attn_norm.weight"), D * 4, cudaMemcpyHostToDevice));
        ENGINE_CUDA_CHECK(cudaMemcpy(lw.ffn_norm,  base + get_off("ffn_norm.weight"),  D * 4, cudaMemcpyHostToDevice));

        const int H_loc = H_mqa_loc, h0 = r * H_loc;
        const size_t blk_per_row = (size_t)(D / 32);
        lw.mqa_w_qkvi   = cc.alloc_q8((size_t) dsa_rows * blk_per_row);
        lw.mqa_wo       = cc.alloc_q8((size_t) D * (H_loc * 256 / 32));
        lw.idx_q_b      = cc.alloc_q8((size_t) 512 * blk_per_row);
        lw.idx_proj     = cc.alloc<float>(4 * D);
        lw.idx_q_norm_w = cc.alloc<float>(D);
        lw.idx_q_norm_b = cc.alloc<float>(D);
        lw.idx_k_norm_w = cc.alloc<float>(128);
        lw.idx_k_norm_b = cc.alloc<float>(128);
        if (!check_alloc_failures("MTP load (DSA weights)", impl_->max_ctx, err)) return false;

        if (!upload_q8_rows_rep(base, get_ent("attn_q.weight"),         D, h0 * 256, H_loc * 256, lw.mqa_w_qkvi, 0, err)) return false;
        if (!upload_q8_rows_rep(base, get_ent("attn_k.weight"),         D, 0,        256,         lw.mqa_w_qkvi, dsa_q, err)) return false;
        if (!upload_q8_rows_rep(base, get_ent("attn_v.weight"),         D, 0,        256,         lw.mqa_w_qkvi, dsa_q + 256, err)) return false;
        if (!upload_q8_rows_rep(base, get_ent("indexer.attn_k.weight"), D, 0,        128,         lw.mqa_w_qkvi, dsa_q + 512, err)) return false;
        if (!upload_q8_cols_rep(base, get_ent("attn_output.weight"),    D, 16 * 256, h0 * 256, H_loc * 256, lw.mqa_wo, err)) return false;
        if (!upload_q8_rows_rep(base, get_ent("indexer.attn_q_b.weight"), D, 0, 512, lw.idx_q_b, 0, err)) return false;
        if (!upload_f32_tensor(base, get_ent("indexer.proj.weight"), (size_t) 4 * (size_t) D, lw.idx_proj, err)) return false;
        ENGINE_CUDA_CHECK(cudaMemcpy(lw.idx_q_norm_w, base + get_off("indexer.q_norm.weight"), D * 4,     cudaMemcpyHostToDevice));
        ENGINE_CUDA_CHECK(cudaMemcpy(lw.idx_q_norm_b, base + get_off("indexer.q_norm.bias"),   D * 4,     cudaMemcpyHostToDevice));
        ENGINE_CUDA_CHECK(cudaMemcpy(lw.idx_k_norm_w, base + get_off("indexer.k_norm.weight"), 128 * 4,   cudaMemcpyHostToDevice));
        ENGINE_CUDA_CHECK(cudaMemcpy(lw.idx_k_norm_b, base + get_off("indexer.k_norm.bias"),   128 * 4,   cudaMemcpyHostToDevice));

        if (!impl_->use_kv_gpu) {
            for (int s = 0; s < n_slots; ++s) {
                auto & mls = cc.slot(s).mtp_state;
                mls.k_cache     = cc.alloc<half>((size_t) impl_->max_ctx * 256);
                mls.v_cache     = cc.alloc<half>((size_t) impl_->max_ctx * 256);
                mls.idx_k_cache = cc.alloc<half>((size_t) impl_->max_ctx * 128);
            }
        } else if (r == 0) {
            auto & kv = impl_->kv;
            ENGINE_CUDA_CHECK(cudaSetDevice(kv.dev_id));
            for (int s = 0; s < n_slots; ++s) {
                auto & kvs = kv.slot(s);
                kvs.mtp_k_cache     = kv.alloc<half>((size_t) impl_->max_ctx * 256);
                kvs.mtp_v_cache     = kv.alloc<half>((size_t) impl_->max_ctx * 256);
                kvs.mtp_idx_k_cache = kv.alloc<half>((size_t) impl_->max_ctx * 128);
            }
            ENGINE_CUDA_CHECK(cudaSetDevice(cc.dev_id));
        }

        lw.ffn_routed_norm  = cc.alloc<float>(D_lat);
        lw.moe_gate_inp_f16 = cc.alloc<half>((size_t) c.n_expert * D);
        lw.moe_exp_bias     = cc.alloc<float>(c.n_expert);
        lw.moe_lat_down     = cc.alloc_q8((size_t) D_lat * (D / 32));
        lw.moe_lat_up       = cc.alloc_q8((size_t) D * (D_lat / 32));
        lw.moe_sh_up        = cc.alloc_q8((size_t) F_sh_loc * (D / 32));
        lw.moe_sh_down      = cc.alloc_q8((size_t) D * (F_sh_loc / 32));
        if (!check_alloc_failures("MTP load (MoE shared/lat)", impl_->max_ctx, err)) return false;

        ENGINE_CUDA_CHECK(cudaMemcpy(lw.ffn_routed_norm, base + get_off("ffn_routed_norm.weight"), D_lat * 4, cudaMemcpyHostToDevice));
        ENGINE_CUDA_CHECK(cudaMemcpy(lw.moe_exp_bias,    base + get_off("exp_probs_b.bias"),       c.n_expert * 4, cudaMemcpyHostToDevice));

        if (!upload_router_f16(base, get_ent("ffn_gate_inp.weight"), c.n_expert, D, lw.moe_gate_inp_f16, err)) return false;
        if (!upload_q8_rows_rep(base, get_ent("ffn_latent_down.weight"), D, 0, D_lat, lw.moe_lat_down, 0, err)) return false;
        if (!upload_q8_rows_rep(base, get_ent("ffn_latent_up.weight"),   D_lat, 0, D, lw.moe_lat_up, 0, err)) return false;
        if (!upload_q8_rows_rep(base, get_ent("ffn_up_shexp.weight"),    D, r * F_sh_loc, F_sh_loc, lw.moe_sh_up, 0, err)) return false;
        if (!upload_q8_cols_rep(base, get_ent("ffn_down_shexp.weight"),  D, 4096, r * F_sh_loc, F_sh_loc, lw.moe_sh_down, err)) return false;

        if (mtp_lay.is_repacked_mxfp4) {
            const size_t up_blks_per_exp = (size_t) F_loc * (D_lat / 32);
            const size_t dn_blks_per_exp = (size_t) D_lat * (F_loc / 32);
            lw.moe_up_qs = cc.alloc<uint4>((size_t) c.n_expert * up_blks_per_exp);
            lw.moe_up_e  = cc.alloc<uint8_t>((size_t) c.n_expert * up_blks_per_exp);
            lw.moe_dn_qs = cc.alloc<uint4>((size_t) c.n_expert * dn_blks_per_exp);
            lw.moe_dn_e  = cc.alloc<uint8_t>((size_t) c.n_expert * dn_blks_per_exp);
            if (!check_alloc_failures("MTP load (MoE experts)", impl_->max_ctx, err)) return false;

            const BlockMxfp4 * up_src = (const BlockMxfp4 *)(base + get_off("ffn_up_exps.weight"));
            tmp_qs.resize((size_t) c.n_expert * up_blks_per_exp);
            tmp_e.resize((size_t) c.n_expert * up_blks_per_exp);
            for (int e = 0; e < c.n_expert; ++e) {
                const BlockMxfp4 * esrc = up_src + ((size_t) e * 4096 + r * F_loc) * (D_lat / 32);
                repack_mxfp4_host(esrc, tmp_qs.data() + (size_t) e * up_blks_per_exp,
                                  tmp_e.data() + (size_t) e * up_blks_per_exp, up_blks_per_exp);
            }
            ENGINE_CUDA_CHECK(cudaMemcpy(lw.moe_up_qs, tmp_qs.data(), tmp_qs.size() * sizeof(uint4), cudaMemcpyHostToDevice));
            ENGINE_CUDA_CHECK(cudaMemcpy(lw.moe_up_e,  tmp_e.data(),  tmp_e.size(), cudaMemcpyHostToDevice));

            const BlockMxfp4 * dn_src = (const BlockMxfp4 *)(base + get_off("ffn_down_exps.weight"));
            tmp_qs.resize((size_t) c.n_expert * dn_blks_per_exp);
            tmp_e.resize((size_t) c.n_expert * dn_blks_per_exp);
            for (int e = 0; e < c.n_expert; ++e) {
                for (int row = 0; row < D_lat; ++row) {
                    const BlockMxfp4 * rsrc = dn_src + ((size_t) e * D_lat + row) * (4096 / 32) + (size_t) r * (F_loc / 32);
                    size_t dst_off = ((size_t) e * D_lat + row) * (F_loc / 32);
                    repack_mxfp4_host(rsrc, tmp_qs.data() + dst_off, tmp_e.data() + dst_off, F_loc / 32);
                }
            }
            ENGINE_CUDA_CHECK(cudaMemcpy(lw.moe_dn_qs, tmp_qs.data(), tmp_qs.size() * sizeof(uint4), cudaMemcpyHostToDevice));
            ENGINE_CUDA_CHECK(cudaMemcpy(lw.moe_dn_e,  tmp_e.data(),  tmp_e.size(), cudaMemcpyHostToDevice));
        } else {
            uint8_t * d_up = cc.alloc<uint8_t>((size_t) c.n_expert * mtp_lay.up_bytes);
            uint8_t * d_dn = cc.alloc<uint8_t>((size_t) c.n_expert * mtp_lay.dn_bytes);
            if (!check_alloc_failures("MTP load (MoE IQ/K experts)", impl_->max_ctx, err)) return false;
            lw.moe_raw_up = d_up;
            lw.moe_raw_dn = d_dn;

            const uint8_t * up_src = base + get_off("ffn_up_exps.weight");
            tmp_raw.resize((size_t) c.n_expert * mtp_lay.up_bytes);
            for (int e = 0; e < c.n_expert; ++e) {
                copy_raw_expert_up_shard(up_src, mtp_lay.up_fmt, e, r, F_loc, D_lat, tmp_raw.data() + (size_t) e * mtp_lay.up_bytes);
            }
            ENGINE_CUDA_CHECK(cudaMemcpy(d_up, tmp_raw.data(), tmp_raw.size(), cudaMemcpyHostToDevice));

            const uint8_t * dn_src = base + get_off("ffn_down_exps.weight");
            tmp_raw.resize((size_t) c.n_expert * mtp_lay.dn_bytes);
            for (int e = 0; e < c.n_expert; ++e) {
                copy_raw_expert_dn_shard(dn_src, mtp_lay.dn_fmt, e, r, F_loc, D_lat, tmp_raw.data() + (size_t) e * mtp_lay.dn_bytes);
            }
            ENGINE_CUDA_CHECK(cudaMemcpy(d_dn, tmp_raw.data(), tmp_raw.size(), cudaMemcpyHostToDevice));
        }

        cc.d_mtp_args      = cc.alloc<int32_t>(2);
        for (int s = 0; s < n_slots; ++s) {
            cc.slot(s).d_mtp_pending_h = cc.alloc<float>(D);
        }
        cc.d_mtp_h_in      = cc.alloc<float>(D);
        cc.d_mtp_eh        = cc.alloc<float>(2 * D);
        cc.d_mtp_x         = cc.alloc<float>(D);
        cc.d_mtp_h_out     = cc.alloc<float>(D);
        cc.d_pf_mtp_eh     = cc.alloc<float>((size_t) impl_->pf_max_b * 2 * D);
        cc.d_pf_mtp_x      = cc.alloc<float>((size_t) impl_->pf_max_b * D);
        cc.d_pf_mtp_res    = cc.alloc<float>((size_t) impl_->pf_max_b * D);

        cc.d_v4_args       = cc.alloc<int32_t>(5);
        cc.d_v4_qx         = cc.alloc<BlockQ8_1>(4u * (size_t)(F_dense_loc / 32));
        cc.d_v4_h_out      = cc.alloc<float>((size_t) 4 * D);
        cc.d_v4_arg_bvals  = cc.alloc<float>((size_t) 4 * 512);
        cc.d_v4_arg_bids   = cc.alloc<int32_t>((size_t) 4 * 512);
        cc.d_v4_arg_vals   = cc.alloc<float>(4);
        cc.d_v4_arg_ids    = cc.alloc<int32_t>(4);
        const bool p2p_host = impl_->has_mapped_p2p && !impl_->has_direct_p2p;
        if (n_cards > 1) {
            cc.d_v4_p2p_ring   = cc.alloc_p2p<uint32_t>((size_t) 4 * 4 * 3840, p2p_host);
            cc.d_v4_p2p_greedy = cc.alloc_p2p<uint32_t>(8, p2p_host);
            if (!check_alloc_failures("MTP load (scratch/P2P)", impl_->max_ctx, err)) return false;
            launch_p2p_sentinel_init(cc.d_v4_p2p_ring,   4 * 4 * 3840, cc.stream);
            launch_p2p_sentinel_init(cc.d_v4_p2p_greedy, 8,            cc.stream);
        } else {
            if (!check_alloc_failures("MTP load (scratch)", impl_->max_ctx, err)) return false;
        }

        cc.v4_conv_snaps.assign(c.n_layer, nullptr);
        cc.v4_ssm_snaps.assign(c.n_layer, nullptr);
        for (int l = 0; l < c.n_layer; ++l) {
            if (c.layer_kind[l] != LayerKind::DSA_MOE) {
                cc.v4_conv_snaps[l] = cc.alloc<float>((size_t) 3 * conv_floats);
                cc.v4_ssm_snaps[l]  = cc.alloc<float>((size_t) 3 * ssm_floats);
            }
        }
        if (!check_alloc_failures("MTP load (verify4 snaps)", impl_->max_ctx, err)) return false;

        for (int s = 0; s < n_slots; ++s) {
            cudaMemsetAsync(cc.slot(s).d_mtp_pending_h, 0, (size_t) D * sizeof(float), cc.stream);
        }
        ENGINE_CUDA_CHECK(cudaStreamSynchronize(cc.stream));
    }

    if (!check_alloc_failures("MTP load", impl_->max_ctx, err)) return false;
    for (int r = 0; r < n_cards; ++r) impl_->cards[r].has_mtp = true;
    return true;
}

bool NemochonkEngine::mtp_loaded() const { return impl_->cards[0].has_mtp; }
void NemochonkEngine::reset_mtp_stats() { impl_->mstats = {}; }
MtpStats NemochonkEngine::mtp_stats() const { return impl_->mstats; }

int NemochonkEngine::step_greedy_mtp(int32_t last_tok, int cur_pos, int draft_k, std::vector<int32_t> & out_tokens,
                                     int * out_draft_k) {
    Gpu0DecodeBoostScope gpu0_boost_scope(impl_->gpu0_boost);
    if (!impl_->cards[0].has_mtp || !impl_->can_graph_mtp() || draft_k <= 0 || cur_pos <= 0 || cur_pos + 4 >= impl_->max_ctx) {
        if (out_draft_k) *out_draft_k = 0;
        int32_t nxt = step_greedy(last_tok, cur_pos);
        out_tokens.push_back(nxt);
        return 1;
    }
    auto & hs = impl_->hslot();
    int K = std::min(draft_k, 3);
    if (impl_->adapt_on && K == 3) {
        K = hs.adapt_k;
        if (K < 3) {
            if (hs.adapt_probe > 0) --hs.adapt_probe;
            else { K = 3; hs.adapt_probe = 8; }   // periodic full-depth probe
        }
    }
    if (out_draft_k) *out_draft_k = K;
    const auto & c = impl_->cfg;
    const int D = c.n_embd;
    const int n_cards = impl_->n_cards;
    const int conv_floats = impl_->gdp_channels() * 3;
    const int ssm_floats  = impl_->gdp_h_loc() * 64 * 128;
    impl_->hist_record(last_tok, cur_pos);

    auto t0 = std::chrono::steady_clock::now();
    int32_t drafts[3] = {0, 0, 0};
    bool pld = false;
    if (impl_->pld_on && std::min(draft_k, 3) == 3) {
        // Prompt-lookup drafting: find the most recent earlier occurrence of the
        // longest suffix (up to pld_max_ngram tokens, min 2) of the history and propose the
        // tokens that followed it. Verification below is unchanged, so the
        // emitted tokens are exactly the trunk's greedy tokens either way.
        const auto & H = hs.tok_hist;
        const int n = (int) H.size();
        const int max_L = std::max(2, std::min(impl_->pld_max_ngram, n - 1));
        if (n == cur_pos + 1) {
            for (int L = max_L; L >= 2 && !pld; --L) {
                for (int st = n - 1 - L; st >= 0; --st) {
                    bool m = true;
                    for (int q = 0; q < L; ++q) {
                        if (H[(size_t)(st + q)] != H[(size_t)(n - L + q)]) { m = false; break; }
                    }
                    if (m && st + L + 3 <= n) {
                        drafts[0] = H[(size_t)(st + L)];
                        drafts[1] = H[(size_t)(st + L + 1)];
                        drafts[2] = H[(size_t)(st + L + 2)];
                        pld = true;
                        impl_->pld_hits++;
                        break;
                    }
                }
            }
        }
    }
    if (!pld) {
        drafts[0] = impl_->run_mtp_step(last_tok, impl_->cards[0].slot().d_mtp_pending_h, impl_->cards[1].slot().d_mtp_pending_h, cur_pos - 1, true);
        for (int j = 1; j < K; ++j) {
            drafts[j] = impl_->run_mtp_step(drafts[j - 1], impl_->cards[0].d_mtp_h_out, impl_->cards[1].d_mtp_h_out, cur_pos - 1 + j, true);
        }
    }
    auto t1 = std::chrono::steady_clock::now();

    const int32_t v_args[5] = {last_tok, drafts[0], drafts[1], drafts[2], cur_pos};
    const bool sparse = (cur_pos + 4 > c.indexer_top_k);
    for (int r = 0; r < n_cards; ++r) {
        auto & cc = impl_->cards[r];
        cudaSetDevice(cc.dev_id);
        cudaMemcpyAsync(cc.d_v4_args, v_args, sizeof(v_args), cudaMemcpyHostToDevice, cc.stream);
    }
    if (impl_->use_kv_gpu) {
        cudaSetDevice(impl_->kv.dev_id);
        cudaMemcpyAsync(impl_->kv.d_v4_args, v_args, sizeof(v_args), cudaMemcpyHostToDevice, impl_->kv.stream);
    }
    if (impl_->use_cuda_graph && impl_->can_graph_mtp() && impl_->ensure_v4_graph(sparse)) {
        auto & s0 = impl_->cards[0].slot();
        auto & s1 = impl_->cards[1].slot();
        auto ge0 = sparse ? s0.graph_exec_v4_sparse : s0.graph_exec_v4_dense;
        auto ge1 = sparse ? s1.graph_exec_v4_sparse : s1.graph_exec_v4_dense;
        if (!impl_->launch_graph_checked(sparse ? "v4_sparse" : "v4_dense", ge0, ge1)) {
            impl_->p2p_v4_slot = 0;
            impl_->enqueue_verify4_body(sparse);
        }
    } else {
        impl_->p2p_v4_slot = 0;
        impl_->enqueue_verify4_body(sparse);
    }

    int32_t pred[4] = {0, 0, 0, 0};
    cudaSetDevice(impl_->cards[0].dev_id);
    cudaMemcpyAsync(pred, impl_->cards[0].d_v4_arg_ids, sizeof(pred), cudaMemcpyDeviceToHost, impl_->cards[0].stream);
    cudaStreamSynchronize(impl_->cards[0].stream);
    if (n_cards > 1) {
        cudaSetDevice(impl_->cards[1].dev_id);
        cudaStreamSynchronize(impl_->cards[1].stream);
    }
    auto t2 = std::chrono::steady_clock::now();

    int accepted = 0;
    while (accepted < K && pred[accepted] == drafts[accepted]) {
        ++accepted;
    }
    for (int i = 0; i <= accepted; ++i) {
        out_tokens.push_back(pred[i]);
    }

    if (pld) {
        // MTP drafting was skipped, so replay (last_tok at cur_pos-1) using the previous
        // d_mtp_pending_h BEFORE overwriting d_mtp_pending_h with the newly verified hidden state.
        impl_->run_mtp_step(last_tok, impl_->cards[0].slot().d_mtp_pending_h, impl_->cards[1].slot().d_mtp_pending_h, cur_pos - 1, false);
    }

    for (int r = 0; r < n_cards; ++r) {
        auto & cc = impl_->cards[r];
        auto & ss = cc.slot();
        cudaSetDevice(cc.dev_id);
        if (accepted < 3) {
            for (int l = 0; l < c.n_layer; ++l) {
                if (cc.v4_conv_snaps[l]) {
                    launch_gdp_commit_snapshot(cc.v4_conv_snaps[l], ss.states[l].conv_state,
                                               cc.v4_ssm_snaps[l],  ss.states[l].ssm_state,
                                               accepted, conv_floats, ssm_floats, cc.stream);
                }
            }
        }
        cudaMemcpyAsync(ss.d_mtp_pending_h, cc.d_v4_h_out + (size_t) accepted * D,
                        (size_t) D * sizeof(float), cudaMemcpyDeviceToDevice, cc.stream);
    }

    for (int j = 1; j <= accepted; ++j) {
        const float * h1 = (n_cards > 1) ? (impl_->cards[1].d_v4_h_out + (size_t)(j - 1) * D) : nullptr;
        impl_->run_mtp_step(drafts[j - 1],
                            impl_->cards[0].d_v4_h_out + (size_t)(j - 1) * D,
                            h1,
                            cur_pos - 1 + j, false);
    }
    for (int i = 0; i <= accepted; ++i) impl_->hist_record(pred[i], cur_pos + 1 + i);
    // hist_record stores the token fed at a position; pred[i] is fed at cur_pos+1+i.
    for (int r = 0; r < n_cards; ++r) {
        cudaSetDevice(impl_->cards[r].dev_id);
        cudaStreamSynchronize(impl_->cards[r].stream);
    }
    impl_->record_and_adapt_experts(accepted + 1, 4);
    auto t3 = std::chrono::steady_clock::now();

    if (impl_->adapt_on && !pld) {
        // Depth only limits how many drafts are proposed; verification and commit
        // are unchanged, so emitted tokens stay the trunk's greedy tokens.
        if (K == 3 && accepted < 3) hs.adapt_k = std::max(1, accepted + 1);
        else if (accepted >= K && K < 3) hs.adapt_k = std::min(3, K + 1);
        else if (K < 3) hs.adapt_k = K;
        // While depth is reduced, force a full-depth step every 8 steps so the
        // depth can climb back when acceptance recovers.
        if (hs.adapt_k == 3) hs.adapt_probe = 0;
        else if (K == 3 || hs.adapt_probe == 0) hs.adapt_probe = 8;
    }
    impl_->mstats.steps += 1;
    impl_->mstats.total_drafted += K;
    impl_->mstats.total_accepted += accepted;
    impl_->mstats.total_emitted += (accepted + 1);
    impl_->mstats.ms_draft  += std::chrono::duration<double, std::milli>(t1 - t0).count();
    impl_->mstats.ms_verify += std::chrono::duration<double, std::milli>(t2 - t1).count();
    impl_->mstats.ms_commit += std::chrono::duration<double, std::milli>(t3 - t2).count();
    return accepted + 1;
}

namespace {
struct SpecCand { int32_t id; float p; };

static inline double xorshift64_uniform01(uint64_t & state) {
    if (state == 0) state = 0x9e3779b97f4a7c15ULL;
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

// Matches fn::runtime::host_sampler (sampling_host.h) exactly:
// finite-only logits, lower-ID tie-break, unlimited top_k when top_k <= 0,
// top_p on raw unscaled logits, min_p threshold (peak + log(min_p)), then temperature softmax.
static void build_filtered_dist(const float * logits, int V, float temperature,
                                float top_p, int top_k, std::vector<SpecCand> & out, float min_p = 0.0f) {
    struct RawCand { int32_t id; float logit; double w; };
    const auto better = [](const RawCand & a, const RawCand & b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    };

    out.clear();
    if (V <= 0 || logits == nullptr) return;

    const bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
    const bool has_min_p = (min_p > 0.0f);

    thread_local std::vector<RawCand> kept;
    kept.clear();

    if (top_k > 0 && top_k < V) {
        const int k = top_k;
        kept.reserve(static_cast<size_t>(k));
        for (int i = 0; i < V; ++i) {
            const float l = logits[i];
            if (!std::isfinite(l)) continue;
            if (static_cast<int>(kept.size()) == k) {
                if (l <= kept.front().logit) continue; // earlier IDs win ties
                std::pop_heap(kept.begin(), kept.end(), better);
                kept.pop_back();
            }
            kept.push_back({i, l, 0.0});
            std::push_heap(kept.begin(), kept.end(), better);
        }
        if (kept.empty()) {
            out.push_back({0, 1.0f});
            return;
        }
        std::sort_heap(kept.begin(), kept.end(), better);

        if (kept.size() > 1) {
            const float peak = kept.front().logit;
            if (has_top_p) {
                double mass = 0.0;
                for (auto & c : kept) {
                    c.w = std::exp(double(c.logit) - peak);
                    mass += c.w;
                }
                const double cutoff = double(top_p) * mass;
                double sum = 0.0;
                size_t n = 0;
                do {
                    sum += kept[n++].w;
                } while (n < kept.size() && sum < cutoff);
                kept.resize(n);
            }
            if (has_min_p) {
                const float threshold = peak + std::log(min_p);
                while (kept.size() > 1 && kept.back().logit < threshold) kept.pop_back();
            }
        }
    } else {
        // Unlimited top_k: find peak in one linear pass, then prune negligible tail (< exp(-36) ~ 2.3e-16)
        // before sorting so V=262144 does not sort 262K entries on CPU every step.
        bool  any_fin = false;
        float peak    = 0.0f;
        for (int i = 0; i < V; ++i) {
            const float l = logits[i];
            if (std::isfinite(l) && (!any_fin || l > peak)) {
                peak    = l;
                any_fin = true;
            }
        }
        if (!any_fin) {
            out.push_back({0, 1.0f});
            return;
        }

        if (!has_top_p && has_min_p) {
            const float threshold = peak + std::log(min_p);
            for (int i = 0; i < V; ++i) {
                const float l = logits[i];
                if (std::isfinite(l) && l >= threshold) kept.push_back({i, l, 0.0});
            }
            // Already sorted by id; compute softmax directly without sorting by logit.
            const float scaled_peak = peak / temperature;
            double mass = 0.0;
            for (auto & c : kept) {
                c.w = std::exp(double(c.logit / temperature) - scaled_peak);
                mass += c.w;
            }
            if (mass <= 0.0 || !std::isfinite(mass)) {
                out.push_back({kept.front().id, 1.0f});
                return;
            }
            out.reserve(kept.size());
            const double inv_mass = 1.0 / mass;
            for (const auto & c : kept) {
                out.push_back({c.id, static_cast<float>(c.w * inv_mass)});
            }
            return;
        }

        if (!has_top_p && !has_min_p) {
            const double scaled_peak = double(peak) / double(temperature);
            const float  cut         = peak - 36.0f * temperature;
            double       mass        = 0.0;
            for (int i = 0; i < V; ++i) {
                const float l = logits[i];
                if (std::isfinite(l) && l >= cut) {
                    const double w = std::exp(double(l / temperature) - scaled_peak);
                    kept.push_back({i, l, w});
                    mass += w;
                }
            }
            if (kept.empty() || mass <= 0.0 || !std::isfinite(mass)) {
                out.push_back({0, 1.0f});
                return;
            }
            out.reserve(kept.size());
            const double inv_mass = 1.0 / mass;
            for (const auto & c : kept) {
                out.push_back({c.id, static_cast<float>(c.w * inv_mass)});
            }
            return;
        }

        // has_top_p (with optional min_p): accumulate exact raw_mass over entries within 24 nats of peak
        // (exp(-24) = 3.8e-11), but only push/sort candidates that can survive min_p (or top-12-nat core
        // with exact fallback if needed), avoiding a 262K CPU sort on every draft/verify position.
        const bool  full_tail = (top_p > 0.999999f);
        const float exp_cut   = peak - 24.0f;
        const float keep_cut  = has_min_p ? (peak + std::log(min_p)) : (peak - 12.0f);
        double      raw_mass  = 0.0;
        double      kept_mass = 0.0;
        for (int i = 0; i < V; ++i) {
            const float l = logits[i];
            if (!std::isfinite(l)) continue;
            if (full_tail || l >= exp_cut) {
                const double w = std::exp(double(l) - peak);
                raw_mass += w;
                if (l >= keep_cut) {
                    kept.push_back({i, l, w});
                    kept_mass += w;
                }
            }
        }
        if (!has_min_p && kept_mass < double(top_p) * raw_mass) {
            kept.clear();
            for (int i = 0; i < V; ++i) {
                const float l = logits[i];
                if (!std::isfinite(l)) continue;
                if (full_tail || l >= exp_cut) {
                    kept.push_back({i, l, std::exp(double(l) - peak)});
                }
            }
        }
        std::sort(kept.begin(), kept.end(), better);
        if (kept.size() > 1) {
            const double cutoff = double(top_p) * raw_mass;
            double sum = 0.0;
            size_t n = 0;
            do {
                sum += kept[n++].w;
            } while (n < kept.size() && sum < cutoff);
            kept.resize(n);
        }
    }

    const float peak = kept.front().logit;
    const float scaled_peak = peak / temperature;
    double mass = 0.0;
    for (auto & c : kept) {
        c.w = std::exp(double(c.logit / temperature) - scaled_peak);
        mass += c.w;
    }
    if (mass <= 0.0 || !std::isfinite(mass)) {
        out.push_back({kept.front().id, 1.0f});
        return;
    }
    out.reserve(kept.size());
    const double inv_mass = 1.0 / mass;
    for (const auto & c : kept) {
        out.push_back({c.id, static_cast<float>(c.w * inv_mass)});
    }
    std::sort(out.begin(), out.end(), [](const SpecCand & a, const SpecCand & b) { return a.id < b.id; });
}

static int32_t sample_from_dist(const std::vector<SpecCand> & dist, uint64_t & rng_state) {
    double u = xorshift64_uniform01(rng_state);
    double acc = 0.0;
    for (const auto & c : dist) {
        acc += c.p;
        if (u <= acc) return c.id;
    }
    return dist.back().id;
}

static float lookup_prob(const std::vector<SpecCand> & dist, int32_t id) {
    auto it = std::lower_bound(dist.begin(), dist.end(), id,
                               [](const SpecCand & c, int32_t key) { return c.id < key; });
    return (it != dist.end() && it->id == id) ? it->p : 0.0f;
}

static int32_t sample_residual_dist(const std::vector<SpecCand> & p_dist,
                                    const std::vector<SpecCand> & q_dist,
                                    uint64_t & rng_state) {
    std::vector<SpecCand> res;
    res.reserve(p_dist.size());
    double z = 0.0;
    size_t i = 0, j = 0;
    while (i < p_dist.size()) {
        int32_t id = p_dist[i].id;
        float pv = p_dist[i].p;
        while (j < q_dist.size() && q_dist[j].id < id) ++j;
        float qv = (j < q_dist.size() && q_dist[j].id == id) ? q_dist[j].p : 0.0f;
        float diff = pv - qv;
        if (diff > 0.0f) {
            res.push_back({id, diff});
            z += diff;
        }
        ++i;
    }
    if (z <= 1e-12 || res.empty()) return sample_from_dist(p_dist, rng_state);
    double u = xorshift64_uniform01(rng_state) * z;
    double acc = 0.0;
    for (const auto & c : res) {
        acc += c.p;
        if (u <= acc) return c.id;
    }
    return res.back().id;
}
} // anonymous namespace

int NemochonkEngine::step_sampled_mtp(int32_t last_tok, int cur_pos, int draft_k,
                                      float temperature, float top_p, int top_k, uint64_t & rng_state,
                                      std::vector<int32_t> & out_tokens, float min_p,
                                      int * out_draft_k) {
    if (temperature <= 0.0f) {
        return step_greedy_mtp(last_tok, cur_pos, draft_k, out_tokens, out_draft_k);
    }
    Gpu0DecodeBoostScope gpu0_boost_scope(impl_->gpu0_boost);
    if (!impl_->cards[0].has_mtp || !impl_->can_graph_mtp() || draft_k <= 0 || cur_pos <= 0 || cur_pos + 4 >= impl_->max_ctx) {
        if (out_draft_k) *out_draft_k = 0;
        step_greedy(last_tok, cur_pos);
        std::vector<float> logits;
        compute_last_logits(logits);
        std::vector<SpecCand> p_dist;
        build_filtered_dist(logits.data(), (int) logits.size(), temperature, top_p, top_k, p_dist, min_p);
        int32_t nxt = sample_from_dist(p_dist, rng_state);
        out_tokens.push_back(nxt);
        return 1;
    }

    const int K = std::min(draft_k, 3);
    if (out_draft_k) *out_draft_k = K;
    const auto & c = impl_->cfg;
    const int D = c.n_embd;
    const int n_cards = impl_->n_cards;
    const int V_loc = impl_->v_loc();
    const int conv_floats = impl_->gdp_channels() * 3;
    const int ssm_floats  = impl_->gdp_h_loc() * 64 * 128;
    impl_->hist_record(last_tok, cur_pos);

    static float * h_pin_logits = nullptr;
    static int h_pin_vocab = 0;
    if (h_pin_vocab < c.n_vocab) {
        if (h_pin_logits) cudaFreeHost(h_pin_logits);
        cudaHostAlloc(&h_pin_logits, (size_t) c.n_vocab * sizeof(float), cudaHostAllocDefault);
        h_pin_vocab = c.n_vocab;
    }
    auto compute_logits_h = [&](const float * h0, const float * h1) -> const float * {
        for (int r = 0; r < n_cards; ++r) {
            auto & cc = impl_->cards[r];
            cudaSetDevice(cc.dev_id);
            launch_q8_0_repacked_gemv_f32(cc.output_local.qs2, cc.output_local.d,
                                          r == 0 ? h0 : h1, cc.d_logits_half,
                                          V_loc, D, 0.0f, false, cc.stream);
            cudaMemcpyAsync(h_pin_logits + (size_t) r * V_loc, cc.d_logits_half,
                            (size_t) V_loc * sizeof(float), cudaMemcpyDeviceToHost, cc.stream);
        }
        for (int r = 0; r < n_cards; ++r) {
            cudaSetDevice(impl_->cards[r].dev_id);
            cudaStreamSynchronize(impl_->cards[r].stream);
        }
        return h_pin_logits;
    };

    auto t0 = std::chrono::steady_clock::now();
    int32_t drafts[3] = {0, 0, 0};
    std::vector<SpecCand> q_dists[3];
    std::vector<float> logits_buf;

    for (int j = 0; j < K; ++j) {
        const int32_t in_tok = (j == 0) ? last_tok : drafts[j - 1];
        const float * h0 = (j == 0) ? impl_->cards[0].slot().d_mtp_pending_h : impl_->cards[0].d_mtp_h_out;
        const float * h1 = (j == 0) ? impl_->cards[1].slot().d_mtp_pending_h : impl_->cards[1].d_mtp_h_out;
        impl_->run_mtp_step(in_tok, h0, h1, cur_pos - 1 + j, true);
        const float * ql = compute_logits_h(impl_->cards[0].d_mtp_h_out, impl_->cards[1].d_mtp_h_out);
        build_filtered_dist(ql, c.n_vocab, temperature, top_p, top_k, q_dists[j], min_p);
        drafts[j] = sample_from_dist(q_dists[j], rng_state);
    }
    auto t1 = std::chrono::steady_clock::now();

    const int32_t v_args[5] = {last_tok, drafts[0], drafts[1], drafts[2], cur_pos};
    const bool sparse = (cur_pos + 4 > c.indexer_top_k);
    for (int r = 0; r < n_cards; ++r) {
        auto & cc = impl_->cards[r];
        cudaSetDevice(cc.dev_id);
        cudaMemcpyAsync(cc.d_v4_args, v_args, sizeof(v_args), cudaMemcpyHostToDevice, cc.stream);
    }
    if (impl_->use_kv_gpu) {
        cudaSetDevice(impl_->kv.dev_id);
        cudaMemcpyAsync(impl_->kv.d_v4_args, v_args, sizeof(v_args), cudaMemcpyHostToDevice, impl_->kv.stream);
    }
    if (impl_->use_cuda_graph && impl_->can_graph_mtp() && impl_->ensure_v4_graph(sparse)) {
        auto & s0 = impl_->cards[0].slot();
        auto & s1 = impl_->cards[1].slot();
        auto ge0 = sparse ? s0.graph_exec_v4_sparse : s0.graph_exec_v4_dense;
        auto ge1 = sparse ? s1.graph_exec_v4_sparse : s1.graph_exec_v4_dense;
        if (!impl_->launch_graph_checked(sparse ? "v4_sparse" : "v4_dense", ge0, ge1)) {
            impl_->p2p_v4_slot = 0;
            impl_->enqueue_verify4_body(sparse);
        }
    } else {
        impl_->p2p_v4_slot = 0;
        impl_->enqueue_verify4_body(sparse);
    }

    // Exact speculative rejection sampling (lazy target logits per position)
    int accepted = 0;
    int32_t emitted_toks[4] = {0, 0, 0, 0};
    std::vector<SpecCand> p_dist;
    for (int i = 0; i < K; ++i) {
        const float * h1 = (n_cards > 1) ? (impl_->cards[1].d_v4_h_out + (size_t) i * D) : nullptr;
        const float * pl = compute_logits_h(impl_->cards[0].d_v4_h_out + (size_t) i * D, h1);
        build_filtered_dist(pl, c.n_vocab, temperature, top_p, top_k, p_dist, min_p);
        const float p_d = lookup_prob(p_dist, drafts[i]);
        const float q_d = lookup_prob(q_dists[i], drafts[i]);
        const double u = xorshift64_uniform01(rng_state);

        if (q_d > 0.0f && u * (double) q_d <= (double) p_d) {
            emitted_toks[i] = drafts[i];
            ++accepted;
        } else {
            emitted_toks[i] = sample_residual_dist(p_dist, q_dists[i], rng_state);
            break;
        }
    }
    if (accepted == K) {
        const float * h1 = (n_cards > 1) ? (impl_->cards[1].d_v4_h_out + (size_t) K * D) : nullptr;
        const float * pl = compute_logits_h(impl_->cards[0].d_v4_h_out + (size_t) K * D, h1);
        build_filtered_dist(pl, c.n_vocab, temperature, top_p, top_k, p_dist, min_p);
        emitted_toks[K] = sample_from_dist(p_dist, rng_state);
    }
    auto t2 = std::chrono::steady_clock::now();

    for (int i = 0; i <= accepted; ++i) {
        out_tokens.push_back(emitted_toks[i]);
    }

    // Commit GDP snapshots + MTP pending hidden state + replay accepted drafts into MTP KV
    for (int r = 0; r < n_cards; ++r) {
        auto & cc = impl_->cards[r];
        auto & ss = cc.slot();
        cudaSetDevice(cc.dev_id);
        if (accepted < 3) {
            for (int l = 0; l < c.n_layer; ++l) {
                if (cc.v4_conv_snaps[l]) {
                    launch_gdp_commit_snapshot(cc.v4_conv_snaps[l], ss.states[l].conv_state,
                                               cc.v4_ssm_snaps[l],  ss.states[l].ssm_state,
                                               accepted, conv_floats, ssm_floats, cc.stream);
                }
            }
        }
        cudaMemcpyAsync(ss.d_mtp_pending_h, cc.d_v4_h_out + (size_t) accepted * D,
                        (size_t) D * sizeof(float), cudaMemcpyDeviceToDevice, cc.stream);
    }
    for (int j = 1; j <= accepted; ++j) {
        const float * h1 = (n_cards > 1) ? (impl_->cards[1].d_v4_h_out + (size_t)(j - 1) * D) : nullptr;
        impl_->run_mtp_step(drafts[j - 1],
                            impl_->cards[0].d_v4_h_out + (size_t)(j - 1) * D,
                            h1,
                            cur_pos - 1 + j, false);
    }
    for (int i = 0; i <= accepted; ++i) impl_->hist_record(emitted_toks[i], cur_pos + 1 + i);
    for (int r = 0; r < n_cards; ++r) {
        cudaSetDevice(impl_->cards[r].dev_id);
        cudaStreamSynchronize(impl_->cards[r].stream);
    }
    impl_->record_and_adapt_experts(accepted + 1, 4);
    auto t3 = std::chrono::steady_clock::now();

    impl_->mstats.steps++;
    impl_->mstats.total_drafted  += K;
    impl_->mstats.total_accepted += accepted;
    impl_->mstats.total_emitted  += accepted + 1;
    impl_->mstats.ms_draft  += std::chrono::duration<double, std::milli>(t1 - t0).count();
    impl_->mstats.ms_verify += std::chrono::duration<double, std::milli>(t2 - t1).count();
    impl_->mstats.ms_commit += std::chrono::duration<double, std::milli>(t3 - t2).count();
    return accepted + 1;
}

void NemochonkEngine::set_prompt_lookup(bool on, int max_ngram) {
    impl_->pld_on = on;
    impl_->pld_max_ngram = (max_ngram >= 2) ? std::min(max_ngram, 64) : 16;
}
long NemochonkEngine::prompt_lookup_hits() const { return impl_->pld_hits; }
void NemochonkEngine::set_overlap_allreduce(bool on) { impl_->overlap_ar = on; }
void NemochonkEngine::set_splitkv(bool on) { nemochonk_set_splitkv(on); }
void NemochonkEngine::set_adaptive_mtp(bool on) {
    impl_->adapt_on = on;
    for (auto & hs : impl_->host_slots) {
        hs.adapt_k = 3;
        hs.adapt_probe = 0;
    }
}

bool NemochonkEngine::load_ablation(const std::string & path, float scale,
                                    int layer_start, int layer_end, std::string & err) {
    const auto & c = impl_->cfg;
    if (c.n_layer <= 0 || c.n_embd <= 0 || impl_->n_cards <= 0) {
        err = "Cannot load ablation before model is loaded";
        return false;
    }
    if (path.empty()) {
        err = "Ablation direction file path is empty";
        return false;
    }
    if (!std::isfinite(scale)) {
        err = "Ablation scale must be finite";
        return false;
    }
    if (layer_end < 0) layer_end = c.n_layer - 1;
    if (layer_start < 0 || layer_start > layer_end || layer_end >= c.n_layer) {
        err = "Invalid ablation layer range [" + std::to_string(layer_start) + ", " +
              std::to_string(layer_end) + "] for n_layer=" + std::to_string(c.n_layer);
        return false;
    }

    const int D = c.n_embd;
    const int L = c.n_layer;

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "Failed to open ablation file: " + path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        ::close(fd);
        err = "Ablation path is not a non-empty regular file: " + path;
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    ScopedMmap mm;
    mm.size = file_size;
    mm.ptr = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mm.ptr == MAP_FAILED) {
        mm.ptr = nullptr;
        err = "mmap failed for ablation file: " + path;
        return false;
    }
    const uint8_t * base = static_cast<const uint8_t *>(mm.ptr);

    auto decode_f32_tensor = [&](const fnfl_gguf_tensor & t, size_t n_elems,
                                 std::vector<float> & dst, std::string & eout) -> bool {
        const std::string tn = t.type_name;
        size_t elem_bytes = 0;
        int kind = 0; // 0=f32, 1=f16, 2=bf16
        if (tn == "f32" || tn == "F32") { elem_bytes = 4; kind = 0; }
        else if (tn == "f16" || tn == "F16") { elem_bytes = 2; kind = 1; }
        else if (tn == "bf16" || tn == "BF16") { elem_bytes = 2; kind = 2; }
        else {
            eout = "Unsupported ablation tensor type '" + tn + "' for " + t.name + " (expected f32/f16/bf16)";
            return false;
        }
        const uint64_t expected_bytes = static_cast<uint64_t>(n_elems) * elem_bytes;
        if (t.bytes != expected_bytes || t.offset > file_size || expected_bytes > file_size - t.offset) {
            eout = "Truncated or malformed GGUF tensor " + t.name + " in " + path;
            return false;
        }
        const uint8_t * src = base + t.offset;
        dst.resize(n_elems);
        if (kind == 0) {
            std::memcpy(dst.data(), src, static_cast<size_t>(expected_bytes));
        } else if (kind == 1) {
            for (size_t i = 0; i < n_elems; ++i) {
                const uint16_t bits = static_cast<uint16_t>(src[2 * i] | (static_cast<uint16_t>(src[2 * i + 1]) << 8));
                dst[i] = fn::quant::f16_to_f32(bits);
            }
        } else {
            for (size_t i = 0; i < n_elems; ++i) {
                const uint16_t bits = static_cast<uint16_t>(src[2 * i] | (static_cast<uint16_t>(src[2 * i + 1]) << 8));
                dst[i] = fn::quant::bf16_to_f32(bits);
            }
        }
        return true;
    };

    int mode = 0;        // 0=[D], 1=[3*D]
    bool per_layer = false;
    std::vector<float> host_dirs; // [vec_len] if !per_layer, else [L * vec_len]

    const bool is_gguf = (file_size >= 4 && std::memcmp(base, "GGUF", 4) == 0);
    if (is_gguf) {
        fnfl_gguf_dir gdir;
        if (!fnfl_gguf_read_dir(path, gdir, err)) {
            return false;
        }
        std::unordered_map<std::string, const fnfl_gguf_tensor *> by_name;
        for (const auto & t : gdir.tensors) by_name[t.name] = &t;

        auto it_global = by_name.find("ablate.direction");
        if (it_global != by_name.end()) {
            const auto & t = *it_global->second;
            const int64_t ne0 = t.ne[0], ne1 = t.ne[1], ne2 = t.ne[2], ne3 = t.ne[3];
            if (ne2 != 1 || ne3 != 1) {
                err = "Unsupported ablation tensor rank for ablate.direction in " + path;
                return false;
            }
            if (ne0 == D && ne1 == 1) {
                mode = 0; per_layer = false;
                if (!decode_f32_tensor(t, static_cast<size_t>(D), host_dirs, err)) return false;
            } else if ((ne0 == 3 * D && ne1 == 1) || (ne0 == D && ne1 == 3)) {
                mode = 1; per_layer = false;
                if (!decode_f32_tensor(t, static_cast<size_t>(3 * D), host_dirs, err)) return false;
            } else if (ne0 == D && ne1 == L) {
                mode = 0; per_layer = true;
                if (!decode_f32_tensor(t, static_cast<size_t>(L) * D, host_dirs, err)) return false;
            } else if (ne0 == 3 * D && ne1 == L) {
                mode = 1; per_layer = true;
                if (!decode_f32_tensor(t, static_cast<size_t>(L) * 3 * D, host_dirs, err)) return false;
            } else {
                err = "Unexpected shape [" + std::to_string(ne0) + ", " + std::to_string(ne1) +
                      "] for ablate.direction (expected [D], [3*D], [D,3], [D,n_layer], or [3*D,n_layer])";
                return false;
            }
        } else {
            per_layer = true;
            int inferred_mode = -1;
            std::vector<float> tmp;
            for (int il = layer_start; il <= layer_end; ++il) {
                const std::string tname = "blk." + std::to_string(il) + ".ablate.direction";
                auto it = by_name.find(tname);
                if (it == by_name.end()) {
                    err = "GGUF ablation file missing 'ablate.direction' and '" + tname + "': " + path;
                    return false;
                }
                const auto & t = *it->second;
                if (t.ne[2] != 1 || t.ne[3] != 1) {
                    err = "Unsupported tensor rank for " + tname;
                    return false;
                }
                int lm = -1;
                if (t.ne[0] == D && t.ne[1] == 1) lm = 0;
                else if ((t.ne[0] == 3 * D && t.ne[1] == 1) || (t.ne[0] == D && t.ne[1] == 3)) lm = 1;
                else {
                    err = "Unexpected shape [" + std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) +
                          "] for " + tname;
                    return false;
                }
                if (inferred_mode < 0) {
                    inferred_mode = lm;
                    mode = lm;
                    host_dirs.assign(static_cast<size_t>(L) * (mode == 1 ? 3 * D : D), 0.0f);
                } else if (lm != inferred_mode) {
                    err = "Inconsistent ablation direction shape at " + tname;
                    return false;
                }
                const size_t vlen = static_cast<size_t>(mode == 1 ? 3 * D : D);
                if (!decode_f32_tensor(t, vlen, tmp, err)) return false;
                std::memcpy(host_dirs.data() + static_cast<size_t>(il) * vlen, tmp.data(), vlen * sizeof(float));
            }
        }
    } else {
        const size_t sz_d    = static_cast<size_t>(D) * sizeof(float);
        const size_t sz_3d   = static_cast<size_t>(3 * D) * sizeof(float);
        const size_t sz_ld   = static_cast<size_t>(L) * sz_d;
        const size_t sz_l3d  = static_cast<size_t>(L) * sz_3d;
        if (file_size == sz_d) {
            mode = 0; per_layer = false;
        } else if (file_size == sz_3d) {
            mode = 1; per_layer = false;
        } else if (file_size == sz_ld) {
            mode = 0; per_layer = true;
        } else if (file_size == sz_l3d) {
            mode = 1; per_layer = true;
        } else {
            err = "Unexpected raw float32 ablation file size (" + std::to_string(file_size) +
                  " B); expected " + std::to_string(sz_d) + " ([D]), " + std::to_string(sz_3d) +
                  " ([3*D]), " + std::to_string(sz_ld) + " ([n_layer,D]), or " +
                  std::to_string(sz_l3d) + " ([n_layer,3*D])";
            return false;
        }
        host_dirs.resize(file_size / sizeof(float));
        std::memcpy(host_dirs.data(), base, file_size);
    }

    const size_t vec_len = static_cast<size_t>(mode == 1 ? 3 * D : D);
    auto normalize_vec = [&](float * v, const std::string & label) -> bool {
        double sq = 0.0;
        for (size_t i = 0; i < vec_len; ++i) {
            if (!std::isfinite(v[i])) {
                err = "Non-finite value in ablation direction " + label;
                return false;
            }
            sq += static_cast<double>(v[i]) * static_cast<double>(v[i]);
        }
        const double norm = std::sqrt(sq);
        if (!std::isfinite(norm) || norm < 1e-8) {
            err = "Zero or near-zero norm in ablation direction " + label;
            return false;
        }
        const double inv = 1.0 / norm;
        for (size_t i = 0; i < vec_len; ++i) {
            v[i] = static_cast<float>(static_cast<double>(v[i]) * inv);
        }
        return true;
    };

    if (!per_layer) {
        if (!normalize_vec(host_dirs.data(), "(shared)")) return false;
    } else {
        for (int il = layer_start; il <= layer_end; ++il) {
            if (!normalize_vec(host_dirs.data() + static_cast<size_t>(il) * vec_len,
                               "layer " + std::to_string(il))) {
                return false;
            }
        }
    }

    // Allocate and upload onto all compute cards before mutating active state.
    const size_t upload_bytes = host_dirs.size() * sizeof(float);
    float * new_bufs[2] = {nullptr, nullptr};
    for (int r = 0; r < impl_->n_cards; ++r) {
        auto & cc = impl_->cards[r];
        cudaSetDevice(cc.dev_id);
        cudaError_t e = cudaMalloc(&new_bufs[r], upload_bytes);
        if (e != cudaSuccess || new_bufs[r] == nullptr) {
            err = "cudaMalloc failed for ablation direction buffer on GPU " +
                  std::to_string(cc.dev_id) + ": " + cudaGetErrorString(e);
            for (int j = 0; j < r; ++j) {
                cudaSetDevice(impl_->cards[j].dev_id);
                cudaFree(new_bufs[j]);
            }
            return false;
        }
        e = cudaMemcpy(new_bufs[r], host_dirs.data(), upload_bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = "cudaMemcpy failed for ablation direction buffer on GPU " +
                  std::to_string(cc.dev_id) + ": " + cudaGetErrorString(e);
            for (int j = 0; j <= r; ++j) {
                cudaSetDevice(impl_->cards[j].dev_id);
                cudaFree(new_bufs[j]);
            }
            return false;
        }
    }

    // Synchronize, invalidate captured graphs, swap buffers, and clear slot caches.
    impl_->destroy_all_slot_graphs();
    for (int r = 0; r < impl_->n_cards; ++r) {
        auto & cc = impl_->cards[r];
        cudaSetDevice(cc.dev_id);
        if (cc.d_ablate_dirs) cudaFree(cc.d_ablate_dirs);
        cc.d_ablate_dirs = new_bufs[r];
        cc.ablate_dir_layer.assign(L, nullptr);
        for (int il = layer_start; il <= layer_end; ++il) {
            cc.ablate_dir_layer[il] = cc.d_ablate_dirs + (per_layer ? static_cast<size_t>(il) * vec_len : 0u);
        }
    }
    impl_->ablate_loaded    = true;
    impl_->ablate_mode      = mode;
    impl_->ablate_per_layer = per_layer;
    impl_->ablate_scale     = scale;
    impl_->ablate_l0        = layer_start;
    impl_->ablate_l1        = layer_end;
    impl_->ablate_active    = (scale != 0.0f);
    for (int s = 0; s < impl_->n_slots; ++s) reset_slot(s);
    return true;
}

void NemochonkEngine::clear_ablation() {
    if (!impl_->ablate_loaded) return;
    impl_->destroy_all_slot_graphs();
    for (int r = 0; r < impl_->n_cards; ++r) {
        auto & cc = impl_->cards[r];
        if (cc.dev_id >= 0) cudaSetDevice(cc.dev_id);
        if (cc.d_ablate_dirs) {
            cudaFree(cc.d_ablate_dirs);
            cc.d_ablate_dirs = nullptr;
        }
        std::fill(cc.ablate_dir_layer.begin(), cc.ablate_dir_layer.end(), nullptr);
    }
    impl_->ablate_loaded    = false;
    impl_->ablate_active    = false;
    impl_->ablate_per_layer = false;
    impl_->ablate_mode      = 0;
    impl_->ablate_scale     = 0.0f;
    impl_->ablate_l0        = 0;
    impl_->ablate_l1        = -1;
    for (int s = 0; s < impl_->n_slots; ++s) reset_slot(s);
}

bool NemochonkEngine::ablation_enabled() const {
    return impl_->ablate_active;
}

std::string NemochonkEngine::ablation_summary() const {
    if (!impl_->ablate_loaded) return "OFF";
    char buf[160];
    std::snprintf(buf, sizeof(buf), "%s(%s,%s,scale=%.3g,L=%d..%d)",
                  impl_->ablate_active ? "ON" : "NOOP",
                  impl_->ablate_mode == 1 ? "3*D" : "D",
                  impl_->ablate_per_layer ? "per-layer" : "shared",
                  impl_->ablate_scale,
                  impl_->ablate_l0,
                  impl_->ablate_l1);
    return buf;
}

} // namespace fn::nemochonk
