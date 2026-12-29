// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#pragma once

// Nemochonk (Mistral 5 Nano 95B-A7B) types, hyperparameters, and quant block layouts.
// Self-contained under fn/nemochonk/ (no ggml/llama/CUDA headers; obeys fn/tools/check-includes.py).

#include <cstdint>
#include <string>
#include <vector>

namespace fn::nemochonk {

// Exact GGUF block_mxfp4 layout: 17 bytes per 32 weights (1-byte UE8M0 scale + 16-byte split-half E2M1 nibbles).
static constexpr int QK_MXFP4 = 32;

struct BlockMxfp4 {
    uint8_t e;
    uint8_t qs[QK_MXFP4 / 2];
};
static_assert(sizeof(BlockMxfp4) == 17, "BlockMxfp4 must be packed 17 bytes");

// Exact GGUF block_q8_0 layout: 34 bytes per 32 weights (2-byte IEEE FP16 scale + 32 int8 quants).
static constexpr int QK_Q8_0 = 32;

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d_f16;
    int8_t   qs[QK_Q8_0];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be packed 34 bytes");

// Activation block for Volta __dp4a (36 bytes, split-half to match MXFP4 nibble layout).
struct BlockQ8_1 {
    float   d;
    int32_t q_lo[4]; // elements 0..15 (4x int8x4)
    int32_t q_hi[4]; // elements 16..31 (4x int8x4)
};
static_assert(sizeof(BlockQ8_1) == 36, "BlockQ8_1 must be 36 bytes");

// Doubled E2M1 lookup table (matching ggml kvalues_mxfp4 = 2 * E2M1_float).
static constexpr int8_t KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

enum class LayerKind : uint8_t {
    GDP_DENSE   = 0, // 3-step Householder GDP + Dense soft-capped ReLU^2 FFN (layers 0, 1, 38, 39)
    GDP_ONLY    = 1, // 3-step Householder GDP only, no FFN/MoE (layers 2, 6, 11, 16, 21, 26, 31, 35)
    DSA_MOE     = 2, // Lightning Indexer DSA NoPE MQA + Shortcut LatentMoE (layers 3, 7, 12, 17, 22, 27, 32, 36)
    GDP_MOE     = 3, // 3-step Householder GDP + Shortcut LatentMoE (20 layers)
    MTP_DSA_MOE = 4, // MTP block 40: nextn.{enorm,hnorm,eh_proj} + DSA NoPE MQA + LatentMoE (no HC)
};

struct NemochonkConfig {
    bool is_mtp = false;           // true only for standalone MTP-only GGUF (no trunk blk.0)
    bool has_bundled_mtp = false;  // true when trunk GGUF also bundles blk.40 MTP layer
    int32_t n_layer = 0;           // total block_count in GGUF (40 for --no-mtp trunk, 41 for bundled or MTP)
    int32_t n_trunk_layers = 0;    // 40 trunk layers (n_layer - n_layer_nextn)
    int32_t n_layer_nextn = 0;     // 0 for --no-mtp trunk, 1 for MTP or bundled GGUF
    int32_t n_ctx_train = 0;       // 1048576
    int32_t n_embd = 0;            // 3072
    int32_t n_vocab = 0;           // 262144
    int32_t n_hc = 3;              // 3 static hyper-connection streams

    // Attention (DSA NoPE MQA)
    int32_t n_head = 0;            // 16
    int32_t d_head = 0;            // 256
    int32_t indexer_n_head = 0;    // 4
    int32_t indexer_head_dim = 0;  // 128
    int32_t indexer_top_k = 0;     // 2048

    // GDP (3-step Householder Gated Delta Product)
    int32_t ssm_n_group = 0;       // 24 heads
    int32_t ssm_d_state = 0;       // 128 (qk dim)
    int32_t ssm_d_inner = 0;       // 1536 (= 24 * 64)
    int32_t ssm_conv_k = 0;        // 4
    int32_t ssm_householder = 3;   // 3

    // LatentMoE
    int32_t n_expert = 0;          // 512
    int32_t n_expert_used = 0;     // 10
    int32_t n_expert_shared = 0;   // 1
    int32_t moe_latent_size = 0;   // 768
    float   expert_weights_scale = 3.16f;
    bool    expert_weights_norm = true;
    int32_t expert_gating_func = 2; // SIGMOID
    bool    router_bias_on_logits = false; // false => "score" space
    float   relu_clamp = 16.0f;

    // Norms
    float rms_eps = 1e-5f;
    float ln_eps  = 1e-6f;

    // Per-layer arrays (length n_layer)
    std::vector<int32_t> n_ff;
    std::vector<int32_t> n_ff_exp;
    std::vector<int32_t> n_head_kv;
    std::vector<LayerKind> layer_kind;
};

struct NemochonkTensorEntry {
    std::string name;
    std::string type_name;
    int64_t ne[4] = {1, 1, 1, 1};
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct NemochonkManifest {
    std::string path;
    NemochonkConfig cfg;
    uint64_t total_tensor_bytes = 0;
    int32_t count_gdp_dense = 0;
    int32_t count_gdp_only = 0;
    int32_t count_dsa_moe = 0;
    int32_t count_gdp_moe = 0;
    int32_t count_mtp = 0;
    std::vector<NemochonkTensorEntry> tensors;
};

// Packed single-expert MXFP4 layout used for host-RAM + hot-VRAM pointer-table offload.
// All 4 sub-buffers [up_qs | up_e | dn_qs | dn_e] are 256-byte aligned (and 4 KiB-aligned for
// F_loc=2048/4096, D_lat=768) so one H2D memcpy swaps an entire expert cleanly.
struct Mxfp4ExpertLayout {
    size_t up_blks     = 0;
    size_t dn_blks     = 0;
    size_t off_up_qs   = 0;
    size_t off_up_e    = 0;
    size_t off_dn_qs   = 0;
    size_t off_dn_e    = 0;
    size_t total_bytes = 0;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline Mxfp4ExpertLayout mxfp4_expert_layout(int F_loc, int D_lat) {
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    Mxfp4ExpertLayout l;
    l.up_blks     = static_cast<size_t>(F_loc) * static_cast<size_t>(D_lat >> 5);
    l.dn_blks     = static_cast<size_t>(D_lat) * static_cast<size_t>(F_loc >> 5);
    l.off_up_qs   = 0;
    l.off_up_e    = align256(l.up_blks * 16u);
    l.off_dn_qs   = align256(l.off_up_e + l.up_blks);
    l.off_dn_e    = align256(l.off_dn_qs + l.dn_blks * 16u);
    l.total_bytes = align256(l.off_dn_e + l.dn_blks);
    return l;
}

} // namespace fn::nemochonk
