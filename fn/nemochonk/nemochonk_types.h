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

enum class ExpertFmt : uint8_t {
    MXFP4   = 0,
    IQ2_XXS = 1,
    IQ2_XS  = 2,
    IQ2_S   = 3,
    IQ3_XXS = 4,
    IQ3_S   = 5,
    IQ4_XS  = 6,
    Q2_K    = 7,
    Q3_K    = 8,
    Q4_K    = 9,
    Q5_K    = 10,
    Q6_K    = 11,
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline int expert_fmt_block_values(ExpertFmt f) {
    return (f == ExpertFmt::MXFP4) ? 32 : 256;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline int expert_fmt_block_bytes(ExpertFmt f) {
    switch (f) {
        case ExpertFmt::MXFP4:   return 17;
        case ExpertFmt::IQ2_XXS: return 66;
        case ExpertFmt::IQ2_XS:  return 74;
        case ExpertFmt::IQ2_S:   return 82;
        case ExpertFmt::IQ3_XXS: return 98;
        case ExpertFmt::IQ3_S:   return 110;
        case ExpertFmt::IQ4_XS:  return 136;
        case ExpertFmt::Q2_K:    return 84;
        case ExpertFmt::Q3_K:    return 110;
        case ExpertFmt::Q4_K:    return 144;
        case ExpertFmt::Q5_K:    return 176;
        case ExpertFmt::Q6_K:    return 210;
    }
    return 17;
}

inline const char * expert_fmt_name(ExpertFmt f) {
    switch (f) {
        case ExpertFmt::MXFP4:   return "mxfp4";
        case ExpertFmt::IQ2_XXS: return "iq2_xxs";
        case ExpertFmt::IQ2_XS:  return "iq2_xs";
        case ExpertFmt::IQ2_S:   return "iq2_s";
        case ExpertFmt::IQ3_XXS: return "iq3_xxs";
        case ExpertFmt::IQ3_S:   return "iq3_s";
        case ExpertFmt::IQ4_XS:  return "iq4_xs";
        case ExpertFmt::Q2_K:    return "q2_k";
        case ExpertFmt::Q3_K:    return "q3_k";
        case ExpertFmt::Q4_K:    return "q4_k";
        case ExpertFmt::Q5_K:    return "q5_k";
        case ExpertFmt::Q6_K:    return "q6_k";
    }
    return "unknown";
}

// GGML returns uppercase 'K' in K-quant names ("q4_K", "q5_K", "q6_K", "q2_K", "q3_K"); normalize to ASCII lowercase.
inline std::string normalize_quant_name(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

inline bool expert_fmt_from_name(const std::string & raw_name, ExpertFmt & out) {
    const std::string name = normalize_quant_name(raw_name);
    if (name == "mxfp4")   { out = ExpertFmt::MXFP4;   return true; }
    if (name == "iq2_xxs") { out = ExpertFmt::IQ2_XXS; return true; }
    if (name == "iq2_xs")  { out = ExpertFmt::IQ2_XS;  return true; }
    if (name == "iq2_s")   { out = ExpertFmt::IQ2_S;   return true; }
    if (name == "iq3_xxs") { out = ExpertFmt::IQ3_XXS; return true; }
    if (name == "iq3_s")   { out = ExpertFmt::IQ3_S;   return true; }
    if (name == "iq4_xs")  { out = ExpertFmt::IQ4_XS;  return true; }
    if (name == "q2_k")    { out = ExpertFmt::Q2_K;    return true; }
    if (name == "q3_k")    { out = ExpertFmt::Q3_K;    return true; }
    if (name == "q4_k")    { out = ExpertFmt::Q4_K;    return true; }
    if (name == "q5_k")    { out = ExpertFmt::Q5_K;    return true; }
    if (name == "q6_k")    { out = ExpertFmt::Q6_K;    return true; }
    return false;
}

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
    std::vector<ExpertFmt> moe_up_fmt;
    std::vector<ExpertFmt> moe_dn_fmt;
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

// General single-expert slab layout for both repacked MXFP4 and raw GGUF IQ2/IQ3/IQ4_XS/Q2_K..Q6_K experts.
struct ExpertSlabLayout {
    ExpertFmt up_fmt      = ExpertFmt::MXFP4;
    ExpertFmt dn_fmt      = ExpertFmt::MXFP4;
    bool      is_repacked_mxfp4 = true;
    size_t    up_bytes    = 0;
    size_t    dn_bytes    = 0;
    size_t    off_up      = 0;
    size_t    off_dn      = 0;
    size_t    total_bytes = 0;
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline ExpertSlabLayout expert_slab_layout(ExpertFmt up_fmt, ExpertFmt dn_fmt, int F_loc, int D_lat) {
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    ExpertSlabLayout s;
    s.up_fmt = up_fmt;
    s.dn_fmt = dn_fmt;
    if (up_fmt == ExpertFmt::MXFP4 && dn_fmt == ExpertFmt::MXFP4) {
        const Mxfp4ExpertLayout m = mxfp4_expert_layout(F_loc, D_lat);
        s.is_repacked_mxfp4 = true;
        s.up_bytes    = m.off_dn_qs;
        s.dn_bytes    = m.total_bytes - m.off_dn_qs;
        s.off_up      = 0;
        s.off_dn      = m.off_dn_qs;
        s.total_bytes = m.total_bytes;
        return s;
    }
    s.is_repacked_mxfp4 = false;
    s.up_bytes    = static_cast<size_t>(F_loc) * static_cast<size_t>(D_lat / expert_fmt_block_values(up_fmt)) *
                    static_cast<size_t>(expert_fmt_block_bytes(up_fmt));
    s.dn_bytes    = static_cast<size_t>(D_lat) * static_cast<size_t>(F_loc / expert_fmt_block_values(dn_fmt)) *
                    static_cast<size_t>(expert_fmt_block_bytes(dn_fmt));
    s.off_up      = 0;
    s.off_dn      = align256(s.up_bytes);
    s.total_bytes = align256(s.off_dn + s.dn_bytes);
    return s;
}

} // namespace fn::nemochonk
