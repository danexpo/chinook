#pragma once

// Internal data types for the self-contained Muse Glimmer 1.5 engine (fn/muse_glimmer/).
// No ggml/llama headers included here (complies with fn/tools/check-includes.py).
//
// TP=2 sharding (TP=1 keeps every dimension whole on one card):
//   attention : Q/K/V/Gate rows split by head (32Q/2KV -> 16Q/1KV per card, gate 4096 -> 2048/card, total 4352 rows);
//               attn_output columns split identically ([6656 x 2048]/card); each card owns 1 KV head with zero replication
//   FFN       : SwiGLU gate/up rows split (19968 -> 9984/card = 39 x 256); ffn_down columns split ([6656 x 9984]/card)
//   reduction : 2 fused TP all-reduces per layer (after W_o and W_down), applying post_norm (eps=1e-8) + residual + next pre_norm
//   vocab     : untied token_embd & output split by vocab rows (202048 -> 101024/card), or token_embd in pinned host RAM

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct fnfl_lora_adapter;

namespace fn::muse_glimmer {

enum class qfmt : int32_t {
    unknown = -1,
    f32     = 0,
    bf16    = 1,
    f16     = 2,
    q4_0    = 3,
    q4_1    = 4,
    q5_0    = 5,
    q5_1    = 6,
    q8_0    = 7,
    q2_0    = 8,
    q2_k    = 9,
    q3_k    = 10,
    q4_k    = 11,
    q5_k    = 12,
    q6_k    = 13,
    iq4_nl  = 14,
    iq4_xs  = 15,
    iq2_xxs = 16,
    iq2_xs  = 17,
    iq2_s   = 18,
    iq3_xxs = 19,
    iq3_s   = 20,
};

inline int32_t qfmt_block_elems(qfmt f) {
    switch (f) {
        case qfmt::f32:
        case qfmt::bf16:
        case qfmt::f16:     return 1;
        case qfmt::q4_0:
        case qfmt::q4_1:
        case qfmt::q5_0:
        case qfmt::q5_1:
        case qfmt::q8_0:
        case qfmt::iq4_nl:  return 32;
        case qfmt::q2_0:    return 64;
        case qfmt::q2_k:
        case qfmt::q3_k:
        case qfmt::q4_k:
        case qfmt::q5_k:
        case qfmt::q6_k:
        case qfmt::iq4_xs:
        case qfmt::iq2_xxs:
        case qfmt::iq2_xs:
        case qfmt::iq2_s:
        case qfmt::iq3_xxs:
        case qfmt::iq3_s:   return 256;
        default:            return 0;
    }
}

inline int32_t qfmt_block_bytes(qfmt f) {
    switch (f) {
        case qfmt::f32:     return 4;
        case qfmt::bf16:
        case qfmt::f16:     return 2;
        case qfmt::q4_0:
        case qfmt::iq4_nl:
        case qfmt::q2_0:    return 18;
        case qfmt::q4_1:    return 20;
        case qfmt::q5_0:    return 22;
        case qfmt::q5_1:    return 24;
        case qfmt::q8_0:    return 34;
        case qfmt::q2_k:    return 84;
        case qfmt::q3_k:    return 110;
        case qfmt::q4_k:    return 144;
        case qfmt::q5_k:    return 176;
        case qfmt::q6_k:    return 210;
        case qfmt::iq4_xs:  return 136;
        case qfmt::iq2_xxs: return 66;
        case qfmt::iq2_xs:  return 74;
        case qfmt::iq2_s:   return 82;
        case qfmt::iq3_xxs: return 98;
        case qfmt::iq3_s:   return 110;
        default:            return 0;
    }
}

inline qfmt qfmt_from_name(const std::string & s) {
    if (s == "f32"     || s == "F32")     return qfmt::f32;
    if (s == "bf16"    || s == "BF16")    return qfmt::bf16;
    if (s == "f16"     || s == "F16")     return qfmt::f16;
    if (s == "q4_0"    || s == "Q4_0")    return qfmt::q4_0;
    if (s == "q4_1"    || s == "Q4_1")    return qfmt::q4_1;
    if (s == "q5_0"    || s == "Q5_0")    return qfmt::q5_0;
    if (s == "q5_1"    || s == "Q5_1")    return qfmt::q5_1;
    if (s == "q8_0"    || s == "Q8_0")    return qfmt::q8_0;
    if (s == "q2_0"    || s == "Q2_0")    return qfmt::q2_0;
    if (s == "q2_K"    || s == "q2_k" || s == "Q2_K") return qfmt::q2_k;
    if (s == "q3_K"    || s == "q3_k" || s == "Q3_K") return qfmt::q3_k;
    if (s == "q4_K"    || s == "q4_k" || s == "Q4_K") return qfmt::q4_k;
    if (s == "q5_K"    || s == "q5_k" || s == "Q5_K") return qfmt::q5_k;
    if (s == "q6_K"    || s == "q6_k" || s == "Q6_K") return qfmt::q6_k;
    if (s == "iq4_nl"  || s == "IQ4_NL")  return qfmt::iq4_nl;
    if (s == "iq4_xs"  || s == "IQ4_XS")  return qfmt::iq4_xs;
    if (s == "iq2_xxs" || s == "IQ2_XXS") return qfmt::iq2_xxs;
    if (s == "iq2_xs"  || s == "IQ2_XS")  return qfmt::iq2_xs;
    if (s == "iq2_s"   || s == "IQ2_S")   return qfmt::iq2_s;
    if (s == "iq3_xxs" || s == "IQ3_XXS") return qfmt::iq3_xxs;
    if (s == "iq3_s"   || s == "IQ3_S")   return qfmt::iq3_s;
    return qfmt::unknown;
}

inline const char * qfmt_name(qfmt f) {
    switch (f) {
        case qfmt::f32:     return "F32";
        case qfmt::bf16:    return "BF16";
        case qfmt::f16:     return "F16";
        case qfmt::q4_0:    return "Q4_0";
        case qfmt::q4_1:    return "Q4_1";
        case qfmt::q5_0:    return "Q5_0";
        case qfmt::q5_1:    return "Q5_1";
        case qfmt::q8_0:    return "Q8_0";
        case qfmt::q2_0:    return "Q2_0";
        case qfmt::q2_k:    return "Q2_K";
        case qfmt::q3_k:    return "Q3_K";
        case qfmt::q4_k:    return "Q4_K";
        case qfmt::q5_k:    return "Q5_K";
        case qfmt::q6_k:    return "Q6_K";
        case qfmt::iq4_nl:  return "IQ4_NL";
        case qfmt::iq4_xs:  return "IQ4_XS";
        case qfmt::iq2_xxs: return "IQ2_XXS";
        case qfmt::iq2_xs:  return "IQ2_XS";
        case qfmt::iq2_s:   return "IQ2_S";
        case qfmt::iq3_xxs: return "IQ3_XXS";
        case qfmt::iq3_s:   return "IQ3_S";
        default:            return "UNKNOWN";
    }
}

inline bool qfmt_is_float(qfmt f) {
    return f == qfmt::f32 || f == qfmt::f16 || f == qfmt::bf16;
}

inline int64_t qfmt_row_bytes(qfmt f, int64_t k) {
    const int32_t be = qfmt_block_elems(f);
    const int32_t bb = qfmt_block_bytes(f);
    if (be <= 0 || k <= 0 || k % be != 0) return 0;
    return (k / be) * bb;
}

// IQ grid tables packed into one per-card device buffer (identical layout to fn/qwen35/)
constexpr int32_t k_grid_iq2xxs = 0;                       // 256 x uint64
constexpr int32_t k_grid_iq2xs  = k_grid_iq2xxs + 256 * 8; // 512 x uint64
constexpr int32_t k_grid_iq2s   = k_grid_iq2xs + 512 * 8;  // 1024 x uint64
constexpr int32_t k_grid_iq3xxs = k_grid_iq2s + 1024 * 8;  // 256 x uint32
constexpr int32_t k_grid_iq3s   = k_grid_iq3xxs + 256 * 4; // 512 x uint32
constexpr int32_t k_grid_bytes  = k_grid_iq3s + 512 * 4;   // 17,408 bytes

// Global KV cache format (SWA layers always stay FP16: ~39-49 MiB/card)
enum class kv_fmt : int32_t {
    f16     = 0, // 2 * head_dim = 256 B/row
    q8_0    = 1, // (head_dim/32)*2 + head_dim = 136 B/row (4 FP16 scales + 128 int8)
    fwht_q4 = 2, // (head_dim/32)*2 + head_dim/2 = 72 B/row (FWHT-rotated int4 + 4 FP16 scales)
};

inline int32_t kv_row_bytes(kv_fmt fmt, int32_t hd) {
    switch (fmt) {
        case kv_fmt::f16:     return hd * 2;
        case kv_fmt::q8_0:    return (hd / 32) * 2 + hd;
        case kv_fmt::fwht_q4: return (hd / 32) * 2 + hd / 2;
        default:              return hd * 2;
    }
}

inline const char * kv_fmt_name(kv_fmt fmt) {
    switch (fmt) {
        case kv_fmt::f16:     return "fp16";
        case kv_fmt::q8_0:    return "q8";
        case kv_fmt::fwht_q4: return "fwht_q4";
        default:              return "fp16";
    }
}

// Q8_1-style activation block with F32 scale and F32 d*sum(qs) (zero F16 sum overflow)
struct q8a_blk {
    float  d;
    float  s;
    int8_t qs[32];
};
static_assert(sizeof(q8a_blk) == 40, "q8a_blk size");

inline size_t q8a_row_bytes(int32_t k) {
    return static_cast<size_t>(k / 32) * sizeof(q8a_blk);
}

constexpr int32_t k_max_layers        = 128;
constexpr int32_t k_max_b             = 16;   // decode / verify rows: 1 anchor + up to 15 DFlash-2 proposals
constexpr int32_t k_max_spec_d        = 15;   // max draft proposals per step
constexpr int32_t k_max_embd          = 8192; // D=6656 <= 8192 (7 float4s/thread at 256 threads)
#ifdef FNFL_HIP
constexpr int32_t k_def_prefill_chunk = 1024; // 3-6% faster than 512 on 2x RX 6900 XT, for 0.2 GiB a card
#else
constexpr int32_t k_def_prefill_chunk = 512;
#endif
constexpr int32_t k_max_prefill_chunk = 2048;
constexpr int32_t k_ar_blocks         = 16;
constexpr int32_t k_flag_stride       = 32;   // 128 B cache-line stride for coherent P2P flags
constexpr int32_t k_attn_splits_swa   = 8;
constexpr int32_t k_attn_splits_glob  = 64;
constexpr int32_t k_attn_part_pad     = 4;     // 128 + 4 = 132 floats (528 B, 16-byte aligned for CUDA float4 stores)
constexpr float   k_post_norm_eps     = 1e-8f; // upstream muse-glimmer.cpp post_norm_eps

// Target hyperparameters (muse-glimmer.*)
struct hparams {
    int32_t n_vocab        = 202048;
    int32_t n_ctx_train    = 1048576;
    int32_t n_layer        = 52;
    int32_t n_embd         = 6656;
    int32_t n_ff           = 19968;
    int32_t n_head         = 32;
    int32_t n_head_kv      = 2;
    int32_t head_dim       = 128;
    int32_t n_swa          = 2048;
    float   freq_base      = 500000.0f;
    float   freq_base_swa  = 500000.0f;
    float   rms_eps        = 1e-5f;
    float   logit_scale    = 1.0f;
    float   softcap        = 20.0f;
    bool    is_swa[k_max_layers]   = {};
    bool    has_rope[k_max_layers] = {};

    int32_t n_swa_layers() const {
        int32_t c = 0;
        for (int32_t i = 0; i < n_layer; ++i) if (is_swa[i]) ++c;
        return c;
    }
    int32_t n_global_layers() const { return n_layer - n_swa_layers(); }
};

struct qmat {
    const uint8_t * data      = nullptr;
    qfmt            fmt       = qfmt::unknown;
    int32_t         rows      = 0;
    int32_t         cols      = 0;
    int32_t         row_bytes = 0;
    const uint8_t * aux       = nullptr; // per-card IQ grid buffer (k_grid_bytes)
};

struct layer_weights {
    bool    is_swa      = true;
    bool    has_rope    = true;
    int32_t hd          = 128;
    int32_t n_q         = 0; // card's Q heads (16 on TP=2, 32 on TP=1)
    int32_t n_kv        = 0; // card's KV heads (1 on TP=2, 2 on TP=1)
    int32_t n_ff        = 0; // card's FFN rows (9984 on TP=2, 19968 on TP=1)

    const float * attn_norm      = nullptr; // [D]
    const float * q_norm         = nullptr; // [hd]
    const float * k_norm         = nullptr; // [hd]
    const float * post_attn_norm = nullptr; // [D]
    const float * ffn_norm       = nullptr; // [D]
    const float * post_ffw_norm  = nullptr; // [D]

    bool qkvg_merged = false; // true when wq/wk/wv/wgate share format and are packed into wqkvg
    qmat wqkvg;               // [(2*n_q + 2*n_kv)*hd, D] = [Q | K | V | Gate]
    qmat wq, wk, wv, wgate;   // individual fallback when formats differ
    qmat wo;                  // [D, n_q * hd]
    qmat ffn_gate;            // [n_ff, D]
    qmat ffn_up;              // [n_ff, D]
    qmat ffn_down;            // [D, n_ff]
};

// TP=2 peer-to-peer / mapped-host exchange descriptor (32-word xbuf slots support 16-row argmax)
struct p2p_card {
    float *    send_buf    = nullptr; // local recv buffer: 2 ping-pong slots of slot_stride floats (uncached on HIP)
    float *    peer_buf    = nullptr; // peer's recv buffer (pushed via posted PCIe writes)
    uint32_t * flag_loc    = nullptr; // local flags: (k_ar_blocks + 1) * k_flag_stride (uncached on HIP)
    uint32_t * flag_rem    = nullptr; // peer's flags (pushed via posted PCIe writes)
    uint32_t * seq_dev     = nullptr; // k_ar_blocks + 1 counters
    float *    xbuf        = nullptr; // local argmax recv buffer: 2 ping-pong slots of 32 floats
    float *    peer_xbuf   = nullptr; // peer's argmax recv buffer
    int64_t    slot_stride = 0;
    bool       host_mem    = false;
};

struct card_ctx {
    int32_t device   = -1;
    int32_t card_idx = 0;
    int32_t n_cards  = 1;

    void * stream = nullptr; // cudaStream_t / hipStream_t
    void * blas   = nullptr; // cublasHandle_t / hipblasHandle_t

    uint8_t * weight_slab  = nullptr;
    size_t    weight_bytes = 0;
    uint8_t * grids        = nullptr; // IQ grid tables (k_grid_bytes)

    int32_t vocab_off = 0;
    int32_t vocab_n   = 0;
    qmat    tok_embd; // vocab-sharded on GPU when !host_embd (or full on one card)
    qmat    lm_head;  // [vocab_n, D]
    const float * output_norm = nullptr; // [D]

    std::vector<layer_weights> layers;

    // Hybrid KV cache (head-major: [n_kv, cells, row_bytes]):
    // SWA layers use kv_fmt::f16 with ring_cells; Global layers use global_kv_fmt with n_ctx cells.
    kv_fmt                   global_kv_fmt = kv_fmt::f16;
    std::vector<uint8_t *>   k_cache;
    std::vector<uint8_t *>   v_cache;
    std::vector<int32_t>     kv_cells;
    std::vector<int32_t>     kv_row_b;
    std::vector<bool>        kv_ring;
    size_t                   kv_bytes = 0;

    // Activation & work buffers (sized for prefill_chunk and k_max_b = 16)
    int32_t   prefill_chunk = k_def_prefill_chunk;
    float *   x         = nullptr; // [prefill_chunk, D]
    float *   xn        = nullptr; // [prefill_chunk, D]
    uint8_t * q8_a      = nullptr; // [prefill_chunk, q8a_row_bytes(D)]
    float *   qkvg      = nullptr; // [prefill_chunk, (2*n_q + 2*n_kv)*hd]
    float *   q_prep    = nullptr; // [prefill_chunk, n_q * hd]
    float *   attn_o    = nullptr; // [prefill_chunk, n_q * hd]
    uint8_t * q8_o      = nullptr; // [k_max_b, q8a_row_bytes(n_q * hd)]
    float *   attn_part = nullptr; // [k_max_b, n_q, k_attn_splits_glob, hd + 2]
    float *   part_a    = nullptr; // [prefill_chunk, D]
    float *   part_f    = nullptr; // [prefill_chunk, D]
    float *   ffn_g     = nullptr; // [prefill_chunk, n_ff]
    float *   ffn_u     = nullptr; // [prefill_chunk, n_ff]
    float *   ffn_h     = nullptr; // [prefill_chunk, n_ff]
    uint8_t * q8_f      = nullptr; // [k_max_b, q8a_row_bytes(n_ff)]
    float *   logits    = nullptr; // [k_max_b, vocab_n]
    uint16_t * w_f16    = nullptr; // prefill dequant weight buffer
    uint16_t * a_f16    = nullptr; // prefill FP16 activation buffer
    float *   a_scale   = nullptr; // [prefill_chunk] per-row FP16 scale
    float *   host_in   = nullptr; // [prefill_chunk, D] for host-embd or vision embed H2D upload

    // Graph-stable device scalars & token slots
    int32_t * d_tok_pf    = nullptr; // [prefill_chunk]
    int32_t * d_tokens    = nullptr; // [k_max_b + 1]
    int32_t * d_pos       = nullptr; // [1]
    int32_t * d_argmax_id = nullptr; // [k_max_b]
    float *   d_argmax_v  = nullptr; // [k_max_b]
    int32_t * d_final_id  = nullptr; // [k_max_b]

    // Pinned host staging
    int32_t * h_tokens    = nullptr; // [k_max_b + 1]
    int32_t * h_meta      = nullptr; // [4]
    int32_t * h_final_id  = nullptr; // [k_max_b]
    float *   h_embd_buf  = nullptr; // [prefill_chunk, D] pinned host staging for host_embd / vision

    p2p_card p2p;

    // Captured decode/verify graphs per batch size B in 1..k_max_b (index 0 unused)
    void * graphs[k_max_b + 1] = {}; // cudaGraphExec_t
};

// Optional pinned host-RAM token_embd table (0 GiB VRAM when --fnfl-host-embd is set)
struct host_embd_table {
    bool                 enabled   = false;
    qfmt                 fmt       = qfmt::unknown;
    int32_t              n_vocab   = 0;
    int32_t              n_embd    = 0;
    int32_t              row_bytes = 0;
    std::vector<uint8_t> data; // raw GGUF tensor bytes kept in host RAM
};

struct load_result {
    std::string model_name;
    std::string format_name;
    std::string chat_template;
    std::string chat_template_tool_use;
    int32_t     n_ctx         = 0;
    int32_t     swa_cells     = 0;
    int32_t     prefill_chunk = k_def_prefill_chunk;
    kv_fmt      global_kv_fmt = kv_fmt::f16;
    uint64_t    total_params  = 0;
    uint64_t    file_bytes    = 0;
    bool        host_embd     = false;
    int32_t     draft_card    = 0; // card chosen for DFlash-2 (highest free VRAM)
    uint8_t     model_fp[32]  = {};
};

// Implemented in muse_glimmer_loader.cpp
bool load_model(const std::string & model_path,
                const std::vector<fnfl_lora_adapter> & lora_adapters,
                const std::vector<int32_t> & devices,
                int32_t n_ctx,
                int32_t prefill_chunk,
                kv_fmt global_kv,
                bool want_host_embd,
                hparams & hp,
                std::vector<card_ctx> & cards,
                host_embd_table & host_embd,
                load_result & lr,
                std::string & err);

void destroy_cards(std::vector<card_ctx> & cards);

// CPU dequantization of one host_embd row (used by --fnfl-host-embd and unit tests)
void host_embd_dequant_row(const host_embd_table & tab, int32_t tok, float * dst);

} // namespace fn::muse_glimmer
