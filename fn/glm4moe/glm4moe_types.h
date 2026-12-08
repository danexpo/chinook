#pragma once

// Internal data types of the self-contained GLM-4.5 / 4.6 / 4.7 MoE engine (fn/glm4moe/): general.architecture ==
// "glm4moe" (GLM-4.5, GLM-4.5-Air, GLM-4.6, GLM-4.7). No ggml/llama headers (fn/tools/check-includes.py).
//
// The forward pass (llama.cpp src/models/glm4-moe.cpp, master 12-02):
//   x = token_embd[tok]
//   per trunk layer il < n_layer (= block_count - nextn_predict_layers; the bundled NextN/MTP block is not loaded):
//     h   = rms(x) * attn_norm
//     q,k,v = Wq h + bq, Wk h + bk, Wv h + bv           (biases optional)
//     q,k = per-head rms(q) * attn_q_norm, rms(k) * attn_k_norm   (optional: GLM-4.5 355B / 4.6 / 4.7)
//     q,k = NeoX RoPE over the first rope.dimension_count dims of each head (GLM: 64 of 128), the rest pass through
//     a   = softmax(q k^T / sqrt(head_dim)) v (GQA, causal)
//     x   = x + Wo a
//     h   = rms(x) * post_attention_norm
//     il < leading_dense_block_count:  f = down(silu(gate h) * (up h))
//     else:  p = sigmoid(router h); top-k by p + exp_probs_b; w = p[sel] (/ sum, x expert_weights_scale)
//            f = sum_k w_k down_k(silu(gate_k h) * (up_k h)) + shexp_down(silu(shexp_gate h) * (shexp_up h))
//     x   = x + f
//   logits = output(rms(x) * output_norm)
//
// Layout on two cards (TP=2; one card is TP=1 with every split below the whole):
//   attention   Q/K/V rows (and biases) split by head, attn_output columns split the same way (row-parallel); the KV
//               cache holds the card's KV heads only
//   dense FFN   gate/up rows split, ffn_down columns split at the same point (row-parallel). The split point is the
//               half aligned down to ffn_down's quant block (so a K-quant ffn_down of n_ff % 512 != 0 splits unevenly)
//   shared exp  the same row/column split as the dense FFN
//   routed MoE  expert-parallel: card c holds experts [c * n_exp / 2, (c + 1) * n_exp / 2) whole (any format), the
//               router and exp_probs_b are replicated (both cards pick bit-identical experts)
//   reduction   one all-reduce after attention and one after the FFN ([B, D]: shared/dense partial + the card's routed
//               pairs summed locally, then exchanged); P2P when the cards can reach each other, else through mapped
//               pinned host memory (the same kernels: only the buffers' home differs)
//   vocab       token_embd and output split by vocab rows; the lookup writes the owned rows and the all-reduce
//               completes them

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::glm4moe {

enum class qfmt : int32_t {
    unknown = -1,
    f32     = 0,
    f16     = 1,
    bf16    = 2,
    q4_0    = 3,
    q5_0    = 4,
    q8_0    = 5,
    q2_0    = 6,
    q4_k    = 7,
    q5_k    = 8,
    q6_k    = 9,
    iq4_nl  = 10,
    iq4_xs  = 11,
    iq3_s   = 12,
    iq3_xxs = 13,
    iq2_s   = 14,
    iq2_xs  = 15,
    iq2_xxs = 16,
};

inline int32_t qfmt_block_elems(qfmt f) {
    switch (f) {
        case qfmt::f32:
        case qfmt::f16:
        case qfmt::bf16:    return 1;
        case qfmt::q4_0:
        case qfmt::q5_0:
        case qfmt::q8_0:
        case qfmt::iq4_nl:  return 32;
        case qfmt::q2_0:    return 64;
        case qfmt::q4_k:
        case qfmt::q5_k:
        case qfmt::q6_k:
        case qfmt::iq4_xs:
        case qfmt::iq3_s:
        case qfmt::iq3_xxs:
        case qfmt::iq2_s:
        case qfmt::iq2_xs:
        case qfmt::iq2_xxs: return 256;
        default:            return 0;
    }
}

inline int32_t qfmt_block_bytes(qfmt f) {
    switch (f) {
        case qfmt::f32:     return 4;
        case qfmt::f16:     return 2;
        case qfmt::bf16:    return 2;
        case qfmt::q4_0:    return 18;
        case qfmt::q5_0:    return 22;
        case qfmt::q8_0:    return 34;
        case qfmt::q2_0:    return 18;
        case qfmt::iq4_nl:  return 18;
        case qfmt::q4_k:    return 144;
        case qfmt::q5_k:    return 176;
        case qfmt::q6_k:    return 210;
        case qfmt::iq4_xs:  return 136;
        case qfmt::iq3_s:   return 110;
        case qfmt::iq3_xxs: return 98;
        case qfmt::iq2_s:   return 82;
        case qfmt::iq2_xs:  return 74;
        case qfmt::iq2_xxs: return 66;
        default:            return 0;
    }
}

// ggml_type_name spellings (fnfl_gguf_tensor::type_name)
inline qfmt qfmt_from_name(const std::string & s) {
    if (s == "f32" || s == "F32") return qfmt::f32;
    if (s == "f16" || s == "F16") return qfmt::f16;
    if (s == "bf16" || s == "BF16") return qfmt::bf16;
    if (s == "q4_0" || s == "Q4_0") return qfmt::q4_0;
    if (s == "q5_0" || s == "Q5_0") return qfmt::q5_0;
    if (s == "q8_0" || s == "Q8_0") return qfmt::q8_0;
    if (s == "q2_0" || s == "Q2_0") return qfmt::q2_0;
    if (s == "q4_K" || s == "q4_k" || s == "Q4_K") return qfmt::q4_k;
    if (s == "q5_K" || s == "q5_k" || s == "Q5_K") return qfmt::q5_k;
    if (s == "q6_K" || s == "q6_k" || s == "Q6_K") return qfmt::q6_k;
    if (s == "iq4_nl" || s == "IQ4_NL") return qfmt::iq4_nl;
    if (s == "iq4_xs" || s == "IQ4_XS") return qfmt::iq4_xs;
    if (s == "iq3_s" || s == "IQ3_S") return qfmt::iq3_s;
    if (s == "iq3_xxs" || s == "IQ3_XXS") return qfmt::iq3_xxs;
    if (s == "iq2_s" || s == "IQ2_S") return qfmt::iq2_s;
    if (s == "iq2_xs" || s == "IQ2_XS") return qfmt::iq2_xs;
    if (s == "iq2_xxs" || s == "IQ2_XXS") return qfmt::iq2_xxs;
    return qfmt::unknown;
}

inline const char * qfmt_name(qfmt f) {
    switch (f) {
        case qfmt::f32:     return "F32";
        case qfmt::f16:     return "F16";
        case qfmt::bf16:    return "BF16";
        case qfmt::q4_0:    return "Q4_0";
        case qfmt::q5_0:    return "Q5_0";
        case qfmt::q8_0:    return "Q8_0";
        case qfmt::q2_0:    return "Q2_0";
        case qfmt::q4_k:    return "Q4_K";
        case qfmt::q5_k:    return "Q5_K";
        case qfmt::q6_k:    return "Q6_K";
        case qfmt::iq4_nl:  return "IQ4_NL";
        case qfmt::iq4_xs:  return "IQ4_XS";
        case qfmt::iq3_s:   return "IQ3_S";
        case qfmt::iq3_xxs: return "IQ3_XXS";
        case qfmt::iq2_s:   return "IQ2_S";
        case qfmt::iq2_xs:  return "IQ2_XS";
        case qfmt::iq2_xxs: return "IQ2_XXS";
        default:            return "UNKNOWN";
    }
}

inline bool qfmt_is_float(qfmt f) {
    return f == qfmt::f32 || f == qfmt::f16 || f == qfmt::bf16;
}

inline int64_t qfmt_row_bytes(qfmt f, int64_t k) {
    const int32_t be = qfmt_block_elems(f);
    const int32_t bb = qfmt_block_bytes(f);
    return be > 0 ? (k / be) * bb : 0;
}

// Q8_1-style activation block of the decode GEMVs: F32 scale and F32 d * sum(qs) (no F16 overflow of the header)
struct q8a_blk {
    float  d;
    float  s;
    int8_t qs[32];
};
static_assert(sizeof(q8a_blk) == 40, "q8a_blk size");

inline size_t q8a_row_bytes(int32_t k) {
    return static_cast<size_t>(k / 32) * sizeof(q8a_blk);
}

constexpr int32_t k_max_layers    = 128;
constexpr int32_t k_max_b         = 8;    // decode / verify rows: 1 + lookup drafts (fnfl_step_result: <= 8 tokens)
constexpr int32_t k_max_embd      = 8192; // embedding_length (the fused all-reduce rows: 256 threads x 8 float4)
constexpr int32_t k_prefill_chunk = 512;  // prefill rows a chunk
constexpr int32_t k_moe_tb        = 8;    // tokens a MoE tile in prefill
// tokens a MoE tile in decode / verify (B > 2): 4, not 8. Wider decode tiles are mostly empty (B <= 8 rows over
// top_k of 128..256 experts: 1-2 tokens an expert), and NB = 8 tiles cost 8-row register sets (occupancy) for them
constexpr int32_t k_moe_tb_decode = 4;
constexpr int32_t k_top_k_max     = 16;   // routed experts a token (GLM: 8)
constexpr int32_t k_max_expert    = 256;  // routed experts (GLM-4.5-Air 128, GLM-4.5/4.6/4.7 160)
constexpr int32_t k_ar_blocks     = 32;   // all-reduce blocks (fixed: their seq counters pair block i with block i)
constexpr int32_t k_attn_splits   = 32;   // decode attention key splits

// The IQ grids of one card, packed in one device buffer of 32-bit words (each kernel stages its format's table into
// LDS): IQ3_S 512 x u32, IQ3_XXS 256 x u32, IQ2_XXS 256 x u64, IQ2_XS 512 x u64, IQ2_S 1024 x u64
constexpr int32_t k_grid_iq3s_off   = 0;
constexpr int32_t k_grid_iq3xxs_off = 512;
constexpr int32_t k_grid_iq2xxs_off = 768;
constexpr int32_t k_grid_iq2xs_off  = 1280;
constexpr int32_t k_grid_iq2s_off   = 2304;
constexpr int32_t k_grid_words      = 4352;

// Hyperparameters (glm4moe.*)
struct hparams {
    int32_t n_vocab         = 151552;
    int32_t n_ctx_train     = 131072;
    int32_t n_layer         = 46;   // trunk layers (block_count - nextn_predict_layers)
    int32_t n_layer_all     = 47;   // block_count
    int32_t n_nextn         = 1;    // nextn_predict_layers (bundled MTP blocks: not loaded)
    int32_t n_embd          = 4096;
    int32_t n_head          = 96;
    int32_t hd              = 128;  // attention.key_length (== value_length)
    int32_t n_rot           = 64;   // rope.dimension_count (NeoX over the first n_rot dims of a head)
    float   freq_base       = 1000000.0f;
    float   freq_scale      = 1.0f; // 1 / rope.scaling.factor (linear scaling only)
    float   rms_eps         = 1e-5f;
    int32_t n_expert        = 128;
    int32_t n_expert_used   = 8;
    int32_t n_expert_shared = 1;
    int32_t n_ff_exp        = 1408;
    int32_t n_dense_lead    = 1;    // leading_dense_block_count
    float   w_scale         = 1.0f; // expert_weights_scale (0 or 1: none)
    bool    w_norm          = true; // expert_weights_norm
    int32_t gating          = 2;    // expert_gating_func: 1 softmax, 2 sigmoid (glm4moe default)
    int32_t n_head_kv[k_max_layers] = {};
    int32_t n_ff[k_max_layers]      = {}; // dense feed_forward_length

    bool is_moe(int32_t il) const { return il >= n_dense_lead; }
};

// Device matrix [rows, cols] row-major in native GGUF blocks
struct qmat {
    const uint8_t * data      = nullptr;
    qfmt            fmt       = qfmt::unknown;
    int32_t         rows      = 0; // output dim (ne[1])
    int32_t         cols      = 0; // input dim (ne[0])
    int32_t         row_bytes = 0;
};

// The card's routed experts' gate and up rows: expert l's gate row r at gate + l * exp_stride + r * row_bytes
struct moe_gu {
    const uint8_t * gate       = nullptr;
    const uint8_t * up         = nullptr;
    size_t          exp_stride = 0;
    qfmt            fmt        = qfmt::unknown;
    int32_t         n_ff       = 0; // rows of gate (and of up)
    int32_t         cols       = 0;
    int32_t         row_bytes  = 0;
};

struct moe_down {
    const uint8_t * data       = nullptr;
    size_t          exp_stride = 0;
    qfmt            fmt        = qfmt::unknown;
    int32_t         rows       = 0; // D
    int32_t         cols       = 0; // n_ff_exp
    int32_t         row_bytes  = 0;
};

struct layer_weights {
    bool    is_moe     = false;
    int32_t n_q        = 0; // the card's Q heads
    int32_t n_kv       = 0; // the card's KV heads
    int32_t n_ff       = 0; // the card's dense-FFN or shared-expert rows (0: no shared expert)
    bool    qkv_merged = false;

    const float * attn_norm      = nullptr;
    const float * post_attn_norm = nullptr;
    const float * q_norm         = nullptr; // [hd] or nullptr
    const float * k_norm         = nullptr;
    const float * bq             = nullptr; // the card's [n_q * hd] slice or nullptr
    const float * bk             = nullptr; // [n_kv * hd]
    const float * bv             = nullptr;
    qmat          wq, wk, wv;               // rows: n_q * hd, n_kv * hd, n_kv * hd
    qmat          wqkv;                     // q | k | v rows packed (qkv_merged)
    qmat          wo;                       // [D, n_q * hd] columns of the card

    // the dense FFN (il < n_dense_lead) or the shared expert (MoE layers)
    qmat ffn_gate, ffn_up; // [n_ff, D]
    qmat ffn_down;         // [D, n_ff]

    // routed experts (is_moe)
    qmat          gate_inp;            // [n_expert, D] replicated
    const float * exp_probs_b = nullptr; // [n_expert] selection bias or nullptr
    moe_gu        exp_gu;
    moe_down      exp_down;
};

// The all-reduce exchange between the 2 cards: k_ar_blocks channels pair block i with the peer's block i; channel
// k_ar_blocks is the argmax exchange. Buffers live in device memory (P2P) or in mapped pinned host memory (fallback).
struct p2p_card {
    float *    send_buf    = nullptr; // 2 ping-pong slots of slot_stride floats
    float *    peer_buf    = nullptr; // the peer's send_buf
    uint32_t * flag_loc    = nullptr; // [k_ar_blocks + 1][k_flag_stride] ready/done seqs
    uint32_t * flag_rem    = nullptr; // the peer's
    uint32_t * seq_dev     = nullptr; // [k_ar_blocks + 1] seq counters (device-side: graph replay safe)
    float *    xbuf        = nullptr; // argmax exchange slots [2][16] (val, id) pairs
    float *    peer_xbuf   = nullptr;
    int64_t    slot_stride = 0;
    bool       host_mem    = false;   // send_buf / flag_loc / xbuf are mapped pinned host memory
};

constexpr int32_t k_flag_stride = 16; // words between flag pairs (64 B)

struct card_ctx {
    int32_t device   = 0;
    int32_t card_idx = 0;
    int32_t n_cards  = 1;

    uint8_t *  weight_slab  = nullptr;
    size_t     weight_bytes = 0;
    uint32_t * grid         = nullptr; // k_grid_words (the packed IQ tables)

    qmat          lm_head;          // output (or tied token_embd) rows [vocab_off, vocab_off + vocab_n)
    qmat          tok_embd;         // token_embd rows [vocab_off, vocab_off + vocab_n)
    const float * output_norm = nullptr;
    int32_t       vocab_off   = 0;
    int32_t       vocab_n     = 0;
    int32_t       exp_off     = 0;  // first local expert
    int32_t       exp_n       = 0;  // local experts

    std::vector<layer_weights> layers;

    // KV caches (FP16), one array per layer: [n_kv][n_ctx][hd] head-major
    std::vector<uint16_t *> k_cache, v_cache;
    int32_t                 kv_cells = 0;

    // activations (mr = k_prefill_chunk rows)
    float *    x         = nullptr; // [mr, D] residual stream
    float *    xn_a      = nullptr; // [mr, D] attn_norm output
    float *    xn_m      = nullptr; // [mr, D] post_attention_norm output (FFN / router input)
    uint8_t *  q8_a      = nullptr; // [mr] q8 rows of xn_a
    uint8_t *  q8_m      = nullptr; // [mr] q8 rows of xn_m
    float *    h_out     = nullptr; // [mr, D] post-output_norm hidden
    uint8_t *  q8_h      = nullptr; // [mr] q8 rows of h_out
    float *    qkv       = nullptr; // [mr, qkv_ld]
    float *    q_rope    = nullptr; // [mr, n_q * hd]
    float *    attn_o    = nullptr; // [mr, n_q * hd]
    uint8_t *  q8_o      = nullptr; // [k_max_b] q8 rows of attn_o
    float *    attn_part = nullptr; // [k_max_b * n_q * k_attn_splits * (hd + 2)]
    float *    part_a    = nullptr; // [mr, D] attention partial
    float *    part_f    = nullptr; // [mr, D] dense / shared-expert partial
    float *    gu        = nullptr; // [mr, 2 * n_ff_max] gate|up (prefill) / gate tmp (decode)
    float *    mlp_h     = nullptr; // [mr, n_ff_max]
    uint8_t *  q8_f      = nullptr; // [k_max_b] q8 rows of mlp_h
    float *    rlogits   = nullptr; // [mr, n_expert]
    int32_t *  sel_e     = nullptr; // [mr * top_k]
    float *    sel_w     = nullptr; // [mr * top_k]
    int32_t *  tiles        = nullptr; // [max_tiles][2 + 2 * k_moe_tb]
    int32_t *  tiles_n      = nullptr; // [1]
    int32_t    max_tiles    = 0;
    int32_t *  moe_exp_cnt  = nullptr; // [exp_n + 1]
    int32_t *  moe_exp_off  = nullptr; // [exp_n]
    int32_t *  moe_grp_tok  = nullptr; // [mr * top_k]
    int32_t *  moe_grp_slot = nullptr; // [mr * top_k]
    uint8_t *  moe_hq       = nullptr; // [max_tiles][k_moe_tb][n_ff_exp] q8
    float *    moe_y     = nullptr; // [mr * top_k, D] the pairs' weighted down outputs
    float *    logits    = nullptr; // [k_max_b, vocab_n]
    uint16_t * w_f16     = nullptr; // prefill dequant [max rows * cols]
    uint16_t * a_f16     = nullptr; // prefill activations [mr * max_k]
    float *    a_scale   = nullptr; // [mr]
    int32_t *  d_tok_pf  = nullptr; // [mr] prefill tokens

    // decode step metadata (device) and pinned host staging
    int32_t * d_tokens    = nullptr; // [k_max_b]
    int32_t * d_pos       = nullptr; // [1] the step's first position
    int32_t * d_argmax_id = nullptr; // [k_max_b]
    float *   d_argmax_v  = nullptr; // [k_max_b]
    int32_t * d_final_id  = nullptr; // [k_max_b] the rows' argmax over both cards
    int32_t * h_tokens    = nullptr; // pinned [k_max_b]
    int32_t * h_meta      = nullptr; // pinned [4]
    int32_t * h_argmax_id = nullptr; // pinned [k_max_b]
    int32_t * h_moe_cnt   = nullptr; // pinned [exp_n + 1]
    int32_t * h_moe_off   = nullptr; // pinned [exp_n]

    p2p_card p2p;

    void * stream   = nullptr;
    void * blas     = nullptr;
    void * ev_route = nullptr;
    void * graph_target[k_max_b + 1] = {};
};

struct load_result {
    uint64_t total_params = 0;
    uint64_t file_bytes   = 0;
    int32_t  n_ctx        = 0;
    bool     p2p_host     = false; // the all-reduce goes through pinned host memory (no peer access)
    int32_t  ffn_split    = 0;     // card 0's share of the dense FFN rows of layer 0 (report)
};

bool load_weights(const std::string & model_path, int32_t n_cards, const int32_t * devices, int32_t n_ctx,
                  hparams & hp, std::vector<card_ctx> & cards, load_result & lr, std::string & err);

void free_card(card_ctx & c);

} // namespace fn::glm4moe
