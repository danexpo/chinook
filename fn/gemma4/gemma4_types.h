#pragma once

// Internal data types for the self-contained Gemma 4 engine (fn/gemma4/): general.architecture == "gemma4" (target)
// and "gemma4-assistant" (the optional MTP draft, -md). No ggml/llama headers (fn/tools/check-includes.py).
//
// Layout on two cards (TP=2, one card is TP=1 with every split below the whole):
//   attention   Q/K/V rows split by head (SWA 16Q/8KV -> 8Q/4KV, global 16Q/2KV -> 8Q/1KV a card), attn_output
//               columns split the same way (row-parallel), KV cache holds the card's KV heads only
//   shared MLP  gate/up rows split (n_ff 2112 -> 1056), ffn_down columns split (row-parallel)
//   MoE         expert-parallel: card c holds experts [c * n_exp / 2, (c + 1) * n_exp / 2) whole (any quant format,
//               no block split), the router is replicated (exact same selection on both cards)
//   reduction   one P2P all-reduce after attention ([B, D]) and ONE after the FFN ([B, 2D]: the MLP and MoE partials
//               packed side by side, since post_ffw_norm_1 / _2 are nonlinear and need each sum whole)
//   vocab       the tied token_embd / output split by vocab rows; the embedding lookup writes the owned rows and the
//               all-reduce completes them (no second copy of the 262144 x 2816 table)

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct fnfl_lora_adapter;

namespace fn::gemma4 {

enum class qfmt : int32_t {
    unknown = -1,
    f32     = 0,
    f16     = 1,
    bf16    = 2,
    q4_0    = 3,
    q8_0    = 4,
    q4_k    = 5,
    q5_k    = 6,
    q6_k    = 7,
    iq4_nl  = 8,
    iq4_xs  = 9,
    iq3_s   = 10,
};

inline int32_t qfmt_block_elems(qfmt f) {
    switch (f) {
        case qfmt::f32:
        case qfmt::f16:
        case qfmt::bf16:   return 1;
        case qfmt::q4_0:
        case qfmt::q8_0:
        case qfmt::iq4_nl: return 32;
        case qfmt::q4_k:
        case qfmt::q5_k:
        case qfmt::q6_k:
        case qfmt::iq4_xs:
        case qfmt::iq3_s:  return 256;
        default:           return 0;
    }
}

inline int32_t qfmt_block_bytes(qfmt f) {
    switch (f) {
        case qfmt::f32:    return 4;
        case qfmt::f16:    return 2;
        case qfmt::bf16:   return 2;
        case qfmt::q4_0:   return 18;
        case qfmt::q8_0:   return 34;
        case qfmt::iq4_nl: return 18;
        case qfmt::q4_k:   return 144;
        case qfmt::q5_k:   return 176;
        case qfmt::q6_k:   return 210;
        case qfmt::iq4_xs: return 136;
        case qfmt::iq3_s:  return 110;
        default:           return 0;
    }
}

inline qfmt qfmt_from_name(const std::string & s) {
    if (s == "f32" || s == "F32") return qfmt::f32;
    if (s == "f16" || s == "F16") return qfmt::f16;
    if (s == "bf16" || s == "BF16") return qfmt::bf16;
    if (s == "q4_0" || s == "Q4_0") return qfmt::q4_0;
    if (s == "q8_0" || s == "Q8_0") return qfmt::q8_0;
    if (s == "q4_K" || s == "q4_k" || s == "Q4_K") return qfmt::q4_k;
    if (s == "q5_K" || s == "q5_k" || s == "Q5_K") return qfmt::q5_k;
    if (s == "q6_K" || s == "q6_k" || s == "Q6_K") return qfmt::q6_k;
    if (s == "iq4_nl" || s == "IQ4_NL") return qfmt::iq4_nl;
    if (s == "iq4_xs" || s == "IQ4_XS") return qfmt::iq4_xs;
    if (s == "iq3_s" || s == "IQ3_S") return qfmt::iq3_s;
    return qfmt::unknown;
}

inline const char * qfmt_name(qfmt f) {
    switch (f) {
        case qfmt::f32:    return "F32";
        case qfmt::f16:    return "F16";
        case qfmt::bf16:   return "BF16";
        case qfmt::q4_0:   return "Q4_0";
        case qfmt::q8_0:   return "Q8_0";
        case qfmt::q4_k:   return "Q4_K";
        case qfmt::q5_k:   return "Q5_K";
        case qfmt::q6_k:   return "Q6_K";
        case qfmt::iq4_nl: return "IQ4_NL";
        case qfmt::iq4_xs: return "IQ4_XS";
        case qfmt::iq3_s:  return "IQ3_S";
        default:           return "UNKNOWN";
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

// Q8_1-style activation block of the decode GEMVs: F32 scale and F32 d * sum(qs), so no activation magnitude can
// overflow the block header (Gemma 4's MoE down inputs exceed the F16 range of a half-precision sum)
struct q8a_blk {
    float  d;
    float  s;
    int8_t qs[32];
};
static_assert(sizeof(q8a_blk) == 40, "q8a_blk size");

inline size_t q8a_row_bytes(int32_t k) {
    return static_cast<size_t>(k / 32) * sizeof(q8a_blk);
}

constexpr int32_t k_max_layers  = 128;
constexpr int32_t k_max_b       = 8;    // decode / verify rows: 1 + drafts (fnfl_step_result returns <= 8 tokens)
constexpr int32_t k_max_embd    = 8192; // embedding_length (the fused all-reduce rows: 256 threads x 8 float4)
constexpr int32_t k_max_spec_d  = 4;    // the assistant's (MTP) chained drafts; lookup bursts go to k_max_b - 1
constexpr int32_t k_prefill_chunk = 512; // prefill rows a chunk
constexpr int32_t k_moe_tb      = 8;    // tokens a MoE tile in prefill
constexpr int32_t k_top_k_max   = 16;   // routed experts a token (Gemma 4: 8)
constexpr int32_t k_ar_blocks   = 32;   // all-reduce blocks (fixed: their seq counters pair block i with block i)
constexpr int32_t k_attn_splits_swa  = 8;
constexpr int32_t k_attn_splits_glob = 64;

// Target hyperparameters (gemma4.*)
struct hparams {
    int32_t n_vocab        = 262144;
    int32_t n_ctx_train    = 262144;
    int32_t n_layer        = 30;
    int32_t n_embd         = 2816;
    int32_t n_head         = 16;
    int32_t hd_full        = 512;
    int32_t hd_swa         = 256;
    int32_t n_rot_full     = 512;
    int32_t n_rot_swa      = 256;
    float   freq_base      = 1000000.0f;
    float   freq_base_swa  = 10000.0f;
    float   rms_eps        = 1e-6f;
    int32_t n_swa          = 1024;
    int32_t n_expert       = 0;
    int32_t n_expert_used  = 0;
    int32_t n_ff_exp       = 0;
    float   softcap        = 0.0f;
    int32_t n_kv_shared    = 0; // the last n layers read an earlier layer's KV
    int32_t n_head_kv[k_max_layers] = {};
    int32_t n_ff[k_max_layers]      = {};
    bool    is_swa[k_max_layers]    = {};

    int32_t hd(int32_t il) const { return is_swa[il] ? hd_swa : hd_full; }
    int32_t n_rot(int32_t il) const { return is_swa[il] ? n_rot_swa : n_rot_full; }
    float   fbase(int32_t il) const { return is_swa[il] ? freq_base_swa : freq_base; }
    int32_t kv_from_start() const { return n_layer - n_kv_shared; }
    bool    has_kv(int32_t il) const { return il < kv_from_start(); }
    // gemma4.cpp: a shared layer reads the KV of the last layer with own KV and the same attention type
    int32_t kv_source(int32_t il) const {
        return has_kv(il) ? il : kv_from_start() - (is_swa[il] ? 2 : 1);
    }
};

// Assistant (gemma4-assistant.*): a Q-only decoder over the target's KV (SWA layers read target layer n_layer - 2,
// global layers n_layer - 1), pre/post projections between the target width and its own
struct ahparams {
    bool    present        = false;
    int32_t n_layer        = 0;
    int32_t n_embd         = 1024;
    int32_t n_embd_out     = 2816; // the target's D
    int32_t n_head         = 16;
    int32_t hd_full        = 512;
    int32_t hd_swa         = 256;
    int32_t n_rot_full     = 512;
    int32_t n_rot_swa      = 256;
    float   freq_base      = 1000000.0f;
    float   freq_base_swa  = 10000.0f;
    float   rms_eps        = 1e-6f;
    int32_t n_head_kv[k_max_layers] = {};
    int32_t n_ff[k_max_layers]      = {};
    bool    is_swa[k_max_layers]    = {};

    int32_t hd(int32_t il) const { return is_swa[il] ? hd_swa : hd_full; }
    int32_t n_rot(int32_t il) const { return is_swa[il] ? n_rot_swa : n_rot_full; }
    float   fbase(int32_t il) const { return is_swa[il] ? freq_base_swa : freq_base; }
};

// Device matrix [rows, cols] row-major in native GGUF blocks
struct qmat {
    const uint8_t * data      = nullptr;
    qfmt            fmt       = qfmt::unknown;
    int32_t         rows      = 0; // output dim (ne[1])
    int32_t         cols      = 0; // input dim (ne[0])
    int32_t         row_bytes = 0;
};

// The card's routed experts' gate and up rows: expert l's gate row r at gate + l * exp_stride + r * row_bytes (the
// merged ffn_gate_up_exps: up = gate + n_ff_exp rows, the same stride)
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
    bool    is_swa   = true;
    bool    has_kv   = true;
    bool    has_v    = false;  // attn_v present (else V = K raw, before k_norm and RoPE)
    bool    is_moe   = false;
    int32_t kv_cache = -1;     // the KV array this layer writes (has_kv) or reads (shared)
    int32_t hd       = 256;
    int32_t n_q      = 0;      // the card's Q heads
    int32_t n_kv     = 0;      // the card's KV heads
    int32_t n_ff     = 0;      // the card's shared-MLP rows

    const float * attn_norm      = nullptr;
    const float * q_norm         = nullptr;
    const float * k_norm         = nullptr;
    const float * post_attn_norm = nullptr;
    const float * rope_freqs     = nullptr; // global layers
    qmat          wq, wk, wv;              // rows: n_q * hd, n_kv * hd, n_kv * hd
    bool          qkv_merged = false;       // wq.data .. covers q|k|v rows contiguously (one GEMV)
    qmat          wqkv;
    qmat          wo;                       // [D, n_q * hd] columns of the card

    const float * ffn_norm       = nullptr;
    qmat          ffn_gate, ffn_up;         // [n_ff_card, D]
    qmat          ffn_down;                 // [D, n_ff_card]
    const float * post_ffw_norm  = nullptr;

    // MoE (is_moe)
    qmat          gate_inp;                 // [n_expert, D] (F32 in Gemma 4, replicated)
    const float * gate_inp_s     = nullptr; // [D]
    const float * pre_ffw_norm_2 = nullptr;
    const float * post_ffw_norm_1 = nullptr;
    const float * post_ffw_norm_2 = nullptr;
    moe_gu        exp_gu;
    moe_down      exp_down;
    const float * down_exps_s    = nullptr; // [n_expert], the global expert's output scale (1 when absent)
    const float * out_scale      = nullptr; // layer_output_scale [1] or nullptr
};

struct alayer_weights {
    bool    is_swa = true;
    int32_t hd     = 256;
    int32_t n_q    = 0;
    int32_t n_kv   = 0;
    int32_t n_ff   = 0;
    int32_t kv_src = -1; // target KV array read
    const float * attn_norm      = nullptr;
    const float * q_norm         = nullptr;
    const float * post_attn_norm = nullptr;
    const float * rope_freqs     = nullptr;
    qmat          wq, wo;
    const float * ffn_norm       = nullptr;
    qmat          ffn_gate, ffn_up, ffn_down;
    const float * post_ffw_norm  = nullptr;
    const float * out_scale      = nullptr;
};

struct assistant_weights {
    bool          present     = false;
    qmat          pre_proj;          // [D_a, 2 * D] replicated
    qmat          post_proj;         // [D, D_a] replicated
    const float * output_norm = nullptr;
    qmat          lm_head;           // the assistant's token_embd rows [vocab_off, +vocab_n) of the card
    std::vector<alayer_weights> layers;
};

// P2P exchange between the 2 cards: k_ar_blocks channels pair block i with the peer's block i; channel k_ar_blocks
// is the argmax exchange (one block)
struct p2p_card {
    float *    send_buf    = nullptr; // 2 ping-pong slots of slot_stride floats
    float *    peer_buf    = nullptr; // the peer's send_buf (P2P readable)
    uint32_t * flag_loc    = nullptr; // [k_ar_blocks + 1][2] ready/done seqs, 16-word stride (uncached on HIP)
    uint32_t * flag_rem    = nullptr; // the peer's
    uint32_t * seq_dev     = nullptr; // [k_ar_blocks + 1] seq counters (device-side: graph replay safe)
    float *    xbuf        = nullptr; // argmax exchange slots [2][16] (val, id) pairs
    float *    peer_xbuf   = nullptr;
    int64_t    slot_stride = 0;
    bool       host_mem    = false;   // send_buf / flag_loc / xbuf in mapped pinned host memory (no P2P)
};

constexpr int32_t k_flag_stride = 16; // words between flag pairs (64 B)

struct card_ctx {
    int32_t device   = 0;
    int32_t card_idx = 0;
    int32_t n_cards  = 1;

    uint8_t * weight_slab  = nullptr;
    size_t    weight_bytes = 0;
    uint32_t * grid_iq3s   = nullptr; // 512 words

    qmat          lm_head;          // tied token_embd (or output) rows [vocab_off, vocab_off + vocab_n)
    qmat          tok_embd;         // the embedding lookup's rows (== lm_head when tied)
    const float * output_norm = nullptr;
    int32_t       vocab_off   = 0;
    int32_t       vocab_n     = 0;
    int32_t       exp_off     = 0;  // first local expert
    int32_t       exp_n       = 0;  // local experts

    std::vector<layer_weights> layers;
    assistant_weights          asst;

    // KV caches (FP16), one array per KV-owning layer: [n_kv][cells][hd] head-major; SWA arrays are rings of
    // swa_cells (position p at cell p % swa_cells), global arrays hold n_ctx cells
    std::vector<uint16_t *> k_cache, v_cache;
    std::vector<int32_t>    kv_cells;
    std::vector<int32_t>    kv_hd, kv_nkv;
    std::vector<bool>       kv_ring;

    // activations (mr = k_prefill_chunk rows)
    float *   x       = nullptr; // [mr, D] residual stream
    float *   xn_a    = nullptr; // [mr, D] attn_norm output (prefill GEMM input)
    float *   xn_m    = nullptr; // [mr, D] ffn_norm output
    float *   xn_e    = nullptr; // [mr, D] pre_ffw_norm_2 output (unused in decode)
    float *   r_in    = nullptr; // [mr, D] router input (rms(x) / sqrt(D) * gate_inp_s)
    uint8_t * q8_a    = nullptr; // [mr] q8 rows of xn_a
    uint8_t * q8_m    = nullptr; // [mr] of xn_m
    uint8_t * q8_e    = nullptr; // [mr] of xn_e
    float *   h_out   = nullptr; // [mr, D] post-output_norm hidden (h_nextn rows)
    uint8_t * q8_h    = nullptr; // [mr] q8 rows of h_out (LM head)
    float *   qkv     = nullptr; // [mr, qkv_max]
    float *   q_rope  = nullptr; // [mr, n_q_max * hd_max]
    float *   attn_o  = nullptr; // [mr, n_q_max * hd_max]
    uint8_t * q8_o    = nullptr; // [mr] q8 rows of attn_o
    float *   attn_part = nullptr; // [k_max_b * n_q_max * splits * (hd_max + 2)]
    float *   part_a  = nullptr; // [mr, D] attention partial
    float *   part_f  = nullptr; // [mr, D] MLP partial
    float *   gu      = nullptr; // [mr, 2 * n_ff_max] gate|up (prefill) / h (decode)
    float *   mlp_h   = nullptr; // [mr, n_ff_max]
    uint8_t * q8_f    = nullptr; // [mr] q8 rows of mlp_h
    float *   rlogits = nullptr; // [mr, n_expert]
    int32_t * sel_e   = nullptr; // [mr * top_k]
    float *   sel_w   = nullptr; // [mr * top_k]
    int32_t * tiles   = nullptr; // [max_tiles][2 + 2 * k_moe_tb] (e_local, n, tok[], slot[]), [0] of tiles_n
    int32_t * tiles_n = nullptr; // [1]
    int32_t   max_tiles = 0;
    int32_t * moe_exp_cnt  = nullptr; // [exp_n + 1] grouped-MoE per-expert token counts (+ cold tile count)
    int32_t * moe_exp_off  = nullptr; // [exp_n] grouped-MoE offsets in grp_tok/grp_slot
    int32_t * moe_grp_tok  = nullptr; // [mr * top_k] token indices sorted by hot local expert
    int32_t * moe_grp_slot = nullptr; // [mr * top_k] pair slot indices sorted by hot local expert
    uint8_t * moe_hq  = nullptr; // [max_tiles][k_moe_tb][n_ff_exp] q8
    float *   moe_y   = nullptr; // [mr * top_k, D] the pairs' weighted down outputs
    float *   logits  = nullptr; // [k_max_b, vocab_n]
    uint16_t * w_f16  = nullptr; // prefill dequant [max dense rows * cols]
    uint16_t * a_f16  = nullptr; // prefill activations [mr * max_k]
    float *   a_scale = nullptr; // [mr] per-row activation scales of the prefill GEMM
    int32_t * d_tok_pf = nullptr; // [mr] prefill tokens

    // assistant scratch (B = 1)
    float *   a_x     = nullptr; // [D_a]
    float *   a_eh    = nullptr; // [2 * D] [embedding | h]
    uint8_t * a_q8    = nullptr; // q8 of the widest input (2 * D)
    float *   a_xn    = nullptr; // [D_a]
    float *   a_q     = nullptr; // [n_q * hd_max]
    float *   a_qr    = nullptr; // [n_q * hd_max] roped
    float *   a_o     = nullptr; // [n_q * hd_max]
    float *   a_part  = nullptr; // [D_a] (and [D] for the embedding)
    float *   a_ff    = nullptr; // [n_ff_a]
    float *   a_h     = nullptr; // [D] h input of the next draft (post_proj output)
    float *   a_logits = nullptr; // [vocab_n]

    // decode step metadata (device) and pinned host staging
    int32_t * d_tokens  = nullptr; // [k_max_b] target rows' tokens (drafts written by the assistant chain)
    int32_t * d_pos     = nullptr; // [1] the step's first position
    int32_t * d_hrow    = nullptr; // [1] the h_out row that feeds the first draft
    int32_t * d_argmax_id = nullptr; // [k_max_b]
    float *   d_argmax_v  = nullptr; // [k_max_b]
    int32_t * d_final_id  = nullptr; // [k_max_b] the target rows' argmax over both cards (argmax_exchange)
    int32_t * h_tokens    = nullptr; // pinned [k_max_b]
    int32_t * h_meta      = nullptr; // pinned [4]: pos, hrow
    int32_t * h_argmax_id = nullptr; // pinned [k_max_b]
    float *   h_argmax_v  = nullptr;
    int32_t * h_drafts    = nullptr; // pinned [k_max_b]
    int32_t * h_moe_cnt   = nullptr; // pinned [exp_n + 1]
    int32_t * h_moe_off   = nullptr; // pinned [exp_n]

    p2p_card p2p;

    void * stream   = nullptr;
    void * blas     = nullptr;
    void * ev_route = nullptr;
    void * graph_target[k_max_b + 1] = {};
    // the chained assistant drafts + verify, one graph a draft depth d = 1 .. spec_d (index d; only spec_d is
    // captured unless the adaptive depth is on)
    void * graph_spec[k_max_spec_d + 1] = {};
};

struct load_result {
    uint64_t total_params = 0;
    uint64_t file_bytes   = 0;
    int32_t  swa_cells    = 0;
    int32_t  n_ctx        = 0; // the KV cells of a global layer (the launch's n_ctx, or the training context)
};

bool load_weights(const std::string & model_path, const std::string & draft_path, int32_t n_cards,
                  const int32_t * devices, int32_t n_ctx, int32_t swa_slack, hparams & hp, ahparams & ahp,
                  std::vector<card_ctx> & cards, load_result & lr, std::string & err,
                  const std::vector<fnfl_lora_adapter> * lora_adapters = nullptr);

void free_card(card_ctx & c);

} // namespace fn::gemma4
