#pragma once

// Internal data types for the self-contained BailingMoE3 engine (fn/bailingmoe3/): general.architecture ==
// "bailingmoe3" (Ling-3.2-Air 124B-A5.5B and its family). No ggml/llama headers (fn/tools/check-includes.py).
//
// The model (llama.cpp src/models/bailingmoe3.cpp): a hybrid of KDA (Kimi Delta Attention: per-channel gated linear
// recurrence, layers with head_count_kv == 0) and MLA (multi-head latent attention, absorbed form: one compressed KV
// row of kv_lora_rank + n_rot values a token), leading dense SwiGLU blocks, then sigmoid-gated grouped top-k MoE
// (512 experts, 8 groups, 4 used, top-8, exp_probs_b selection bias, normalized, x expert_weights_scale) with one
// shared expert, per-layer SwiGLU clamps. The bundled NextN (MTP) block (the last nextn_predict_layers blocks) is not
// run: its tensors are skipped at load.
//
// Layout on two cards (TP=2; one card is TP=1 with every split below the whole):
//   KDA         heads split (32 -> 16 a card): q/k/v/f_a/g_a rows of the card's heads (packed into one GEMV when they
//               share a format, ssm_beta's rows too), the q/k/v conv1d channels, dt_bias, ssm_a; the recurrent state
//               [heads][128][128] and the conv window are the card's heads only; attn_output columns split
//               (row-parallel)
//   MLA         Q heads split (attn_q rows, attn_gate rows, attn_k_b / attn_v_b heads); attn_kv_a_mqa and
//               attn_kv_a_norm replicated, so every card writes the same compressed KV cache (FP16 [cells][576]);
//               attn_output columns split
//   dense FFN   gate/up rows split, ffn_down columns split
//   MoE         expert-parallel: card c holds experts [c * n_exp / 2, (c + 1) * n_exp / 2) whole; the router is
//               replicated (the same selection on both cards); the shared expert's rows split when its formats allow
//               the split, else whole on card 0
//   reduction   one P2P all-reduce after the mixer ([B, D]) and one after the FFN ([B, 2D]: the dense / shared partial
//               and the routed pairs packed side by side)
//   vocab       token_embd and output split by vocab rows (the embedding lookup writes the owned rows, the all-reduce
//               completes them)

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::bailingmoe3 {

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
    iq2_xxs = 11,
    iq2_xs  = 12,
    iq2_s   = 13,
    iq3_xxs = 14,
    q2_0    = 15,
};

inline int32_t qfmt_block_elems(qfmt f) {
    switch (f) {
        case qfmt::f32:
        case qfmt::f16:
        case qfmt::bf16:    return 1;
        case qfmt::q4_0:
        case qfmt::q8_0:
        case qfmt::iq4_nl:  return 32;
        case qfmt::q2_0:    return 64;
        case qfmt::q4_k:
        case qfmt::q5_k:
        case qfmt::q6_k:
        case qfmt::iq4_xs:
        case qfmt::iq3_s:
        case qfmt::iq2_xxs:
        case qfmt::iq2_xs:
        case qfmt::iq2_s:
        case qfmt::iq3_xxs: return 256;
        default:            return 0;
    }
}

inline int32_t qfmt_block_bytes(qfmt f) {
    switch (f) {
        case qfmt::f32:     return 4;
        case qfmt::f16:     return 2;
        case qfmt::bf16:    return 2;
        case qfmt::q4_0:    return 18;
        case qfmt::q8_0:    return 34;
        case qfmt::iq4_nl:  return 18;
        case qfmt::q2_0:    return 18;
        case qfmt::q4_k:    return 144;
        case qfmt::q5_k:    return 176;
        case qfmt::q6_k:    return 210;
        case qfmt::iq4_xs:  return 136;
        case qfmt::iq3_s:   return 110;
        case qfmt::iq2_xxs: return 66;
        case qfmt::iq2_xs:  return 74;
        case qfmt::iq2_s:   return 82;
        case qfmt::iq3_xxs: return 98;
        default:            return 0;
    }
}

// ggml_type_name spellings (fn/borrowed/gguf_tensors: fnfl_gguf_tensor::type_name), either case
inline qfmt qfmt_from_name(const std::string & s) {
    std::string l = s;
    for (char & ch : l) {
        ch = (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
    }
    if (l == "f32") return qfmt::f32;
    if (l == "f16") return qfmt::f16;
    if (l == "bf16") return qfmt::bf16;
    if (l == "q4_0") return qfmt::q4_0;
    if (l == "q8_0") return qfmt::q8_0;
    if (l == "q4_k") return qfmt::q4_k;
    if (l == "q5_k") return qfmt::q5_k;
    if (l == "q6_k") return qfmt::q6_k;
    if (l == "iq4_nl") return qfmt::iq4_nl;
    if (l == "iq4_xs") return qfmt::iq4_xs;
    if (l == "iq3_s") return qfmt::iq3_s;
    if (l == "iq2_xxs") return qfmt::iq2_xxs;
    if (l == "iq2_xs") return qfmt::iq2_xs;
    if (l == "iq2_s") return qfmt::iq2_s;
    if (l == "iq3_xxs") return qfmt::iq3_xxs;
    if (l == "q2_0") return qfmt::q2_0;
    return qfmt::unknown;
}

inline const char * qfmt_name(qfmt f) {
    switch (f) {
        case qfmt::f32:     return "F32";
        case qfmt::f16:     return "F16";
        case qfmt::bf16:    return "BF16";
        case qfmt::q4_0:    return "Q4_0";
        case qfmt::q8_0:    return "Q8_0";
        case qfmt::q4_k:    return "Q4_K";
        case qfmt::q5_k:    return "Q5_K";
        case qfmt::q6_k:    return "Q6_K";
        case qfmt::iq4_nl:  return "IQ4_NL";
        case qfmt::iq4_xs:  return "IQ4_XS";
        case qfmt::iq3_s:   return "IQ3_S";
        case qfmt::iq2_xxs: return "IQ2_XXS";
        case qfmt::iq2_xs:  return "IQ2_XS";
        case qfmt::iq2_s:   return "IQ2_S";
        case qfmt::iq3_xxs: return "IQ3_XXS";
        case qfmt::q2_0:    return "Q2_0";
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

// Q8_1-style activation block of the decode GEMVs (F32 scale, F32 d * sum(qs)): no activation magnitude overflows the
// block header
struct q8a_blk {
    float  d;
    float  s;
    int8_t qs[32];
};
static_assert(sizeof(q8a_blk) == 40, "q8a_blk size");

inline size_t q8a_row_bytes(int32_t k) {
    return static_cast<size_t>(k / 32) * sizeof(q8a_blk);
}

// The device IQ grid buffer (uint32 words): iq3s_grid (512 words), iq2xxs_grid (256 x u64), iq2xs_grid (512 x u64),
// iq2s_grid (1024 x u64), iq3xxs_grid (256 words); a kernel of one of these formats copies its table into LDS
constexpr int32_t k_grid_iq3s    = 0;
constexpr int32_t k_grid_iq2xxs  = 512;
constexpr int32_t k_grid_iq2xs   = 1024;
constexpr int32_t k_grid_iq2s    = 2048;
constexpr int32_t k_grid_iq3xxs  = 4096;
constexpr int32_t k_grid_words   = 4352;

constexpr int32_t k_max_layers    = 128;
constexpr int32_t k_max_b         = 8;    // decode / verify rows (fnfl_step_result returns <= 8 tokens)
constexpr int32_t k_max_embd      = 8192; // embedding_length (the fused all-reduce rows: 256 threads x 8 float4)
constexpr int32_t k_prefill_chunk = 512;  // prefill rows a chunk
constexpr int32_t k_moe_tb        = 8;    // tokens a MoE tile in prefill
// tokens a MoE tile in decode / verify (B > 2): 4, not 8. Wider decode tiles are mostly empty (B <= 8 rows over
// top_k of 128..256 experts: 1-2 tokens an expert), and NB = 8 tiles cost 8-row register sets (occupancy) for them
constexpr int32_t k_moe_tb_decode = 4;
constexpr int32_t k_top_k_max     = 16;   // routed experts a token (Ling: 8)
constexpr int32_t k_max_experts   = 512;  // the router kernel's lanes x 16
constexpr int32_t k_ar_blocks     = 32;   // all-reduce blocks (fixed: their seq counters pair block i with block i)
constexpr int32_t k_mla_splits    = 32;   // decode attention key splits
constexpr int32_t k_kda_hd        = 128;  // the KDA kernels' head size (kda.head_dim)
constexpr int32_t k_mla_lat       = 512;  // the MLA kernels' kv_lora_rank
constexpr int32_t k_mla_rot       = 64;   // the MLA kernels' rope.dimension_count
constexpr int32_t k_mla_row       = k_mla_lat + k_mla_rot; // a compressed KV cache row (FP16)

// Target hyperparameters (bailingmoe3.*)
struct hparams {
    int32_t n_vocab        = 157184;
    int32_t n_ctx_train    = 262144;
    int32_t n_layer        = 42; // the trunk: block_count - nextn_predict_layers
    int32_t n_layer_all    = 43;
    int32_t n_embd         = 2560;
    int32_t n_head         = 32;
    float   rms_eps        = 1e-6f;
    // KDA
    int32_t kda_hd         = 128;
    int32_t d_conv         = 4;
    float   gate_lb        = -5.0f;
    // MLA
    int32_t kv_lora        = 512;
    int32_t q_lora         = 0;
    int32_t n_rot          = 64;
    int32_t qk_head        = 192; // key_length_mla
    int32_t qk_nope        = 128;
    int32_t v_head         = 128; // value_length_mla
    float   freq_base      = 6000000.0f;
    float   freq_scale     = 1.0f;
    // FFN
    int32_t n_ff           = 6144;
    int32_t n_dense_lead   = 2;
    int32_t n_expert       = 512;
    int32_t n_expert_used  = 8;
    int32_t n_ff_exp       = 768;
    int32_t n_ff_shexp     = 768;
    int32_t n_group        = 8;
    int32_t n_group_used   = 4;
    float   w_scale        = 2.5f;
    bool    w_norm         = true;
    int32_t gating         = 2; // 1 softmax, 2 sigmoid
    bool    is_kda[k_max_layers]     = {};
    float   clamp_exp[k_max_layers]  = {};
    float   clamp_shexp[k_max_layers] = {};

    int32_t d_inner() const { return n_head * kda_hd; }
};

// Device matrix [rows, cols] row-major in native GGUF blocks
struct qmat {
    const uint8_t * data      = nullptr;
    qfmt            fmt       = qfmt::unknown;
    int32_t         rows      = 0; // output dim (ne[1])
    int32_t         cols      = 0; // input dim (ne[0])
    int32_t         row_bytes = 0;
};

// The card's routed experts' gate and up rows: expert l's gate row r at gate + l * gate_stride + r * gate_rb
struct moe_gu {
    const uint8_t * gate        = nullptr;
    const uint8_t * up          = nullptr;
    size_t          gate_stride = 0;
    size_t          up_stride   = 0;
    qfmt            gate_fmt    = qfmt::unknown;
    qfmt            up_fmt      = qfmt::unknown;
    int32_t         gate_rb     = 0;
    int32_t         up_rb       = 0;
    int32_t         n_ff        = 0; // rows of gate (and of up)
    int32_t         cols        = 0;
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
    bool is_kda = true;
    bool is_moe = false;

    const float * attn_norm = nullptr;
    const float * ffn_norm  = nullptr;

    // ---- KDA (the card's n_h heads, ch = n_h * kda_hd channels) ----
    int32_t n_h = 0;
    int32_t ch  = 0;
    // the input projections' output row: [q ch | k ch | v ch | f ch | g ch | beta n_h] (in_ld floats); merged: one
    // qmat over all of it, else the six matrices write their columns
    bool          in_merged = false;
    qmat          w_in;              // merged
    qmat          wq, wk, wv, wf, wg, wbeta;
    int32_t       in_ld     = 0;
    const float * conv_w    = nullptr; // [3 ch][d_conv] (q, then k, then v channels)
    const float * dt_bias   = nullptr; // [ch]
    const float * ssm_a     = nullptr; // [n_h]
    const float * ssm_norm  = nullptr; // [kda_hd]
    int32_t       kda_idx   = -1;      // the layer's slot in the recurrent state arrays

    // ---- MLA (the card's n_h Q heads) ----
    // input row: [q n_h * qk_head | gate n_h | kv_a kv_lora + n_rot] (mla_ld floats)
    bool          mla_merged = false;
    qmat          w_mla;             // merged
    qmat          wq_mla, wgate, wkv_a;
    int32_t       mla_ld     = 0;
    const float * kv_norm    = nullptr; // [kv_lora]
    qmat          wk_b;              // one head: [kv_lora rows, qk_nope cols]; heads wkb_hs bytes apart
    size_t        wkb_hs     = 0;
    qmat          wv_b;              // one head: [v_head rows, kv_lora cols]
    size_t        wvb_hs     = 0;
    int32_t       mla_idx    = -1;   // the layer's compressed KV cache

    qmat wo; // [D, n_h * (kda_hd | v_head)] the card's columns

    // ---- FFN ----
    int32_t n_ff = 0; // the card's dense rows (leading dense layers)
    qmat    ffn_gate, ffn_up, ffn_down;
    // MoE
    qmat          gate_inp;          // [n_expert, D] replicated
    const float * probs_b = nullptr; // [n_expert] exp_probs_b
    moe_gu        exp_gu;
    moe_down      exp_down;
    bool          sh_on   = false;   // this card computes (a part of) the shared expert
    int32_t       n_ff_sh = 0;       // its rows
    qmat          sh_gate, sh_up, sh_down;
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

    uint8_t *  weight_slab  = nullptr;
    size_t     weight_bytes = 0;
    uint32_t * grid         = nullptr; // k_grid_words

    qmat          lm_head;   // output (or the tied token_embd) rows [vocab_off, vocab_off + vocab_n)
    qmat          tok_embd;  // token_embd rows [vocab_off, vocab_off + vocab_n)
    const float * output_norm = nullptr;
    int32_t       vocab_off   = 0;
    int32_t       vocab_n     = 0;
    int32_t       exp_off     = 0; // first local expert
    int32_t       exp_n       = 0; // local experts
    int32_t       n_h         = 0; // the card's heads (KDA and MLA alike)

    std::vector<layer_weights> layers;

    // ---- recurrent (KDA) state, layer by layer in kda_idx order ----
    int32_t n_kda     = 0;
    float * kda_S     = nullptr; // [n_kda][n_h][hd (v row j)][hd (k col i)]
    float * kda_conv  = nullptr; // [n_kda][d_conv - 1][3 ch] the last d_conv - 1 raw inputs (oldest first)
    float * kda_prefill_ws = nullptr; // chunk-32 WY KDA prefill workspace
    float * ckpt_S    = nullptr; // the prompt checkpoint (same layout)
    float * ckpt_conv = nullptr;
    // the verify's records (B >= 2 rows): what a commit of n accepted rows replays
    float * rec_x     = nullptr; // [n_kda][k_max_b][3 ch] raw conv inputs
    float * rec_k     = nullptr; // [n_kda][k_max_b][ch] normalized k
    float * rec_v     = nullptr; // [n_kda][k_max_b][ch]
    float * rec_g     = nullptr; // [n_kda][k_max_b][ch] log decay
    float * rec_b     = nullptr; // [n_kda][k_max_b][n_h] beta
    int32_t * d_n_acc = nullptr; // [1] the rows a commit replays

    // ---- MLA compressed KV caches (FP16 [cells][k_mla_row]), replicated on the cards ----
    std::vector<uint16_t *> mla_cache;
    int32_t                 cells = 0;

    // ---- activations (mr = k_prefill_chunk rows) ----
    float *   x       = nullptr; // [mr, D] residual stream
    float *   xn      = nullptr; // [mr, D] attn_norm output
    uint8_t * q8_x    = nullptr; // [mr] q8 rows of xn
    float *   xm      = nullptr; // [mr, D] ffn_norm output
    uint8_t * q8_m    = nullptr; // [mr] q8 rows of xm
    float *   h_out   = nullptr; // [mr, D] output_norm rows
    uint8_t * q8_h    = nullptr; // [mr]
    float *   proj    = nullptr; // [mr, proj_ld] the mixer's input projections
    int32_t   proj_ld = 0;
    float *   conv_o  = nullptr; // [mr, 3 ch] KDA q|k|v after conv + SiLU (+ L2 for q, k)
    float *   gbuf    = nullptr; // [mr, ch] KDA log decay g
    float *   bbuf    = nullptr; // [mr, n_h] KDA beta
    float *   mix_o   = nullptr; // [mr, max(ch, n_h * 512)] KDA out / MLA latent out
    uint8_t * q8_o    = nullptr; // [mr] q8 rows of mix_o (wo, wv_b inputs)
    float *   q_att   = nullptr; // [mr, n_h * 576] MLA absorbed queries
    uint8_t * q8_q    = nullptr; // [mr] q8 of the q_nope heads [n_h][qk_nope]
    float *   mla_v   = nullptr; // [mr, n_h * v_head] MLA per-head values (after wv_b, gated)
    uint8_t * q8_v    = nullptr; // [mr]
    float *   attn_part = nullptr; // [k_max_b * n_h * k_mla_splits * (512 + 2)]
    float *   part_a  = nullptr; // [mr, D] mixer partial
    float *   part_f  = nullptr; // [mr, D] dense / shared FFN partial
    float *   gu      = nullptr; // [mr, 2 * n_ff_max] gate|up (prefill) / scratch (decode)
    float *   mlp_h   = nullptr; // [mr, n_ff_max]
    uint8_t * q8_f    = nullptr; // [mr] q8 rows of mlp_h
    float *   rlogits = nullptr; // [mr, n_expert]
    int32_t * sel_e   = nullptr; // [mr * top_k]
    float *   sel_w   = nullptr; // [mr * top_k]
    int32_t * tiles        = nullptr; // [max_tiles][2 + 2 * k_moe_tb]
    int32_t * tiles_n      = nullptr; // [1]
    int32_t   max_tiles    = 0;
    int32_t * moe_exp_cnt  = nullptr; // [exp_n + 1]
    int32_t * moe_exp_off  = nullptr; // [exp_n]
    int32_t * moe_grp_tok  = nullptr; // [mr * top_k]
    int32_t * moe_grp_slot = nullptr; // [mr * top_k]
    uint8_t * moe_hq       = nullptr; // [max_tiles][k_moe_tb][n_ff_exp] q8
    float *   moe_gf  = nullptr; // [max_tiles][k_moe_tb][n_ff_exp] gate scratch (gate / up formats differ)
    float *   moe_y   = nullptr; // [mr * top_k, D]
    float *   logits  = nullptr; // [k_max_b, vocab_n]
    uint16_t * w_f16  = nullptr; // prefill dequant
    size_t     w_f16_n = 0;
    uint16_t * a_f16  = nullptr; // prefill activations
    size_t     a_f16_n = 0;
    float *   a_scale = nullptr; // [mr]
    int32_t * d_tok_pf = nullptr; // [mr]

    // decode step metadata (device) and pinned host staging
    int32_t * d_tokens    = nullptr; // [k_max_b]
    int32_t * d_pos       = nullptr; // [1]
    int32_t * d_argmax_id = nullptr; // [k_max_b]
    float *   d_argmax_v  = nullptr; // [k_max_b]
    int32_t * d_final_id  = nullptr; // [k_max_b]
    int32_t * h_tokens    = nullptr; // pinned [k_max_b]
    int32_t * h_meta      = nullptr; // pinned [4]: pos, n_acc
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
    int32_t  n_kda        = 0;
    int32_t  n_mla        = 0;
    int32_t  nextn_skipped = 0;
};

bool load_weights(const std::string & model_path, int32_t n_cards, const int32_t * devices, int32_t n_ctx,
                  hparams & hp, std::vector<card_ctx> & cards, load_result & lr, std::string & err);

void free_card(card_ctx & c);

} // namespace fn::bailingmoe3
