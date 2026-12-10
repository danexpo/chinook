#pragma once

// Internal data types for the Qwen3.5 / Qwen3.6 MoE-hybrid engine (fn/qwen35moe/). No ggml/llama headers
// (fn/tools/check-includes.py).
//
// Layout on two cards (TP=2; one card is TP=1 with every split below the whole):
//   full attention  Q(+gate) / K / V rows split by head, attn_output columns split the same way (row-parallel)
//   GDN             Q/K groups and V heads split (V heads modulo-striped over the groups), ssm_out columns split
//   shared expert   gate/up rows split (n_ff_shexp / 2 a card), ffn_down_shexp columns split
//   routed experts  every expert on both cards, its FFN channels split: gate/up rows [c * n_ff_card, +n_ff_card),
//                   ffn_down_exps columns the same (so each card's top-k work is balanced whatever the routing);
//                   the router (+ the shared expert's gate row appended) is replicated, both cards select the same
//                   experts from the same (all-reduced, bit-identical) hidden state
//   reduction       one all-reduce after the attention/GDN block, one after the FFN (routed + shared partials)
//   vocab           token_embd split by columns (all-gathered), output split by vocab rows

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct fnfl_lora_adapter;

namespace fn::qwen35moe {

enum class qfmt : int32_t {
    unknown = -1,
    f32     = 0,
    f16     = 1,
    bf16    = 2,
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
    iq2_xxs = 14,
    iq2_xs  = 15,
    iq2_s   = 16,
    iq3_xxs = 17,
    iq3_s   = 18,
    iq4_nl  = 19,
    iq4_xs  = 20,
};

inline int32_t qfmt_block_elems(qfmt f) {
    switch (f) {
        case qfmt::f32:
        case qfmt::f16:
        case qfmt::bf16:    return 1;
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
        case qfmt::iq2_xxs:
        case qfmt::iq2_xs:
        case qfmt::iq2_s:
        case qfmt::iq3_xxs:
        case qfmt::iq3_s:
        case qfmt::iq4_xs:  return 256;
        default:            return 0;
    }
}

inline int32_t qfmt_block_bytes(qfmt f) {
    switch (f) {
        case qfmt::f32:     return 4;
        case qfmt::f16:     return 2;
        case qfmt::bf16:    return 2;
        case qfmt::q4_0:    return 18;
        case qfmt::q4_1:    return 20;
        case qfmt::q5_0:    return 22;
        case qfmt::q5_1:    return 24;
        case qfmt::q8_0:    return 34;
        case qfmt::q2_0:    return 18;
        case qfmt::q2_k:    return 84;
        case qfmt::q3_k:    return 110;
        case qfmt::q4_k:    return 144;
        case qfmt::q5_k:    return 176;
        case qfmt::q6_k:    return 210;
        case qfmt::iq2_xxs: return 66;
        case qfmt::iq2_xs:  return 74;
        case qfmt::iq2_s:   return 82;
        case qfmt::iq3_xxs: return 98;
        case qfmt::iq3_s:   return 110;
        case qfmt::iq4_nl:  return 18;
        case qfmt::iq4_xs:  return 136;
        default:            return 0;
    }
}

// ggml_type_name() spellings (gguf_tensors' type_name), upper case accepted too
inline qfmt qfmt_from_name(const std::string & s) {
    std::string l = s;
    for (auto & ch : l) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    if (l == "f32")     return qfmt::f32;
    if (l == "f16")     return qfmt::f16;
    if (l == "bf16")    return qfmt::bf16;
    if (l == "q4_0")    return qfmt::q4_0;
    if (l == "q4_1")    return qfmt::q4_1;
    if (l == "q5_0")    return qfmt::q5_0;
    if (l == "q5_1")    return qfmt::q5_1;
    if (l == "q8_0")    return qfmt::q8_0;
    if (l == "q2_0")    return qfmt::q2_0;
    if (l == "q2_k")    return qfmt::q2_k;
    if (l == "q3_k")    return qfmt::q3_k;
    if (l == "q4_k")    return qfmt::q4_k;
    if (l == "q5_k")    return qfmt::q5_k;
    if (l == "q6_k")    return qfmt::q6_k;
    if (l == "iq2_xxs") return qfmt::iq2_xxs;
    if (l == "iq2_xs")  return qfmt::iq2_xs;
    if (l == "iq2_s")   return qfmt::iq2_s;
    if (l == "iq3_xxs") return qfmt::iq3_xxs;
    if (l == "iq3_s")   return qfmt::iq3_s;
    if (l == "iq4_nl")  return qfmt::iq4_nl;
    if (l == "iq4_xs")  return qfmt::iq4_xs;
    return qfmt::unknown;
}

inline const char * qfmt_name(qfmt f) {
    switch (f) {
        case qfmt::f32:     return "F32";
        case qfmt::f16:     return "F16";
        case qfmt::bf16:    return "BF16";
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
        case qfmt::iq2_xxs: return "IQ2_XXS";
        case qfmt::iq2_xs:  return "IQ2_XS";
        case qfmt::iq2_s:   return "IQ2_S";
        case qfmt::iq3_xxs: return "IQ3_XXS";
        case qfmt::iq3_s:   return "IQ3_S";
        case qfmt::iq4_nl:  return "IQ4_NL";
        case qfmt::iq4_xs:  return "IQ4_XS";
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

// The IQ grid tables' device copy, one buffer a card (fn/kernels/experts/grids.h's tables, packed at load):
// iq2xxs u64[256] | iq2xs u64[512] | iq2s u64[1024] | iq3xxs u32[256] | iq3s u32[512]
constexpr int32_t k_grid_iq2xxs = 0;
constexpr int32_t k_grid_iq2xs  = k_grid_iq2xxs + 256 * 8;
constexpr int32_t k_grid_iq2s   = k_grid_iq2xs + 512 * 8;
constexpr int32_t k_grid_iq3xxs = k_grid_iq2s + 1024 * 8;
constexpr int32_t k_grid_iq3s   = k_grid_iq3xxs + 256 * 4;
constexpr int32_t k_grid_bytes  = k_grid_iq3s + 512 * 4;

// Dynamic hyperparameters loaded from GGUF (qwen35moe.*)
struct hparams {
    int32_t n_vocab         = 248320;
    int32_t n_ctx_train     = 262144;
    int32_t n_layer         = 40;     // target decoder layers (excludes the MTP blk.<n_layer>)
    int32_t n_nextn         = 0;      // 0 or 1 (bundled MTP block at blk.<n_layer>)
    int32_t n_embd          = 2048;   // D
    int32_t n_head          = 16;     // full-attention Q heads
    int32_t n_head_kv       = 2;      // full-attention KV heads
    int32_t head_dim        = 256;    // key_length == value_length
    int32_t n_rot           = 64;     // partial NeoX RoPE dims (text: the M-RoPE sections all see the same position)
    float   rope_freq_base  = 10000000.0f;
    float   rms_eps         = 1e-6f;
    int32_t full_attn_int   = 4;      // full attention every Nth layer (3, 7, 11, ...)
    // GDN (linear attention)
    int32_t ssm_d_conv      = 4;
    int32_t ssm_d_state     = 128;    // head_k_dim == head_v_dim
    int32_t ssm_n_group     = 16;     // total Q/K heads
    int32_t ssm_dt_rank     = 32;     // total V heads
    int32_t ssm_d_inner     = 4096;   // ssm_dt_rank * ssm_d_state
    // MoE
    int32_t n_expert        = 256;
    int32_t n_expert_used   = 8;
    int32_t n_ff_exp        = 512;    // routed expert intermediate dim
    int32_t n_ff_shexp      = 512;    // shared expert intermediate dim (0: no shared expert)
    bool    expert_norm     = true;   // renormalize the selected softmax weights (qwen35moe: always)
    float   expert_scale    = 1.0f;   // expert_weights_scale (1: none)
    std::vector<uint8_t> recurrent;   // per layer: 1 = GDN, 0 = full attention (from the GGUF or the interval)

    bool is_full_attn(int32_t il) const {
        if (il >= 0 && il < static_cast<int32_t>(recurrent.size())) return recurrent[static_cast<size_t>(il)] == 0;
        return ((il + 1) % full_attn_int) == 0;
    }
    int32_t n_full_layers() const {
        int32_t c = 0;
        for (int32_t i = 0; i < n_layer; ++i) if (is_full_attn(i)) ++c;
        return c;
    }
    int32_t n_gdn_layers() const {
        return n_layer - n_full_layers();
    }
};

// Device matrix [rows, cols] stored row-major in native GGUF blocks. grid: the card's IQ grid buffer (IQ formats).
struct qmat {
    const uint8_t * data      = nullptr;
    qfmt            fmt       = qfmt::unknown;
    int32_t         rows      = 0;   // output dim M (ne[1] in GGUF)
    int32_t         cols      = 0;   // input dim K (ne[0] in GGUF)
    int32_t         row_bytes = 0;   // bytes per row
    const uint8_t * grid      = nullptr;
};

// The routed experts of one projection on one card: n_expert matrices [rows, cols], expert e at data + e * stride
struct qexp {
    const uint8_t * data      = nullptr;
    qfmt            fmt       = qfmt::unknown;
    int32_t         n_expert  = 0;
    int32_t         rows      = 0;
    int32_t         cols      = 0;
    int32_t         row_bytes = 0;
    int64_t         stride    = 0;   // bytes per expert
    const uint8_t * grid      = nullptr;
};

// Per-layer weights resident on one card (card c of n_cards)
struct layer_weights {
    bool is_full = false;
    int32_t attn_idx = -1; // index into the KV cache layers (0..n_full-1, or n_full for MTP)
    int32_t gdn_idx  = -1; // index into the GDN state layers (0..n_gdn-1)

    const float * attn_norm      = nullptr; // [D]
    const float * post_attn_norm = nullptr; // [D]

    // Full attention (is_full)
    qmat          attn_q;                   // [n_head_card * 2 * head_dim, D] (Q | gate interleaved per head)
    qmat          attn_k;                   // [n_kv_card * head_dim, D]
    qmat          attn_v;                   // [n_kv_card * head_dim, D]
    qmat          attn_out;                 // [D, n_head_card * head_dim] (row-parallel)
    const float * attn_q_norm    = nullptr; // [head_dim]
    const float * attn_k_norm    = nullptr; // [head_dim]

    // GDN linear attention (!is_full)
    qmat          attn_qkv;                 // [conv_ch_card, D] (Q_card | K_card | V_card)
    qmat          attn_gate;                // [v_dim_card, D]
    qmat          ssm_alpha;                // [v_head_card, D]
    qmat          ssm_beta;                 // [v_head_card, D]
    const float * ssm_a          = nullptr; // [v_head_card]
    const float * ssm_dt_bias    = nullptr; // [v_head_card]
    const float * ssm_conv1d     = nullptr; // [conv_ch_card][d_conv]
    const float * ssm_norm       = nullptr; // [head_v_dim]
    qmat          ssm_out;                  // [D, v_dim_card] (row-parallel)

    // MoE FFN (all layers)
    qmat          router;                   // F32 [n_expert (+1: the shared expert's gate), D], replicated
    qexp          exp_gate;                 // [n_ff_card, D] x n_expert
    qexp          exp_up;                   // [n_ff_card, D] x n_expert
    qexp          exp_down;                 // [D, n_ff_card] x n_expert (row-parallel)
    bool          has_shexp      = false;
    qmat          sh_gate;                  // [n_ff_sh_card, D]
    qmat          sh_up;                    // [n_ff_sh_card, D]
    qmat          sh_down;                  // [D, n_ff_sh_card] (row-parallel)
};

// Bundled MTP draft layer weights (blk.<n_layer>) on one card
struct mtp_weights {
    bool          present          = false;
    const float * enorm            = nullptr; // [D]
    const float * hnorm            = nullptr; // [D]
    qmat          eh_proj;                    // [D, 2*D] (replicated)
    const float * shared_head_norm = nullptr; // [D]
    layer_weights block;                      // full attention + MoE FFN
};

// Maximum batch size of an MTP speculative verify (B = 1 + spec_d, spec_d <= 4)
constexpr int32_t k_max_b = 5;
// Maximum rows of ANY decode/verify step: MTP verify (<= k_max_b), a wide --fnfl-lookup copy burst or a DFlash2 block
// (B = 1 + n_draft). Bounded by fnfl_step_result::tokens[8]. Every per-row decode kernel is batch-invariant.
constexpr int32_t k_max_verify = 8;
static_assert(k_max_verify >= k_max_b, "k_max_verify must cover the MTP verify batch");
constexpr int32_t k_prefill_chunk = 512; // prefill chunk size (rows)
// Chunked WY GDN prefill workspace geometry (BT = 32, head_dim = 128):
// per (chunk, v_head): W[32,128] + U[32,128] + P[32,32] + eg[32] + wd[32] = 9280 floats
constexpr int32_t k_gdn_wy_bt          = 32;
constexpr int32_t k_gdn_wy_item_floats = k_gdn_wy_bt * 128 + k_gdn_wy_bt * 128 + k_gdn_wy_bt * k_gdn_wy_bt + 2 * k_gdn_wy_bt;

inline size_t gdn_prefill_ws_floats(int32_t max_rows, int32_t conv_ch, int32_t n_v_head) {
    const size_t conv_floats = static_cast<size_t>(max_rows) * static_cast<size_t>(conv_ch);
    const size_t n_chunks    = static_cast<size_t>((max_rows + k_gdn_wy_bt - 1) / k_gdn_wy_bt);
    const size_t wy_floats   = n_chunks * static_cast<size_t>(n_v_head) * static_cast<size_t>(k_gdn_wy_item_floats);
    return conv_floats + wy_floats;
}

// MoE limits and tile geometry: the pairs (token, routed expert) are grouped by expert into tiles of at most
// k_moe_nb tokens; a tile is int32 [e, n, tok[k_moe_nb], slot[k_moe_nb]] (slot = token * top_k + j)
constexpr int32_t k_max_expert = 1024;
constexpr int32_t k_max_top_k  = 16;
constexpr int32_t k_moe_nb     = 8;
// tile width cap of decode / verify passes (T <= k_max_verify): B = 5..8 rows over top_k of 256 experts give 1-2 tokens
// an expert, so 8-wide tiles are mostly empty slots and cost 8-row register sets; 4-wide tiles (an expert may take 2)
constexpr int32_t k_moe_nb_decode = 4;
constexpr int32_t k_tile_ints  = 2 + 2 * k_moe_nb;

// tokens a tile of a T-row pass holds (decode B: the smallest power of two >= B; prefill: k_moe_nb)
inline int32_t moe_nb_for(int32_t T) {
    return T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : k_moe_nb;
}
// decode / verify passes: capped at k_moe_nb_decode (a token's sums do not depend on the tile width)
inline int32_t moe_nb_decode(int32_t T) {
    const int32_t nb = moe_nb_for(T);
    return nb < k_moe_nb_decode ? nb : k_moe_nb_decode;
}
// an upper bound of the tiles of T rows (sum over experts of ceil(n_e / nb))
inline int32_t moe_max_tiles(int32_t T, int32_t top_k, int32_t n_expert, int32_t nb) {
    const int32_t pairs = T * top_k;
    const int32_t a     = pairs < n_expert ? pairs : n_expert;
    return (pairs + nb - 1) / nb + a;
}

// P2P exchange state between 2 cards (zero-copy direct peer reads/writes, or both cards' buffers in mapped pinned
// host memory when the GPUs cannot reach each other: the same kernels then exchange through host RAM)
struct p2p_card {
    float *    send_buf    = nullptr; // 4 slots [4 * slot_stride]: 0/1 multi-block all-reduce, 2/3 flag lane 0
    float *    peer_buf    = nullptr; // peer card's send_buf
    uint32_t * flag_loc    = nullptr; // local [ready_seq, done_seq] flags (uncached / coherent)
    uint32_t * flag_rem    = nullptr; // peer card's flags
    uint32_t * seq_dev     = nullptr; // device-side counters incremented by each exchange (graph safe)
    int32_t    slot_stride = 0;       // floats per ping-pong slot (k_prefill_chunk * D)
    bool       host_staged = false;   // send_buf / flag_loc are mapped pinned host memory
};

// Per-card GPU weights + scratch + KV/GDN state
struct card_ctx {
    int32_t device    = 0;
    int32_t card_idx  = 0;
    int32_t n_cards   = 1;

    // Single contiguous weight allocation on this card
    uint8_t * weight_slab  = nullptr;
    size_t    weight_bytes = 0;
    uint8_t * grid         = nullptr; // k_grid_bytes, the IQ grid tables

    // Embeddings + final norm + LM head
    qmat          tok_embd;                   // [n_vocab, D_card] (column-sharded)
    const float * output_norm = nullptr;      // [D]
    qmat          lm_head;                    // [vocab_n, D] (vocab-sharded)
    int32_t       vocab_off   = 0;
    int32_t       vocab_n     = 0;

    // Optional draft subset LM head (packed subset of lm_head rows for the MTP / DFlash2 drafts)
    qmat          draft_lm_head;
    int32_t *     draft_subset_ids = nullptr;
    int32_t       draft_subset_n   = 0;

    std::vector<layer_weights> layers;
    mtp_weights                mtp;

    // KV cache (FP16) for all full-attn layers + optional MTP layer: [n_kv_layers][n_ctx][n_kv_card][head_dim]
    uint16_t * k_cache = nullptr;
    uint16_t * v_cache = nullptr;
    int32_t    n_ctx   = 0;

    // GDN recurrent state (F32): S [n_gdn][v_head_card][d_state][d_state], conv [n_gdn][d_conv - 1][conv_ch_card]
    float * gdn_state = nullptr;
    float * gdn_conv  = nullptr;

    // Reversible speculative GDN records (B <= k_max_verify), committed by gdn_commit_all(n_accept)
    float * gdn_rec_k    = nullptr; // [n_gdn][k_max_verify][g_card * d_state]
    float * gdn_rec_v    = nullptr; // [n_gdn][k_max_verify][v_dim_card]
    float * gdn_rec_gb   = nullptr; // [n_gdn][k_max_verify][v_head_card * 2]
    float * gdn_rec_conv = nullptr; // [n_gdn][k_max_verify][conv_ch_card]

    // Activation scratch (rows: up to k_prefill_chunk)
    float *    x_buf      = nullptr; // [mr, D] residual stream
    float *    x_norm     = nullptr; // [mr, D]
    float *    h_nextn    = nullptr; // [k_max_verify, D] target post-output_norm rows (MTP seed)
    float *    mtp_x      = nullptr; // [k_max_verify, D]
    float *    mtp_eh     = nullptr; // [k_max_verify, 2*D]
    float *    q_full     = nullptr; // [mr, n_head_card * 2 * head_dim]
    float *    q_buf      = nullptr; // [mr, n_head_card * head_dim]
    float *    gate_buf   = nullptr; // [mr, n_head_card * head_dim]
    float *    k_tmp      = nullptr; // [mr, n_kv_card * head_dim]
    float *    v_tmp      = nullptr; // [mr, n_kv_card * head_dim]
    float *    attn_out   = nullptr; // [mr, max(n_head_card * head_dim, v_dim_card)]
    float *    qkv_buf    = nullptr; // [mr, conv_ch_card]
    float *    z_buf      = nullptr; // [mr, v_dim_card]
    float *    ab_buf     = nullptr; // [2][mr][v_head_card] (alpha, beta)
    float *    ffn_g      = nullptr; // [mr, n_ff_sh_card] shared expert gate / SwiGLU output
    float *    ffn_u      = nullptr; // [mr, n_ff_sh_card]
    float *    partial    = nullptr; // [mr, D] local partial before the all-reduce
    float *    logits     = nullptr; // [k_max_verify, vocab_n]
    uint8_t *  x_q8       = nullptr; // [mr, max_k] Q8_1 activations
    uint8_t *  sh_q8      = nullptr; // [mr, n_ff_sh_card] Q8_1 shared expert hidden
    uint16_t * w_f16      = nullptr; // prefill FP16 dequant buffer [max_m * max_k]
    uint16_t * a_f16      = nullptr; // prefill FP16 activations [mr * max_k]
    float *    attn_part  = nullptr; // split-KV partials
    float *    gdn_prefill_ws = nullptr; // preallocated GDN prefill workspace (conv_out + chunked WY items)

    // MoE scratch
    float *    router_logits = nullptr; // [mr, n_expert + 1]
    int32_t *  moe_sel_e     = nullptr; // [mr * top_k]
    float *    moe_sel_w     = nullptr; // [mr * top_k]
    float *    moe_sh_w      = nullptr; // [mr] sigmoid(shared gate)
    int32_t *  moe_tiles     = nullptr; // [max_tiles(mr) * k_tile_ints]
    int32_t *  moe_tiles_n   = nullptr; // [1]
    int32_t *  moe_exp_cnt   = nullptr; // [n_expert + 1] grouped-MoE counts (+ cold tile count)
    int32_t *  moe_exp_off   = nullptr; // [n_expert] grouped-MoE offsets in grp_tok/grp_slot
    int32_t *  moe_grp_tok   = nullptr; // [mr * top_k]
    int32_t *  moe_grp_slot  = nullptr; // [mr * top_k]
    float *    moe_h         = nullptr; // [max(mr * top_k, 2 * mr), n_ff_card] routed SwiGLU hidden / grouped gu
    uint8_t *  moe_hq8       = nullptr; // [mr * top_k, n_ff_card] Q8_1
    float *    moe_y         = nullptr; // [mr * top_k, D] routed down outputs (unweighted)

    // Device-side decode step metadata (graphs replay without recapture)
    int32_t * d_tokens    = nullptr; // [k_max_verify]
    int32_t * d_pos       = nullptr; // [1]
    int32_t * d_mtp_pos   = nullptr; // [1]
    int32_t * d_n_accept  = nullptr; // [1]
    int32_t * d_argmax_id = nullptr; // [k_max_verify]
    float *   d_argmax_v  = nullptr; // [k_max_verify]
    int32_t * d_prefill_tok = nullptr; // [k_prefill_chunk + 1] prefill chunk tokens

    // Pinned host staging
    int32_t * h_tokens    = nullptr; // [k_max_verify]
    int32_t * h_argmax_id = nullptr; // [k_max_verify]
    float *   h_argmax_v  = nullptr; // [k_max_verify]
    int32_t * h_moe_cnt   = nullptr; // [n_expert + 1]
    int32_t * h_moe_off   = nullptr; // [n_expert]

    p2p_card p2p;

    void * stream   = nullptr; // cudaStream_t / hipStream_t
    void * blas     = nullptr; // cublasHandle_t / hipblasHandle_t
    void * ev_route = nullptr; // cudaEvent_t / hipEvent_t (grouped MoE route sync)
    // Captured graphs for target decode/verify B = 1..k_max_verify and MTP draft B = 1
    void * graph_exec[k_max_verify + 1] = {};
    void * mtp_exec                     = nullptr;
};

// Loader entry point (qwen35moe_loader.cpp). load_mtp = false skips the bundled MTP block (its weights and its KV
// layer) even when the GGUF carries it, e.g. under --fnfl-dflash2 where the external drafter replaces it; hp.n_nextn
// still reports what the file has.
bool load_weights(const std::string & model_path,
                  const std::string & draft_subset_path,
                  int32_t n_cards,
                  const int32_t * devices,
                  int32_t n_ctx,
                  bool load_mtp,
                  hparams & hp,
                  std::vector<card_ctx> & cards,
                  uint64_t & total_params,
                  uint64_t & total_file_bytes,
                  std::string & err,
                  const std::vector<fnfl_lora_adapter> * lora_adapters = nullptr);

void free_card(card_ctx & c);

} // namespace fn::qwen35moe
