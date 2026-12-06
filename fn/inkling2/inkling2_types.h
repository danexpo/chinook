#pragma once

// Internal data types of the self-contained Inkling 2 engine (fn/inkling2/): general.architecture == "inkling2"
// (Inkling-2-Small) and "inkling2_loop" (Inkling-2-Mini, the looped core). No ggml/llama headers
// (fn/tools/check-includes.py).
//
// The math is llama.cpp's src/models/inkling2.cpp and inkling2-loop.cpp (src-master-1202):
//   x0        = rms(token_embd[tok]) * token_embd_norm
//   layer il  (physical layer p, visit ip; cache slot s keeps its own KV and short-convolution state)
//     inputs  = mix(blocks, cur, attn_res_query[p]) (1 query on SWA layers, 3 on full layers: Q, K, V; layer 0: cur)
//               looped passes > 0: input_j = control(input_j, message_j) with the pass's messages (below)
//     n_j     = rms(input_j) * attn_norm (SWA) | attn_{q,k,v}_inp_norm (full)
//     Q = wq n_0, G = attn_gate n_0, R = attn_rel n_0, S = attn_sink_proj n_0
//     K = conv(wk n_1, attn_k_conv, full: taps attn_k_conv_proj n_1), V = conv(wv n_2, attn_v_conv, taps ...)
//     Q = clip(Q * attn_q_clip, qk_clip) (* tau on full layers), K = clip(K, qk_clip), V = rms(V) (value_norm)
//     R = clip(R * attn_rel_clip, relative_clip) (* tau on full layers)
//     attention: softmax over keys of (Q.K / sqrt(hd) + R.T[min(d, extent)]) with the sink logit S (T[extent] = 0),
//               NoPE, causal, SWA window n_swa on SWA layers
//     a       = conv(wo (O * sigmoid(G)), attn_post_conv)
//     ip % block_size == 0: blocks += cur (the layer input), cur = a; else cur = cur + a
//     f       = rms(mix(blocks, cur, ffn_res_query)) (looped: control(., message_ffn)) * ffn_norm
//     cur     = cur + conv(MoE(f), ffn_post_conv)
//   MoE: sigmoid router (+ exp_probs_b for the selection only), top-k, weights / (sum + 1e-20) * expert_weights_scale,
//        SITU(gate, up) = beta tanh(gate / beta) sigmoid(gate) * lb tanh(up / lb), down
//   head: rms(mix(blocks, cur, output_res_query)) * output_norm, output, cap tanh(x / cap), the unpadded vocabulary
//   tau(pos) = 1 + alpha * log(max(1, (pos + 1) / floor))
//   conv(x, w, taps) = (x + sum_i w[i] x[t - (L - 1) + i] + sum_lag taps[head][lag] x[t - lag]) / sqrt((taps ? 2 : 1) L + 1)
//   mix(blocks, cur, q) = softmax_s(q . rms(s) / sqrt(D)) . rms(s) over s in blocks + {cur} (rms eps 1e-6)
//   inkling2_loop: prelude [0, start), the core [start, end) run loop.count times (each pass from the prelude output
//   and blocks), the coda [end, n). Pass p > 0 mixes 4 messages per core layer from the previous pass's bank (its
//   blocks after the first core block, and its output): messages = mix(bank, bank_out, loop_msg_query);
//   control(c, m) = c - tanh(F g) c + tanh(G g) m, g = ctrl_down [rms(c); rms(m)]
//
// Layout on two cards (TP=2; one card is TP=1 with every split below the whole):
//   attention   Q / gate / rel / sink rows and the K / V rows (and their conv channels, conv-proj taps, KV cache)
//               split by head; attn_output columns split (row-parallel) -> P2P all-reduce [B, D]
//   MoE         expert-parallel: card c holds experts [c E / 2, (c + 1) E / 2); router replicated -> all-reduce [B, D]
//   vocab       token_embd and output split by (padded) vocab rows; the lookup's all-reduce completes the embedding
//   replicated  every D-wide op (mix, norms, controllers, the post-attention / post-FFN convolutions, the router)

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::inkling2 {

enum class qfmt : int32_t {
    unknown = -1,
    f32     = 0,
    f16     = 1,
    bf16    = 2,
    q4_0    = 3,
    q8_0    = 4,
    q2_0    = 5,  // ggml type 42: 64 weights, d (F16) + 2-bit codes, w = (q - 1) d
    q4_k    = 6,
    q5_k    = 7,
    q6_k    = 8,
    iq4_nl  = 9,
    iq4_xs  = 10,
    iq3_s   = 11,
    iq3_xxs = 12,
    iq2_xxs = 13,
    iq2_xs  = 14,
    iq2_s   = 15,
    iq1_s   = 16,
    iq1_m   = 17,
};

constexpr int32_t k_n_qfmt = 18;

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
        case qfmt::iq3_xxs:
        case qfmt::iq2_xxs:
        case qfmt::iq2_xs:
        case qfmt::iq2_s:
        case qfmt::iq1_s:
        case qfmt::iq1_m:   return 256;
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
        case qfmt::iq3_xxs: return 98;
        case qfmt::iq2_xxs: return 66;
        case qfmt::iq2_xs:  return 74;
        case qfmt::iq2_s:   return 82;
        case qfmt::iq1_s:   return 50;
        case qfmt::iq1_m:   return 56;
        default:            return 0;
    }
}

inline const char * qfmt_name(qfmt f) {
    switch (f) {
        case qfmt::f32:     return "F32";
        case qfmt::f16:     return "F16";
        case qfmt::bf16:    return "BF16";
        case qfmt::q4_0:    return "Q4_0";
        case qfmt::q8_0:    return "Q8_0";
        case qfmt::q2_0:    return "Q2_0";
        case qfmt::q4_k:    return "Q4_K";
        case qfmt::q5_k:    return "Q5_K";
        case qfmt::q6_k:    return "Q6_K";
        case qfmt::iq4_nl:  return "IQ4_NL";
        case qfmt::iq4_xs:  return "IQ4_XS";
        case qfmt::iq3_s:   return "IQ3_S";
        case qfmt::iq3_xxs: return "IQ3_XXS";
        case qfmt::iq2_xxs: return "IQ2_XXS";
        case qfmt::iq2_xs:  return "IQ2_XS";
        case qfmt::iq2_s:   return "IQ2_S";
        case qfmt::iq1_s:   return "IQ1_S";
        case qfmt::iq1_m:   return "IQ1_M";
        default:            return "UNKNOWN";
    }
}

// ggml_type_name spellings (case-insensitive)
inline qfmt qfmt_from_name(const std::string & s) {
    std::string l = s;
    for (char & ch : l) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    static const char * const names[k_n_qfmt] = {"f32",    "f16",    "bf16",    "q4_0",    "q8_0",   "q2_0",
                                                 "q4_k",   "q5_k",   "q6_k",    "iq4_nl",  "iq4_xs", "iq3_s",
                                                 "iq3_xxs", "iq2_xxs", "iq2_xs", "iq2_s",   "iq1_s",  "iq1_m"};
    for (int32_t i = 0; i < k_n_qfmt; ++i) {
        if (l == names[i]) {
            return static_cast<qfmt>(i);
        }
    }
    return qfmt::unknown;
}

inline bool qfmt_is_float(qfmt f) {
    return f == qfmt::f32 || f == qfmt::f16 || f == qfmt::bf16;
}

inline int64_t qfmt_row_bytes(qfmt f, int64_t k) {
    const int32_t be = qfmt_block_elems(f);
    const int32_t bb = qfmt_block_bytes(f);
    return be > 0 ? (k / be) * bb : 0;
}

// the grid tables (one device buffer a card): byte offsets of each table
constexpr int32_t k_grid_iq2xxs = 0;                    // uint64 [256]
constexpr int32_t k_grid_iq2xs  = k_grid_iq2xxs + 2048; // uint64 [512]
constexpr int32_t k_grid_iq2s   = k_grid_iq2xs + 4096;  // uint64 [1024]
constexpr int32_t k_grid_iq3xxs = k_grid_iq2s + 8192;   // uint32 [256]
constexpr int32_t k_grid_iq3s   = k_grid_iq3xxs + 1024; // uint32 [512]
constexpr int32_t k_grid_iq1s   = k_grid_iq3s + 2048;   // uint64 [2048] (int8 values -1, 0, 1)
constexpr int32_t k_grid_bytes  = k_grid_iq1s + 16384;

constexpr int32_t k_max_layers    = 128;  // physical layers and cache slots (visits)
constexpr int32_t k_max_b         = 8;    // decode / verify rows (fnfl_step_result returns <= 8 tokens)
constexpr int32_t k_max_embd      = 8192;
constexpr int32_t k_prefill_chunk = 512;  // prefill rows a chunk
constexpr int32_t k_moe_tb        = 8;    // tokens a MoE tile
constexpr int32_t k_top_k_max     = 16;
constexpr int32_t k_max_states    = 16;   // states of one depth mix (blocks + cur)
constexpr int32_t k_max_conv      = 8;    // shortconv.l_cache
constexpr int32_t k_max_rel       = 32;   // relative_length
constexpr int32_t k_ctrl          = 4;    // loop controllers: Q, K, V, FFN
constexpr int32_t k_ar_blocks     = 32;   // all-reduce blocks (each pairs with the peer's block of the same index)
constexpr int32_t k_flag_stride   = 16;   // words between flag pairs (64 B)
constexpr int32_t k_attn_qv       = 48;   // query vectors an attention block holds (rows x the GQA group)
constexpr int32_t k_attn_splits_swa  = 4;
constexpr int32_t k_attn_splits_glob = 32;
constexpr int32_t k_attn_splits_pf   = 4;  // prefill's most key splits
constexpr int32_t k_max_ckpt      = 64;

// Model hyperparameters (inkling2.* / inkling2_loop.*, both GGUF spellings)
struct hparams {
    std::string arch;
    int32_t n_vocab       = 0; // padded rows of token_embd / output
    int32_t n_vocab_out   = 0; // the unpadded vocabulary (the logits the server sees)
    int32_t n_ctx_train   = 0;
    int32_t n_layer       = 0; // physical layers in the file
    int32_t n_embd        = 0;
    int32_t hd            = 128;
    int32_t n_expert      = 0;
    int32_t n_expert_used = 0;
    int32_t n_ff_exp      = 0;
    float   rms_eps       = 1e-6f;
    float   qk_clip       = 0.0f;
    float   rel_clip      = 0.0f;
    int32_t n_rel         = 0;
    int32_t rel_extent    = 0;
    int32_t n_swa         = 0;
    float   log_floor     = 1.0f;
    float   log_alpha     = 0.0f;
    int32_t n_conv        = 4;
    int32_t block_size    = 1;
    float   situ_beta     = 1.0f;
    float   situ_lb       = 0.0f;
    float   w_scale       = 0.0f;
    float   softcap       = 0.0f;
    bool    value_norm    = true; // V = rms(V) (inkling2.value_norm; upstream always)
    bool    norm_values   = true; // the depth mix's values are normalized (attn_res_normalize_values; upstream always)
    int32_t n_head[k_max_layers]    = {};
    int32_t n_head_kv[k_max_layers] = {};
    bool    is_swa[k_max_layers]    = {};

    // inkling2_loop
    bool    loop       = false;
    int32_t loop_start = 0;
    int32_t loop_end   = 0;
    int32_t loop_count = 1;
    int32_t gate_rank  = 0;

    // cache slots: the physical layers, then the core again for each later pass
    int32_t n_slot() const { return loop ? n_layer + (loop_count - 1) * (loop_end - loop_start) : n_layer; }
    int32_t slot_phys(int32_t s) const {
        return s < n_layer ? s : loop_start + (s - n_layer) % (loop_end - loop_start);
    }
};

// Device matrix [rows, cols] row-major in native GGUF blocks
struct qmat {
    const uint8_t * data      = nullptr;
    qfmt            fmt       = qfmt::unknown;
    int32_t         rows      = 0; // output dim (ne[1])
    int32_t         cols      = 0; // input dim (ne[0])
    int64_t         row_bytes = 0;
};

// one expert tensor of a layer: expert e's rows at ptr[e] (device memory or mapped pinned host memory; 0 for an expert
// another card holds)
struct exp_mat {
    const uint64_t * ptr       = nullptr; // device table [n_expert]
    qfmt             fmt       = qfmt::unknown;
    int32_t          rows      = 0;
    int32_t          cols      = 0;
    int64_t          row_bytes = 0;
};

struct ctrl_weights {
    qmat down;   // [rank, 2 D]
    qmat gain;   // [D, rank]
    qmat forget; // [D, rank]
};

struct layer_weights {
    bool    is_swa  = true;
    int32_t n_q     = 0; // the card's Q heads
    int32_t n_kv    = 0; // the card's KV heads
    int32_t extent  = 0; // relative-bias rows (T[extent] = 0 past it)

    const float * attn_norm = nullptr;                      // SWA
    const float * q_in_norm = nullptr, * k_in_norm = nullptr, * v_in_norm = nullptr; // full
    qmat wq, wk, wv, wgate, wrel, wsink; // rows of the card's heads
    qmat wo;                             // [D, n_q * hd] the card's columns
    qmat k_dyn, v_dyn;                   // full: [n_kv * L, D] taps
    const float * q_clip    = nullptr;   // [n_q * hd]
    const float * rel_clip  = nullptr;   // [n_q * n_rel]
    const float * rel_table = nullptr;   // [(extent + 1) * n_rel], row extent zero
    const float * k_conv    = nullptr;   // [n_kv * hd][L]
    const float * v_conv    = nullptr;
    const float * post_conv = nullptr;   // [D][L]
    const float * ffn_conv  = nullptr;
    const float * attn_res_q = nullptr;  // [nq, D] (nullptr on layer 0)
    int32_t       attn_res_nq = 0;
    const float * ffn_res_q  = nullptr;  // [D]

    const float * ffn_norm    = nullptr;
    qmat          gate_inp;              // [n_expert, D] replicated
    const float * exp_probs_b = nullptr; // [n_expert] or nullptr
    exp_mat       gate, up, down;        // fused gate_up: up.ptr == nullptr, up rows at gate + n_ff rows
    bool          gu_fused = false;

    // inkling2_loop core layers
    bool          has_ctrl  = false;
    const float * msg_query = nullptr; // [4, D]
    ctrl_weights  ctrl[k_ctrl];
};

// P2P exchange between the 2 cards (the all-reduce and the argmax exchange)
struct p2p_card {
    float *    send_buf    = nullptr; // 2 ping-pong slots of slot_stride floats
    float *    peer_buf    = nullptr; // the peer's send_buf
    uint32_t * flag_loc    = nullptr; // [k_ar_blocks + 1][k_flag_stride] ready / done seqs (uncached on HIP)
    uint32_t * flag_rem    = nullptr; // the peer's
    uint32_t * seq_dev     = nullptr; // [k_ar_blocks + 1] seq counters (device-side: graph replay safe)
    float *    xbuf        = nullptr; // argmax exchange slots [2][2 * k_max_b]
    float *    peer_xbuf   = nullptr;
    int64_t    slot_stride = 0;
};

struct card_ctx {
    int32_t device   = 0;
    int32_t card_idx = 0;
    int32_t n_cards  = 1;

    std::vector<void *> dev_allocs;  // freed by free_card
    std::vector<void *> host_allocs; // pinned (host-resident experts)
    size_t   weight_bytes      = 0;  // device
    size_t   host_expert_bytes = 0;  // pinned host
    int32_t  experts_host      = 0;  // expert matrices placed in host memory
    uint8_t * grids            = nullptr;

    qmat          tok_embd;          // vocab rows [vocab_off, vocab_off + vocab_n)
    qmat          lm_head;
    const float * tok_norm     = nullptr;
    const float * output_norm  = nullptr;
    const float * output_res_q = nullptr;
    int32_t       vocab_off = 0, vocab_n = 0;
    int32_t       exp_off = 0, exp_n = 0;

    std::vector<layer_weights> layers; // physical layers

    // caches per slot: KV FP16 [n_kv][cells][hd] (SWA: rings of swa_cells); conv state [ch][L - 1]
    std::vector<uint16_t *> k_cache, v_cache;
    std::vector<int32_t>    kv_cells;
    std::vector<bool>       kv_ring;
    float *  conv_all    = nullptr; // [n_slot][conv_ch][L - 1]
    int32_t  conv_ch     = 0;       // 2 n_kv hd + 2 D (the widest layer's, all layers the same here)
    float *  conv_ext    = nullptr; // [n_slot][k_max_b][conv_ch] the step's conv inputs (committed after verify)
    float *  conv_ckpt   = nullptr; // [n_ckpt][n_slot * conv_ch * (L - 1)]
    int32_t  n_ckpt      = 0;

    // activations (mr = k_prefill_chunk rows)
    float * x       = nullptr; // [mr, D] the residual stream (cur)
    float * ffn_in  = nullptr; // [mr, D]
    float * blk     = nullptr; // [n_blk][mr, D] block states
    int32_t n_blk   = 0;
    float * prelude = nullptr; // [mr, D] (loop)
    float * bank_out = nullptr; // [mr, D] (loop)
    float * msg     = nullptr; // [4][mr, D]
    float * mixo    = nullptr; // [3][mr, D]
    float * ninp    = nullptr; // [3][mr, D] normed attention inputs
    float * g2      = nullptr; // [mr, 2 D]
    float * cdown   = nullptr; // [mr, rank]
    float * cgain   = nullptr; // [mr, D]
    float * cforget = nullptr; // [mr, D]
    float * q       = nullptr; // [mr, n_q hd]
    float * gte     = nullptr; // [mr, n_q hd]
    float * r       = nullptr; // [mr, n_q n_rel]
    float * snk     = nullptr; // [mr, n_q]
    float * k_pre   = nullptr; // [mr, n_kv hd]
    float * v_pre   = nullptr;
    float * k_post  = nullptr;
    float * v_post  = nullptr;
    float * kd      = nullptr; // [mr, n_kv L]
    float * vd      = nullptr;
    float * bias    = nullptr; // [mr, n_q, extent_max + 1]
    int32_t bias_ld = 0;       // extent_max + 1
    float * attn_part = nullptr;
    int64_t attn_part_floats = 0;
    float * attn_o  = nullptr; // [mr, n_q hd]
    float * part    = nullptr; // [mr, D] partial sums before the all-reduce
    float * conv_out = nullptr; // [mr, D]
    float * fnorm   = nullptr; // [mr, D] FFN input (normed)
    float * rlogits = nullptr; // [mr, n_expert]
    int32_t * sel_e = nullptr; // [mr * top_k]
    float *   sel_w = nullptr;
    int32_t * tiles = nullptr; // [max_tiles][2 + k_moe_tb]
    int32_t * tiles_n = nullptr;
    int32_t   max_tiles = 0;
    float *   moe_h = nullptr; // [mr * top_k, n_ff]
    float *   moe_y = nullptr; // [mr * top_k, D]
    float *   h_out = nullptr; // [mr, D] the head's input
    float *   logits = nullptr; // [k_max_b, vocab_n]
    uint16_t * w_f16 = nullptr; // prefill dequant
    size_t     w_f16_elems = 0;
    uint16_t * a_f16 = nullptr; // [mr * max_k]
    float *    a_scale = nullptr;
    int32_t *  d_tok_pf = nullptr;

    // step metadata (device) and pinned staging
    int32_t * d_tokens  = nullptr; // [k_max_b]
    int32_t * d_meta    = nullptr; // [4]: pos, n_commit (rows of the last step to commit, 0: none)
    int32_t * d_argmax_id = nullptr;
    float *   d_argmax_v  = nullptr;
    int32_t * d_final_id  = nullptr;
    int32_t * h_tokens    = nullptr;
    int32_t * h_meta      = nullptr;
    int32_t * h_argmax_id = nullptr;

    p2p_card p2p;

    void * stream = nullptr;
    void * blas   = nullptr;
    void * graph_target[k_max_b + 1] = {};
};

struct load_result {
    uint64_t total_params = 0;
    uint64_t file_bytes   = 0;
    int32_t  swa_cells    = 0;
    int32_t  n_ctx        = 0;
};

struct load_options {
    int32_t n_ctx        = 0;     // 0: auto (the training context capped by memory)
    int32_t reserve_mib  = 768;   // device memory left free after everything
    int32_t n_ckpt       = 16;    // conv-state checkpoints
    int32_t device_cap_mib = -1;  // a ceiling on each device's use; -1 none
    bool    experts_host = false; // every expert in pinned host memory (testing)
};

bool load_weights(const std::string & model_path, int32_t n_cards, const int32_t * devices, const load_options & opt,
                  hparams & hp, std::vector<card_ctx> & cards, load_result & lr, std::string & err);

void free_card(card_ctx & c);

} // namespace fn::inkling2
