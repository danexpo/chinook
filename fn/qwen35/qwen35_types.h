#pragma once

// Internal data types for the Qwen3.5 / Qwen3.8 dense-hybrid engine (fn/qwen35/).
// No ggml/llama headers included here (complies with fn/tools/check-includes.py).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct fnfl_lora_adapter;

namespace fn::qwen35 {

enum class qfmt : int32_t {
    unknown = -1,
    f32     = 0,
    bf16    = 1,
    q4_0    = 2,
    q8_0    = 3,
    q4_k    = 4,
    q5_k    = 5,
    q6_k    = 6,
    iq4_nl  = 7,
    iq4_xs  = 8,
    // Formats decoded through the generic 32-value sub-block path (qwen35_kernels.cu gen::decode_sub32 and the
    // host mirror in qwen35_host_embd.h): every GGUF type a Qwen3.5 / Qwen3.8 quant mix uses (llama-quant picks
    // Q2_K / Q3_K / IQ2_XS / IQ3_S for some tensors of the IQ2 / IQ3 mixes; Ternary-Bonsai is Q2_0)
    f16     = 9,
    q5_0    = 10,
    q2_0    = 11,
    q4_1    = 12,
    q5_1    = 13,
    q2_k    = 14,
    q3_k    = 15,
    iq2_xxs = 16,
    iq2_xs  = 17,
    iq2_s   = 18,
    iq3_xxs = 19,
    iq3_s   = 20,
};

inline int32_t qfmt_block_elems(qfmt f) {
    switch (f) {
        case qfmt::f32:     return 1;
        case qfmt::bf16:    return 1;
        case qfmt::f16:     return 1;
        case qfmt::q4_0:    return 32;
        case qfmt::q8_0:    return 32;
        case qfmt::iq4_nl:  return 32;
        case qfmt::q5_0:    return 32;
        case qfmt::q4_1:    return 32;
        case qfmt::q5_1:    return 32;
        case qfmt::q2_0:    return 64;
        case qfmt::q4_k:    return 256;
        case qfmt::q5_k:    return 256;
        case qfmt::q6_k:    return 256;
        case qfmt::iq4_xs:  return 256;
        case qfmt::q2_k:    return 256;
        case qfmt::q3_k:    return 256;
        case qfmt::iq2_xxs: return 256;
        case qfmt::iq2_xs:  return 256;
        case qfmt::iq2_s:   return 256;
        case qfmt::iq3_xxs: return 256;
        case qfmt::iq3_s:   return 256;
        default:            return 0;
    }
}

inline int32_t qfmt_block_bytes(qfmt f) {
    switch (f) {
        case qfmt::f32:     return 4;
        case qfmt::bf16:    return 2;
        case qfmt::f16:     return 2;
        case qfmt::q4_0:    return 18;
        case qfmt::q8_0:    return 34;
        case qfmt::iq4_nl:  return 18;
        case qfmt::q5_0:    return 22;
        case qfmt::q4_1:    return 20;
        case qfmt::q5_1:    return 24;
        case qfmt::q2_0:    return 18;
        case qfmt::q4_k:    return 144;
        case qfmt::q5_k:    return 176;
        case qfmt::q6_k:    return 210;
        case qfmt::iq4_xs:  return 136;
        case qfmt::q2_k:    return 84;
        case qfmt::q3_k:    return 110;
        case qfmt::iq2_xxs: return 66;
        case qfmt::iq2_xs:  return 74;
        case qfmt::iq2_s:   return 82;
        case qfmt::iq3_xxs: return 98;
        case qfmt::iq3_s:   return 110;
        default:            return 0;
    }
}

// ggml_type_name() spellings (lower case, "_K" for the K-quants) plus the upper-case GGUF spellings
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

// Formats whose 32-value sub-block decode reads the IQ grid tables (qmat::aux)
inline bool qfmt_uses_grid(qfmt f) {
    return f == qfmt::iq2_xxs || f == qfmt::iq2_xs || f == qfmt::iq2_s || f == qfmt::iq3_xxs || f == qfmt::iq3_s;
}

// Bytes of k values; 0 when k is not a positive multiple of the format's block (callers treat 0 as an error)
inline int64_t qfmt_row_bytes(qfmt f, int64_t k) {
    const int32_t be = qfmt_block_elems(f);
    const int32_t bb = qfmt_block_bytes(f);
    if (be <= 0 || k <= 0 || k % be != 0) return 0;
    return (k / be) * bb;
}

// IQ grid tables packed into one device buffer (each card's weight slab, qmat::aux), byte offsets. Filled from
// fn::experts' grids (fn/kernels/experts/grids.h, the GGUF definition) by the loader.
constexpr int32_t k_grid_iq2xxs = 0;                              // 256 x uint64
constexpr int32_t k_grid_iq2xs  = k_grid_iq2xxs + 256 * 8;        // 512 x uint64
constexpr int32_t k_grid_iq2s   = k_grid_iq2xs + 512 * 8;         // 1024 x uint64
constexpr int32_t k_grid_iq3xxs = k_grid_iq2s + 1024 * 8;         // 256 x uint32
constexpr int32_t k_grid_iq3s   = k_grid_iq3xxs + 256 * 4;        // 512 x uint32
constexpr int32_t k_grid_bytes  = k_grid_iq3s + 512 * 4;          // 17,408

// Dynamic hyperparameters loaded from GGUF
struct hparams {
    int32_t n_vocab         = 248320;
    int32_t n_ctx_train     = 262144;
    int32_t n_layer         = 64;     // target decoder layers (excludes MTP blk.64)
    int32_t n_nextn         = 0;      // 0 or 1 (bundled MTP block at blk.<n_layer>)
    int32_t n_embd          = 5120;   // D
    int32_t n_ff            = 17408;  // dense SwiGLU intermediate dim
    int32_t n_head          = 24;     // full-attention Q heads
    int32_t n_head_kv       = 4;      // full-attention KV heads
    int32_t head_dim        = 256;    // key_length == value_length
    int32_t n_rot           = 64;     // partial NeoX RoPE dims
    float   rope_freq_base  = 10000000.0f;
    float   rms_eps         = 1e-6f;
    int32_t full_attn_int   = 4;      // full attention every Nth layer (3, 7, 11, ...)
    // GDN (linear attention) parameters
    int32_t ssm_d_conv      = 4;
    int32_t ssm_d_state     = 128;    // head_k_dim == head_v_dim
    int32_t ssm_n_group     = 16;     // total Q/K heads
    int32_t ssm_dt_rank     = 48;     // total V heads
    int32_t ssm_d_inner     = 6144;   // ssm_dt_rank * ssm_d_state

    // Per-layer full-attention flags from qwen35.attention.recurrent_layers (when the GGUF has it; empty = use
    // full_attn_int, as llama.cpp's qwen35 loader does)
    std::vector<uint8_t> full_mask;

    bool is_full_attn(int32_t il) const {
        if (il >= 0 && static_cast<size_t>(il) < full_mask.size()) return full_mask[static_cast<size_t>(il)] != 0;
        return full_attn_int > 0 && ((il + 1) % full_attn_int) == 0;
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

// Device quantized matrix [rows, cols] stored row-major in native GGUF quant blocks
struct qmat {
    const uint8_t * data      = nullptr;
    qfmt            fmt       = qfmt::unknown;
    int32_t         rows      = 0;   // output dim M (ne[1] in GGUF)
    int32_t         cols      = 0;   // input dim K (ne[0] in GGUF)
    int32_t         row_bytes = 0;   // bytes per row
    const uint8_t * aux       = nullptr; // this card's IQ grid buffer (k_grid_bytes); set on every bound qmat
};

// Per-layer weights resident on one card (card c of n_cards)
struct layer_weights {
    bool is_full = false;
    int32_t attn_idx = -1; // index into KV cache array (0..n_full-1, or n_full for MTP)
    int32_t gdn_idx  = -1; // index into GDN state array (0..n_gdn-1)

    const float * attn_norm      = nullptr; // [D]
    const float * post_attn_norm = nullptr; // [D]

    // Full attention (when is_full == true)
    qmat          attn_q;                   // [n_head_card * 2 * head_dim, D]
    qmat          attn_k;                   // [n_kv_card * head_dim, D]
    qmat          attn_v;                   // [n_kv_card * head_dim, D]
    qmat          attn_out;                 // [D, n_head_card * head_dim] (row-parallel)
    const float * attn_q_norm    = nullptr; // [head_dim]
    const float * attn_k_norm    = nullptr; // [head_dim]

    // GDN linear attention (when is_full == false)
    qmat          attn_qkv;                 // [conv_ch_card, D] (Q_card | K_card | V_card)
    qmat          attn_gate;                // [v_dim_card, D]
    qmat          ssm_alpha;                // [v_head_card, D]
    qmat          ssm_beta;                 // [v_head_card, D]
    const float * ssm_a          = nullptr; // [v_head_card]
    const float * ssm_dt_bias    = nullptr; // [v_head_card]
    const float * ssm_conv1d     = nullptr; // [conv_ch_card, d_conv] (transposed to [d_conv][conv_ch_card] or [conv_ch_card][4])
    const float * ssm_norm       = nullptr; // [head_v_dim]
    qmat          ssm_out;                  // [D, v_dim_card] (row-parallel)

    // Dense SwiGLU FFN (all layers)
    qmat          ffn_gate;                 // [n_ff_card, D]
    qmat          ffn_up;                   // [n_ff_card, D]
    qmat          ffn_down;                 // [D, n_ff_card] (row-parallel)
};

// Bundled MTP draft layer weights (blk.<n_layer>) on one card
struct mtp_weights {
    bool          present          = false;
    const float * enorm            = nullptr; // [D]
    const float * hnorm            = nullptr; // [D]
    qmat          eh_proj;                    // [D, 2*D] (replicated or col-sharded: we split [D_card, 2*D] + allgather or replicate!)
    const float * shared_head_norm = nullptr; // [D]
    layer_weights block;                      // full-attention + dense SwiGLU
};

// Maximum batch size for MTP speculative verify (B = 1 + spec_d, up to spec_d = 4 -> B = 5)
constexpr int32_t k_max_b = 5;
// Maximum rows of ANY decode/verify step: MTP verify (<= k_max_b) or a wide --fnfl-lookup copy burst
// (B = 1 + n_draft). Bounded by fnfl_step_result::tokens[8] (one step emits at most B tokens; checked in the engine).
// Every per-row decode kernel is batch-invariant, so a B-row verify is bit-identical to B sequential B=1 steps.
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
// Rows of the pinned host-embedding staging buffer: a prefill chunk plus the one-row-shifted MTP KV-fill tokens
constexpr int32_t k_host_embd_rows = k_prefill_chunk + 1;
static_assert(k_host_embd_rows >= k_max_verify, "host embedding stage must cover a verify batch");

// Untied token_embd kept in host RAM (--fnfl-host-embd / CHINOOK_HOST_EMBD=1): raw GGUF rows [n_vocab, n_embd]
// in their native quant format; the CPU dequantizes only the rows a step needs (fn/qwen35/qwen35_host_embd.h).
struct host_embd_table {
    std::vector<uint8_t> data;              // [rows * row_bytes] raw quant blocks (empty = embedding stays on GPU)
    qfmt                 fmt       = qfmt::unknown;
    int32_t              rows      = 0;     // n_vocab
    int32_t              cols      = 0;     // n_embd (full D, not sharded)
    int64_t              row_bytes = 0;
    uint64_t             saved_bytes_per_card = 0; // VRAM the GPU shard of token_embd would have taken per card

    bool active() const { return !data.empty(); }
};

// P2P exchange state between 2 cards (zero-copy direct peer reads/writes)
struct p2p_card {
    float *    send_buf    = nullptr; // 2 ping-pong slots [2 * slot_stride]
    float *    peer_buf    = nullptr; // peer card's send_buf pointer (directly readable over PCIe P2P / NVLink)
    uint32_t * flag_loc    = nullptr; // local [ready_seq, done_seq] flags (uncached / coherent)
    uint32_t * flag_rem    = nullptr; // peer card's [ready_seq, done_seq] flags
    uint32_t * seq_dev     = nullptr; // device-side counter incremented by each exchange (HIP-graph safe!)
    int32_t    slot_stride = 0;       // floats per ping-pong slot (k_prefill_chunk * D)
    bool       host_mem    = false;   // send_buf / flag_loc live in mapped pinned host memory (no P2P)
};

// Per-card GPU weights + scratch + KV/GDN state
struct card_ctx {
    int32_t device    = 0;
    int32_t card_idx  = 0;
    int32_t n_cards   = 1;

    // Single contiguous weight allocation on this card
    uint8_t * weight_slab  = nullptr;
    size_t    weight_bytes = 0;

    // Embeddings + final norm + LM head
    qmat          tok_embd;                   // [n_vocab, D_card] (sharded along D across cards on a block boundary)
                                              // data == nullptr when the engine's host_embd_table is active;
                                              // one card + tied output: aliases lm_head (same rows, same bytes)
    const float * output_norm = nullptr;      // [D]
    qmat          lm_head;                    // [n_vocab_card, D] (sharded along vocab across cards)
    int32_t       vocab_off   = 0;            // starting vocab ID on this card
    int32_t       vocab_n     = 0;            // number of vocab rows on this card

    // Optional fast draft subset LM head (packed subset of lm_head rows for MTP speed)
    qmat          draft_lm_head;              // [n_subset_card, D]
    int32_t *     draft_subset_ids = nullptr; // global vocab IDs for this card's subset rows
    int32_t       draft_subset_n   = 0;

    std::vector<layer_weights> layers;
    mtp_weights                mtp;

    // KV cache (FP16) for all full-attn layers + optional MTP layer:
    // layout: [n_kv_layers][n_ctx][n_kv_card][head_dim] (half = uint16_t)
    uint16_t * k_cache = nullptr;
    uint16_t * v_cache = nullptr;
    int32_t    n_ctx   = 0;

    // GDN recurrent state (F32) for all GDN layers:
    // S: [n_gdn_layers][v_head_card][128][128]
    // conv: [n_gdn_layers][d_conv - 1][conv_ch_card]
    float * gdn_state = nullptr;
    float * gdn_conv  = nullptr;

    // Reversible speculative scratch for GDN (B <= k_max_verify):
    // During speculative verify B, we write rank-1 records & new conv taps here instead of mutating gdn_state/gdn_conv,
    // then gdn_commit(n_accept) advances gdn_state & gdn_conv by exactly n_accept tokens!
    // rec_k:     [n_gdn_layers][k_max_verify][n_group_card * 128]
    // rec_v:     [n_gdn_layers][k_max_verify][v_head_card * 128] (or delta)
    // rec_gb:    [n_gdn_layers][k_max_verify][v_head_card * 2]   (decay, beta)
    // rec_conv:  [n_gdn_layers][k_max_verify][conv_ch_card]      (raw pre-conv qkv inputs)
    float * gdn_rec_k    = nullptr;
    float * gdn_rec_v    = nullptr;
    float * gdn_rec_gb   = nullptr;
    float * gdn_rec_conv = nullptr;

    // Decode & prefill activation scratch buffers (F32 / FP16 / Q8_1)
    float *    x_buf      = nullptr; // [max_rows, D] main hidden state
    float *    x_norm     = nullptr; // [max_rows, D] normalized hidden state
    float *    h_nextn    = nullptr; // [k_max_verify, D] saved target post-output_norm hidden state for MTP
    float *    mtp_x      = nullptr; // [k_max_verify, D] MTP residual stream (rows > 0 only for batched KV catch-up)
    float *    mtp_eh     = nullptr; // [max_rows, 2*D] concatenated [e_norm | h_norm]
    float *    q_full     = nullptr; // [max_rows, n_head_card * 2 * head_dim]
    float *    q_buf      = nullptr; // [max_rows, n_head_card * head_dim]
    float *    gate_buf   = nullptr; // [max_rows, n_head_card * head_dim]
    float *    k_tmp      = nullptr; // [max_rows, n_kv_card * head_dim]
    float *    v_tmp      = nullptr; // [max_rows, n_kv_card * head_dim]
    float *    attn_out   = nullptr; // [max_rows, n_head_card * head_dim]
    float *    qkv_buf    = nullptr; // [max_rows, conv_ch_card]
    float *    z_buf      = nullptr; // [max_rows, v_dim_card]
    float *    ab_buf     = nullptr; // [max_rows, 2 * v_head_card] (alpha, beta)
    float *    ffn_g      = nullptr; // [max_rows, n_ff_card]
    float *    ffn_u      = nullptr; // [max_rows, n_ff_card]
    float *    partial    = nullptr; // [max_rows, D] local partial output before P2P all-reduce
    float *    logits     = nullptr; // [k_max_verify, vocab_n] F32 logits for decode/verify
    uint8_t *  x_q8       = nullptr; // [k_max_verify, max_k_q8_bytes] Q8_1 quantized activations for dp4a decode
    uint16_t * w_f16      = nullptr; // reusable FP16 dequant buffer for prefill GEMM [max_m * max_k]
    uint16_t * a_f16      = nullptr; // reusable FP16 activation buffer for prefill GEMM [k_prefill_chunk * max_k]
    float *    attn_part  = nullptr; // Split-KV FlashDecoding partial outputs [k_max_verify * n_head_card * 32 * (head_dim + 2)]
    float *    gdn_prefill_ws = nullptr; // Preallocated GDN prefill workspace (conv_out + chunked WY items)

    // Device-side decode step metadata (so decode/verify graphs can be replayed with ZERO graph recaptures!)
    int32_t * d_tokens      = nullptr; // [k_max_verify] input token IDs
    int32_t * d_prefill_tok = nullptr; // [k_prefill_chunk + 1] preallocated prefill token IDs
    int32_t * d_pos         = nullptr; // [1] starting position for this decode/verify step
    int32_t * d_mtp_pos   = nullptr; // [1] starting position for MTP draft step
    int32_t * d_n_accept  = nullptr; // [1] accepted token count for gdn_commit
    int32_t * d_argmax_id = nullptr; // [k_max_verify] local best token ID per row
    float *   d_argmax_v  = nullptr; // [k_max_verify] local best logit per row

    // Pinned host staging for zero-overhead D2H/H2D
    int32_t * h_tokens    = nullptr; // [k_max_verify]
    int32_t * h_argmax_id = nullptr; // [k_max_verify]
    float *   h_argmax_v  = nullptr; // [k_max_verify]
    // Host-RAM embedding only: pinned FP32 rows [k_host_embd_rows, D] the CPU dequantizes into, then copies H2D
    // straight into x_buf / x_norm (full D on every card: TP=2 skips the embed all-gather). Written only after the
    // card's stream has been synchronized since its previous use.
    float *   h_embd_stage = nullptr;

    p2p_card p2p;

    void * stream   = nullptr; // cudaStream_t / hipStream_t
    void * blas     = nullptr; // cublasHandle_t / hipblasHandle_t
    // Captured graphs for target decode/verify B = 1..k_max_verify and MTP draft B = 1
    void * graph_exec[k_max_verify + 1] = {};
    void * mtp_exec                = nullptr;
};

namespace kern {
struct attn_cli_overrides;
}

// Loader entry point (implemented in qwen35_loader.cpp)
bool load_weights(const std::string & model_path,
                  const std::string & draft_subset_path,
                  int32_t n_cards,
                  const int32_t * devices,
                  int32_t n_ctx,
                  bool load_mtp,
                  bool host_embd_req,
                  hparams & hp,
                  host_embd_table & host_embd,
                  std::vector<card_ctx> & cards,
                  uint64_t & total_params,
                  uint64_t & total_file_bytes,
                  std::string & err,
                  const kern::attn_cli_overrides * attn_cli = nullptr,
                  const std::vector<fnfl_lora_adapter> * lora_adapters = nullptr);

void free_card(card_ctx & c);

} // namespace fn::qwen35
