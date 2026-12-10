#pragma once

// DSpark drafter of the Inkling 2 engine (fn/inkling2/): a standalone speculative-decoding draft model for
// Inkling-2-Mini (general.architecture "dflash", llama.cpp's DSpark export, e.g. dspark-Inkling-2-Mini-Q8_0.gguf) and
// Inkling-2-Small (general.architecture "inkling2-mtp", the checkpoint's mtp.safetensors kept verbatim under "mtp.").
// No ggml/llama headers, no CUDA headers here (fn/tools/check-includes.py); streams are `void *`.
//
// The math is llama.cpp's src/models/dflash.cpp + dspark.cpp (VARIANT_DSPARK, BACKBONE_BASE) and
// common/speculative.cpp (common_speculative_impl_draft_dspark), src-master-1202:
//
// ---- Target taps (the features the target hands over) ----
//   target_layers() = the GGUF's dflash.target_layers / inkling2-mtp.target_layer_ids, e.g. Mini [5, 23, 41, 48],
//   Small [5, 11, 17, 23, 29, 35, 41, 48]. They index LAYER VISITS of the target forward pass (loop passes counted:
//   Inkling-2-Mini's prelude + loop.count x core + coda = n_visits = 48), exactly llama.cpp's res->t_layer_inp[]:
//     tap v < n_visits : the residual stream `cur` ENTERING visit v (inkling2.cpp / inkling2-loop.cpp
//                        `res->t_layer_inp[visit++] = cur` right before build_layer; the partial block, NOT a depth
//                        mix). In fn/inkling2/inkling2_engine.cpp that is card_ctx::x right before
//                        layer(c, sched[v], ...), i.e. before the v-th entry of the visit schedule runs.
//                        (v = 0 would be the normed embedding x0.)
//     tap v == n_visits: the FINAL NORM OUTPUT rms(mix(blocks, cur, output_res_query)) * output_norm - the head's
//                        input before the LM-head matmul and the soft cap (inkling2.cpp build_output
//                        `res->t_layer_inp[n_layer] = cur`); in the engine: card_ctx::h_out after head()'s rms_rows.
//   Taps are F32 [n_tok, n_embd] rows (row stride ld floats) on the drafter's device, in target_layers() order.
//   With TP=2 every one of them is replicated on both cards (x / h_out are all-reduced), so card 0's copy is enough.
//
// ---- Positions ----
//   The target processed tokens at positions [0, P); it sampled token `anchor` for position P (not yet run through
//   the target). The drafter's context KV holds positions [0, kv_pos()); a draft needs kv_pos() == P.
//   ingest_context(pos, n, taps): positions [pos, pos + n) from the target's taps of exactly those positions (prefill
//   chunks; after a verify step the ACCEPTED rows: the old anchor and the accepted drafts). Per draft layer l:
//     m_l = rms(sum_i ctx_mix[l][i] * tap_i) * ctx_norm_l          (ctx_mix = softmax(fuse_weight[l]), from the file)
//     K   = rope(rms_head(attn_k_ctx m_l) * attn_k_ctx_norm, pos), V = attn_v_ctx m_l   -> the layer's FP16 cache
//   and f_rnn = rms(sum_i markov_ctx_mix[i] * tap_i) * markov_ctx_norm, kept for the last few positions.
//
// ---- One block (draft at anchor position P = kv_pos()) ----
//   rows   x = [anchor_embd, mask_embd[0], ..., mask_embd[B - 2]] at positions P .. P + B - 1
//          anchor_embd = rms(target_tok_embd[anchor]) * token_embd_norm  == the target's own normed embedding x0
//          (the DSpark export's token_embd_norm IS the target's embed_norm). Pass that normed row
//          (anchor_is_raw = false), or the raw target embedding row (anchor_is_raw = true; "dflash" files only).
//   layer  n = rms(x) attn_norm; Q / K / V = wq / wk / wv n; Q = rms_head(Q) q_norm, K = rms_head(K) k_norm;
//          NeoX RoPE (theta from the file) of Q and K at P + b; attention NON-CAUSAL over the block's own B keys
//          plus the context keys [lo, P): lo = 0 on full layers, lo = max(0, P - W) on sliding layers (W = 1024,
//          the whole block shares the anchor's mask row: llama.cpp's block_uniform, n_swa = W + 1); scale 1/sqrt(hd)
//          x += wo attn; x += down(silu(gate f) * up f), f = rms(x) ffn_norm
//   hidden = rms(x) output_norm    [B, n_embd]; rows 1 .. B - 1 are the draft rows (dflash.sample_from_anchor false)
//   base logits of draft row j = target LM head . hidden row (1 + j)  - NO soft cap, the unpadded vocabulary
//   (the DSpark GGUF ships no output.weight: llama.cpp reads the target's `output` through ctx_other)
//   Markov head (GRU-like "rnn_hidden"), greedy, draft rows j = 0 .. n - 1 (block row i = j + 1), prev = anchor:
//     joint = [state (R); markov_w1[prev] (R); hidden_i (n_embd); f_rnn (n_embd)], f_rnn of position P - 1
//     g = joint_proj joint + b (3R): gate = sigmoid(g[0:R]), cand = tanh(g[R:2R]), latent = tanh(g[2R:3R])
//     state = cand + gate * (state - cand)          (state starts at 0)
//     col = softcap(base_j + markov_w2 latent + markov_w2.bias), cap = final_logit_softcapping
//     token_j = argmax(col) (lowest id on ties) = next prev
//   inkling2-mtp files carry hidden_out (n_embd x R) instead of markov_w2: markov_w2 = lm_head . hidden_out and
//   markov_w2.bias = lm_head . hidden_out.bias (the converter's fold) - built on the device by fold_head().
//
// ---- Wiring (inkling2_engine.cpp) ----
//   load:      drafter.load(path, cards[0].device, hp.n_embd, hp.n_vocab_out, n_visits, n_ctx, err)
//              inkling2-mtp: for every LM-head slice (each card's lm_head rows, readable from the drafter's device -
//              P2P on for card 1): fold_head(cards[c].lm_head, cards[c].vocab_off, stream, err), then finish_fold().
//   prefill:   save the tap rows of each chunk (x before the listed visits, h_out for n_visits), then
//              ingest_context(chunk_start, chunk_rows, taps, D, stream)
//   each step (anchor token a at position P, kv_pos() == P):
//              1. anchor row: the target's embed() of a (cc.x row 0 after embed(c, d_tok, 1)) -> forward_block(P, x, false, n, st)
//              2. engine: logits rows j < n = lm_head . draft_hidden() row j (kern::gemv over draft_hidden(), ld n_embd;
//                 TP=2: each card its vocab slice, copied into base_logits() at column vocab_off), no soft cap
//              3. markov_draft(a, n, base_logits(), base_logits_ld(), out, st) -> out.tokens[0 .. out.n)
//              4. verify [a, out.tokens...] on the target; m drafts accepted -> ingest_context(P, 1 + m, taps of
//                 the verify rows 0 .. m) (the rows' taps were saved during verify); kv_pos() is then P + 1 + m.
//              (or ingest all 1 + n verify rows, then truncate(P + 1 + m))
//   truncate:  truncate(n_keep) when the target truncates / a prompt-cache prefix is reused.
//   draft_block() bundles 1-3 when a single LM head on the drafter's device covers the whole vocabulary.
//   Graphs: forward_block and markov_draft(_async) replay CUDA / HIP graphs of their launch sequences. Every
//   step-varying value (the anchor position, the sliding rings' high-water mark, the f_rnn ring slot, the anchor
//   token) goes through a tiny device metadata buffer written by one eager prep kernel (by-value arguments: no host
//   buffer to race on) right before the graph launch; the anchor row is copied by that kernel too, so any
//   anchor_embd pointer is safe. forward_block keeps one graph per attention split bucket (n_split rounded to a power
//   of two: a few graphs per conversation), markov_draft one per n_draft when the logits are base_logits().
//   FNFL_INK_DSPARK_GRAPHS=0 (else FNFL_INK_GRAPHS=0) runs the same kernels eagerly; a failed capture falls back to
//   eager with one warning. The target's decode graphs are unaffected.

#include "fn/inkling2/inkling2_types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::inkling2 {

constexpr int32_t k_dspark_max_block = 16; // block_size limit
constexpr int32_t k_dspark_max_taps  = 8;  // target_layers limit
constexpr int32_t k_dspark_max_layer = 16; // draft layers limit

struct dspark_draft_out {
    int32_t n = 0;           // number of drafted tokens (0 .. max_draft(), <= 8)
    int32_t tokens[8] = {};  // drafted token IDs
};

// What a DSpark GGUF holds (host-only parse: no device touched)
struct dspark_info {
    std::string arch;                // "dflash" or "inkling2-mtp"
    int32_t     n_embd      = 0;
    int32_t     n_layer     = 0;
    int32_t     n_head      = 0;
    int32_t     n_head_kv   = 0;
    int32_t     head_dim    = 0;
    int32_t     n_ff        = 0;
    int32_t     block_size  = 0;
    int32_t     n_swa       = 0;     // the window W: keys [P - W, P) on sliding layers (llama.cpp n_swa = W + 1)
    int32_t     markov_rank = 0;
    int32_t     n_vocab_w1  = 0;     // markov_w1 rows
    int32_t     n_vocab_w2  = 0;     // markov_w2 rows (0: folded from the target head, inkling2-mtp)
    float       rms_eps     = 1e-6f;
    float       rope_theta  = 1e6f;
    float       softcap     = 0.0f;  // applied after the Markov bias (rnn head with f_rnn)
    bool        has_markov_context = false; // f_rnn
    bool        rnn_head           = false; // joint_proj present
    bool        sample_from_anchor = false;
    bool        has_tok_norm       = false;
    bool        needs_fold         = false; // inkling2-mtp: markov_w2 = lm_head . hidden_out
    std::vector<int32_t> target_layers;
    std::vector<bool>    is_swa;     // [n_layer]
    std::vector<float>   ctx_mix;    // [n_layer][n_taps] (softmaxed)
    std::vector<float>   markov_mix; // [n_taps] (empty without f_rnn)
    uint64_t    weight_bytes = 0;    // tensor bytes in the file
};

class dspark_drafter {
public:
    dspark_drafter();
    ~dspark_drafter();
    dspark_drafter(const dspark_drafter &)             = delete;
    dspark_drafter & operator=(const dspark_drafter &) = delete;

    // Parses and validates a DSpark GGUF on the CPU only (metadata, tensor names / shapes / formats) against the
    // target's n_embd, unpadded vocabulary and layer visits (n_visits: the last target layer id must equal it).
    static bool inspect(const std::string & path, int32_t n_embd, int32_t n_vocab_out, int32_t n_visits,
                        dspark_info & info, std::string & err);

    // Loads a DSpark GGUF onto `device`: weights, the per-layer context caches (FP16; full layers max_ctx + B rows,
    // sliding layers a ring of W + 128), scratch. The current device is restored afterwards.
    bool load(const std::string & path, int32_t device, int32_t n_embd, int32_t n_vocab_out, int32_t n_visits,
              int32_t max_ctx, std::string & err);
    void unload();

    bool    loaded() const;
    int32_t device() const;
    int32_t block_size() const;   // B (8)
    int32_t max_draft() const;    // tokens a block proposes: B - 1 (B with sample_from_anchor), capped at 8
    int32_t kv_pos() const;       // context positions ingested: [0, kv_pos())
    int32_t max_ctx() const;
    size_t  vram_bytes() const;
    const std::vector<int32_t> & target_layers() const; // visit ids, see the top; the last one == n_visits
    int32_t n_taps() const;
    const dspark_info & info() const;
    std::string summary() const;

    bool uses_markov_head() const;    // always true for a loaded drafter (DSpark): the bias needs the base logits
    bool needs_head_fold() const;     // inkling2-mtp until finish_fold() succeeded
    // inkling2-mtp: fold the target head's rows [row0, row0 + lm.rows) (one call a vocab slice; lm's data readable
    // from the drafter's device; formats F32 / F16 / BF16 / Q8_0 / Q4_0 / Q5_0 / Q4_K / Q5_K / Q6_K). Then
    // finish_fold().
    bool fold_head(const qmat & lm, int32_t row0, void * stream, std::string & err, int32_t lm_device = -1);
    bool finish_fold(void * stream, std::string & err); // every row [0, n_vocab_out) folded?

    // Reset the context to empty.
    void reset(void * stream);
    // Rewind to new_pos (<= kv_pos()). Sliding layers stay exact when kv_pos's high-water mark is within 128 - B of
    // new_pos; a deeper rewind masks their window to positions >= new_pos until it is refilled (drafts stay valid).
    void truncate(int32_t new_pos, void * stream);

    // Ingest committed target positions [pos_start, pos_start + n_tok): h_taps[i] -> device float rows
    // [n_tok][ld] of target_layers()[i] for those positions. pos_start <= kv_pos() (an earlier start rewinds first);
    // pos_start + n_tok <= max_ctx(). Any n_tok (processed 8 rows at a time). kv_pos() becomes pos_start + n_tok.
    bool ingest_context(int32_t pos_start, int32_t n_tok, const float * const * h_taps, int32_t ld, void * stream);

    // Phase 1: the block forward at anchor position pos (== kv_pos(), >= 1 with f_rnn): fills draft_hidden().
    // The block always runs all B rows (the trained block; the attention is non-causal, so fewer mask rows would
    // change every row) - n_draft only bounds the request.
    // n_draft: rows wanted (1 .. max_draft()). False (nothing queued) when the block cannot run (no f_rnn for pos-1,
    // pos + B > the cache, not loaded, unfolded head).
    bool forward_block(int32_t pos, const float * anchor_embd, bool anchor_is_raw, int32_t n_draft, void * stream);
    // device [max_draft()][n_embd]: the output-normed hidden rows of the draft rows (block rows 1 .. B - 1)
    const float * draft_hidden() const;
    // device [max_draft()][base_logits_ld()] F32: a buffer for the engine's base logits (lm_head . draft_hidden())
    float * base_logits();
    int64_t base_logits_ld() const; // >= n_vocab_out (the unpadded vocabulary)

    // Phase 2 (after the engine wrote the base logits of rows [0, n_draft)): the Markov chain from anchor_token.
    // logits: device [n_draft][ld] (nullptr: base_logits()). Synchronizes the stream; out.n = n_draft.
    bool markov_draft(int32_t anchor_token, int32_t n_draft, const float * logits, int64_t ld, dspark_draft_out & out,
                      void * stream);
    // the same without the host copy: tokens land in draft_tokens_dev() [n_draft] (int32, device)
    bool markov_draft_async(int32_t anchor_token, int32_t n_draft, const float * logits, int64_t ld, void * stream);
    const int32_t * draft_tokens_dev() const;

    // Phases 1 + base logits + 2 with one LM head (on the drafter's device) covering every token [0, n_vocab_out).
    // max_d: tokens wanted (capped at max_draft()); false (out.n = 0) when no draft can be made.
    bool draft_block(int32_t pos, int32_t anchor_token, const float * anchor_embd, bool anchor_is_raw, int32_t max_d,
                     const qmat & lm_head, dspark_draft_out & out, void * stream);

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// ---- Device launchers (inkling2_dspark.cu), used by inkling2_dspark.cpp only ----
namespace dspark_kern {

// y[b * ldy + r] = W[r] . x[b * ldx ...] for r < w.rows, b < B <= 8. Formats: F32, F16, BF16, Q8_0, Q4_0, Q5_0,
// Q4_K, Q5_K, Q6_K (w.cols a multiple of the block). False: format not handled.
// 4 lanes a 32-weight sub-block (8 contiguous weights a lane: coalesced W and float4 x reads) when the format's
// alignment holds, else one lane a sub-block.
bool gemv(const qmat & w, const float * x, int32_t ldx, float * y, int32_t ldy, int32_t B, void * stream);
bool gemv_supported(qfmt f);
// the fused Markov output: token = argmax_v softcap(base[v] + (W x)[v] + bias2[v]) over v < n <= w.rows (lowest v on
// ties, NaN loses); *d_tok_out = *d_prev = it. part_v / part_i hold >= gemv_argmax_parts(w) entries. One vector x.
bool    gemv_argmax(const qmat & w, const float * x, const float * base, const float * bias2, int32_t n, float cap,
                    float * part_v, int32_t * part_i, int32_t * d_tok_out, int32_t * d_prev, void * stream);
int32_t gemv_argmax_parts(const qmat & w);

// out[t][c] = rms(sum_i mix[i] * taps[i][t * ld + c]) * g[c] (g nullptr: unweighted), t < T
struct mix_args {
    const float * taps[k_dspark_max_taps] = {};
    float         w[k_dspark_max_taps]    = {};
    int32_t       n_taps = 0;
    int32_t       ld     = 0;
};
void mix_norm(const mix_args & a, int32_t T, int32_t D, const float * g, float eps, float * out, int32_t ldo,
              void * stream);

// y = rms(x) * w (w nullptr: unweighted), rows of n
void rms_rows(const float * x, int32_t ldx, const float * w, float eps, float * y, int32_t ldy, int32_t B, int32_t n,
              void * stream);
// x[b] += a[b] (rows of n, contiguous)
void add_rows(float * x, const float * a, int32_t B, int32_t n, void * stream);
// dst rows = src rows
void copy_rows(float * dst, int32_t ldd, const float * src, int32_t lds, int32_t B, int32_t n, void * stream);
// h = silu(g) * u, [B][n] contiguous, in place into g
void silu_mul(float * g, const float * u, int32_t B, int32_t n, void * stream);

// per head: v = rms_head(v) * w (w nullptr: none), then NeoX RoPE (rope: false: none) at position pos0 + b
// (+ *d_pos when d_pos != nullptr: graph-replay safe); then (cache != nullptr) store F16 at cache[h][cell(pos)][hd]
// with cell = ring ? pos % cells : pos
struct head_args {
    float *       v      = nullptr; int32_t ldv = 0;
    int32_t       n_head = 0, hd = 128;
    const float * w      = nullptr;
    float         eps    = 1e-6f;
    bool          rope   = true;
    float         theta  = 1e6f;
    int32_t       pos0   = 0;
    uint16_t *    cache  = nullptr; int32_t cells = 0; bool ring = false;
    const int32_t * d_pos = nullptr;
};
void head_norm_rope(const head_args & a, int32_t B, void * stream);

// the block attention: queries q [B][n_q * hd] (all B rows at positions pos0 .. pos0 + B - 1, non-causal), keys /
// values the FP16 caches [n_kv][cells][hd] at positions [lo, pos0 + B) (the block's own rows stored there already).
// d_meta != nullptr (graph-replay safe): the key range comes from the device block metadata {pos, ring_lo}:
// hi = pos + B, lo = swa_w > 0 ? max(pos - swa_w, 0) : 0, on a ring also >= ring_lo; n_split must be set.
struct attn_args {
    const float *    q = nullptr; int32_t ldq = 0;
    const uint16_t * kc = nullptr; const uint16_t * vc = nullptr;
    int32_t          cells = 0; bool ring = false;
    int32_t          n_q = 0, n_kv = 0, hd = 128;
    int32_t          lo = 0, hi = 0; // key positions [lo, hi)
    float            scale = 1.0f;
    const int32_t *  d_meta  = nullptr;
    int32_t          swa_w   = 0;
    int32_t          n_split = 0;    // 0: attn_splits(hi - lo)
};
int32_t attn_splits(int32_t n_keys);
int32_t attn_splits_pow2(int32_t n_keys); // attn_splits rounded up to a power of two (the graph buckets)
int64_t attn_part_floats(int32_t B, int32_t n_q, int32_t hd, int32_t n_split);
void    attention(const attn_args & a, int32_t B, float * part, float * out, int32_t ldo, void * stream);

// ---- Markov head ----
// joint = [state (R); w1[prev] (R); hidden (D); f_rnn (D, optional)]; prev = *d_prev
bool markov_joint(const float * state, const qmat & w1, const int32_t * d_prev, const float * hidden,
                  const float * f_rnn, int32_t R, int32_t D, float * joint, void * stream);
// the same with f_rnn = frnn_ring + *d_slot * D (*d_slot < 0: no f_rnn): graph-replay safe
bool markov_joint_ring(const float * state, const qmat & w1, const int32_t * d_prev, const float * hidden,
                       const float * frnn_ring, const int32_t * d_slot, int32_t R, int32_t D, float * joint,
                       void * stream);
// g (3R) += b; state = cand + sigmoid(g0) (state - cand), cand = tanh(g1); latent = tanh(g2)
void markov_gru(float * g, const float * b, float * state, float * latent, int32_t R, void * stream);
// token = argmax_v softcap(base[v] + bias[v] + bias2[v]) over v < n (lowest v on ties); *d_tok_out = *d_prev = it
void markov_argmax(const float * base, const float * bias, const float * bias2, int32_t n, float cap, float * part_v,
                   int32_t * part_i, int32_t * d_tok_out, int32_t * d_prev, void * stream);
int32_t argmax_parts(int32_t n);

// fold: dst [rows][R] BF16 = transpose(src [R][ld]) rows [0, rows)
void transpose_to_bf16(const float * src, int64_t ld, int32_t R, int32_t rows, uint16_t * dst, void * stream);
// dst[i] = v (int32)
void fill_i32(int32_t * dst, int32_t v, int32_t n, void * stream);

// ---- Graph prep (eager, right before a graph launch; by-value arguments) ----
// x row 0 = anchor (g != nullptr: rms(anchor) * g); d_meta[0] = pos, d_meta[1] = ring_lo
void block_prep(float * x, const float * anchor, const float * g, float eps, int32_t C, int32_t * d_meta, int32_t pos,
                int32_t ring_lo, void * stream);
// *d_prev = anchor, state[0, R) = 0, *d_slot = slot
void markov_prep(int32_t * d_prev, int32_t anchor, float * state, int32_t R, int32_t * d_slot, int32_t slot,
                 void * stream);

} // namespace dspark_kern
} // namespace fn::inkling2
