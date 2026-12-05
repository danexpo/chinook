#pragma once

// Native CUDA/HIP DFlash2 parallel speculative drafter for FNFL.
// Targets: Qwen4-35B-A3B-Dflash2 (hidden 2048, 4-stream HC taps via fn/runtime/) and dense targets such as
// z-lab/Qwen3.8-27B-DFlash2 (hidden 5120, single-stream taps via fn/qwen35/). Every size comes from config.json.
// Pure C++ public header (no CUDA includes) so runtime.h / target.h can reference it cleanly.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::dflash2 {

constexpr int32_t max_taps      = 8;
constexpr int32_t max_block     = 16;
constexpr int32_t max_draft_out = 8;
constexpr int32_t selector_k    = 16;
constexpr int32_t max_rec_rows       = 8;
constexpr int32_t k_far_chunk        = 16;
constexpr int32_t k_far_capacity     = 32768;
constexpr int32_t k_far_max_chunks   = k_far_capacity / k_far_chunk;
constexpr int32_t k_far_max_select   = 32;
constexpr int32_t k_prompt_tap_rows  = 8192;

struct config {
    int32_t n_layers        = 5;
    int32_t hidden_size     = 2048;
    int32_t intermediate    = 6144;
    int32_t n_q_heads       = 16;
    int32_t n_kv_heads      = 2;
    int32_t head_dim        = 128;
    int32_t vocab_size      = 248320;
    int32_t sliding_window  = 2048;
    int32_t block_size      = 8;
    int32_t mask_token_id   = 248077;
    int32_t conv_kernel     = 2;
    int32_t conv_group      = 16;
    int32_t selector_rank   = 256;
    int32_t selector_top_k  = 16;
    float   rms_eps         = 1e-6f;
    float   rope_theta      = 1e7f;
    bool    tap_pre         = false; // false = block-input at target_layer_ids[i]+1 (output of target_layer_ids[i]); true = input of target_layer_ids[i]
    int32_t retrieve_chunks = 0;     // 0 = disabled; 1..32 = top-K 16-token far chunks retrieved per layer
    int32_t far_capacity    = k_far_capacity;
    int32_t num_target_layers = 0;   // config.json "num_target_layers" (0 = not given)
    bool    q8_weights      = false; // true: q/k/v/o/gate/up/down + fc stored as Q8 (int8 + per-32 FP16 scales)
    std::vector<int32_t> target_layer_ids; // from config.json: [19, 23, 27, 31, 35] (Qwen4) / [5, 19, 33, 47, 61] (Qwen3.8-27B)
    std::vector<int32_t> tap_layers;       // prompt input layers: [20, 24, 28, 32, 36] (or [19..35] if tap_pre)
    std::vector<int32_t> record_layers;    // decode records_after layers: tap_layers[i] - 1 ([19..35], or [18..34] if tap_pre)
};

class engine {
public:
    engine();
    ~engine();
    engine(const engine &) = delete;
    engine & operator=(const engine &) = delete;

    // Load config.json + model.safetensors from model_path (dir or .safetensors file).
    // Weights and per-slot W=2048 sliding-window KV rings live on `dev0` (Card 0);
    // tiny tap-landing + lm_head scratch buffers also live on `dev1` (Card 1; may equal dev0 in single-card mode).
    // Candidate selector codebooks stay in host RAM (~254 MiB BF16, 0 MiB GPU VRAM).
    // prompt_lanes: prefill tap staging lanes (2 = Qwen4 runtime's double-buffered reads; 1 = single-lane callers).
    // Weight format: Q8 (int8 rows + per-32 FP16 scales, ~half the VRAM) by default when hidden_size >= 4096 (any card),
    // FP16 otherwise (Qwen4's 2048-wide drafter). CHINOOK_DFLASH2_Q8=1 forces Q8, =0 / off / false / no forces FP16.
    bool init(const std::string & model_path, int32_t n_slots, int32_t dev0, bool tap_pre, std::string & err,
              int32_t dev1 = -1, int32_t retrieve_chunks = 0, int32_t prompt_lanes = 2);
    void destroy();

    bool           ready() const;
    const config & cfg() const;
    int32_t        device() const;
    int32_t        n_taps() const;
    int32_t        tap_layer(int32_t idx) const;        // prompt_path layer index (sub=0 S after hct_mix)
    int32_t        tap_record_layer(int32_t idx) const; // decode/verify records_after layer index (tap_layer - 1)
    int32_t        retrieve_chunks() const;
    int32_t        far_capacity() const;
    bool           q8_weights() const;
    size_t         weight_bytes() const;     // device bytes of the draft weights on Card 0
    size_t         workspace_bytes() const;  // all other device bytes (KV rings, taps, workspaces) on Card 0

    // Per-slot, per-card decode/verify record landing buffers for pass_record_layer:
    //   x:      [max_rec_rows=5][4][1024] F32
    //   inject: [max_rec_rows=5][4] F32
    //   out:    [max_rec_rows=5][1024] F32
    float * slot_rec_x(int32_t slot, int32_t card, int32_t tap_idx) const;
    float * slot_rec_inject(int32_t slot, int32_t card, int32_t tap_idx) const;
    float * slot_rec_out(int32_t slot, int32_t card, int32_t tap_idx) const;
    // Per-slot block-input mixed_attn landing buffers on Card 0: [max_rec_rows=5][hidden_size] F32 each.
    float *                slot_mixed_tap(int32_t slot, int32_t tap_idx) const;
    const float * const *  slot_mixed_ptrs(int32_t slot) const;

    // Prompt prefill tap staging buffers on Card 0: [sliding_window][hidden_size] FP16 each.
    uint16_t * prompt_tap_buf(int32_t tap_idx, int32_t lane = 0) const;
    const uint16_t * const * prompt_tap_ptrs(int32_t lane = 0) const;

    // Begin/finish a prefill chunk tap capture of `cap_rows` rows (uses GPU prompt_taps when <= W, pinned host staging up to 8192 when retrieval enabled).
    void prompt_tap_begin(int32_t lane, int32_t cap_rows);
    bool prompt_tap_finish(int32_t slot, int32_t lane, int64_t pos0, int32_t cap_rows, void * stream0, std::string & err);
    // Average [n_rows][4][hidden_size] F32 streams S on Card 0 into prompt_tap_buf(tap_idx, lane) + dst_row * hidden_size (FP16).
    bool prompt_tap_s_f32(int32_t lane, int32_t tap_idx, int32_t dst_row, int32_t n_rows, const float * s_f32,
                          void * stream0, std::string & err);
    // Copy [n_rows][hidden_size] FP16 mixed16 rows on Card 0 directly into prompt_tap_buf(tap_idx, lane) + dst_row * D.
    bool prompt_tap_mixed_f16(int32_t lane, int32_t tap_idx, int32_t dst_row, int32_t n_rows, const uint16_t * mixed16,
                              void * stream0, std::string & err);

    // ---- Dense single-stream targets (no 4-stream HC averaging), e.g. fn/qwen35/ ----
    // Tap semantics: tap idx i is the hidden state AFTER target layer tap_record_layer(i) (its residual output, before
    // any final norm); tap_record_layer(i) = target_layer_ids[i] by default, target_layer_ids[i] - 1 with tap_pre
    // (-1 = the token embeddings).
    // Prefill: convert [n_rows][hidden_size] F32 rows on Card 0 to FP16 into prompt_tap_buf(tap_idx, lane) + dst_row * D
    // (or the pinned host staging when prompt_tap_begin chose it). Call between prompt_tap_begin / prompt_tap_finish.
    bool prompt_tap_f32(int32_t lane, int32_t tap_idx, int32_t dst_row, int32_t n_rows, const float * x_f32,
                        void * stream0, std::string & err);
    // Decode/verify: copy [n_rows][hidden_size] F32 rows on Card 0 into slot_mixed_tap(slot, tap_idx) + row0 * D.
    // One kernel launch on stream0 and no device switch, so it may be recorded into a CUDA/HIP graph.
    bool decode_tap_f32(int32_t slot, int32_t tap_idx, int32_t row0, int32_t n_rows, const float * x_f32,
                        void * stream0, std::string & err);
    // Commit: inject the first n_rows rows of every slot_mixed_tap(slot, *) as positions [pos0, pos0 + n_rows).
    bool commit_decode_taps(int32_t slot, int64_t pos0, int32_t n_rows, void * stream0, std::string & err);

    // Reset or truncate a slot's W=2048 sliding-window KV ring on Card 0.
    bool reset_slot(int32_t slot, void * stream0, std::string & err);
    bool truncate_slot(int32_t slot, int64_t n_keep, void * stream0, std::string & err);

    // Inject newly committed target rows [pos0 .. pos0 + n_rows - 1] from raw taps [n_rows][D] on Card 0.
    bool inject_f32(int32_t slot, int64_t pos0, int32_t n_rows, const float * const * taps, void * stream0,
                    std::string & err);
    bool inject_f16(int32_t slot, int64_t pos0, int32_t n_rows, const uint16_t * const * taps, void * stream0,
                    std::string & err);

    // Compute hc_stream_mean on Card 0 & Card 1 from slot's recorded (x, inject, out), P2P-assemble on Card 0,
    // and inject rows [0..n_rows-1] at positions [pos0 .. pos0 + n_rows - 1] into slot's W=2048 KV ring.
    bool inject_from_records(int32_t slot, int64_t pos0, int32_t n_rows, void * stream0, void * stream1,
                             std::string & err);

    // Run the 5-layer b=block_size parallel DFlash2 block on Card 0 for anchor at `pos`.
    // Writes:
    //   out_hidden_f32: [d_want][hidden_size] F32 on Card 0 (rows 1..d_want after final RMSNorm)
    //   out_hp_host:    [d_want][selector_rank] F32 on host (out_hidden @ hidden_projection.T)
    bool run_block(int32_t slot, int64_t pos, const float * anchor_embd_f32, const float * mask_embd_f32,
                   int32_t d_want, float * out_hidden_f32, float * out_hp_host, void * stream0, std::string & err);

    // Same block forward from a caller-built block input: block_in_f32 = [block_size][hidden_size] F32 on Card 0
    // (row 0 = anchor token embedding, rows 1.. = mask token embedding, all from the TARGET's token_embd).
    bool run_block_rows(int32_t slot, int64_t pos, const float * block_in_f32, int32_t d_want,
                        float * out_hidden_f32, float * out_hp_host, void * stream0, std::string & err);

    // Decoupled draft API for targets that own their embedding + lm_head (fn/qwen35/): the caller writes the anchor
    // token's full [hidden_size] F32 embedding to anchor_embd_dev() (and once, the mask token's to mask_embd_dev()),
    // then this runs the block at anchor position `pos` and returns:
    //   draft_hidden_dev(): [d_want][hidden_size] F32 on Card 0, after DFlash2's own final norm (feed the target's
    //                       lm_head directly; NOT the target's output_norm)
    //   hp_pinned_host():   [d_want][selector_rank] F32 for select_tokens (valid after stream0 is synchronized)
    bool draft_block_hidden(int32_t slot, int64_t pos, int32_t d_want, void * stream0, std::string & err);

    // Host-side candidate selector (greedy argmax chain).
    bool select_tokens(int32_t anchor_tok, int32_t d_want, const float * hp_host,
                       const float * top16_vals_host, const int32_t * top16_ids_host,
                       int32_t * prop_out, float * probs_out = nullptr) const;

    // Host-side candidate selector with temperature sampling (temp > 0):
    // Samples prop_out[m] from softmax(scores / temp) over the 16 candidates, and writes the exact 16-entry
    // proposal distribution into q_ids_out[m * 16 ..] and q_probs_out[m * 16 ..] for lossless rejection sampling.
    bool select_tokens_sampled(int32_t anchor_tok, int32_t d_want, const float * hp_host,
                               const float * top16_vals_host, const int32_t * top16_ids_host,
                               float temp, float top_p, float min_p, uint64_t & rng_state,
                               int32_t * prop_out, int32_t * q_ids_out, float * q_probs_out, int32_t * q_n_out = nullptr) const;

    // Utility: merge two cards' local top-K lists [d_want][K] into one global top-K [d_want][K].
    static void merge_top_k(int32_t d_want, int32_t k,
                            const float * v0, const int32_t * id0,
                            const float * v1, const int32_t * id1,
                            float * out_v, int32_t * out_id);

    // GPU helpers (usable on any card):
    static bool top16_reduce(const float * logits, int32_t rows, int32_t n_cols, int32_t id_offset,
                             float * out_vals_dev, int32_t * out_ids_dev, void * stream, std::string & err);
    static bool embed_gather_q8(const uint8_t * table_q8, int32_t tok, int32_t n_own, float * dst_f32,
                                void * stream, std::string & err);

    // Qwen4 only: gather 1 full token embedding [2048] F32 onto Card 0 dst_dev from Card 0 & Card 1 Q8_0 halves.
    bool gather_full_embd_q8(const uint8_t * embd0, const uint8_t * embd1, int32_t tok, float * dst_dev0,
                             void * stream0, void * stream1, std::string & err);

    // Pre-allocated Card 0 / Card 1 scratch buffers for target::dflash2_step (no per-step cudaMalloc).
    float *   mask_embd_dev() const;
    float *   anchor_embd_dev() const;
    float *   draft_hidden_dev() const;        // [max_draft_out][hidden_size] F32 on Card 0
    int8_t *  lm_x_codes(int32_t card) const;  // [max_draft_out][hidden_size] I8 on card
    float *   lm_x_scales(int32_t card) const; // [max_draft_out][64][2] F32 on card
    float *   lm_top16_v(int32_t card) const;  // [max_draft_out][16] F32 on card
    int32_t * lm_top16_id(int32_t card) const; // [max_draft_out][16] I32 on card
    void *    sync_event_c0() const;           // cudaEvent_t on dev0
    void *    sync_event_c1() const;           // cudaEvent_t on dev1
    float *   hp_pinned_host() const;          // [max_draft_out][selector_rank] pinned host buffer

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace fn::dflash2
