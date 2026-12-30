#pragma once

// Native CUDA/HIP DFlash2 parallel speculative drafter for FNFL.
// Targets: Qwen4-35B-A3B-Dflash2 (hidden 2048, 4-stream HC taps via fn/runtime/) and dense targets such as
// z-lab/Qwen3.8-27B-DFlash2 (hidden 5120, single-stream taps via fn/qwen35/). Every size comes from config.json.
// Pure C++ public header (no CUDA includes) so runtime.h / target.h can reference it cleanly.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::samp { struct qlist; }

namespace fn::dflash2 {

constexpr int32_t max_taps      = 8;
constexpr int32_t max_block     = 16;
constexpr int32_t max_draft_out = 15;
constexpr int32_t selector_k    = 16;
constexpr int32_t max_rec_rows  = 16;
constexpr int32_t k_far_chunk        = 16;
constexpr int32_t k_far_capacity     = 32768;
constexpr int32_t k_far_max_chunks   = k_far_capacity / k_far_chunk;
constexpr int32_t k_far_max_select   = 32;
constexpr int32_t k_prompt_tap_rows  = 8192;

// 2-level hierarchical far-KV index, used when far_capacity > k_far_capacity (up to 1M tokens):
//   level 2 (VRAM): per super-chunk of 16 child chunks (256 tokens) and KV head, the FP16 mean key plus the per-dim
//                   max/min envelope of the 16 child mean keys, and the max/min chunk position of its children;
//   level 1 (mapped pinned host RAM): the int8 K/V rows, scales, positions, and the per-chunk FP16 mean keys.
// Retrieval scores every super-chunk in VRAM, keeps the top S, then scores only their 16 * S child chunks.
constexpr int32_t k_far_super_chunk      = 256;
constexpr int32_t k_far_super_children   = k_far_super_chunk / k_far_chunk; // 16
constexpr int32_t k_far_hier_capacity    = 1048576;
constexpr int32_t k_far_hier_max_super   = k_far_hier_capacity / k_far_super_chunk; // 4096
constexpr int32_t k_far_hier_max_select  = 64;  // max S (top super-chunks kept by stage 1)
constexpr int32_t k_far_hier_def_select  = 64;  // default S: 1024 candidate child chunks (~1.6% of 1M tokens)
// Super score = max(q.mean + gamma * envelope term, q.outlier); gamma 0 = never above the best child, 1 = box UB.
constexpr float   k_far_hier_def_gamma   = 0.25f;

// Far retrieval modes of the standalone far_index (see below).
enum class far_mode : int32_t {
    resident = 0, // the existing single-level kernels (capacity <= k_far_capacity, everything in VRAM)
    flat     = 1, // single-level exact scan over every chunk mean key, any capacity (the brute-force baseline)
    hier     = 2, // 2-level hierarchical retrieval
};

// Where the level-1 arrays (int8 K/V, scales, positions, chunk mean keys) live.
enum class far_placement : int32_t {
    automatic = 0, // VRAM when capacity <= k_far_capacity, mapped pinned host RAM above
    vram      = 1,
    host      = 2,
};

// Standalone single-slot far-KV archive + retrieval, built from the same kernels the engine uses. It lets
// fnfl-dflash2-test check and benchmark 32K..1M-token retrieval without a draft checkpoint.
class far_index {
public:
    far_index();
    ~far_index();
    far_index(const far_index &) = delete;
    far_index & operator=(const far_index &) = delete;

    // capacity: tokens, rounded up to a multiple of k_far_super_chunk, at most k_far_hier_capacity.
    // ksum_vram: keep the chunk mean keys in VRAM even when the rest of level 1 is on the host.
    bool init(int32_t n_layers, int32_t n_kv, int32_t capacity, int32_t device, far_placement placement,
              bool ksum_vram, std::string & err);
    void destroy();

    bool reset(void * stream, std::string & err);
    bool truncate(int64_t n_keep, void * stream, std::string & err);
    // Archive rows [pos0, pos0 + n_rows) of one layer: k16 = [n_rows][n_kv][128] FP16, v = [n_rows][n_kv][128] F32,
    // both on the device. Layer 0 owns the position bookkeeping, so write layer 0 first for every row range.
    bool write(int32_t layer, int64_t pos0, int32_t n_rows, const uint16_t * k16_dev, const float * v_dev,
               void * stream, std::string & err);
    // Select the top_k (<= k_far_max_select) far chunks of `layer` for a query at position `pos` with a sliding
    // window of `win` tokens; q_dev = [n_q][128] F32 on the device (GQA groups are averaged per KV head as in the
    // engine). gather: also dequantize + re-RoPE the selection into VRAM staging, as the engine's attention reads it.
    bool retrieve(int32_t layer, far_mode mode, const float * q_dev, int32_t n_q, int32_t top_k, int32_t win,
                  int64_t pos, bool gather, void * stream, std::string & err);
    // Copy the last selection to the host: sel = [n_kv][k_far_max_select] chunk slots (ascending position),
    // nsel = [n_kv]. Synchronizes `stream`.
    bool read_selection(std::vector<int32_t> & sel, std::vector<int32_t> & nsel, void * stream, std::string & err);
    // Copy the last gather to the host: k16 / v16 = [n_kv][k_far_max_select * k_far_chunk][128] FP16 bits (far
    // window order), valid = [n_kv][k_far_max_select * k_far_chunk]. Synchronizes `stream`.
    bool read_gather(std::vector<uint16_t> & k16, std::vector<uint16_t> & v16, std::vector<int8_t> & valid,
                     void * stream, std::string & err);
    // Copy one layer's chunk mean keys ([n_chunks][n_kv][128] FP16 bits) and chunk positions ([n_chunks]) to the host.
    bool read_chunk_means(int32_t layer, std::vector<uint16_t> & ksum, std::vector<int64_t> & cpos, void * stream,
                          std::string & err);

    void    set_super_select(int32_t s);   // S, clamped to [1, k_far_hier_max_select]
    void    set_gamma(float g);
    int32_t super_select() const;
    float   gamma() const;
    int32_t capacity() const;
    int32_t n_chunks() const;
    int32_t n_super() const;
    bool    level1_on_host() const;
    bool    ksum_on_host() const;
    size_t  vram_bytes() const;
    size_t  host_bytes() const;
    // Bytes a retrieve() of `mode` reads, per layer and call (summaries, candidate keys, positions; + gathered rows).
    size_t  bytes_per_retrieve(far_mode mode, int32_t top_k, bool gather) const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// Source weight format for building a compact draft-only Q4_0 lm_head copy.
enum class lm_head_src_fmt : int32_t {
    dp2_q8_0 = 0, // DP2-packed GPU Q8_0 (fn::dense::pack)
    dp2_q6_k = 1, // DP2-packed GPU Q6_K (fn::dense::pack)
    dp2_q5_k = 2, // DP2-packed GPU Q5_K (fn::dense::pack)
    raw_q8_0 = 3, // Standard GGUF Q8_0 rows on device
    raw_q6_k = 4, // Standard GGUF Q6_K rows on device
    raw_q5_k = 5, // Standard GGUF Q5_K rows on device
    f32      = 6, // Dense F32 [n_vocab][k] rows on device
};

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
    bool    far_hier        = false; // far_capacity > k_far_capacity: 2-level index, level 1 in mapped host RAM
    int32_t far_super_select = k_far_hier_def_select; // S for the hierarchical path
    float   far_super_gamma  = k_far_hier_def_gamma;
    int32_t num_target_layers = 0;   // config.json "num_target_layers" (0 = not given)
    bool    q8_weights      = false; // true: q/k/v/o/gate/up/down + fc stored as Q8 (int8 + per-32 FP16 scales)
    bool    q4_weights      = false; // true: native GGUF Q4_K or Q4_0 draft weights
    bool    from_gguf       = false; // true: loaded from a GGUF file (-md dflash-*.gguf)
    bool    has_tok_norm    = false; // true: optional token_embd_norm.weight present
    float   logit_scale     = 0.0f;  // optional draft logit scale (0 = disabled)
    float   softcap         = 0.0f;  // optional draft final logit softcap (0 = disabled)
    bool    softcap_post    = false; // optional selector_softcap_after_correction
    std::vector<int32_t> target_layer_ids; // from config.json or GGUF dflash.target_layers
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
    // far_capacity (tokens, used when retrieve_chunks > 0): 0 = CHINOOK_DFLASH2_FAR_CAP or k_far_capacity. Up to
    // k_far_capacity keeps the resident single-level far archive in VRAM; above it (up to k_far_hier_capacity) the
    // archive moves to mapped pinned host RAM behind the 2-level index (S from CHINOOK_DFLASH2_FAR_SUPER;
    // CHINOOK_DFLASH2_FAR_KSUM_VRAM=1 keeps the chunk mean keys in VRAM: 32 MiB per layer at 1M with n_kv = 2).
    bool init(const std::string & model_path, int32_t n_slots, int32_t dev0, bool tap_pre, std::string & err,
              int32_t dev1 = -1, int32_t retrieve_chunks = 0, int32_t prompt_lanes = 2, int32_t far_capacity = 0);
    void destroy();

    bool           ready() const;
    const config & cfg() const;
    int32_t        device() const;
    int32_t        n_taps() const;
    int32_t        tap_layer(int32_t idx) const;        // prompt_path layer index (sub=0 S after hct_mix)
    int32_t        tap_record_layer(int32_t idx) const; // decode/verify records_after layer index (tap_layer - 1)
    int32_t        retrieve_chunks() const;
    int32_t        far_capacity() const;
    bool           far_hierarchical() const;
    size_t         far_host_bytes() const;   // mapped pinned host bytes of the hierarchical far archives
    bool           q8_weights() const;
    bool           q4_weights() const;
    bool           has_tok_norm() const;
    size_t         weight_bytes() const;     // device bytes of the draft weights on Card 0
    size_t         workspace_bytes() const;  // all other device bytes (KV rings, taps, workspaces) on Card 0

    // Optional slot KV ring serialization (for RAM / FSB1 v2 NVMe state blobs)
    size_t         slot_state_bytes() const;
    bool           save_slot_state(int32_t slot, void * dst, size_t bytes, void * stream0, std::string & err) const;
    bool           load_slot_state(int32_t slot, const void * src, size_t bytes, void * stream0, std::string & err);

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
    // Only the rows the draft needs run (block_rows_for in dflash2.cu), at most block_size.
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
    bool draft_block_hidden(int32_t slot, int64_t pos, int32_t d_want, void * stream0, std::string & err,
                            bool copy_hp_to_host = true);

    // Multi-slot joint DFlash2 draft helpers: run a slot's cached block graph and copy its [d_want] hidden and
    // selector-projection rows into contiguous row offset `row_off` of joint_hidden_dev() / joint_hp_dev().
    bool run_block_joint_slot(int32_t slot, int64_t pos, int32_t d_want, int32_t row_off,
                              void * stream0, std::string & err);
    // Batched multi-slot DFlash2 block forward (2..4 slots in one 5-layer Tensor Core pass on Card 0).
    // Sets used_batched = false (returns true) when unsupported so the caller can fall back to run_block_joint_slot.
    bool run_block_joint_batched(int32_t nm, const int32_t * slots, const int64_t * positions,
                                 const int32_t * anchor_toks, int32_t dd,
                                 const uint8_t * embd0, const uint8_t * embd1,
                                 void * stream0, void * stream1, bool & used_batched, std::string & err);
    float * joint_hidden_dev() const;
    float * joint_hp_dev() const;

    bool merge_and_select_greedy_gpu_joint(int32_t nm, const int32_t * anchor_toks, int32_t dd, bool two_cards,
                                           const float * top16_v0_dev, const int32_t * top16_i0_dev,
                                           const float * top16_v1_dev, const int32_t * top16_i1_dev,
                                           void * stream0, void * stream1,
                                           int32_t * prop_out, float * probs_out, std::string & err) const;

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
                               int32_t * prop_out, int32_t * q_ids_out, float * q_probs_out,
                               int32_t * q_n_out = nullptr, int32_t top_k = 0) const;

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

    // Part A: Lossless draft-only Q4_0 lm_head + fused per-CTA top-16 reduction (inspired by sunjeewa/amperegen).
    // Builds compact block-32 symmetric Q4_0 copies (18 B / 32 weights) of target lm_head on Card 0 (and Card 1 when
    // w_dev1 != nullptr). Opt-in via CHINOOK_DFLASH2_Q4_HEAD=1 (default 0; clean fallback on OOM).
    bool init_draft_lm_head_q4(int32_t n_vocab_card, int32_t k, lm_head_src_fmt fmt,
                               const uint8_t * w_dev0, const uint8_t * w_dev1,
                               void * stream0, void * stream1, std::string & err);
    bool draft_lm_head_ready() const;
    bool draft_lm_head_top16(int32_t card, int32_t rows, const int8_t * x_codes, const float * x_scales,
                             int32_t id_offset, float * out_vals_dev, int32_t * out_ids_dev,
                             void * stream, std::string & err) const;
    static bool q4_lm_head_top16(const uint8_t * q4_qs, const uint16_t * q4_d, int32_t n_vocab, int32_t k,
                                 int32_t rows, const int8_t * x_codes, const float * x_scales,
                                 int32_t id_offset, float * out_vals_dev, int32_t * out_ids_dev,
                                 void * stream, std::string & err);

    // Part B: Zero-VRAM pinned-mapped host-RAM GPU CandidateSelector walk + TP2 top-16 merge
    // (inspired by sunjeewa/amperegen). Controlled by CHINOOK_DFLASH2_GPU_SEL=1/0 (default 1 when mapped pointers work).
    bool gpu_selector_ready() const;
    bool merge_and_select_greedy_gpu(int32_t anchor_tok, int32_t d_want, bool two_cards,
                                     const float * top16_v0_dev, const int32_t * top16_i0_dev,
                                     const float * top16_v1_dev, const int32_t * top16_i1_dev,
                                     void * stream0, void * stream1,
                                     int32_t * prop_out, float * probs_out, std::string & err) const;
    bool merge_and_select_greedy_gpu_dev(int32_t anchor_tok, int32_t d_want, bool two_cards,
                                         const float * top16_v0_dev, const int32_t * top16_i0_dev,
                                         const float * top16_v1_dev, const int32_t * top16_i1_dev,
                                         void * stream0, void * stream1,
                                         int32_t * d_prop_out, float * d_probs_out, std::string & err) const;
    bool select_tokens_greedy_gpu(int32_t anchor_tok, int32_t d_want,
                                  const float * top16_vals_dev, const int32_t * top16_ids_dev,
                                  void * stream0, int32_t * prop_out, float * probs_out, std::string & err) const;

    // GPU sampled CandidateSelector walk (path::topk): writes exact q_list directly on Card 0, P2P-unpacks compact
    // top-16 packets into Card 1's q_list on stream1, and returns sampled proposals + selected probabilities.
    bool merge_and_select_sampled_gpu(int32_t anchor_tok, int32_t d_want, bool two_cards,
                                      const float * top16_v0_dev, const int32_t * top16_i0_dev,
                                      const float * top16_v1_dev, const int32_t * top16_i1_dev,
                                      float temp, float top_p, float min_p, uint64_t & rng_state,
                                      fn::samp::qlist * q_list_c0, fn::samp::qlist * q_list_c1,
                                      void * stream0, void * stream1,
                                      int32_t * prop_out, float * probs_out, std::string & err,
                                      int32_t top_k = 0) const;
    bool merge_and_select_sampled_gpu_joint(int32_t nm, const int32_t * anchor_toks, int32_t dd, bool two_cards,
                                            const bool * slot_sampled,
                                            const float * temp, const float * top_p, const float * min_p,
                                            uint64_t * const * rng_states,
                                            fn::samp::qlist * const * q_list_c0, fn::samp::qlist * const * q_list_c1,
                                            const float * top16_v0_dev, const int32_t * top16_i0_dev,
                                            const float * top16_v1_dev, const int32_t * top16_i1_dev,
                                            void * stream0, void * stream1,
                                            int32_t * prop_out, float * probs_out, std::string & err,
                                            const int32_t * top_k = nullptr) const;

    // Qwen4 only: gather 1 full token embedding [2048] F32 onto Card 0 dst_dev from Card 0 & Card 1 Q8_0 halves.
    bool gather_full_embd_q8(const uint8_t * embd0, const uint8_t * embd1, int32_t tok, float * dst_dev0,
                             void * stream0, void * stream1, std::string & err);

    // Pre-allocated Card 0 / Card 1 scratch buffers for target::dflash2_step (no per-step cudaMalloc).
    float *   mask_embd_dev() const;
    float *   anchor_embd_dev() const;
    float *   draft_hidden_dev() const;        // [max_draft_out][hidden_size] F32 on Card 0
    int8_t *  lm_x_codes(int32_t card) const;  // [max_draft_out][hidden_size] I8 on card
    float *   lm_x_scales(int32_t card) const; // [max_draft_out][hidden_size/32][2] F32 on card
    float *   lm_top16_v(int32_t card) const;  // [max_draft_out][16] F32 on card
    int32_t * lm_top16_id(int32_t card) const; // [max_draft_out][16] I32 on card
    float *   lm_top16_v_pinned(int32_t card) const;  // [max_draft_out][16] pinned host
    int32_t * lm_top16_id_pinned(int32_t card) const; // [max_draft_out][16] pinned host
    void *    sync_event_c0() const;           // cudaEvent_t on dev0
    void *    sync_event_c1() const;           // cudaEvent_t on dev1
    float *   hp_pinned_host() const;          // [max_draft_out][selector_rank] pinned host buffer

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

// ---- Host-side drafter policies for single-slot DFlash2 targets (fn/qwen35/, fn/qwen35moe/) ----

// The adaptive draft depth (--fnfl-adaptive-d 1): a self-measuring throughput hysteresis over closed speculative steps
// of one drafter (same rule as fn/inkling2's DSpark depth). Per depth n it keeps the EMA wall (ms) of a step drafting
// n rows (draft + verify + commit) and per draft position j the EMA of P(accepted >= j) (sampled up to the rows
// drafted); tokens(n) = 1 + sum_{j <= n} reach[j], throughput(n) = tokens(n) / wall(n). Down one when two decided steps
// in a row accept nothing or the shallower depth's throughput beats the current one by the margin; up one after two
// full-runway steps in a row unless a fresh reading of the deeper depth says it loses (a reading older than k_stale
// steps is probed again). A change waits k_cool steps. Off: depth() is the fixed depth, observe() does nothing.
// Measured on the box it runs on (no per-GPU price tables), so it needs no retuning for RDNA2 vs Volta.
struct depth_policy {
    static constexpr double  k_w         = 0.125; // EMA weight: a ~8-step memory
    static constexpr double  k_margin    = 0.03;  // the throughput hysteresis band
    static constexpr double  k_row_guess = 0.08;  // a draft row's wall share before two depths are measured
    static constexpr int32_t k_cool      = 3;     // decided steps between changes
    static constexpr int32_t k_stale     = 64;    // steps after which a depth's reading is re-probed
    static constexpr int32_t k_n         = max_draft_out + 1; // depths 1 .. max_draft_out (15)

    bool    on = false;
    int32_t lo = 1, hi = 1, start = 1, d = 1;
    int32_t full_run = 0, zero_run = 0, cool = 0;
    int64_t obs           = 0;
    double  reach[k_n]    = {};
    double  wall[k_n]     = {};
    int64_t wall_obs[k_n] = {};
    // statistics (kept across resets)
    int64_t hist[k_n] = {};
    int64_t ups = 0, downs = 0;

    void arm(int32_t lo_, int32_t hi_, int32_t start_) {
        on    = true;
        lo    = std::max(1, lo_);
        hi    = std::max(lo, std::min(k_n - 1, hi_));
        start = std::max(lo, std::min(hi, start_));
        reset();
    }

    // a new conversation: the start depth, no readings
    void reset() {
        d        = start;
        full_run = 0;
        zero_run = 0;
        cool     = 0;
        obs      = 0;
        for (int32_t j = 0; j < k_n; ++j) {
            reach[j]    = -1.0;
            wall[j]     = -1.0;
            wall_obs[j] = 0;
        }
    }

    int32_t depth(int32_t fixed) const { return on ? d : fixed; }

    double tokens(int32_t n) const {
        double t = 1.0, r1 = 1.0, r2 = 1.0; // r1: reach[j - 1], r2: reach[j - 2] (reach[0] = 1)
        for (int32_t j = 1; j <= n; ++j) {
            const double r = reach[j] >= 0.0 ? reach[j] : (r2 > 1e-9 ? std::min(1.0, r1 * r1 / r2) : 0.0);
            t += r;
            r2 = r1;
            r1 = r;
        }
        return t;
    }

    // the wall of one more draft row: the slope between the measured depths furthest apart
    double row_ms() const {
        int32_t a = -1, b = -1;
        for (int32_t n = 1; n < k_n; ++n) {
            if (wall[n] >= 0.0) {
                a = a < 0 ? n : a;
                b = n;
            }
        }
        if (a >= 0 && b > a) {
            return std::max(0.0, (wall[b] - wall[a]) / static_cast<double>(b - a));
        }
        return a >= 0 ? k_row_guess * wall[a] : 0.0;
    }

    double tput(int32_t n) const {
        const double w = wall[n] >= 0.0 ? wall[n] : wall[d] + static_cast<double>(n - d) * row_ms();
        return w > 1e-6 ? tokens(n) / w : 0.0;
    }

    // one closed speculative step of this drafter: n rows drafted (the depth asked, fewer near the context or budget
    // end, at an EOG or a tau cut), acc accepted by the verify, the step's wall ms
    void observe(int32_t n, int32_t acc, double ms) {
        if (!on || n <= 0 || n >= k_n) {
            return;
        }
        ++obs;
        ++hist[n];
        for (int32_t j = 1; j <= n; ++j) {
            const double r = acc >= j ? 1.0 : 0.0;
            reach[j]       = reach[j] < 0.0 ? r : reach[j] + k_w * (r - reach[j]);
        }
        wall[n]     = wall[n] < 0.0 ? ms : wall[n] + k_w * (ms - wall[n]);
        wall_obs[n] = obs;
        if (n != d) {
            return; // a capped step: sampled, no decision
        }
        full_run = acc >= n ? full_run + 1 : 0;
        zero_run = acc <= 0 ? zero_run + 1 : 0;
        if (cool > 0) {
            --cool;
            return;
        }
        const double t_cur = tput(d);
        int32_t      nd    = d;
        if (d > lo && (zero_run >= 2 || tput(d - 1) > t_cur * (1.0 + k_margin))) {
            nd = d - 1;
        } else if (d < hi && full_run >= 2) {
            const bool fresh = wall[d + 1] >= 0.0 && obs - wall_obs[d + 1] <= k_stale;
            if (!fresh || tput(d + 1) >= t_cur * (1.0 - k_margin)) {
                nd = d + 1;
            }
        }
        if (nd == d) {
            return;
        }
        (nd > d ? ups : downs) += 1;
        d        = nd;
        cool     = k_cool;
        full_run = 0;
        zero_run = 0;
    }
};

// Hybrid MTP + DFlash2 routing (--fnfl-hybrid): an online per-conversation throughput bandit (the same schedule as
// fn/runtime's hybrid_pick). Warm-up: kWarm steps on the arm that usually wins at this context length (DFlash2 from
// 4096 tokens on), kWarm on the other; then the faster EMA tok/s arm (DFlash2 needs a 2% edge), with kProbe steps of
// the other arm every kEvery steps so a drift in either rate is noticed. reset() on a fresh conversation.
struct hybrid_pick {
    static constexpr int32_t k_mtp = 0, k_df2 = 1;
    double  rate[2] = {0.0, 0.0}; // EMA tokens/ms: 0 = MTP, 1 = DFlash2
    int32_t seen[2] = {0, 0};
    int32_t steps   = 0;
    int64_t used[2] = {0, 0};     // statistics (kept across resets)

    void reset() {
        rate[0] = rate[1] = 0.0;
        seen[0] = seen[1] = 0;
        steps   = 0;
    }

    int32_t choose(int64_t ctx_n) const {
        constexpr int32_t kWarm = 3, kEvery = 96, kProbe = 2;
        const int32_t first = (ctx_n >= 4096) ? k_df2 : k_mtp;
        if (steps < kWarm) return first;
        if (steps < 2 * kWarm) return 1 - first;
        const int32_t best = (rate[k_df2] > rate[k_mtp] * 1.02) ? k_df2 : k_mtp;
        return ((steps - 2 * kWarm) % kEvery >= kEvery - kProbe) ? (1 - best) : best;
    }

    // one closed speculative step drafted by `arm`: tokens emitted over wall ms
    void observe(int32_t arm, int32_t tokens, double wall_ms) {
        if (arm < 0 || arm > 1 || wall_ms <= 1e-3) return;
        const double r = static_cast<double>(tokens) / wall_ms;
        rate[arm] = (seen[arm] == 0) ? r : (0.75 * rate[arm] + 0.25 * r);
        ++seen[arm];
        ++used[arm];
        ++steps;
    }
};

} // namespace fn::dflash2
