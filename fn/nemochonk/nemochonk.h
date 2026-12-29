// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#pragma once

// Public host-side interface for fn/nemochonk/ (no CUDA headers; obeys fn/tools/check-includes.py).

#include "nemochonk_types.h"

#include <memory>
#include <string>
#include <vector>

namespace fn::nemochonk {

// Read and validate all Nemochonk GGUF hyperparameters and expected tensors (both trunk and MTP GGUFs).
bool load_manifest(const std::string & gguf_path, NemochonkManifest & out, std::string & err);

// Human-readable one-paragraph summary of a loaded manifest.
std::string format_manifest_summary(const NemochonkManifest & m);

struct MtpStats {
    int64_t steps = 0;
    int64_t total_drafted = 0;
    int64_t total_accepted = 0;
    int64_t total_emitted = 0;
    double  ms_draft = 0.0;
    double  ms_verify = 0.0;
    double  ms_commit = 0.0;
};

struct NemochonkLoadOptions {
    int     kv_gpu           = -1;    // Optional 3rd GPU for KV/indexer offload (-1 = off)
    bool    host_embd        = false; // Place token_embd in mapped pinned host RAM
    bool    reserve_for_mtp  = true;  // Reserve VRAM for pinned blk.40 MTP when planning/offloading
    bool    force_offload    = false; // Force host-RAM expert offload even if model fits in VRAM
    int64_t expert_cache_mib = -1;    // Per-card hot-expert VRAM pool cap in MiB (-1 = auto, >=0 forces offload)
    int32_t device_cap_mib   = -1;    // Per-GPU total VRAM ceiling in MiB (-1 = uncapped, matches --fnfl-device-cap-mib)
    int     pf_max_b         = 0;     // Prefill batch size (0 = auto: 2048 resident / 512 offload)
    int     n_slots          = 1;     // Number of independent serving slots (1..4; max_ctx is per-slot)
    std::string mtp_path_hint;        // Optional path to external MTP GGUF for exact VRAM reservation
};

// 1-GPU (TP=1) or 2-GPU (TP=2) Trunk Engine for Mistral 5 Nano (40 layers, LatentMoE + Q8_0 trunk).
class NemochonkEngine {
public:
    NemochonkEngine();
    ~NemochonkEngine();
    NemochonkEngine(const NemochonkEngine &) = delete;
    NemochonkEngine & operator=(const NemochonkEngine &) = delete;

    // Load the 40-layer GGUF across devices (gpu0, gpu1) in TP=2, or on gpu0 alone in TP=1 when gpu1 < 0 || gpu1 == gpu0.
    bool load(const std::string & gguf_path, int gpu0, int gpu1, int max_ctx,
              const NemochonkLoadOptions & opt, std::string & err);
    bool load(const std::string & gguf_path, int gpu0, int gpu1, int max_ctx, std::string & err, int kv_gpu = -1) {
        NemochonkLoadOptions opt;
        opt.kv_gpu = kv_gpu;
        return load(gguf_path, gpu0, gpu1, max_ctx, opt, err);
    }

    // Clear all GDP recurrent states, conv states, and KV/indexer caches on the active slot (or a specific slot).
    void reset();
    void reset_slot(int slot_id);
    int  num_slots() const;
    int  active_slot() const;
    void set_active_slot(int slot_id);
    int  prefill_chunk_size() const;

    // Optional pre-encoded vision embedding span overlaid onto token embeddings during prefill.
    struct ImageEmbedSpan {
        int           offset   = 0;        // prompt token position where this image begins
        int           n_tokens = 0;        // number of consecutive embedding rows [n_tokens, n_embd]
        const float * embeds   = nullptr;  // host F32 pointer, alive across the prefill call
    };

    // Resumable chunked prefill helpers for multi-slot interleaving (operate on the active slot).
    // prepare_prefill_cached restores the deepest valid prefix checkpoint (< n_tokens) or resets the slot,
    // returning start_pos. prefill_chunk runs a single chunk (<= prefill_chunk_size()) at pos0; when is_final
    // is true, returns the greedy next token (and populates last logits state for compute_last_logits).
    int     prepare_prefill_cached(const int32_t * tokens, int n_tokens, int max_reuse = -1);
    int32_t prefill_chunk(const int32_t * tokens, int n_tokens, int pos0, bool is_final,
                          bool * out_error = nullptr, bool save_cp_if_full = false,
                          const ImageEmbedSpan * images = nullptr, int n_images = 0);
    void    commit_prefill_tokens(const int32_t * tokens, int n_tokens);
    void    abort_prefill_cache();

    // Run one token through all 40 trunk layers and return the greedy next token ID.
    // Call sequentially with pos = 0, 1, 2, ... (prefill tokens + decode tokens).
    int32_t step_greedy(int32_t token_id, int pos);
    // Batched Tensor-Core prefill from pos=0 (or continuing at pos0); returns greedy next token after last prompt token.
    // Optional progress(done, total, user) callback returns false to cancel between chunks (sets *out_cancelled).
    // Real GPU/BLAS failures set *out_error (when non-null) and return -1 without setting *out_cancelled.
    using PrefillProgressFn = bool (*)(int done, int total, void * user);
    int32_t prefill_batch(const int32_t * tokens, int n_tokens, int pos0 = 0,
                          PrefillProgressFn progress = nullptr, void * user = nullptr,
                          bool * out_cancelled = nullptr, bool * out_error = nullptr,
                          const ImageEmbedSpan * images = nullptr, int n_images = 0);
    void    enable_prefix_cache(bool on, int checkpoint_stride = 4096);
    int32_t prefill_cached(const int32_t * tokens, int n_tokens, int * out_reused_tokens = nullptr,
                           PrefillProgressFn progress = nullptr, void * user = nullptr,
                           bool * out_cancelled = nullptr, bool * out_error = nullptr,
                           const ImageEmbedSpan * images = nullptr, int n_images = 0,
                           int max_reuse = -1);
    // Compute full vocab logits [n_vocab] from the last step/prefill normalized hidden state (for stochastic sampling).
    void compute_last_logits(std::vector<float> & out_logits);

    // Load the depth-1 (rolled K<=3) MTP draft head (blk.40) from its GGUF (TP=1 or TP=2 matching the trunk).
    bool load_mtp(const std::string & mtp_gguf_path, std::string & err);
    bool mtp_loaded() const;

    // Run one lossless greedy MTP speculative step (draft K in 1..3, bit-exact B=4 verify + GDP snapshot commit).
    // Appends the a+1 newly emitted tokens (a accepted drafts + 1 bonus/correction token) to out_tokens.
    int step_greedy_mtp(int32_t last_tok, int cur_pos, int draft_k, std::vector<int32_t> & out_tokens,
                        int * out_draft_k = nullptr);
    // Speculative rejection sampling MTP step for temperature > 0 (Leviathan et al. 2023).
    // Uses the exact same (top_k -> top_p -> min_p -> temperature) distribution as fn::runtime::host_sampler.
    int step_sampled_mtp(int32_t last_tok, int cur_pos, int draft_k,
                         float temperature, float top_p, int top_k, uint64_t & rng_state,
                         std::vector<int32_t> & out_tokens, float min_p = 0.0f,
                         int * out_draft_k = nullptr);
    void set_prompt_lookup(bool on, int max_ngram = 16);
    long prompt_lookup_hits() const;
    void set_splitkv(bool on);
    void set_overlap_allreduce(bool on);
    void set_adaptive_mtp(bool on);
    void reset_mtp_stats();
    MtpStats mtp_stats() const;

    // Opt-in 3-stream Hyper-Connection residual directional ablation (disabled by default;
    // zero overhead when off). Loads unit-normalized direction vector(s) from either a raw
    // little-endian float32 file of shape [D], [3*D], [n_layer, D], or [n_layer, 3*D], or a
    // GGUF file containing F32/F16/BF16 tensor "ablate.direction" or per-layer
    // "blk.{il}.ablate.direction" ([D] or [3*D]). Applies S <- S - scale * (S . r) * r after
    // attention/GDP and FFN/MoE hc_write on trunk layers [layer_start, layer_end] (inclusive;
    // layer_end < 0 defaults to n_layer - 1). Invalidates captured graphs and slot caches.
    bool load_ablation(const std::string & path, float scale, int layer_start, int layer_end,
                       std::string & err);
    void clear_ablation();
    bool ablation_enabled() const;
    std::string ablation_summary() const;

    const NemochonkConfig & config() const;
    int num_cards() const;
    bool mtp_eligible() const;
    bool p2p_enabled() const;
    const char * p2p_mode_name() const;
    bool offload_enabled() const;
    std::string residency_summary() const;
    void enable_profile(bool on);
    void enable_cuda_graph(bool on);
    void reset_profile();
    std::string profile_summary() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace fn::nemochonk
