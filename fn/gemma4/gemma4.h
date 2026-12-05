#pragma once

// Self-contained Gemma 4 engine for Chinook (general.architecture "gemma4": iSWA attention with p-RoPE global layers,
// shared GEGLU MLP + 128-expert top-8 MoE, final logit soft-cap), with the optional "gemma4-assistant" MTP drafter
// (-md). TP=2 (two GPUs, P2P all-reduce, expert-parallel MoE) or TP=1 (--fnfl-single-card) on AMD ROCm HIP (gfx1030+,
// Wave32) and NVIDIA CUDA (sm_70+). One slot (n_parallel 1).

#include "fn/fnfl.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::gemma4 {

class engine {
public:
    engine();
    ~engine();

    engine(const engine &)             = delete;
    engine & operator=(const engine &) = delete;

    bool load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err);

    fnfl_status set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err);

    fnfl_status prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse, int32_t * n_processed,
                        fnfl_progress progress, void * user);

    fnfl_status step(int32_t slot, fnfl_step_result & result);

    fnfl_status truncate(int32_t slot, int32_t n_keep);

    fnfl_status slot_tokens(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const;

    fnfl_status release_slot(int32_t slot);

    // the tokens whose KV the slot holds (fnfl_slot_held)
    int32_t held(int32_t slot) const;

    std::string last_error() const;

    bool resident_tp() const;

    // the server's read jobs: one chunk (k_prefill_chunk tokens) a step
    fnfl_status      read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                int32_t * n_processed, std::string & err);
    fnfl_read_status read_step(int32_t slot, int32_t n_groups);
    void             read_cancel(int32_t slot);
    bool             read_info(int32_t slot, fnfl_read_report & info) const;

    // the prompt cache's state blob: the KV of the held tokens (fnfl_state_bytes / dump / adopt)
    int64_t     state_size(int32_t slot, std::string & err) const;
    fnfl_status state_save(int32_t slot, void * dst, int64_t bytes, std::string & err);
    fnfl_status state_load(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                           std::string & err);

    bool pool(fnfl_pool_report & out) const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace fn::gemma4
