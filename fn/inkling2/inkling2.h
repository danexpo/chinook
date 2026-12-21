#pragma once

// Self-contained Inkling 2 engine for Chinook: general.architecture "inkling2" (Inkling-2-Small) and "inkling2_loop"
// (Inkling-2-Mini, a looped core with low-rank controllers). NoPE attention with a learned relative-position bias,
// attention sinks, L2 clips and log-scale tau, short convolutions (with dynamic taps on full layers), block attention
// residuals (depth mix), a SITU sigmoid-routed MoE (split or fused gate / up experts) and a soft-capped head.
// TP=2 (two GPUs, P2P all-reduce, heads / experts / vocab split) or TP=1 (--fnfl-single-card) on AMD ROCm HIP
// (gfx1030+, Wave32), NVIDIA CUDA (sm_70+) and Pascal (sm_61, FNFL_PASCAL). Experts past the cards' memory are served
// from mapped pinned host memory. One slot (n_parallel 1). Decode / verify of 1..8 rows as captured graphs; n-gram
// lookup drafts (--fnfl-lookup); the thinking budget; a host-RAM state blob (KV and short-convolution state).

#include "fn/runtime/engine_iface.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::inkling2 {

class engine final : public fn::standalone_engine {
public:
    engine();
    ~engine() override;

    engine(const engine &)             = delete;
    engine & operator=(const engine &) = delete;

    bool load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) override;

    fnfl_status set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) override;

    fnfl_status prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse, int32_t * n_processed,
                        fnfl_progress progress, void * user) override;

    fnfl_status step(int32_t slot, fnfl_step_result & result) override;

    fnfl_status truncate(int32_t slot, int32_t n_keep) override;

    fnfl_status slot_tokens(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const override;

    fnfl_status release_slot(int32_t slot) override;

    // the tokens whose state the slot holds (fnfl_slot_held)
    int32_t held(int32_t slot) const override;

    std::string last_error() const override;

    bool resident_tp() const override;

    // the server's read jobs: one chunk (k_prefill_chunk tokens) a step
    fnfl_status      read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                int32_t * n_processed, std::string & err) override;
    fnfl_read_status read_step(int32_t slot, int32_t n_groups) override;
    void             read_cancel(int32_t slot) override;
    bool             read_info(int32_t slot, fnfl_read_report & info) const override;

    // the prompt cache's state blob: the KV and short-convolution state of the held tokens (fnfl_state_bytes / dump /
    // adopt). state_dump / state_adopt are the same calls under qwen35's names.
    int64_t     state_size(int32_t slot, std::string & err) const override;
    fnfl_status state_save(int32_t slot, void * dst, int64_t bytes, std::string & err);
    fnfl_status state_load(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                           std::string & err);
    fnfl_status state_dump(int32_t slot, void * dst, int64_t bytes, std::string & err) override {
        return state_save(slot, dst, bytes, err);
    }
    fnfl_status state_adopt(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                            std::string & err) override {
        return state_load(slot, src, bytes, pfx, n_pfx, err);
    }

    bool pool(fnfl_pool_report & out) const override;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

void register_engine();

} // namespace fn::inkling2
