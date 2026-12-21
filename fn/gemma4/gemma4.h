#pragma once

// Self-contained Gemma 4 engine for Chinook (general.architecture "gemma4": iSWA attention with p-RoPE global layers,
// shared GEGLU MLP + 128-expert top-8 MoE, final logit soft-cap), with the optional "gemma4-assistant" MTP drafter
// (-md). TP=2 (two GPUs, P2P all-reduce, expert-parallel MoE) or TP=1 (--fnfl-single-card) on AMD ROCm HIP (gfx1030+,
// Wave32) and NVIDIA CUDA (sm_70+). One slot (n_parallel 1).

#include "fn/runtime/engine_iface.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::gemma4 {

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

    // the tokens whose KV the slot holds (fnfl_slot_held)
    int32_t held(int32_t slot) const override;

    std::string last_error() const override;

    bool resident_tp() const override;

    // the server's read jobs: one chunk (k_prefill_chunk tokens) a step
    fnfl_status      read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                int32_t * n_processed, std::string & err) override;
    fnfl_read_status read_step(int32_t slot, int32_t n_groups) override;
    void             read_cancel(int32_t slot) override;
    bool             read_info(int32_t slot, fnfl_read_report & info) const override;

    // the prompt cache's state blob: the KV of the held tokens (fnfl_state_bytes / dump / adopt)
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

} // namespace fn::gemma4
