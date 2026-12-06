#pragma once

// Self-contained BailingMoE3 engine for Chinook (general.architecture "bailingmoe3": Ling-3.2-Air / Flash): KDA
// (Kimi Delta Attention, gated delta rule with per-channel decay) and MLA (absorbed, FP16 compressed KV) layers,
// leading dense SwiGLU blocks, a grouped sigmoid router (exp_probs_b, top-k of the best groups) over the routed
// experts plus a shared expert, SwiGLU clamps per layer. The NextN (MTP) block is skipped. TP=2 (two GPUs, P2P
// all-reduce, expert-parallel MoE) or TP=1 (--fnfl-single-card) on AMD ROCm HIP (gfx1030+, Wave32), NVIDIA CUDA
// (sm_70+) and Pascal (sm_61, FNFL_PASCAL). One slot (n_parallel 1); n-gram lookup drafts (--fnfl-lookup) verified
// in batches of up to 8 rows, the recurrent state committed for the accepted rows only.

#include "fn/fnfl.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::bailingmoe3 {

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

    // the tokens whose state the slot holds (fnfl_slot_held)
    int32_t held(int32_t slot) const;

    std::string last_error() const;

    bool resident_tp() const;

    // the server's read jobs: one chunk (k_prefill_chunk tokens) a step
    fnfl_status      read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                int32_t * n_processed, std::string & err);
    fnfl_read_status read_step(int32_t slot, int32_t n_groups);
    void             read_cancel(int32_t slot);
    bool             read_info(int32_t slot, fnfl_read_report & info) const;

    // the prompt cache's state blob (fnfl_state_bytes / dump / adopt), host RAM: the MLA compressed KV rows of the
    // held tokens and the KDA recurrent states + conv windows after them
    int64_t     state_size(int32_t slot, std::string & err) const;
    fnfl_status state_save(int32_t slot, void * dst, int64_t bytes, std::string & err);
    fnfl_status state_load(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                           std::string & err);

    bool pool(fnfl_pool_report & out) const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace fn::bailingmoe3
