#pragma once

// Self-contained GLM-4.5 MoE engine for Chinook (general.architecture "glm4moe": GLM-4.5, GLM-4.5-Air, GLM-4.6,
// GLM-4.7): GQA attention with Q/K/V biases, optional per-head QK RMSNorm and partial NeoX RoPE; leading dense SwiGLU
// layers, then sigmoid-routed (exp_probs_b selection bias) top-k SwiGLU experts plus a shared expert. The bundled
// NextN/MTP blocks are skipped; drafts come from the n-gram lookup (--fnfl-lookup). TP=2 (two GPUs: P2P all-reduce, or
// through mapped host memory without peer access; expert-parallel MoE) or TP=1 (--fnfl-single-card) on AMD ROCm HIP
// (gfx1030+, Wave32), NVIDIA CUDA (sm_70+) and Pascal (sm_61, FNFL_PASCAL). One slot (n_parallel 1).

#include "fn/fnfl.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::glm4moe {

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

    // the same blob under the qwen35 engine's names
    fnfl_status state_dump(int32_t slot, void * dst, int64_t bytes, std::string & err) {
        return state_save(slot, dst, bytes, err);
    }
    fnfl_status state_adopt(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                            std::string & err) {
        return state_load(slot, src, bytes, pfx, n_pfx, err);
    }

    bool pool(fnfl_pool_report & out) const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace fn::glm4moe
