#pragma once

// Self-contained Qwen3.5 / Qwen3.8 dense-hybrid (GDN + GQA + Dense SwiGLU + bundled MTP) engine for Chinook.
// Supports TP=2 (2 GPUs with P2P all-reduce) and TP=1 (--fnfl-single-card) on both AMD ROCm HIP (gfx1030+) and
// NVIDIA CUDA (sm_70+), with dynamic multi-quant GGUF loading and zero regressions to Qwen4/Flash-Next.

#include "fn/fnfl.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::qwen35 {

class engine {
public:
    engine();
    ~engine();

    engine(const engine &) = delete;
    engine & operator=(const engine &) = delete;

    bool load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err);

    fnfl_status set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err);

    fnfl_status prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                        int32_t * n_processed, fnfl_progress progress, void * user);

    fnfl_status step(int32_t slot, fnfl_step_result & result);

    fnfl_status truncate(int32_t slot, int32_t n_keep);

    fnfl_status slot_tokens(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const;

    fnfl_status release_slot(int32_t slot);

    std::string last_error() const;

    bool resident_tp() const;

    // Multi-slot / async read-job surface used by llama-server
    fnfl_status read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                           int32_t * n_processed, std::string & err);
    fnfl_read_status read_step(int32_t slot, int32_t n_groups);
    void read_cancel(int32_t slot);
    bool read_info(int32_t slot, fnfl_read_report & info) const;

    // Pool report
    bool pool(fnfl_pool_report & out) const;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace fn::qwen35
