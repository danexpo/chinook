#pragma once

// Self-contained Qwen3.5 / Qwen3.6 MoE-hybrid engine for Chinook (general.architecture "qwen35moe": Qwen3.5-35B-A3B,
// Qwen3.6-35B-A3B, Qwen3.5-122B-A10B, ...): Gated DeltaNet layers + a full-attention layer every
// full_attention_interval (QK-norm, partial NeoX RoPE, sigmoid output gate), and on every layer a softmax top-k routed
// SwiGLU MoE (renormalized weights) plus a sigmoid-gated shared SwiGLU expert, with the optional bundled MTP block.
// TP=2 (two GPUs: heads / GDN groups / shared-expert and routed-expert FFN columns split across the cards, P2P or
// host-staged all-reduce) or TP=1 (--fnfl-single-card) on AMD ROCm HIP (gfx1030+, Wave32), NVIDIA CUDA (sm_70+) and
// Pascal (sm_61, FNFL_PASCAL). One slot (n_parallel 1). The public surface matches fn::qwen35::engine 1:1.

#include "fn/runtime/engine_iface.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::qwen35moe {

// The draft depth a --fnfl-dflash2 launch runs at unless --fnfl-spec-d is explicit (B = 8 verify; clamped to the
// drafter's block_size - 1), as fn::qwen35::k_dflash2_spec_d.
constexpr int32_t k_dflash2_spec_d = 7;

class engine final : public fn::standalone_engine {
public:
    engine();
    ~engine() override;

    engine(const engine &)             = delete;
    engine & operator=(const engine &) = delete;

    bool load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) override;

    fnfl_status set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) override;

    fnfl_status prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                        int32_t * n_processed, fnfl_progress progress, void * user) override;

    fnfl_status step(int32_t slot, fnfl_step_result & result) override;

    fnfl_status truncate(int32_t slot, int32_t n_keep) override;

    fnfl_status slot_tokens(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const override;

    fnfl_status release_slot(int32_t slot) override;

    // the tokens whose target KV / GDN state the slot holds (fnfl_slot_held)
    int32_t held(int32_t slot) const override;

    std::string last_error() const override;

    bool resident_tp() const override;

    // Multi-slot / async read-job surface used by llama-server
    fnfl_status      read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                int32_t * n_processed, std::string & err) override;
    fnfl_read_status read_step(int32_t slot, int32_t n_groups) override;
    void             read_cancel(int32_t slot) override;
    bool             read_info(int32_t slot, fnfl_read_report & info) const override;

    // The prompt cache's host-RAM state blob (fnfl_state_bytes / dump / adopt): the slot's exact state at pos held
    // tokens - per card the FullAttn KV rows [0, pos), every GDN recurrent state + conv window, and with the bundled
    // MTP its KV rows [0, mtp_pos) + the paired target hidden row. The MoE layers hold no state. Adopting restores it
    // bit for bit (the DFlash2 drafter's window restarts empty: drafts are proposals the target verifies).
    int64_t     state_size(int32_t slot, std::string & err) const override;
    fnfl_status state_dump(int32_t slot, void * dst, int64_t bytes, std::string & err) override;
    fnfl_status state_adopt(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                            std::string & err) override;

    // Pool report
    bool pool(fnfl_pool_report & out) const override;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

void register_engine();

} // namespace fn::qwen35moe
