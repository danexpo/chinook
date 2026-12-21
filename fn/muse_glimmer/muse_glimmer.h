#pragma once

// Self-contained Muse Glimmer 1.5 engine for Chinook (general.architecture "muse-glimmer"):
// 52-layer dense transformer (D=6656, FFN=19968, 32Q/2KV HD=128 GQA 16:1, 3:1 SWA-2048 NORM-RoPE /
// Global-NoPE hybrid attention, elementwise sigmoid attention gate, unweighted embd RMSNorm, 1e-8 post-norms,
// logit scale + tanh softcap) with native DFlash-2 speculative decoding up to d=15 (B=16 verify), hybrid
// FP16-SWA + FP16/Q8_0/FWHT-Q4 Global KV, RAM + FSB1 v2 NVMe prompt caching, and optional host-CPU vision.
// Supports TP=2 (two GPUs with P2P / mapped-host all-reduce) and TP=1 (--fnfl-single-card) on AMD ROCm HIP
// (gfx1030+) and NVIDIA CUDA (sm_70+ / sm_61).

#include "fn/runtime/engine_iface.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::muse_glimmer {

// Default speculative draft depth when DFlash-2 is attached and --fnfl-spec-d is unset (clamped to block_size - 1).
constexpr int32_t k_dflash2_spec_d = 15;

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

    // Prefill with pre-encoded image embeddings (each image replaces a contiguous run of placeholder tokens
    // starting at image_offsets[k] with image_embeds[k] of shape [image_n_tokens[k], n_embd] F32).
    fnfl_status prefill_with_embeds(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                    const int32_t * image_offsets, const float * const * image_embeds,
                                    const int32_t * image_n_tokens, int32_t n_images,
                                    int32_t * n_processed, fnfl_progress progress, void * user) override;

    fnfl_status step(int32_t slot, fnfl_step_result & result) override;

    fnfl_status truncate(int32_t slot, int32_t n_keep) override;

    fnfl_status slot_tokens(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const override;

    fnfl_status release_slot(int32_t slot) override;

    int32_t     held(int32_t slot) const override;
    std::string last_error() const override;
    bool        resident_tp() const override;

    // Multi-slot / async read-job surface used by llama-server
    fnfl_status      read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                int32_t * n_processed, std::string & err) override;
    fnfl_status      read_begin_with_embeds(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                            const int32_t * image_offsets, const float * const * image_embeds,
                                            const int32_t * image_n_tokens, int32_t n_images,
                                            int32_t * n_processed, std::string & err) override;
    fnfl_read_status read_step(int32_t slot, int32_t n_groups) override;
    void             read_cancel(int32_t slot) override;
    bool             read_info(int32_t slot, fnfl_read_report & info) const override;

    // Host-CPU ViT-G/14 vision hooks (owned by engine when --mmproj is provided)
    bool         has_vision() const override;
    int32_t      image_token() const override;
    const char * image_start_tag() const override;
    const char * image_end_tag() const override;
    bool         prepare_image(const uint8_t * data, size_t n, const fnfl_image_limits & limits,
                               fnfl_image_info & info, std::shared_ptr<const void> & out_handle,
                               std::string & err) const override;
    fnfl_status  prefill_images(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                const int64_t * image_cells, const std::shared_ptr<const void> * image_handles,
                                int32_t n_images, int32_t * n_processed, fnfl_progress progress, void * user,
                                std::string & err) override;
    fnfl_status  read_begin_images(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                   const int64_t * image_cells, const std::shared_ptr<const void> * image_handles,
                                   int32_t n_images, int32_t * n_processed, std::string & err) override;

    // RAM and FSB1 v2 NVMe state blobs: exact target KV (39 SWA rings + 13 Global KV prefix) + optional DFlash-2 ring
    int64_t     state_size(int32_t slot, std::string & err) const override;
    fnfl_status state_dump(int32_t slot, void * dst, int64_t bytes, std::string & err) override;
    fnfl_status state_adopt(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                            std::string & err) override;
    bool        state_adoptable(int32_t slot) const override;
    bool        state_fingerprint(uint8_t out[32]) const override;

    bool pool(fnfl_pool_report & out) const override;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

void register_engine();

} // namespace fn::muse_glimmer
