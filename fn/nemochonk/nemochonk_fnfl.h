// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// Native Chinook fnfl_engine adapter for fn::nemochonk::NemochonkEngine (Mistral 5 Nano, 2x Volta sm_70).
#pragma once

#include "fn/runtime/engine_iface.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::nemochonk {

// Default speculative draft depth when MTP is attached and --fnfl-spec-d is unset.
constexpr int32_t k_default_spec_d = 3;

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

    int32_t     held(int32_t slot) const override;
    std::string last_error() const override;
    bool        resident_tp() const override;

    // Async read-job surface used by llama-server
    fnfl_status      read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                int32_t * n_processed, std::string & err) override;
    fnfl_read_status read_step(int32_t slot, int32_t n_groups) override;
    void             read_cancel(int32_t slot) override;
    bool             read_info(int32_t slot, fnfl_read_report & info) const override;

    int64_t     state_size(int32_t slot, std::string & err) const override;
    fnfl_status state_dump(int32_t slot, void * dst, int64_t bytes, std::string & err) override;
    fnfl_status state_adopt(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                            std::string & err) override;

    bool         has_vision() const override;
    int32_t      image_token() const override;
    const char * image_start_tag() const override;
    const char * image_end_tag() const override;
    bool         prepare_image(const uint8_t * data, size_t n, const fnfl_image_limits & limits,
                               fnfl_image_info & info, std::shared_ptr<const void> & out_handle,
                               std::string & err) const override;
    fnfl_status  prefill_with_embeds(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                     const int32_t * image_offsets, const float * const * image_embeds,
                                     const int32_t * image_n_tokens, int32_t n_images,
                                     int32_t * n_processed, fnfl_progress progress, void * user) override;
    fnfl_status  read_begin_with_embeds(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                        const int32_t * image_offsets, const float * const * image_embeds,
                                        const int32_t * image_n_tokens, int32_t n_images,
                                        int32_t * n_processed, std::string & err) override;
    fnfl_status  prefill_images(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                const int64_t * image_cells, const std::shared_ptr<const void> * image_handles,
                                int32_t n_images, int32_t * n_processed, fnfl_progress progress, void * user,
                                std::string & err) override;
    fnfl_status  read_begin_images(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                   const int64_t * image_cells, const std::shared_ptr<const void> * image_handles,
                                   int32_t n_images, int32_t * n_processed, std::string & err) override;

    bool pool(fnfl_pool_report & out) const override;

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

void register_engine();

} // namespace fn::nemochonk
