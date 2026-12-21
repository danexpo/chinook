#pragma once

// Common virtual interface and static descriptor registry for Chinook standalone engines
// (non-Qwen4 architectures under fn/<arch>/). Pure C++17 host header: zero CUDA/HIP, ggml,
// or llama headers so fnfl-engine-iface stays lightweight and satisfies check-includes.py.

#include "fn/fnfl.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fn {

// Virtual contract implemented by every standalone architecture engine under fn/<arch>/.
// Core Qwen4 / Flash-Next (fn::runtime::engine + split pipeline) remains separate.
class standalone_engine {
public:
    virtual ~standalone_engine() = default;

    standalone_engine(const standalone_engine &)             = delete;
    standalone_engine & operator=(const standalone_engine &) = delete;

    // Required engine lifecycle and decode/read-job surface
    virtual bool load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) = 0;

    virtual fnfl_status set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) = 0;

    virtual fnfl_status prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                int32_t * n_processed, fnfl_progress progress, void * user) = 0;

    virtual fnfl_status step(int32_t slot, fnfl_step_result & result) = 0;

    virtual fnfl_status truncate(int32_t slot, int32_t n_keep) = 0;

    virtual fnfl_status slot_tokens(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const = 0;

    virtual fnfl_status release_slot(int32_t slot) = 0;

    virtual int32_t held(int32_t slot) const = 0;

    virtual std::string last_error() const = 0;

    virtual bool resident_tp() const = 0;

    virtual fnfl_status read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                   int32_t * n_processed, std::string & err) = 0;

    virtual fnfl_read_status read_step(int32_t slot, int32_t n_groups) = 0;

    virtual void read_cancel(int32_t slot) = 0;

    virtual bool read_info(int32_t slot, fnfl_read_report & info) const = 0;

    virtual bool pool(fnfl_pool_report & out) const = 0;

    // Optional prompt-cache state blob hooks (RAM prompt cache and FSB1 v2 NVMe cartridges)
    virtual int64_t state_size(int32_t slot, std::string & err) const {
        (void) slot;
        err = "external state blobs not supported";
        return -1;
    }

    virtual fnfl_status state_dump(int32_t slot, void * dst, int64_t bytes, std::string & err) {
        (void) slot;
        (void) dst;
        (void) bytes;
        err = "external state blobs not supported";
        return FNFL_NOT_BUILT;
    }

    virtual fnfl_status state_adopt(int32_t slot, const void * src, int64_t bytes,
                                    const int32_t * pfx, int64_t n_pfx, std::string & err) {
        (void) slot;
        (void) src;
        (void) bytes;
        (void) pfx;
        (void) n_pfx;
        err = "external state blobs not supported";
        return FNFL_NOT_BUILT;
    }

    virtual bool state_adoptable(int32_t slot) const {
        (void) slot;
        return false;
    }

    virtual bool state_fingerprint(uint8_t out[32]) const {
        (void) out;
        return false;
    }

    // Optional vision / multimodal hooks (engines supporting --mmproj override these)
    virtual bool has_vision() const { return false; }

    // Negative means fall back to the core Qwen4 image token ID.
    virtual int32_t image_token() const { return -1; }

    // Null means fall back to core Qwen4 vision start/end tags.
    virtual const char * image_start_tag() const { return nullptr; }
    virtual const char * image_end_tag() const { return nullptr; }

    virtual bool prepare_image(const uint8_t * data, size_t n, const fnfl_image_limits & limits,
                               fnfl_image_info & info, std::shared_ptr<const void> & out_handle,
                               std::string & err) const {
        (void) data;
        (void) n;
        (void) limits;
        (void) info;
        (void) out_handle;
        err = "image input is not supported";
        return false;
    }

    virtual fnfl_status prefill_with_embeds(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                            const int32_t * image_offsets, const float * const * image_embeds,
                                            const int32_t * image_n_tokens, int32_t n_images,
                                            int32_t * n_processed, fnfl_progress progress, void * user) {
        (void) slot;
        (void) tokens;
        (void) n_tokens;
        (void) n_reuse;
        (void) image_offsets;
        (void) image_embeds;
        (void) image_n_tokens;
        (void) n_images;
        (void) n_processed;
        (void) progress;
        (void) user;
        return FNFL_NOT_BUILT;
    }

    virtual fnfl_status read_begin_with_embeds(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                               const int32_t * image_offsets, const float * const * image_embeds,
                                               const int32_t * image_n_tokens, int32_t n_images,
                                               int32_t * n_processed, std::string & err) {
        (void) slot;
        (void) tokens;
        (void) n_tokens;
        (void) n_reuse;
        (void) image_offsets;
        (void) image_embeds;
        (void) image_n_tokens;
        (void) n_images;
        (void) n_processed;
        err = "image embedding input is not supported";
        return FNFL_NOT_BUILT;
    }

    virtual fnfl_status prefill_images(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                       const int64_t * image_cells, const std::shared_ptr<const void> * image_handles,
                                       int32_t n_images, int32_t * n_processed, fnfl_progress progress, void * user,
                                       std::string & err) {
        (void) image_cells;
        (void) image_handles;
        if (n_images < 0) {
            err = "invalid negative image count";
            return FNFL_BAD_REQUEST;
        }
        if (n_images == 0) {
            return prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
        }
        err = "image input is not supported";
        return FNFL_BAD_REQUEST;
    }

    virtual fnfl_status read_begin_images(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                          const int64_t * image_cells, const std::shared_ptr<const void> * image_handles,
                                          int32_t n_images, int32_t * n_processed, std::string & err) {
        (void) image_cells;
        (void) image_handles;
        if (n_images < 0) {
            err = "invalid negative image count";
            return FNFL_BAD_REQUEST;
        }
        if (n_images == 0) {
            return read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err);
        }
        err = "image input is not supported";
        return FNFL_BAD_REQUEST;
    }

protected:
    standalone_engine() = default;
};

enum class draft_kind {
    none = 0,
    bundled_mtp,
    sibling_mtp,
    sibling_dspark,
    sibling_dflash2,
};

// Metadata, planner hooks, backend availability, and factory for one standalone architecture.
struct engine_descriptor {
    std::vector<std::string> arch_names;     // GGUF general.architecture keys served by this engine
    std::string              err_prefix;     // prefix used in glue validation errors (e.g. "gemma4", "muse_glimmer")
    std::string              display_name;   // human name in single-slot error messages (e.g. "Gemma 4")
    std::string              plan_name;      // CHINOOK_PLAN engine= name (empty: use GGUF general.architecture)

    draft_kind               draft = draft_kind::none;
    std::string              auto_draft_why;  // CHINOOK_EXPLAIN reason appended when sibling draft is auto-found
    std::string              auto_mmproj_why; // CHINOOK_EXPLAIN reason appended when sibling mmproj is auto-found

    // Default speculative draft depth when --fnfl-spec-d is unset (0: leave fnfl_config::spec_d untouched)
    int32_t                  default_spec_d_cuda           = 0;
    int32_t                  default_spec_d_hip            = 0;
    bool                     default_spec_d_requires_draft = false;

    // DFlash-2 default block depth (0: no DFlash-2 support)
    int32_t                  dflash2_spec_d          = 0;
    bool                     spec_draft_n_max_always = false;

    // Planner and validation capabilities
    bool                     single_slot_only           = true;
    bool                     reject_explicit_multi_slot = true; // false: clamp/let load() adjust meta.n_slots=1
    bool                     supports_lora              = false;
    std::string              lora_refusal;          // optional override for LoRA refusal error text
    bool                     supports_vision       = false;
    bool                     supports_lookup       = true;
    bool                     supports_host_embd    = false;
    bool                     supports_rope_cli     = false;
    bool                     supports_prompt_chunk = false;
    bool                     uses_draft_subset     = false;
    bool                     vram_skip_experts     = false; // loader can spill routed experts to host RAM

    // Backend / SM constraints and refusal text when create is null
    bool                     cuda_only = false;
    int32_t                  min_sm    = 0;
    int32_t                  max_sm    = 0;
    std::string              unsupported_reason;

    // Optional planner callbacks
    std::function<std::string(const std::string & model_path)> find_sibling_draft;
    std::function<std::string(const std::string & model_path)> find_sibling_mmproj;
    std::function<bool(const fnfl_load_params & params)>       has_spec_draft;
    std::function<void(fnfl_load_params & params, std::string & why)> autoconfig_hook;

    // Engine factory; nullptr indicates the engine is known but disabled in this build
    std::function<std::unique_ptr<standalone_engine>()> create;

    int32_t default_spec_d(bool is_hip) const {
        return is_hip ? default_spec_d_hip : default_spec_d_cuda;
    }

    bool is_available() const { return static_cast<bool>(create); }
};

// Register (or atomically replace) an immutable engine descriptor for all of its arch_names. Thread-safe.
void register_engine(engine_descriptor desc);

// Look up an immutable descriptor by GGUF general.architecture. Returns null if unknown (core or unsupported).
std::shared_ptr<const engine_descriptor> find_engine(const std::string & arch);

// Return all distinct registered immutable descriptors in registration order.
std::vector<std::shared_ptr<const engine_descriptor>> registered_engines();

// Check whether a descriptor has an active factory on this build; populates err on refusal.
bool check_engine_available(const engine_descriptor & desc, std::string & err);

// Lowercase ASCII copy helper shared by sibling-file discovery hooks.
std::string ascii_lower(std::string s);

// Scan model_path's directory for regular files matching "<prefix>*.gguf" (case-insensitive),
// excluding model_path itself, sorted lexicographically by full path.
std::vector<std::string> find_sibling_ggufs(const std::string & model_path, const char * prefix);

// Test helper to clear the process-wide registry between isolated unit test cases.
void clear_engine_registry_for_test();

} // namespace fn
