#pragma once

// Shared NemoChonk-Volta engine_descriptor builder used by both the live sm_70 engine
// (nemochonk_fnfl.cpp) and the non-sm_70 / HIP refusal stub (nemochonk_stub.cpp).
// Pure C++17 host header: zero CUDA/HIP headers.

#include "fn/borrowed/gguf_tensors.h"
#include "fn/runtime/engine_iface.h"

#include <cstdio>
#include <string>
#include <vector>

namespace fn::nemochonk {

inline fn::engine_descriptor make_base_descriptor() {
    fn::engine_descriptor desc;
    desc.arch_names          = {"nemochonk"};
    desc.err_prefix          = "nemochonk";
    desc.display_name        = "NemoChonk";
    desc.plan_name           = "nemochonk";
    desc.draft               = fn::draft_kind::sibling_mtp;
    desc.auto_draft_why      = " -md sibling NemoChonk MTP found;";
    desc.default_spec_d_cuda = 3;
    desc.default_spec_d_hip  = 3;
    desc.single_slot_only           = true;  // keep auto -np at 1 when omitted
    desc.reject_explicit_multi_slot = false; // allow explicit -np 2..4 in engine::load()
    desc.supports_lora       = false;
    desc.lora_refusal        = "nemochonk: --lora adapters are not supported by the NemoChonk engine";
    desc.supports_vision     = true;
    desc.auto_mmproj_why     = " sibling mmproj, CPU Pixtral vision;";
    desc.supports_lookup     = true;
    desc.supports_host_embd  = true;
    desc.vram_skip_experts   = true;
    desc.cuda_only           = false;
    desc.min_sm              = 70;
    desc.max_sm              = 70;
    desc.unsupported_reason =
        "nemochonk: this Chinook binary was built without NemoChonk support "
        "(rebuild with -DCHINOOK_NEMOCHONK=ON on NVIDIA CUDA sm_70 or AMD ROCm HIP Wave32)";
    desc.find_sibling_draft = [](const std::string & model_path) -> std::string {
        const int64_t nextn = fnfl_gguf_read_int(model_path, "nemochonk.nextn_predict_layers");
        if (nextn > 0) {
            return {};
        }
        const int64_t trunk_embd  = fnfl_gguf_read_int(model_path, "nemochonk.embedding_length");
        const int64_t trunk_vocab = fnfl_gguf_read_int(model_path, "nemochonk.vocab_size");
        std::vector<std::string> found;
        for (const std::string & cand : fn::find_sibling_ggufs(model_path, "mtp-")) {
            std::string arch;
            if (!fnfl_gguf_read_string(cand, "general.architecture", arch) || arch != "nemochonk") {
                continue;
            }
            if (fnfl_gguf_read_int(cand, "nemochonk.nextn_predict_layers") != 1) {
                continue;
            }
            if (trunk_embd > 0 && fnfl_gguf_read_int(cand, "nemochonk.embedding_length") != trunk_embd) {
                continue;
            }
            if (trunk_vocab > 0 && fnfl_gguf_read_int(cand, "nemochonk.vocab_size") != trunk_vocab) {
                continue;
            }
            found.push_back(cand);
        }
        if (found.size() > 1) {
            std::fprintf(stderr,
                         "CHINOOK_PLAN: warning: multiple compatible sibling NemoChonk MTP GGUFs found (%zu); "
                         "pass -md explicitly to select one\n",
                         found.size());
            return {};
        }
        return found.empty() ? std::string() : found.front();
    };
    desc.find_sibling_mmproj = [](const std::string & model_path) -> std::string {
        const int64_t trunk_embd = fnfl_gguf_read_int(model_path, "nemochonk.embedding_length");
        std::vector<std::string> found;
        for (const std::string & cand : fn::find_sibling_ggufs(model_path, "mmproj-")) {
            std::string ptype;
            if (!fnfl_gguf_read_string(cand, "clip.projector_type", ptype) &&
                !fnfl_gguf_read_string(cand, "clip.vision.projector_type", ptype)) {
                continue;
            }
            if (ptype != "pixtral") continue;
            if (trunk_embd > 0 && fnfl_gguf_read_int(cand, "clip.vision.projection_dim") != trunk_embd) {
                continue;
            }
            found.push_back(cand);
        }
        // Prefer BF16, then F16, then any compatible Pixtral mmproj
        for (const std::string & f : found) {
            const size_t slash = f.find_last_of("/\\");
            const std::string name = fn::ascii_lower(slash == std::string::npos ? f : f.substr(slash + 1));
            if (name.find("bf16") != std::string::npos) return f;
        }
        for (const std::string & f : found) {
            const size_t slash = f.find_last_of("/\\");
            const std::string name = fn::ascii_lower(slash == std::string::npos ? f : f.substr(slash + 1));
            if (name.find("f16") != std::string::npos) return f;
        }
        return found.empty() ? std::string() : found.front();
    };
    desc.has_spec_draft = [](const fnfl_load_params & p) -> bool {
        return !p.draft_path.empty() || fnfl_gguf_read_int(p.model_path, "nemochonk.nextn_predict_layers") > 0;
    };
    desc.autoconfig_hook = [](fnfl_load_params & p, std::string & /*why*/) {
        // NemoChonk always runs Pixtral vision on host CPU (0 MiB VRAM); mark vision_host so
        // explicit --mmproj files are counted in fnfl_glue's host RAM admission budget.
        if (!p.config.mmproj.empty()) {
            p.config.vision_host = true;
        }
    };
    return desc;
}

} // namespace fn::nemochonk
