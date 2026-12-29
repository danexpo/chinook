// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// Native Chinook fnfl_engine adapter wrapping fn::nemochonk::NemochonkEngine for unified llama-server serving.

#include "fn/nemochonk/nemochonk_fnfl.h"
#include "fn/nemochonk/nemochonk.h"
#include "fn/nemochonk/nemochonk_desc.h"
#include "fn/borrowed/gguf_meta.h"
#include "fn/runtime/sampling_host.h"
#include "fn/runtime/think_budget.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unordered_set>

#include <cuda_runtime.h>

namespace fn::nemochonk {
namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

int32_t env_int(const char * name, int32_t def) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') return def;
    char * end = nullptr;
    const long r = std::strtol(v, &end, 10);
    return (end != v) ? static_cast<int32_t>(r) : def;
}

bool env_off(const char * name) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') return false;
    const std::string s = v;
    return s == "0" || s == "off" || s == "false" || s == "no";
}

int32_t resolve_lookup_n(int32_t cfg_lookup) {
    if (cfg_lookup >= 0) return cfg_lookup;
    const char * ev = std::getenv("FNFL_LOOKUP");
    if (ev != nullptr && *ev != '\0') {
        char * end = nullptr;
        const long v = std::strtol(ev, &end, 10);
        if (end != ev) return static_cast<int32_t>(std::max<long>(0, v));
    }
    return 0;
}

struct progress_bridge {
    fnfl_progress cb         = nullptr;
    void *        user       = nullptr;
    const int *   reused_ptr = nullptr;
    int32_t       full       = 0;
    int32_t       chunk_done = 0;
};

bool prefill_progress_trampoline(int chunk_done, int /*chunk_total*/, void * opaque) {
    auto * b = static_cast<progress_bridge *>(opaque);
    if (b == nullptr) return true;
    b->chunk_done = chunk_done;
    const int32_t from = (b->reused_ptr != nullptr) ? *b->reused_ptr : 0;
    if (b->cb != nullptr) {
        return b->cb(b->user, from, from + chunk_done, b->full);
    }
    return true;
}

} // namespace

struct engine::impl {
    static constexpr int32_t k_max_slots = 4;

    NemochonkEngine nc;
    NemochonkConfig cfg;

    int32_t n_slots    = 1;
    int32_t n_ctx_slot = 65536;
    int32_t draft_k    = 0;

    std::unordered_set<int32_t> eog;
    std::vector<float>          logits;
    std::string                 last_err;

    struct read_job {
        bool                 active      = false;
        bool                 cancel      = false;
        std::vector<int32_t> full;
        int32_t              from        = 0;
        int32_t              done        = 0;
        int32_t              total       = 0;
        int32_t              chunk_size  = 512;
        int32_t              chunks      = 1;
        int32_t              chunks_done = 0;
        int32_t              processed   = 0;
        int32_t              steps       = 0;
        double               service_ms  = 0.0;
        double               longest_ms  = 0.0;
    };

    struct slot_ctx {
        fnfl_sampling             samp;
        fn::runtime::host_sampler sampler;
        fn::think::tracker        think;
        std::mt19937_64           rng;
        uint64_t                  rng_u64 = 0x9e3779b97f4a7c15ULL;

        std::vector<int32_t> tokens;
        int32_t              pos             = 0;
        int32_t              pending         = -1;
        int32_t              budget          = 0;
        bool                 bootstrap       = false;
        bool                 mtp_in_sync     = false;
        bool                 physical_desync = false;
        read_job             rj;
    };

    std::vector<slot_ctx> slots;

    bool valid_slot(int32_t slot) const { return slot >= 0 && slot < n_slots && slot < static_cast<int32_t>(slots.size()); }
    slot_ctx & slot_at(int32_t slot) { return slots[static_cast<size_t>(slot)]; }
    const slot_ctx & slot_at(int32_t slot) const { return slots[static_cast<size_t>(slot)]; }

    bool is_eog(int32_t tok) const { return eog.find(tok) != eog.end(); }

    void reset_slot_state(int32_t slot) {
        if (!valid_slot(slot)) return;
        nc.reset_slot(slot);
        slot_ctx & s = slot_at(slot);
        s.tokens.clear();
        s.pos             = 0;
        s.pending         = -1;
        s.budget          = 0;
        s.bootstrap       = false;
        s.mtp_in_sync     = false;
        s.physical_desync = false;
        s.rj              = read_job{};
    }

    int32_t sample_current_logits(slot_ctx & s, int32_t greedy_tok, const std::vector<int32_t> & hist,
                                  const int32_t * extra = nullptr, int32_t n_extra = 0) {
        const bool greedy_only = (s.samp.temperature <= 0.0f || s.samp.top_k == 1 || s.samp.top_p <= 0.0f) &&
                                 !fn::runtime::host_penalties_active(s.samp);
        if (greedy_only) return greedy_tok;
        nc.compute_last_logits(logits);
        const int32_t tok = s.sampler.sample(logits.data(), cfg.n_vocab, s.samp, s.rng, hist, extra, n_extra);
        return tok >= 0 ? tok : greedy_tok;
    }

    // Conservative upper bound on how many tokens an MTP verify batch may emit without
    // any possibility of crossing a forced thinking-budget boundary.
    int32_t safe_think_room(const slot_ctx & s) const {
        if (!s.think.active()) return 16;
        if (s.think.forced() >= 0) return 0;
        if (s.samp.reasoning_loop_detect || s.think.loop_broken()) return 1;
        if (s.think.reasoning()) {
            const int32_t r = s.think.room();
            // Inside the sentence-end wait window, any sentence-ending token immediately forces
            // the budget message, so fall back to single-token decode there.
            const int32_t b = s.think.budget();
            if (b >= 0 && fn::think::reserve_ok(b, s.samp.think_message.size())) {
                if (r <= fn::think::wait_window(b) + 1) return 1;
            }
            return std::max(0, r);
        }
        // Outside reasoning: an accepted draft could emit the opening [THINK] token on position 0
        // and immediately need a forced close if remaining budget is tiny (e.g. reasoning_budget == 0).
        if (!s.think.has_budget()) return 16;
        const int32_t b = s.think.budget();
        int32_t reserve = static_cast<int32_t>(s.samp.think_lead.size());
        if (fn::think::reserve_ok(b, s.samp.think_message.size())) {
            reserve += static_cast<int32_t>(s.samp.think_message.size()) + fn::think::wait_window(b);
        }
        const int32_t free_after_open = b - s.think.counted() - reserve;
        // Token 0 opens [THINK] (0 counted), tokens 1..K count up to K reasoning tokens.
        return std::max(1, free_after_open + 1);
    }

    fnfl_status run_full_prefill(int32_t slot, std::vector<int32_t> && full, int32_t * n_processed,
                                 fnfl_progress progress, void * user, std::string & err) {
        slot_ctx & s = slot_at(slot);
        const int32_t total = static_cast<int32_t>(full.size());
        if (total <= 0) {
            err = "nemochonk: empty prompt";
            return FNFL_BAD_REQUEST;
        }
        if (total >= n_ctx_slot) {
            err = "nemochonk: prompt length (" + std::to_string(total) + ") exceeds per-slot context (" +
                  std::to_string(n_ctx_slot) + ")";
            return FNFL_NO_CONTEXT;
        }

        nc.set_active_slot(slot);
        if (s.physical_desync) {
            nc.reset_slot(slot);
            s.physical_desync = false;
        }

        int reused = 0;
        bool cancelled = false;
        bool prefill_err = false;
        progress_bridge pb{progress, user, &reused, total, 0};
        const int32_t greedy_first = nc.prefill_cached(
            full.data(), total, &reused,
            progress != nullptr ? &prefill_progress_trampoline : nullptr,
            progress != nullptr ? &pb : nullptr,
            &cancelled, &prefill_err);

        if (prefill_err) {
            reset_slot_state(slot);
            err = "nemochonk: prefill failed (GPU stream or BLAS error)";
            return FNFL_ERROR;
        }

        if (cancelled) {
            const int32_t kept = std::clamp(reused + pb.chunk_done, 0, total);
            // FNFL_CANCELLED reports the total prompt prefix retained in the slot.
            if (n_processed != nullptr) *n_processed = kept;
            s.tokens.assign(full.begin(), full.begin() + kept);
            s.pos             = kept;
            s.pending         = -1;
            s.bootstrap       = false;
            s.mtp_in_sync     = false;
            s.physical_desync = false;
            return FNFL_CANCELLED;
        }

        if (n_processed != nullptr) {
            *n_processed = std::max(0, total - reused);
        }

        const int32_t first_tok = sample_current_logits(s, greedy_first, full);
        s.tokens          = std::move(full);
        s.pos             = total;
        s.pending         = first_tok;
        s.bootstrap       = true;
        s.mtp_in_sync     = nc.mtp_loaded() && nc.mtp_eligible();
        s.physical_desync = false;

        const int32_t room = std::max(0, n_ctx_slot - s.pos);
        s.budget = (s.samp.max_tokens >= 0) ? std::min(s.samp.max_tokens, room) : room;
        return FNFL_OK;
    }
};

engine::engine() : p_(std::make_unique<impl>()) {}
engine::~engine() = default;

bool engine::load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) {
    if (params.n_parallel < 1 || params.n_parallel > impl::k_max_slots) {
        err = "nemochonk: supported slot count (-np) is 1.." + std::to_string(impl::k_max_slots) +
              "; got " + std::to_string(params.n_parallel);
        return false;
    }
    p_->n_slots = params.n_parallel;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
#ifdef FNFL_HIP
        err = "nemochonk: requires at least 1 ROCm HIP Wave32 GPU; found " + std::to_string(n_dev);
#else
        err = "nemochonk: requires at least 1 CUDA GPU (Volta sm_70); found " + std::to_string(n_dev);
#endif
        return false;
    }

    int gpu0 = 0;
    int gpu1 = -1;
    if (params.config.single_card >= 0) {
        if (params.config.single_card >= n_dev) {
            err = "nemochonk: --fnfl-single-card " + std::to_string(params.config.single_card) +
                  " out of range (found " + std::to_string(n_dev) + " GPU(s))";
            return false;
        }
        gpu0 = params.config.single_card;
        gpu1 = -1;
    } else if (n_dev >= 2) {
        gpu0 = 0;
        gpu1 = 1;
    } else {
        gpu0 = 0;
        gpu1 = -1;
    }

    const int use_devs[2] = {gpu0, gpu1};
    const int n_use_devs  = (gpu1 >= 0) ? 2 : 1;
    for (int i = 0; i < n_use_devs; ++i) {
        const int d = use_devs[i];
#ifdef FNFL_HIP
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess || prop.warpSize != 32) {
            err = "nemochonk: HIP GPU " + std::to_string(d) +
                  " does not support Wave32 execution (warpSize=" + std::to_string(prop.warpSize) + ")";
            return false;
        }
#else
        int maj = 0, min = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, d);
        if (maj != 7 || min != 0) {
            err = "nemochonk: GPU " + std::to_string(d) + " has compute capability sm_" +
                  std::to_string(maj) + std::to_string(min) +
                  ", but NemoChonk CUDA kernels require NVIDIA Volta sm_70 (Tesla V100 / Quadro GV100)";
            return false;
        }
#endif
    }

    fnfl_gguf_meta gmeta;
    if (!fnfl_gguf_read_meta(params.model_path, gmeta, err)) {
        return false;
    }

    const int32_t train_ctx = gmeta.n_ctx_train > 0 ? gmeta.n_ctx_train : 1048576;
    // -c is total context across all slots; partition explicitly into fixed per-slot contexts.
    // Default to 65536 if -c 0 / unset so 2x 32 GiB V100 never OOMs on the 1M training context.
    const int32_t req_total_ctx = params.n_ctx > 0 ? params.n_ctx : 65536;
    int32_t req_ctx_slot = req_total_ctx / p_->n_slots;
    if (req_ctx_slot > train_ctx) req_ctx_slot = train_ctx;
    if (req_ctx_slot < 64) {
        err = "nemochonk: per-slot context (-c " + std::to_string(req_total_ctx) + " / -np " +
              std::to_string(p_->n_slots) + " = " + std::to_string(req_ctx_slot) + ") must be at least 64";
        return false;
    }
    p_->n_ctx_slot = req_ctx_slot;

    const int kv_gpu = env_int("CHINOOK_NEMOCHONK_KV_GPU", -1);
    const bool spec_off = (params.config.spec_d == 0);
    NemochonkLoadOptions load_opt;
    load_opt.kv_gpu          = kv_gpu;
    load_opt.host_embd       = params.config.host_embd;
    load_opt.device_cap_mib  = params.config.device_cap_mib;
    load_opt.n_slots         = p_->n_slots;
    load_opt.mtp_path_hint   = params.draft_path;
    load_opt.reserve_for_mtp = !spec_off &&
                               (!params.draft_path.empty() ||
                                fnfl_gguf_read_int(params.model_path, "nemochonk.nextn_predict_layers") > 0);
    if (!p_->nc.load(params.model_path, gpu0, gpu1, p_->n_ctx_slot, load_opt, err)) {
        return false;
    }
    p_->cfg = p_->nc.config();

    if (env_off("CHINOOK_NEMOCHONK_GRAPH")) {
        p_->nc.enable_cuda_graph(false);
    }
    if (!env_off("CHINOOK_NEMOCHONK_PREFIX_CACHE")) {
        const int stride = env_int("CHINOOK_NEMOCHONK_CP_STRIDE", 4096);
        p_->nc.enable_prefix_cache(true, stride);
    }

    // Load MTP draft head unless speculation is explicitly disabled (--fnfl-spec-d 0)
    // or TP=2 GPU-to-GPU P2P transport (direct or coherent mapped-host) is unavailable.
    if (!spec_off && !p_->nc.mtp_eligible()) {
        std::fprintf(stderr,
                     "FNFL nemochonk: GPU P2P unavailable; disabling MTP speculative decoding "
                     "(host-staged single-token decode only)\n");
    } else if (!spec_off) {
        std::string mtp_path;
        if (!params.draft_path.empty()) {
            mtp_path = params.draft_path;
        } else if (p_->cfg.has_bundled_mtp) {
            mtp_path = params.model_path;
        }
        if (!mtp_path.empty()) {
            if (!p_->nc.load_mtp(mtp_path, err)) {
                return false;
            }
        }
    }

    if (spec_off || !p_->nc.mtp_loaded() || !p_->nc.mtp_eligible()) {
        p_->draft_k = 0;
    } else {
        int32_t d = params.config.spec_d > 0 ? params.config.spec_d : k_default_spec_d;
        p_->draft_k = std::clamp(d, 1, 3);
    }

    const int32_t lookup_n = resolve_lookup_n(params.config.lookup);
    p_->nc.set_prompt_lookup(lookup_n > 0, lookup_n >= 2 ? lookup_n : 16);
    p_->nc.set_adaptive_mtp(params.config.adaptive_d);
    // Keep split-KV off by default so sparse decode and MTP draft use the two-stage MQA kernels.
    p_->nc.set_splitkv(false);
    p_->nc.set_overlap_allreduce(true);

    p_->eog.clear();
    for (int32_t id : params.eog_ids) p_->eog.insert(id);
    for (int32_t id : params.config.test_eog) p_->eog.insert(id);
    if (p_->eog.empty()) p_->eog.insert(2); // Tekken </s>

    p_->slots.assign(static_cast<size_t>(p_->n_slots), impl::slot_ctx{});
    for (auto & s : p_->slots) {
        s.samp.temperature     = params.temperature;
        s.samp.top_k           = params.top_k;
        s.samp.top_p           = params.top_p;
        s.samp.min_p           = params.min_p;
        s.samp.penalty_last_n  = params.penalty_last_n;
        s.samp.penalty_repeat  = params.penalty_repeat;
        s.samp.penalty_freq    = params.penalty_freq;
        s.samp.penalty_present = params.penalty_present;
        s.samp.n_ctx           = p_->n_ctx_slot;
    }

    meta.arch                   = gmeta.arch;
    meta.name                   = gmeta.name.empty() ? "nemochonk" : gmeta.name;
    meta.chat_template          = gmeta.chat_template;
    meta.chat_template_tool_use = gmeta.chat_template_tool_use;
    meta.format_name            = gmeta.format_name;
    meta.n_ctx_train            = p_->cfg.n_ctx_train;
    meta.n_embd                 = p_->cfg.n_embd;
    meta.n_params               = gmeta.n_params;
    meta.size                   = gmeta.size;
    meta.n_ctx_slot             = p_->n_ctx_slot;
    meta.n_slots                = p_->n_slots;
    meta.pool_cells             = 0;
    meta.pool_page_cells        = 0;
    meta.single_resident        = false;
    meta.adaptive_d             = params.config.adaptive_d && p_->draft_k > 0;
    meta.full_vocab_sampling    = true;

    std::fprintf(stderr,
#ifdef FNFL_HIP
                 "FNFL nemochonk: ready on %dx HIP Wave32 (TP=%d, P2P=%s, slots=%d, ctx_slot=%d, total_ctx=%d, mtp=%s, draft_k=%d, lookup=%d, adaptive=%s, %s)\n",
#else
                 "FNFL nemochonk: ready on %dx Volta (TP=%d, P2P=%s, slots=%d, ctx_slot=%d, total_ctx=%d, mtp=%s, draft_k=%d, lookup=%d, adaptive=%s, %s)\n",
#endif
                 p_->nc.num_cards(),
                 p_->nc.num_cards(),
                 p_->nc.p2p_mode_name(),
                 p_->n_slots,
                 p_->n_ctx_slot,
                 p_->n_slots * p_->n_ctx_slot,
                 p_->nc.mtp_loaded() ? "ON" : "OFF",
                 p_->draft_k,
                 lookup_n,
                 params.config.adaptive_d ? "ON" : "OFF",
                 p_->nc.residency_summary().c_str());
    return true;
}

fnfl_status engine::set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) {
    if (!p_->valid_slot(slot)) {
        err = "nemochonk: invalid slot " + std::to_string(slot);
        return FNFL_BAD_REQUEST;
    }
    if (!std::isfinite(params.temperature) || params.temperature < 0.0f) {
        err = "nemochonk: temperature must be finite and >= 0";
        return FNFL_BAD_REQUEST;
    }
    if (!std::isfinite(params.top_p) || params.top_p < 0.0f) {
        err = "nemochonk: top_p must be finite and >= 0";
        return FNFL_BAD_REQUEST;
    }
    if (!std::isfinite(params.min_p) || params.min_p < 0.0f || params.min_p > 1.0f) {
        err = "nemochonk: min_p must be finite and in [0, 1]";
        return FNFL_BAD_REQUEST;
    }
    if (!fn::runtime::host_penalties_check(params, err)) {
        return FNFL_BAD_REQUEST;
    }
    fn::think::config tc;
    tc.budget        = params.reasoning_budget;
    tc.loop_detect   = params.reasoning_loop_detect;
    tc.open          = params.think_open;
    tc.close         = params.think_close;
    tc.ends          = params.think_ends;
    tc.open_at_start = params.think_open_at_start;
    tc.utf8          = params.think_utf8;
    tc.message       = params.think_message;
    tc.lead          = params.think_lead;
    tc.tail          = params.think_tail;
    if (!fn::think::check(tc, err)) {
        return FNFL_BAD_REQUEST;
    }

    auto & s = p_->slot_at(slot);
    s.samp = params;
    s.think.reset(tc);
    s.sampler.reset();
    const uint64_t seed = params.seed != 0 ? params.seed : 0x9e3779b97f4a7c15ULL;
    s.rng.seed(seed);
    s.rng_u64 = seed;
    return FNFL_OK;
}

fnfl_status engine::prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                            int32_t * n_processed, fnfl_progress progress, void * user) {
    if (!p_->valid_slot(slot)) {
        p_->last_err = "nemochonk: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    auto & s = p_->slot_at(slot);
    if (s.rj.active) {
        p_->last_err = "nemochonk: cannot prefill while read job is active on slot " + std::to_string(slot);
        return FNFL_BAD_REQUEST;
    }
    if (n_tokens < 0 || (n_tokens > 0 && tokens == nullptr) || n_reuse < 0 ||
        n_reuse > static_cast<int32_t>(s.tokens.size()) || (n_reuse + n_tokens) <= 0) {
        p_->last_err = "nemochonk: invalid prefill arguments";
        return FNFL_BAD_REQUEST;
    }
    std::vector<int32_t> full;
    full.reserve(static_cast<size_t>(n_reuse + n_tokens));
    full.insert(full.end(), s.tokens.begin(), s.tokens.begin() + n_reuse);
    if (n_tokens > 0) {
        full.insert(full.end(), tokens, tokens + n_tokens);
    }

    std::string perr;
    const fnfl_status st = p_->run_full_prefill(slot, std::move(full), n_processed, progress, user, perr);
    if (st != FNFL_OK && !perr.empty()) p_->last_err = perr;
    return st;
}

fnfl_status engine::step(int32_t slot, fnfl_step_result & result) {
    result = fnfl_step_result{};
    if (!p_->valid_slot(slot)) {
        p_->last_err = "nemochonk: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    auto & s = p_->slot_at(slot);
    if (s.rj.active) {
        p_->last_err = "nemochonk: step called while read job is active on slot " + std::to_string(slot);
        return FNFL_BAD_REQUEST;
    }
    if (s.pending < 0) {
        p_->last_err = "nemochonk: step called without active prefill";
        return FNFL_BAD_REQUEST;
    }
    if (s.budget <= 0) {
        result.end = true;
        return FNFL_OK;
    }

    // First step emits the already-computed post-prefill token (even if pos == n_ctx_slot - 1).
    if (s.bootstrap) {
        int32_t tok = s.pending;
        const int32_t forced = s.think.active() ? s.think.forced() : -1;
        if (forced >= 0) {
            tok = forced;
            s.pending = forced;
            result.think_forced |= 1u;
        }
        if (s.think.tracks()) {
            const int32_t eb      = s.think.extra_n();
            result.think_add[0]   = s.think.observe(tok);
            result.think_extra[0] = s.think.extra_n() - eb;
        }
        result.tokens[0] = tok;
        result.n_tokens  = 1;
        s.bootstrap      = false;
        s.budget        -= 1;
        result.end = (!s.samp.ignore_eos && p_->is_eog(tok)) || s.budget <= 0 || s.pos >= p_->n_ctx_slot - 1;
        return FNFL_OK;
    }

    if (s.pos >= p_->n_ctx_slot - 1) {
        result.end = true;
        return FNFL_OK;
    }
    if (s.physical_desync) {
        p_->last_err = "nemochonk: cannot continue stepping after early terminal trim without re-prefill";
        return FNFL_ERROR;
    }

    p_->nc.set_active_slot(slot);
    const int32_t last_tok = s.pending;
    const int32_t cur_pos  = s.pos;

    const int32_t forced     = s.think.active() ? s.think.forced() : -1;
    const int32_t think_room = p_->safe_think_room(s);
    const bool    penalties  = fn::runtime::host_penalties_active(s.samp);
    const int32_t max_emit   = std::min({ s.budget, p_->n_ctx_slot - 1 - cur_pos, std::max(1, think_room) });

    const bool can_mtp = (forced < 0) && !penalties && s.mtp_in_sync &&
                         p_->nc.mtp_eligible() && p_->draft_k >= 1 && max_emit >= 2 &&
                         cur_pos > 0 && (cur_pos + 4 < p_->n_ctx_slot);

    if (can_mtp) {
        const int K = std::min<int>(p_->draft_k, std::min<int>(3, max_emit - 1));
        const long pld_before = p_->nc.prompt_lookup_hits();
        std::vector<int32_t> emitted;
        emitted.reserve(4);
        int actual_d = 0;
        const bool greedy = (s.samp.temperature <= 0.0f || s.samp.top_k == 1 || s.samp.top_p <= 0.0f);
        if (greedy) {
            p_->nc.step_greedy_mtp(last_tok, cur_pos, K, emitted, &actual_d);
        } else {
            p_->nc.step_sampled_mtp(last_tok, cur_pos, K,
                                    s.samp.temperature, s.samp.top_p, s.samp.top_k,
                                    s.rng_u64, emitted, s.samp.min_p, &actual_d);
        }
        const bool used_lookup = (p_->nc.prompt_lookup_hits() > pld_before);
        const int32_t n_raw = static_cast<int32_t>(emitted.size());
        if (n_raw <= 0) {
            p_->last_err = "nemochonk: MTP step produced 0 tokens";
            return FNFL_ERROR;
        }

        // Advance engine ledger to match what MTP physically committed (last_tok + emitted[0..n_raw-2]).
        s.tokens.push_back(last_tok);
        for (int32_t i = 0; i < n_raw - 1; ++i) {
            s.tokens.push_back(emitted[static_cast<size_t>(i)]);
        }
        s.pos     = cur_pos + n_raw;
        s.pending = emitted.back();

        int32_t final_n = 0;
        bool    ended   = false;
        for (int32_t i = 0; i < n_raw; ++i) {
            const int32_t tok = emitted[static_cast<size_t>(i)];
            result.tokens[final_n] = tok;
            if (s.think.tracks()) {
                const int32_t eb            = s.think.extra_n();
                result.think_add[final_n]   = s.think.observe(tok);
                result.think_extra[final_n] = s.think.extra_n() - eb;
            }
            ++final_n;
            if ((!s.samp.ignore_eos && p_->is_eog(tok)) || final_n >= s.budget) {
                ended = true;
                break;
            }
        }
        // If EOG or budget cut early inside an MTP batch, keep logical pos/tokens consistent
        // and flag physical GPU state for checkpoint restore on the next prefill.
        if (final_n < n_raw) {
            s.tokens.resize(static_cast<size_t>(cur_pos + final_n));
            s.pos             = cur_pos + final_n;
            s.pending         = emitted[static_cast<size_t>(final_n - 1)];
            s.mtp_in_sync     = false;
            s.physical_desync = true;
        }

        s.budget       -= final_n;
        result.n_tokens = final_n;
        result.d        = actual_d;
        result.a        = actual_d > 0 ? std::max(0, final_n - 1) : 0;
        result.lookup   = used_lookup;
        result.end      = ended || s.budget <= 0 || s.pos >= p_->n_ctx_slot - 1;
        return FNFL_OK;
    }

    // Single-token fallback (no MTP, TP=2 without P2P, penalties active, or thinking budget close/window).
    const int32_t greedy_nxt = p_->nc.step_greedy(last_tok, cur_pos);
    s.mtp_in_sync = false;

    int32_t tok = greedy_nxt;
    if (forced >= 0) {
        tok = forced;
        result.think_forced |= 1u;
    } else {
        tok = p_->sample_current_logits(s, greedy_nxt, s.tokens, &last_tok, 1);
    }

    s.tokens.push_back(last_tok);
    s.pos     = cur_pos + 1;
    s.pending = tok;
    s.budget -= 1;

    if (s.think.tracks()) {
        const int32_t eb      = s.think.extra_n();
        result.think_add[0]   = s.think.observe(tok);
        result.think_extra[0] = s.think.extra_n() - eb;
    }
    result.tokens[0] = tok;
    result.n_tokens  = 1;
    result.d         = 0;
    result.a         = 0;
    result.end       = (!s.samp.ignore_eos && p_->is_eog(tok)) || s.budget <= 0 || s.pos >= p_->n_ctx_slot - 1;
    return FNFL_OK;
}

fnfl_status engine::truncate(int32_t slot, int32_t n_keep) {
    if (!p_->valid_slot(slot)) {
        p_->last_err = "nemochonk: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    auto & s = p_->slot_at(slot);
    if (s.rj.active) {
        p_->last_err = "nemochonk: cannot truncate while read job is active";
        return FNFL_BAD_REQUEST;
    }
    if (n_keep < 0) n_keep = 0;
    if (n_keep == 0) {
        p_->reset_slot_state(slot);
        return FNFL_OK;
    }
    if (n_keep < static_cast<int32_t>(s.tokens.size())) {
        s.tokens.resize(static_cast<size_t>(n_keep));
    }
    // Recurrent GDP states cannot be arbitrarily sliced; prefill_cached will restore the nearest checkpoint <= n_keep.
    s.pos             = static_cast<int32_t>(s.tokens.size());
    s.pending         = -1;
    s.bootstrap       = false;
    s.mtp_in_sync     = false;
    s.physical_desync = false;
    return FNFL_OK;
}

fnfl_status engine::slot_tokens(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const {
    if (!p_->valid_slot(slot)) return FNFL_BAD_REQUEST;
    const auto & s = p_->slot_at(slot);
    tokens  = s.tokens;
    pending = s.pending;
    return FNFL_OK;
}

fnfl_status engine::release_slot(int32_t slot) {
    if (!p_->valid_slot(slot)) return FNFL_BAD_REQUEST;
    auto & s = p_->slot_at(slot);
    if (s.rj.active) {
        p_->nc.set_active_slot(slot);
        p_->nc.abort_prefill_cache();
        s.physical_desync = true;
    }
    s.rj = impl::read_job{};
    return FNFL_OK;
}

int32_t engine::held(int32_t slot) const {
    if (!p_->valid_slot(slot)) return 0;
    return static_cast<int32_t>(p_->slot_at(slot).tokens.size());
}

std::string engine::last_error() const { return p_->last_err; }

bool engine::resident_tp() const { return p_->nc.num_cards() == 2 && !p_->nc.offload_enabled(); }

fnfl_status engine::read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                               int32_t * n_processed, std::string & err) {
    if (!p_->valid_slot(slot)) {
        err = "nemochonk: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    auto & s = p_->slot_at(slot);
    if (s.rj.active) {
        err = "nemochonk: read job already active on slot " + std::to_string(slot);
        return FNFL_BAD_REQUEST;
    }
    if (n_tokens < 0 || (n_tokens > 0 && tokens == nullptr) || n_reuse < 0 ||
        n_reuse > static_cast<int32_t>(s.tokens.size()) || (n_reuse + n_tokens) <= 0) {
        err = "nemochonk: invalid read_begin arguments";
        return FNFL_BAD_REQUEST;
    }
    const int32_t total = n_reuse + n_tokens;
    if (total >= p_->n_ctx_slot) {
        err = "nemochonk: prompt length (" + std::to_string(total) + ") exceeds per-slot context (" +
              std::to_string(p_->n_ctx_slot) + ")";
        return FNFL_NO_CONTEXT;
    }

    std::vector<int32_t> full;
    full.reserve(static_cast<size_t>(total));
    full.insert(full.end(), s.tokens.begin(), s.tokens.begin() + n_reuse);
    if (n_tokens > 0) {
        full.insert(full.end(), tokens, tokens + n_tokens);
    }

    p_->nc.set_active_slot(slot);
    if (s.physical_desync) {
        p_->nc.reset_slot(slot);
        s.physical_desync = false;
    }
    const int32_t reused = p_->nc.prepare_prefill_cached(full.data(), total);
    const int32_t chunk_sz = std::max(64, p_->nc.prefill_chunk_size());

    s.rj             = impl::read_job{};
    s.rj.active      = true;
    s.rj.full        = std::move(full);
    s.rj.from        = reused;
    s.rj.done        = reused;
    s.rj.total       = total;
    s.rj.chunk_size  = chunk_sz;
    s.rj.chunks      = std::max(1, (total - reused + chunk_sz - 1) / chunk_sz);
    s.rj.chunks_done = 0;
    s.rj.processed   = std::max(0, total - reused);

    s.tokens.assign(s.rj.full.begin(), s.rj.full.begin() + reused);
    s.pos         = reused;
    s.pending     = -1;
    s.bootstrap   = false;
    s.mtp_in_sync = false;

    if (n_processed != nullptr) *n_processed = s.rj.processed;
    return FNFL_OK;
}

fnfl_read_status engine::read_step(int32_t slot, int32_t /*n_groups*/) {
    if (!p_->valid_slot(slot)) return FNFL_READ_ERROR;
    auto & s = p_->slot_at(slot);
    if (!s.rj.active) return FNFL_READ_ERROR;
    if (s.rj.cancel) {
        p_->nc.set_active_slot(slot);
        // Preserve already-completed prefix chunks and their checkpoints for reuse on retry.
        if (s.rj.done > 0) {
            p_->nc.commit_prefill_tokens(s.rj.full.data(), s.rj.done);
        } else {
            p_->nc.abort_prefill_cache();
        }
        s.tokens.assign(s.rj.full.begin(), s.rj.full.begin() + s.rj.done);
        s.pos             = s.rj.done;
        s.pending         = -1;
        s.bootstrap       = false;
        s.mtp_in_sync     = false;
        s.physical_desync = false;
        s.rj.active       = false;
        return FNFL_READ_CANCELLED;
    }

    const auto ts0 = clk::now();
    p_->nc.set_active_slot(slot);
    const int32_t B = std::min(s.rj.chunk_size, s.rj.total - s.rj.done);
    const bool is_last = (s.rj.done + B == s.rj.total);
    const bool save_cp_if_full = (s.rj.done + B + s.rj.chunk_size > s.rj.total);
    bool chunk_err = false;
    const int32_t greedy_first = p_->nc.prefill_chunk(
        s.rj.full.data() + s.rj.done, B, s.rj.done, is_last, &chunk_err, save_cp_if_full);
    const double dt = ms_since(ts0);

    if (chunk_err) {
        p_->reset_slot_state(slot);
        p_->last_err = "nemochonk: prefill chunk failed on slot " + std::to_string(slot);
        return FNFL_READ_ERROR;
    }

    s.rj.done        += B;
    s.rj.chunks_done += 1;
    s.rj.steps       += 1;
    s.rj.service_ms  += dt;
    s.rj.longest_ms   = std::max(s.rj.longest_ms, dt);
    s.pos             = s.rj.done;
    s.tokens.assign(s.rj.full.begin(), s.rj.full.begin() + s.rj.done);

    if (!is_last) {
        return FNFL_READ_CHUNK_DONE;
    }

    p_->nc.commit_prefill_tokens(s.rj.full.data(), s.rj.total);
    const int32_t first_tok = p_->sample_current_logits(s, greedy_first, s.rj.full);
    s.tokens          = std::move(s.rj.full);
    s.pos             = s.rj.total;
    s.pending         = first_tok;
    s.bootstrap       = true;
    s.mtp_in_sync     = p_->nc.mtp_loaded() && p_->nc.mtp_eligible();
    s.physical_desync = false;
    const int32_t room = std::max(0, p_->n_ctx_slot - s.pos);
    s.budget          = (s.samp.max_tokens >= 0) ? std::min(s.samp.max_tokens, room) : room;
    s.rj.active       = false;
    return FNFL_READ_DONE;
}

void engine::read_cancel(int32_t slot) {
    if (p_->valid_slot(slot) && p_->slot_at(slot).rj.active) {
        p_->slot_at(slot).rj.cancel = true;
    }
}

bool engine::read_info(int32_t slot, fnfl_read_report & info) const {
    if (!p_->valid_slot(slot)) return false;
    const auto & rj = p_->slot_at(slot).rj;
    info = fnfl_read_report{};
    info.live            = rj.active;
    info.cancel          = rj.cancel;
    info.total           = rj.total;
    info.from            = rj.from;
    info.committed       = rj.done;
    info.chunk           = rj.chunks_done;
    info.chunks          = rj.chunks;
    info.next_rows       = rj.active ? std::min(rj.chunk_size, rj.total - rj.done) : 0;
    info.steps           = rj.steps;
    info.chunks_done     = rj.chunks_done;
    info.service_ms      = rj.service_ms;
    info.longest_step_ms = rj.longest_ms;
    return true;
}

int64_t engine::state_size(int32_t /*slot*/, std::string & err) const {
    err = "nemochonk: external state blobs not supported (uses internal prefix checkpoints)";
    return -1;
}

fnfl_status engine::state_dump(int32_t /*slot*/, void * /*dst*/, int64_t /*bytes*/, std::string & err) {
    err = "nemochonk: external state blobs not supported";
    return FNFL_NOT_BUILT;
}

fnfl_status engine::state_adopt(int32_t /*slot*/, const void * /*src*/, int64_t /*bytes*/,
                                const int32_t * /*pfx*/, int64_t /*n_pfx*/, std::string & err) {
    err = "nemochonk: external state blobs not supported";
    return FNFL_NOT_BUILT;
}

fnfl_status engine::prefill_images(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                   const int64_t * /*image_cells*/,
                                   const std::shared_ptr<const void> * /*image_handles*/, int32_t n_images,
                                   int32_t * n_processed, fnfl_progress progress, void * user, std::string & err) {
    if (n_images < 0) {
        err = "nemochonk: invalid negative image count";
        return FNFL_BAD_REQUEST;
    }
    if (n_images == 0) {
        return prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
    }
    err = "nemochonk: image input is not supported yet";
    return FNFL_BAD_REQUEST;
}

fnfl_status engine::read_begin_images(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                      const int64_t * /*image_cells*/,
                                      const std::shared_ptr<const void> * /*image_handles*/, int32_t n_images,
                                      int32_t * n_processed, std::string & err) {
    if (n_images < 0) {
        err = "nemochonk: invalid negative image count";
        return FNFL_BAD_REQUEST;
    }
    if (n_images == 0) {
        return read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err);
    }
    err = "nemochonk: image input is not supported";
    return FNFL_BAD_REQUEST;
}

bool engine::pool(fnfl_pool_report & out) const {
    out = fnfl_pool_report{};
    out.on             = false;
    out.capacity_cells = static_cast<int64_t>(p_->n_slots) * static_cast<int64_t>(p_->n_ctx_slot);
    const int32_t lim  = std::min<int32_t>(p_->n_slots, 8);
    for (int32_t i = 0; i < lim; ++i) {
        out.mapped[i] = p_->slots[static_cast<size_t>(i)].pos;
        out.busy[i]   = p_->slots[static_cast<size_t>(i)].rj.active;
    }
    return true;
}

void register_engine() {
    fn::engine_descriptor desc = make_base_descriptor();
    desc.unsupported_reason.clear();
    desc.create = []() { return std::make_unique<engine>(); };
    fn::register_engine(std::move(desc));
}

} // namespace fn::nemochonk
