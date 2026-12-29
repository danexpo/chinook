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
    NemochonkEngine nc;
    NemochonkConfig cfg;

    int32_t n_ctx   = 65536;
    int32_t draft_k = 0;

    std::unordered_set<int32_t> eog;
    fnfl_sampling               samp;
    fn::runtime::host_sampler   sampler;
    fn::think::tracker          think;
    std::mt19937_64             rng;
    uint64_t                    rng_u64 = 0x9e3779b97f4a7c15ULL;

    std::vector<int32_t> tokens;
    std::vector<float>   logits;
    int32_t              pos             = 0;
    int32_t              pending         = -1;
    int32_t              budget          = 0;
    bool                 bootstrap       = false;
    bool                 mtp_in_sync     = false;
    bool                 physical_desync = false;
    std::string          last_err;

    struct read_job {
        bool                 active      = false;
        bool                 cancel      = false;
        std::vector<int32_t> full;
        int32_t              from        = 0;
        int32_t              done        = 0;
        int32_t              total       = 0;
        int32_t              processed   = 0;
        int32_t              steps       = 0;
        double               service_ms  = 0.0;
        double               longest_ms  = 0.0;
    } rj;

    bool is_eog(int32_t tok) const { return eog.find(tok) != eog.end(); }

    void reset_slot_state() {
        nc.reset();
        tokens.clear();
        pos             = 0;
        pending         = -1;
        budget          = 0;
        bootstrap       = false;
        mtp_in_sync     = false;
        physical_desync = false;
    }

    int32_t sample_current_logits(int32_t greedy_tok, const std::vector<int32_t> & hist,
                                  const int32_t * extra = nullptr, int32_t n_extra = 0) {
        const bool greedy_only = (samp.temperature <= 0.0f || samp.top_k == 1 || samp.top_p <= 0.0f) &&
                                 !fn::runtime::host_penalties_active(samp);
        if (greedy_only) return greedy_tok;
        nc.compute_last_logits(logits);
        const int32_t tok = sampler.sample(logits.data(), cfg.n_vocab, samp, rng, hist, extra, n_extra);
        return tok >= 0 ? tok : greedy_tok;
    }

    // Conservative upper bound on how many tokens an MTP verify batch may emit without
    // any possibility of crossing a forced thinking-budget boundary.
    int32_t safe_think_room() const {
        if (!think.active()) return 16;
        if (think.forced() >= 0) return 0;
        if (samp.reasoning_loop_detect || think.loop_broken()) return 1;
        if (think.reasoning()) {
            const int32_t r = think.room();
            // Inside the sentence-end wait window, any sentence-ending token immediately forces
            // the budget message, so fall back to single-token decode there.
            const int32_t b = think.budget();
            if (b >= 0 && fn::think::reserve_ok(b, samp.think_message.size())) {
                if (r <= fn::think::wait_window(b) + 1) return 1;
            }
            return std::max(0, r);
        }
        // Outside reasoning: an accepted draft could emit the opening [THINK] token on position 0
        // and immediately need a forced close if remaining budget is tiny (e.g. reasoning_budget == 0).
        if (!think.has_budget()) return 16;
        const int32_t b = think.budget();
        int32_t reserve = static_cast<int32_t>(samp.think_lead.size());
        if (fn::think::reserve_ok(b, samp.think_message.size())) {
            reserve += static_cast<int32_t>(samp.think_message.size()) + fn::think::wait_window(b);
        }
        const int32_t free_after_open = b - think.counted() - reserve;
        // Token 0 opens [THINK] (0 counted), tokens 1..K count up to K reasoning tokens.
        return std::max(1, free_after_open + 1);
    }

    fnfl_status run_full_prefill(std::vector<int32_t> && full, int32_t * n_processed,
                                 fnfl_progress progress, void * user, std::string & err) {
        const int32_t total = static_cast<int32_t>(full.size());
        if (total <= 0) {
            err = "nemochonk: empty prompt";
            return FNFL_BAD_REQUEST;
        }
        if (total >= n_ctx) {
            err = "nemochonk: prompt length (" + std::to_string(total) + ") exceeds context (" +
                  std::to_string(n_ctx) + ")";
            return FNFL_NO_CONTEXT;
        }

        if (physical_desync) {
            nc.reset();
            physical_desync = false;
        }

        int reused = 0;
        bool cancelled = false;
        progress_bridge pb{progress, user, &reused, total, 0};
        const int32_t greedy_first = nc.prefill_cached(
            full.data(), total, &reused,
            progress != nullptr ? &prefill_progress_trampoline : nullptr,
            progress != nullptr ? &pb : nullptr,
            &cancelled);

        if (cancelled) {
            const int32_t kept = std::clamp(reused + pb.chunk_done, 0, total);
            if (n_processed != nullptr) *n_processed = std::max(0, kept - reused);
            tokens.assign(full.begin(), full.begin() + kept);
            pos             = kept;
            pending         = -1;
            bootstrap       = false;
            mtp_in_sync     = false;
            physical_desync = true;
            return FNFL_CANCELLED;
        }

        if (n_processed != nullptr) {
            *n_processed = std::max(0, total - reused);
        }

        const int32_t first_tok = sample_current_logits(greedy_first, full);
        tokens          = std::move(full);
        pos             = total;
        pending         = first_tok;
        bootstrap       = true;
        mtp_in_sync     = nc.mtp_loaded() && nc.mtp_eligible();
        physical_desync = false;

        const int32_t room = std::max(0, n_ctx - pos);
        budget = (samp.max_tokens >= 0) ? std::min(samp.max_tokens, room) : room;
        return FNFL_OK;
    }
};

engine::engine() : p_(std::make_unique<impl>()) {}
engine::~engine() = default;

bool engine::load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) {
    if (params.n_parallel != 1) {
        err = "nemochonk: the NemoChonk engine serves one slot (-np 1); got " +
              std::to_string(params.n_parallel);
        return false;
    }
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
    // Default to 65536 if -c 0 / unset so 2x 32 GiB V100 never OOMs on the 1M training context.
    int32_t req_ctx = params.n_ctx > 0 ? params.n_ctx : 65536;
    if (req_ctx > train_ctx) req_ctx = train_ctx;
    p_->n_ctx = req_ctx;

    const int kv_gpu = env_int("CHINOOK_NEMOCHONK_KV_GPU", -1);
    const bool spec_off = (params.config.spec_d == 0);
    NemochonkLoadOptions load_opt;
    load_opt.kv_gpu          = kv_gpu;
    load_opt.host_embd       = params.config.host_embd;
    load_opt.device_cap_mib  = params.config.device_cap_mib;
    load_opt.mtp_path_hint   = params.draft_path;
    load_opt.reserve_for_mtp = !spec_off &&
                               (!params.draft_path.empty() ||
                                fnfl_gguf_read_int(params.model_path, "nemochonk.nextn_predict_layers") > 0);
    if (!p_->nc.load(params.model_path, gpu0, gpu1, p_->n_ctx, load_opt, err)) {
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

    p_->samp.temperature     = params.temperature;
    p_->samp.top_k           = params.top_k;
    p_->samp.top_p           = params.top_p;
    p_->samp.min_p           = params.min_p;
    p_->samp.penalty_last_n  = params.penalty_last_n;
    p_->samp.penalty_repeat  = params.penalty_repeat;
    p_->samp.penalty_freq    = params.penalty_freq;
    p_->samp.penalty_present = params.penalty_present;
    p_->samp.n_ctx           = p_->n_ctx;

    meta.arch                   = gmeta.arch;
    meta.name                   = gmeta.name.empty() ? "nemochonk" : gmeta.name;
    meta.chat_template          = gmeta.chat_template;
    meta.chat_template_tool_use = gmeta.chat_template_tool_use;
    meta.format_name            = gmeta.format_name;
    meta.n_ctx_train            = p_->cfg.n_ctx_train;
    meta.n_embd                 = p_->cfg.n_embd;
    meta.n_params               = gmeta.n_params;
    meta.size                   = gmeta.size;
    meta.n_ctx_slot             = p_->n_ctx;
    meta.n_slots                = 1;
    meta.pool_cells             = 0;
    meta.pool_page_cells        = 0;
    meta.single_resident        = false;
    meta.adaptive_d             = params.config.adaptive_d && p_->draft_k > 0;
    meta.full_vocab_sampling    = true;

    std::fprintf(stderr,
#ifdef FNFL_HIP
                 "FNFL nemochonk: ready on %dx HIP Wave32 (TP=%d, P2P=%s, ctx=%d, mtp=%s, draft_k=%d, lookup=%d, adaptive=%s, %s)\n",
#else
                 "FNFL nemochonk: ready on %dx Volta (TP=%d, P2P=%s, ctx=%d, mtp=%s, draft_k=%d, lookup=%d, adaptive=%s, %s)\n",
#endif
                 p_->nc.num_cards(),
                 p_->nc.num_cards(),
                 p_->nc.p2p_mode_name(),
                 p_->n_ctx,
                 p_->nc.mtp_loaded() ? "ON" : "OFF",
                 p_->draft_k,
                 lookup_n,
                 params.config.adaptive_d ? "ON" : "OFF",
                 p_->nc.residency_summary().c_str());
    return true;
}

fnfl_status engine::set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) {
    if (slot != 0) {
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

    p_->samp = params;
    p_->think.reset(tc);
    p_->sampler.reset();
    const uint64_t seed = params.seed != 0 ? params.seed : 0x9e3779b97f4a7c15ULL;
    p_->rng.seed(seed);
    p_->rng_u64 = seed;
    return FNFL_OK;
}

fnfl_status engine::prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                            int32_t * n_processed, fnfl_progress progress, void * user) {
    if (slot != 0) {
        p_->last_err = "nemochonk: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    if (n_tokens < 0 || (n_tokens > 0 && tokens == nullptr) || n_reuse < 0 ||
        n_reuse > static_cast<int32_t>(p_->tokens.size()) || (n_reuse + n_tokens) <= 0) {
        p_->last_err = "nemochonk: invalid prefill arguments";
        return FNFL_BAD_REQUEST;
    }
    std::vector<int32_t> full;
    full.reserve(static_cast<size_t>(n_reuse + n_tokens));
    full.insert(full.end(), p_->tokens.begin(), p_->tokens.begin() + n_reuse);
    if (n_tokens > 0) {
        full.insert(full.end(), tokens, tokens + n_tokens);
    }

    std::string perr;
    const fnfl_status st = p_->run_full_prefill(std::move(full), n_processed, progress, user, perr);
    if (st != FNFL_OK && !perr.empty()) p_->last_err = perr;
    return st;
}

fnfl_status engine::step(int32_t slot, fnfl_step_result & result) {
    result = fnfl_step_result{};
    if (slot != 0) {
        p_->last_err = "nemochonk: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    if (p_->pending < 0) {
        p_->last_err = "nemochonk: step called without active prefill";
        return FNFL_BAD_REQUEST;
    }
    if (p_->budget <= 0) {
        result.end = true;
        return FNFL_OK;
    }

    // First step emits the already-computed post-prefill token (even if pos == n_ctx - 1).
    if (p_->bootstrap) {
        int32_t tok = p_->pending;
        const int32_t forced = p_->think.active() ? p_->think.forced() : -1;
        if (forced >= 0) {
            tok = forced;
            p_->pending = forced;
            result.think_forced |= 1u;
        }
        if (p_->think.tracks()) {
            const int32_t eb      = p_->think.extra_n();
            result.think_add[0]   = p_->think.observe(tok);
            result.think_extra[0] = p_->think.extra_n() - eb;
        }
        result.tokens[0] = tok;
        result.n_tokens  = 1;
        p_->bootstrap    = false;
        p_->budget      -= 1;
        result.end = (!p_->samp.ignore_eos && p_->is_eog(tok)) || p_->budget <= 0 || p_->pos >= p_->n_ctx - 1;
        return FNFL_OK;
    }

    if (p_->pos >= p_->n_ctx - 1) {
        result.end = true;
        return FNFL_OK;
    }
    if (p_->physical_desync) {
        p_->last_err = "nemochonk: cannot continue stepping after early terminal trim without re-prefill";
        return FNFL_ERROR;
    }

    const int32_t last_tok = p_->pending;
    const int32_t cur_pos  = p_->pos;

    const int32_t forced     = p_->think.active() ? p_->think.forced() : -1;
    const int32_t think_room = p_->safe_think_room();
    const bool    penalties  = fn::runtime::host_penalties_active(p_->samp);
    const int32_t max_emit   = std::min({ p_->budget, p_->n_ctx - 1 - cur_pos, std::max(1, think_room) });

    const bool can_mtp = (forced < 0) && !penalties && p_->mtp_in_sync &&
                         p_->nc.mtp_eligible() && p_->draft_k >= 1 && max_emit >= 2 &&
                         cur_pos > 0 && (cur_pos + 4 < p_->n_ctx);

    if (can_mtp) {
        const int K = std::min<int>(p_->draft_k, std::min<int>(3, max_emit - 1));
        const long pld_before = p_->nc.prompt_lookup_hits();
        std::vector<int32_t> emitted;
        emitted.reserve(4);
        int actual_d = 0;
        const bool greedy = (p_->samp.temperature <= 0.0f || p_->samp.top_k == 1 || p_->samp.top_p <= 0.0f);
        if (greedy) {
            p_->nc.step_greedy_mtp(last_tok, cur_pos, K, emitted, &actual_d);
        } else {
            p_->nc.step_sampled_mtp(last_tok, cur_pos, K,
                                    p_->samp.temperature, p_->samp.top_p, p_->samp.top_k,
                                    p_->rng_u64, emitted, p_->samp.min_p, &actual_d);
        }
        const bool used_lookup = (p_->nc.prompt_lookup_hits() > pld_before);
        const int32_t n_raw = static_cast<int32_t>(emitted.size());
        if (n_raw <= 0) {
            p_->last_err = "nemochonk: MTP step produced 0 tokens";
            return FNFL_ERROR;
        }

        // Advance engine ledger to match what MTP physically committed (last_tok + emitted[0..n_raw-2]).
        p_->tokens.push_back(last_tok);
        for (int32_t i = 0; i < n_raw - 1; ++i) {
            p_->tokens.push_back(emitted[static_cast<size_t>(i)]);
        }
        p_->pos     = cur_pos + n_raw;
        p_->pending = emitted.back();

        int32_t final_n = 0;
        bool    ended   = false;
        for (int32_t i = 0; i < n_raw; ++i) {
            const int32_t tok = emitted[static_cast<size_t>(i)];
            result.tokens[final_n] = tok;
            if (p_->think.tracks()) {
                const int32_t eb            = p_->think.extra_n();
                result.think_add[final_n]   = p_->think.observe(tok);
                result.think_extra[final_n] = p_->think.extra_n() - eb;
            }
            ++final_n;
            if ((!p_->samp.ignore_eos && p_->is_eog(tok)) || final_n >= p_->budget) {
                ended = true;
                break;
            }
        }
        // If EOG or budget cut early inside an MTP batch, keep logical pos/tokens consistent
        // and flag physical GPU state for checkpoint restore on the next prefill.
        if (final_n < n_raw) {
            p_->tokens.resize(static_cast<size_t>(cur_pos + final_n));
            p_->pos             = cur_pos + final_n;
            p_->pending         = emitted[static_cast<size_t>(final_n - 1)];
            p_->mtp_in_sync     = false;
            p_->physical_desync = true;
        }

        p_->budget     -= final_n;
        result.n_tokens = final_n;
        result.d        = actual_d;
        result.a        = actual_d > 0 ? std::max(0, final_n - 1) : 0;
        result.lookup   = used_lookup;
        result.end      = ended || p_->budget <= 0 || p_->pos >= p_->n_ctx - 1;
        return FNFL_OK;
    }

    // Single-token fallback (no MTP, TP=2 without P2P, penalties active, or thinking budget close/window).
    const int32_t greedy_nxt = p_->nc.step_greedy(last_tok, cur_pos);
    p_->mtp_in_sync = false;

    int32_t tok = greedy_nxt;
    if (forced >= 0) {
        tok = forced;
        result.think_forced |= 1u;
    } else {
        tok = p_->sample_current_logits(greedy_nxt, p_->tokens, &last_tok, 1);
    }

    p_->tokens.push_back(last_tok);
    p_->pos     = cur_pos + 1;
    p_->pending = tok;
    p_->budget -= 1;

    if (p_->think.tracks()) {
        const int32_t eb      = p_->think.extra_n();
        result.think_add[0]   = p_->think.observe(tok);
        result.think_extra[0] = p_->think.extra_n() - eb;
    }
    result.tokens[0] = tok;
    result.n_tokens  = 1;
    result.d         = 0;
    result.a         = 0;
    result.end       = (!p_->samp.ignore_eos && p_->is_eog(tok)) || p_->budget <= 0 || p_->pos >= p_->n_ctx - 1;
    return FNFL_OK;
}

fnfl_status engine::truncate(int32_t slot, int32_t n_keep) {
    if (slot != 0) {
        p_->last_err = "nemochonk: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    if (p_->rj.active) {
        p_->last_err = "nemochonk: cannot truncate while read job is active";
        return FNFL_BAD_REQUEST;
    }
    if (n_keep < 0) n_keep = 0;
    if (n_keep == 0) {
        p_->reset_slot_state();
        return FNFL_OK;
    }
    if (n_keep < static_cast<int32_t>(p_->tokens.size())) {
        p_->tokens.resize(static_cast<size_t>(n_keep));
    }
    // Recurrent GDP states cannot be arbitrarily sliced; prefill_cached will restore the nearest checkpoint <= n_keep.
    p_->pos             = static_cast<int32_t>(p_->tokens.size());
    p_->pending         = -1;
    p_->bootstrap       = false;
    p_->mtp_in_sync     = false;
    p_->physical_desync = false;
    return FNFL_OK;
}

fnfl_status engine::slot_tokens(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const {
    if (slot != 0) return FNFL_BAD_REQUEST;
    tokens  = p_->tokens;
    pending = p_->pending;
    return FNFL_OK;
}

fnfl_status engine::release_slot(int32_t slot) {
    if (slot != 0) return FNFL_BAD_REQUEST;
    p_->rj.active = false;
    p_->reset_slot_state();
    return FNFL_OK;
}

int32_t engine::held(int32_t slot) const {
    if (slot != 0) return 0;
    return static_cast<int32_t>(p_->tokens.size());
}

std::string engine::last_error() const { return p_->last_err; }

bool engine::resident_tp() const { return p_->nc.num_cards() == 2 && !p_->nc.offload_enabled(); }

fnfl_status engine::read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                               int32_t * n_processed, std::string & err) {
    if (slot != 0) {
        err = "nemochonk: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    if (p_->rj.active) {
        err = "nemochonk: read job already active on slot 0";
        return FNFL_BAD_REQUEST;
    }
    if (n_tokens < 0 || (n_tokens > 0 && tokens == nullptr) || n_reuse < 0 ||
        n_reuse > static_cast<int32_t>(p_->tokens.size()) || (n_reuse + n_tokens) <= 0) {
        err = "nemochonk: invalid read_begin arguments";
        return FNFL_BAD_REQUEST;
    }
    const int32_t total = n_reuse + n_tokens;
    if (total >= p_->n_ctx) {
        err = "nemochonk: prompt length (" + std::to_string(total) + ") exceeds context (" +
              std::to_string(p_->n_ctx) + ")";
        return FNFL_NO_CONTEXT;
    }

    std::vector<int32_t> full;
    full.reserve(static_cast<size_t>(total));
    full.insert(full.end(), p_->tokens.begin(), p_->tokens.begin() + n_reuse);
    if (n_tokens > 0) {
        full.insert(full.end(), tokens, tokens + n_tokens);
    }

    p_->rj            = impl::read_job{};
    p_->rj.active     = true;
    p_->rj.full       = std::move(full);
    p_->rj.from       = n_reuse;
    p_->rj.done       = n_reuse;
    p_->rj.total      = total;
    p_->rj.processed  = total - n_reuse;
    if (n_processed != nullptr) *n_processed = p_->rj.processed;
    return FNFL_OK;
}

fnfl_read_status engine::read_step(int32_t slot, int32_t /*n_groups*/) {
    if (slot != 0 || !p_->rj.active) return FNFL_READ_ERROR;
    if (p_->rj.cancel) {
        p_->rj.active = false;
        return FNFL_READ_CANCELLED;
    }

    const auto ts0 = clk::now();
    std::string perr;
    int32_t proc = 0;
    auto cancel_cb = [](void * opaque, int32_t /*from*/, int32_t /*done*/, int32_t /*total*/) -> bool {
        auto * rj = static_cast<impl::read_job *>(opaque);
        return rj == nullptr || !rj->cancel;
    };
    const fnfl_status st = p_->run_full_prefill(std::move(p_->rj.full), &proc, cancel_cb, &p_->rj, perr);
    const double dt = ms_since(ts0);
    p_->rj.steps     += 1;
    p_->rj.processed  = proc;
    p_->rj.service_ms += dt;
    p_->rj.longest_ms = std::max(p_->rj.longest_ms, dt);
    p_->rj.active     = false;

    if (st == FNFL_CANCELLED) {
        p_->rj.done = p_->pos;
        return FNFL_READ_CANCELLED;
    }
    if (st != FNFL_OK) {
        p_->last_err = perr;
        return FNFL_READ_ERROR;
    }
    p_->rj.done = p_->rj.total;
    return FNFL_READ_DONE;
}

void engine::read_cancel(int32_t slot) {
    if (slot == 0 && p_->rj.active) p_->rj.cancel = true;
}

bool engine::read_info(int32_t slot, fnfl_read_report & info) const {
    if (slot != 0) return false;
    info = fnfl_read_report{};
    info.live            = p_->rj.active;
    info.cancel          = p_->rj.cancel;
    info.total           = p_->rj.total;
    info.from            = p_->rj.from;
    info.committed       = p_->rj.done;
    info.chunk           = p_->rj.active ? 0 : 1;
    info.chunks          = 1;
    info.next_rows       = p_->rj.active ? (p_->rj.total - p_->rj.done) : 0;
    info.steps           = p_->rj.steps;
    info.chunks_done     = p_->rj.steps;
    info.service_ms      = p_->rj.service_ms;
    info.longest_step_ms = p_->rj.longest_ms;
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
    out.capacity_cells = p_->n_ctx;
    out.mapped[0]      = p_->pos;
    out.busy[0]        = p_->rj.active;
    return true;
}

void register_engine() {
    fn::engine_descriptor desc = make_base_descriptor();
    desc.unsupported_reason.clear();
    desc.create = []() { return std::make_unique<engine>(); };
    fn::register_engine(std::move(desc));
}

} // namespace fn::nemochonk
