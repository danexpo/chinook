#include "server-context.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-schema.h"
#include "server-splice.h"
#include "server-stream.h"
#include "server-tu.h"

#include "build-info.h"
#include "common.h"
#include "llama.h"
#include "log.h"

// the engine: FNFL drives the model; this file keeps the server's tasks, slots, prefix matching, stop strings, streaming
// and metrics, and hands each slot's prefill and steps to it
#include "fn/fnfl.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <random>
#include <utility>
#include <fstream>
#include <mutex>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_STARTED,           // after assigning a task and before its prompt is read
    SLOT_STATE_PROCESSING_PROMPT, // MU1: its read is a job (prepared, its chunks running in turns)
    SLOT_STATE_GENERATING,
};

struct server_slot {
    int id;

    const llama_vocab * vocab = nullptr;

    // TODO: move members that belong to the task (such as `generated_text`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx = 0; // context size per slot

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;
    int32_t n_step_ahead  = 0; // SV1: tokens of the current engine step after the one being processed

    size_t last_nl_pos = 0;

    std::string  generated_text;
    std::string  debug_generated_text;
    think_close_hide think_hide; // FBH1 K2: the model's own closing tag right after a forced close is not shown
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    // the tokens the engine holds for this slot, and the last generated token, which the next step feeds
    server_prompt prompt;
    llama_token   sampled = LLAMA_TOKEN_NULL;

    // BG2: the answers the slot generated to end-of-generation and still holds, ascending, for later turns' splices
    std::vector<server_answer> answers;

    // (ticket TU2, Amendment 1; MU1) the cached prefix a not-begun task's read will reuse, computed once per task
    // (tu_remaining), and when its last turn began (tu_order's rotation)
    int     tu_prefix_id_task = -1;
    int32_t tu_prefix         = 0;
    int64_t tu_last_read_seq  = 0;
    // MU1: the read job's prefix kept by the shell, its new tokens and the engine's processed count (start_prompt's),
    // its start time, and a cancellation the client asked for while it reads (BG1: honored at the chunk's end)
    int32_t tu_n_past      = 0;
    int32_t tu_n_new       = 0;
    int32_t tu_n_processed = 0;
    int64_t tu_t_start     = 0;
    bool    tu_cancel      = false;
    // PRD1 item 9 (the split): the front's read ended, its back halves are out; out of the reader order, polled
    bool    tu_finishing      = false;
    // Deferred admission while active slots temporarily hold too many KV pool pages
    bool    tu_kv_wait           = false;
    int32_t tu_kv_wait_min_avail = 0;

    // PCK1 (CHINOOK_PREFIX_CHECKPOINTS / CHINOOK_PREFIX_COALESCE): the task's shared-prefix checkpoints still to save
    // (ascending absolute token counts). A read with targets runs in phases, each ending at the next target, where the
    // state goes into the --fnfl-pc cache before the next phase continues from it
    std::vector<int32_t> pc_targets;
    int32_t pc_phase_end = 0;     // the current phase's end (absolute; 0: the read is not phased)
    int32_t pc_phase_np  = 0;     // TU: the current phase's n_processed
    int32_t pc_np_acc    = 0;     // TU: the finished phases' n_processed
    int32_t pc_dump_at   = 0;     // TU: a checkpoint waiting for the prefiller to be idle (0: none)
    int64_t pc_dump_until_us = 0; // TU: ... at most until then (skipped after)
    bool    pc_cont      = false; // TU: STARTED again for the read's next phase (sampling, headers, stats kept)
    bool    pc_retarget  = false; // TU: the read was cancelled to stop at pc_targets.front() (a coalesced arrival)
    int32_t pc_best_skipped_ram = 0; // observability: deepest eligible RAM blob skipped due to <= n_slot_held
    // Last completed turn's prompt length and generated count (persisted across reset(), cleared on prompt_clear/adopt)
    size_t  pc_last_prompt_n = 0;
    size_t  pc_last_gen_n    = 0;

    server_slot_stats stats;

    // J11-M (draft telemetry): accepted count at each proposal position (merged into metrics on reset)
    std::vector<uint64_t> n_accepted_per_pos;

    // J12 (adaptive depth): per-request depth histogram (1..15) + transitions for speculative steps (zero when off)
    uint64_t adaptive_d_hist[16] = {};
    uint64_t adaptive_changes   = 0;
    int32_t  adaptive_prev_d    = 0;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()
    // PC1: server_context installs this to snapshot the slot's engine state before a release resets it
    std::function<void(const server_slot &, const char *)> cache_pc_dump;

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        last_nl_pos    = 0;
        generated_text = "";
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;
        n_step_ahead   = 0;

        generated_tokens.clear();
        generated_token_probs.clear();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear(); // J11-M: flushed with stats by callback_on_reset
        for (auto & v : adaptive_d_hist) {
            v = 0; // J12: flushed with stats by callback_on_reset
        }
        adaptive_changes = 0;
        adaptive_prev_d  = 0;

        n_predict_max        = -1;
        tu_kv_wait           = false;
        tu_kv_wait_min_avail = 0;

        pc_targets.clear();
        pc_phase_end     = 0;
        pc_phase_np      = 0;
        pc_np_acc        = 0;
        pc_dump_at       = 0;
        pc_dump_until_us = 0;
        pc_cont          = false;
        pc_retarget      = false;
        pc_best_skipped_ram = 0;
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            // PC1: the answered prompt's state is alive here (reset() and any engine release follow), and
            // reset() does not touch prompt.tokens - keep it while the answer still rides in the prompt
            if (cache_pc_dump) {
                cache_pc_dump(*this, "release");
            }

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            callback_on_reset(*this);

            if (task && stats.n_gen > 0) {
                pc_last_prompt_n = task->tokens.size();
                pc_last_gen_n    = size_t(stats.n_gen);
            } else {
                pc_last_prompt_n = 0;
                pc_last_gen_n    = 0;
            }

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        if (stats.think_budget >= 0) {
            SLT_INF(*this, "thinking budget = %d: %llu reasoning tokens counted, %llu past it finishing a character, "
                    "%llu message, newline, closing and blank-line tokens forced\n", stats.think_budget,
                    (unsigned long long) stats.n_think, (unsigned long long) stats.n_think_extra,
                    (unsigned long long) stats.n_think_forced);
        } else if (stats.n_think_forced > 0) {
            SLT_INF(*this, "reasoning loop break: %llu reasoning tokens counted, %llu message, newline, closing and "
                    "blank-line tokens forced\n", (unsigned long long) stats.n_think,
                    (unsigned long long) stats.n_think_forced);
        }
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(vocab, true);
                res["generated"] = generated_text.empty() ? debug_generated_text : generated_text;
            }
        }

        return res;
    }
};

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    const llama_vocab * vocab = nullptr;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    // GLFL16 thinking budget: the model's reasoning opening and closing sequences (the chat template's reasoning tags,
    // tokenized with the model's vocabulary at load; empty: the template has none, and a budget is refused)
    std::vector<int32_t> think_open, think_close;
    std::vector<std::vector<int32_t>> think_ends;  // C2: the other reasoning endings (never forced)
    std::shared_ptr<const std::vector<uint32_t>> think_utf8; // IFR1 R3: the tokens not whole UTF-8 characters
    // FBH1 A2: the reasoning tags' texts (a budget message may hold none) and the server's message, tokenized once
    std::vector<std::string> think_tag_list;
    std::vector<int32_t> think_message;
    // FBH1 K1: the forced close's form, the model's own: its newline before the closing sequence, its blank line after
    std::vector<int32_t> think_lead, think_tail;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

    // (ticket TU2; MU1) the two-user scheduling policy's effective values, for GET /props (any thread)
    json tu_props_json() const {
        std::lock_guard<std::mutex> lock(tu_props_mutex);
        return tu_props;
    }

public:
    fnfl_engine * get_engine() const { return engine; }
private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // the tokenizer (CPU only) and the engine
    llama_vocab *   vocab_own = nullptr;
    fnfl_engine *   engine    = nullptr;
    fnfl_model_meta model_meta;

    int32_t n_ctx_slot_val = 0;

    // slots / clients
    std::vector<server_slot> slots;

    // (tickets TU1..TU6; MU1) two-user scheduling, engaged whenever the server has more than one slot: a slot's read is
    // a job of layer groups (fnfl_read_*), the generating slots' steps run between its slices. The policy is runtime
    // state: slice_ms and group, with POST /props (TU2); TU6's fix and fair_read are permanent behavior
    struct tu_policy_t {
        int32_t slice_ms   = 100;  // a slice's budget
        // layers a group (the engine's, for chunks that start after a change). MU1's G2 preset: 2, not TU6's 4: at
        // 8,192 rows a group of 4 takes about 190 ms, twice the slice; 2 fits it (engineer's preset decision, MU1)
        int32_t group      = 2;
        // V1's fixed preset: the short-read class (uncached <= fast_limit first), TU6's reviewed n_batch, whatever
        // the launch's -b. A turn is one FNFL chunk (PF1's partition, the read's numerics), and a reader served out of
        // turn runs its chunk in the other-reader lane in slices, so TU6's n_ubatch cap has no counterpart
        int32_t fast_limit = 4096;
        // APF1: the writers' pause target P beside a read (--fnfl-writer-pause-ms, POST /props tu.writer_pause_ms):
        // each box's read units run before the latest start that keeps every writer group's next completed step
        // within P of its last one (fn/runtime/pace.h; best effort)
        int32_t writer_pause_ms = 100;
    } tu_policy;

    bool tu_engaged = false;
    // FMU1: resident TP (fnfl_resident_tp): the path is chosen from what is active each iteration (a lone writer the
    // one-slot body, a lone reader whole chunks, writers beside a reader 1-layer groups; admissions charged to slices;
    // the next reader's chunk staged ahead). Off (the one-card and cached configurations): MU1's and MXMU1's loop
    bool tu_resident = false;
    int32_t tu_version = 1; // +1 per accepted POST /props

    // PC1 (--fnfl-pc): the prompt-keyed state cache over the engine's blob API (fn/fnfl.h fnfl_state_*).
    // Every site runs on the task thread (the init-time reset fires it with an empty prompt, and it skips);
    // the dump's copy costs what a checkpoint save costs (w158: ~1.9 s per 105k), inline, between tasks.
    struct fnfl_pc_entry {
        std::shared_ptr<const std::vector<uint8_t>> blob; // fnfl_state_dump's bytes, shared zero-copy with async NVMe writer
        llama_tokens         tokens; // the prompt they belong to (kept for the prefix match)
        int64_t              t_last  = 0;
    };
    std::vector<fnfl_pc_entry> fnfl_pc;
    int64_t                    fnfl_pc_bytes = 0; // the blobs' sum, against cache_ram_mib
    fnfl_pc_store *            pc_store      = nullptr; // opt-in same-host NVMe cartridge store (--fnfl-pc-dir)
    uint64_t                   pc_model_fp   = 0;

    // the budget (MiB; -1: no limit; 0: disabled even with the flag)
    int64_t fnfl_pc_budget() const {
        return params_base.cache_ram_mib < 0 ? -1 :
               int64_t(params_base.cache_ram_mib) * 1024 * 1024;
    }

    void fnfl_pc_evict(const char * why) {
        const int64_t budget = fnfl_pc_budget();
        while (budget >= 0 && fnfl_pc_bytes > budget && fnfl_pc.size() > 1) {
            size_t oldest = 0;
            for (size_t i = 1; i < fnfl_pc.size(); i++) {
                if (fnfl_pc[i].t_last < fnfl_pc[oldest].t_last) {
                    oldest = i;
                }
            }
            fnfl_pc_bytes -= int64_t(fnfl_pc[oldest].blob->size());
            SRV_INF("fnfl-pc (%s): budget over, dropped a %zu-token entry, %lld MiB held\n", why,
                    fnfl_pc[oldest].tokens.size(), (long long) (fnfl_pc_bytes / (1024 * 1024)));
            fnfl_pc.erase(fnfl_pc.begin() + oldest);
        }
    }

    // the slot's live engine state into a cache entry keyed by the slot's prompt; quiet no-op when the
    // slot is empty, not held (fnfl_slot_held is the engine's own liveness), images, busy, or split
    // returns true when the state is in the cache afterwards (kept, or an entry of the same prompt replaced); *st_out
    // (optional) gets the dump's status (FNFL_NOT_BUILT: this engine has no blobs), FNFL_ERROR when it was not tried
    bool fnfl_pc_dump(const server_slot & slot, const char * why, fnfl_status * st_out = nullptr) {
        if (st_out != nullptr) {
            *st_out = FNFL_ERROR;
        }
        if (!params_base.fnfl.prompt_cache || engine == nullptr) {
            return false;
        }
        if (params_base.fnfl.prompt_cache_evict_only && why != nullptr && std::strcmp(why, "release") == 0) {
            return false;
        }
        const llama_tokens & tokens = slot.prompt.tokens.get_tokens();
        const int32_t        held   = fnfl_slot_held(engine, slot.id);
        if (held <= 0 || held < params_base.fnfl.prompt_cache_min_tokens || (int32_t) tokens.size() < held) {
            return false;
        }
        std::string       err;
        const int64_t     bytes = fnfl_state_bytes(engine, slot.id, err);
        if (bytes < 0) {
            SRV_INF("fnfl-pc (%s, slot %d): no blob (%s)\n", why, slot.id, err.c_str());
            return false;
        }
        const int64_t  budget       = fnfl_pc_budget();
        const bool     keep_in_ram  = budget < 0 || bytes <= budget;
        const uint64_t disk_quota   = params_base.fnfl.prompt_cache_disk_gb > 0
                                          ? uint64_t(params_base.fnfl.prompt_cache_disk_gb) << 30
                                          : 0;
        const bool     keep_on_disk = pc_store != nullptr &&
                                      (disk_quota == 0 || uint64_t(bytes) + 4096ull <= disk_quota);
        if (!keep_in_ram && !keep_on_disk) {
            SRV_INF("fnfl-pc (%s, slot %d): %lld MiB alone exceeds the budget, not kept\n", why, slot.id,
                    (long long) (bytes / (1024 * 1024)));
            return false;
        }
        const uint64_t pfx_hash = keep_on_disk ? fnfl_prompt_key(tokens.data(), held) : 0;
        if (!keep_in_ram && keep_on_disk) {
            std::string pre_err;
            if (!fnfl_pc_store_would_accept(pc_store, pfx_hash, held, bytes, pre_err)) {
                return false; // already on disk (LRU touched) or bounded async write queue full; skip GPU dump
            }
        }
        auto blob_buf = std::make_shared<std::vector<uint8_t>>((size_t) bytes);
        // timed because what PC1 now asks of the dump is a money question: the state of a 200k-token
        // conversation is ~4.4 GiB crossing the bus, and w162-p1c could not say what that costs - the
        // only numbers on hand were whole-turn walls, which were not comparable (one arm stopped at
        // eos, the other at the token cap), and that is how a transfer cost I had no right to claim
        // got written down and taken back again (record 9d305ed). So the dump reports its own time,
        // beside the byte count that produced it.
        const int64_t     t_dump0 = ggml_time_us();
        const fnfl_status st_dump = fnfl_state_dump(engine, slot.id, blob_buf->data(), bytes, err);
        if (st_out != nullptr) {
            *st_out = st_dump;
        }
        if (st_dump != FNFL_OK) {
            SRV_INF("fnfl-pc (%s, slot %d): dump failed (%s)\n", why, slot.id, err.c_str());
            return false;
        }
        const double dump_ms = (ggml_time_us() - t_dump0) / 1000.0;
        metrics.fnfl_pc.n_dumps++;
        metrics.fnfl_pc.dump_bytes += uint64_t(bytes);

        std::shared_ptr<const std::vector<uint8_t>> blob = std::move(blob_buf);
        if (keep_on_disk) {
            std::string derr;
            if (!fnfl_pc_store_put_async(pc_store, pfx_hash, held, blob, derr)) {
                SRV_INF("fnfl-pc-disk (%s, slot %d): skipped persist of %d tokens (%s)\n",
                        why, slot.id, held, derr.c_str());
            }
        }
        if (!keep_in_ram) {
            SRV_INF("fnfl-pc (%s, slot %d): queued %d tokens (%lld bytes) for NVMe (RAM budget %lld MiB), dump %.1f ms\n",
                    why, slot.id, held, (long long) bytes, (long long) (budget / (1024 * 1024)), dump_ms);
            return false; // not held in RAM (disk-only persist)
        }
        fnfl_pc_entry e;
        e.blob = std::move(blob);
        e.tokens.assign(tokens.begin(), tokens.begin() + (size_t) held);
        e.t_last = ggml_time_us();
        for (fnfl_pc_entry & x : fnfl_pc) { // the same prompt again replaces its entry
            if (x.tokens == e.tokens) {
                fnfl_pc_bytes -= int64_t(x.blob->size());
                x.blob = std::move(e.blob);
                fnfl_pc_bytes += int64_t(x.blob->size());
                x.t_last     = e.t_last;
                fnfl_pc_evict(why);
                return true;
            }
        }
        const size_t n_kept = e.tokens.size();
        fnfl_pc_bytes += bytes;
        fnfl_pc.push_back(std::move(e));
        SRV_INF("fnfl-pc (%s, slot %d): kept %zu tokens (%lld bytes), %zu entries, %lld MiB, dump %.1f ms\n",
                why, slot.id, n_kept, (long long) bytes, fnfl_pc.size(),
                (long long) (fnfl_pc_bytes / (1024 * 1024)), dump_ms);
        fnfl_pc_evict(why);
        return true;
    }

    // the deepest cached state whose tokens are a strict prefix of the task's, and the slot does not
    // already cover in place; adoption is the engine's job from there (begin's own prefix-hash check is
    // the final arbiter), so a failure only costs the full prefill
    void fnfl_pc_adopt(server_slot & slot) {
        slot.pc_best_skipped_ram = 0;
        if (!params_base.fnfl.prompt_cache || engine == nullptr || !slot.task || !slot.task->params.cache_prompt) {
            return;
        }
        const llama_tokens & task_tokens = slot.task->tokens.get_tokens();
        if (task_tokens.empty()) {
            return;
        }
        const size_t n_slot_held =
            slot.prompt.tokens.get_common_prefix(slot.task->tokens); // what the slot already answers for
        int64_t max_text_prefix = (int64_t) task_tokens.size();
        for (const auto & im : slot.task->images) {
            if (im.first >= 0 && im.first < max_text_prefix) {
                max_text_prefix = im.first;
            }
        }
        size_t pick = fnfl_pc.size(); // deepest wins; ties keep the earlier entry (deterministic)
        for (size_t i = 0; i < fnfl_pc.size(); i++) {
            const llama_tokens & e = fnfl_pc[i].tokens;
            if (e.empty() || e.size() >= task_tokens.size() || server_common_prefix(e, task_tokens) != e.size()) {
                continue; // not a strict prefix of the task's prompt
            }
            if ((int64_t) e.size() > max_text_prefix) {
                continue; // text-only state blobs cannot cover an image span (images after e.size() still adopt cleanly)
            }
            if (e.size() <= n_slot_held) {
                metrics.fnfl_pc.ram_skipped_eligible++;
                if ((int32_t) e.size() > slot.pc_best_skipped_ram) {
                    slot.pc_best_skipped_ram = (int32_t) e.size();
                }
                continue; // the slot itself already carries it; the engine resumes in place
            }
            if (pick == fnfl_pc.size() || e.size() > fnfl_pc[pick].tokens.size()) {
                pick = i;
            }
        }
        const int64_t best_ram_n = pick < fnfl_pc.size() ? (int64_t) fnfl_pc[pick].tokens.size() : 0;

        // Opt-in same-host NVMe persistence: try disk if it holds a strictly deeper verified prefix than
        // both the slot and RAM. If disk misses or fails adoption, fall through cleanly to RAM (if any).
        if (pc_store != nullptr) {
            const int64_t min_disk_n = std::max<int64_t>((int64_t) n_slot_held, best_ram_n);
            const int64_t max_disk_n = std::min<int64_t>((int64_t) task_tokens.size() - 1, max_text_prefix);
            if (max_disk_n > min_disk_n) {
                int64_t     disk_bytes = 0;
                double      verify_ms  = 0.0;
                double      adopt_ms   = 0.0;
                std::string derr;
                const int64_t n_disk = fnfl_pc_store_adopt_best(
                    pc_store, engine, slot.id, task_tokens.data(), (int64_t) task_tokens.size(),
                    min_disk_n, max_disk_n, disk_bytes, verify_ms, adopt_ms, derr);
                if (n_disk > 0) {
                    llama_tokens pfx(task_tokens.begin(), task_tokens.begin() + (size_t) n_disk);
                    slot.prompt.tokens = server_tokens(pfx);
                    slot.answers.clear();
                    slot.tu_prefix           = (int32_t) n_disk;
                    slot.pc_best_skipped_ram = 0;
                    slot.pc_last_prompt_n    = 0;
                    slot.pc_last_gen_n       = 0;
                    metrics.fnfl_pc.disk_adopts++;
                    metrics.fnfl_pc.disk_adopt_tokens += uint64_t(n_disk);
                    metrics.fnfl_pc.disk_upload_bytes += uint64_t(disk_bytes);
                    SRV_INF("fnfl-pc-disk (slot %d): adopted %lld of %zu task tokens (verify %.1f ms, adopt %.1f ms, "
                            "%lld MiB uploaded); the engine resumes from there\n",
                            slot.id, (long long) n_disk, task_tokens.size(), verify_ms, adopt_ms,
                            (long long) (disk_bytes / (1024 * 1024)));
                    return;
                }
                if (n_disk == 0) {
                    metrics.fnfl_pc.disk_misses++;
                }
                if (!derr.empty()) {
                    SRV_INF("fnfl-pc-disk (slot %d): disk adopt fallback (%s)\n", slot.id, derr.c_str());
                }
            }
        }

        if (pick == fnfl_pc.size()) {
            return;
        }
        std::string       err;
        const llama_tokens & pfx = fnfl_pc[pick].tokens; // the tokens the blob's rows stand for
        const int64_t          t_adopt0 = ggml_time_us(); // the same money question, other direction
        if (fnfl_state_adopt(engine, slot.id, fnfl_pc[pick].blob->data(), (int64_t) fnfl_pc[pick].blob->size(),
                              pfx.data(), (int64_t) pfx.size(), err) != FNFL_OK) {
            SRV_INF("fnfl-pc (slot %d): adopting %zu tokens failed (%s); full prefill follows\n", slot.id,
                    fnfl_pc[pick].tokens.size(), err.c_str());
            return;
        }
        fnfl_pc[pick].t_last = ggml_time_us();
        // P1c: the engine's side of an adopt is only half of it. Everything the launch computes from
        // here - n_past, fnfl_truncate, prompt_keep_first, BG1's splice and SV1's state check - reads
        // slot.prompt.tokens, so the server's view has to become the adopted prefix or it keeps
        // arithmetic for the conversation the slot was serving when this task arrived (w161-micro,
        // run 20261120-124217: the marker fired, then the prefill came in with the few tokens the two
        // conversations shared and the engine refused it). The answers go with the prompt they answered
        // (prompt_clear's pairing is the precedent): BG1 has nothing to splice here, exactly as before.
        slot.prompt.tokens = server_tokens(pfx);
        slot.answers.clear();
        slot.tu_prefix           = (int32_t) pfx.size(); // computed at launch from the prompt this replaced
        slot.pc_best_skipped_ram = 0;
        slot.pc_last_prompt_n    = 0;
        slot.pc_last_gen_n       = 0;
        metrics.fnfl_pc.ram_adopts++;
        metrics.fnfl_pc.ram_adopt_tokens += uint64_t(pfx.size());
        metrics.fnfl_pc.ram_upload_bytes += uint64_t(fnfl_pc[pick].blob->size());
        SRV_INF("fnfl-pc (slot %d): adopted %zu of %zu task tokens in %.1f ms (%lld MiB uploaded); "
                "the engine resumes from there\n", slot.id, fnfl_pc[pick].tokens.size(), task_tokens.size(),
                (ggml_time_us() - t_adopt0) / 1000.0, (long long) (fnfl_pc[pick].blob->size() / (1024 * 1024)));
    }

    // PCK1: shared-prefix checkpoints (CHINOOK_PREFIX_CHECKPOINTS) and in-flight shared-prefix coalescing
    // (CHINOOK_PREFIX_COALESCE), both over --fnfl-pc. A hybrid model's state at n tokens serves only prompts that
    // carry all n, so the cache's per-conversation entries never serve a second conversation with the same system
    // prompt and tools. A read whose prompt shares a long prefix with a recent prompt, a cache entry or another slot's
    // task, beyond what it reuses itself, runs in phases: up to that prefix, a dump into the cache, then the rest.
    // An arrival that shares a long prefix with a read in progress waits (held here, not queued) until that read has
    // saved the prefix, then adopts it and reads only its own suffix. Every decision is on the task thread.
    bool    pc_ckpt_on     = false; // CHINOOK_PREFIX_CHECKPOINTS (default on with --fnfl-pc)
    bool    pc_coalesce_on = false; // CHINOOK_PREFIX_COALESCE (default on with --fnfl-pc and more than one slot)
    bool    pc_blob_off    = false; // the engine has no state blobs (FNFL_NOT_BUILT): both stay off
    int32_t pc_min_tokens  = 1024;  // CHINOOK_COALESCE_MIN_TOKENS, else max(--fnfl-pc-min-tokens, 1024)

    static constexpr int32_t pc_tail        = 16;  // a checkpoint leaves at least this many tokens to the next phase
    static constexpr int32_t pc_cluster     = 512; // divergence points this close share one checkpoint (the lowest)
    static constexpr size_t  pc_max_targets = 3;
    static constexpr size_t  pc_recent_max  = 8;
    static constexpr size_t  pc_holds_max   = 16;
    static constexpr int64_t pc_hold_cap_us = 30ll * 1000 * 1000; // a held task never waits longer
    static constexpr int64_t pc_dump_wait_us = 2ll * 1000 * 1000; // TU: a phase's dump waits this long for the prefiller

    std::deque<llama_tokens> pc_recent; // the latest task prompts: divergence sources

    struct pc_hold {
        server_task task;
        int         id_slot    = -1; // the slot whose read saves the shared prefix
        int         id_owner   = -1; // that read's task
        int32_t     n_shared   = 0;
        int64_t     t_start_us = 0;
    };
    std::vector<pc_hold> pc_holds;
    std::deque<int>      pc_unheld; // tasks released from a hold: never held again (bounded)

    void pc_init() {
        const auto env_on = [](const char * name) {
            const char * v = getenv(name);
            return v == nullptr || (std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "false") != 0);
        };
        if (pc_store != nullptr) {
            fnfl_pc_store_close(pc_store);
            pc_store    = nullptr;
            pc_model_fp = 0;
        }
        if (!params_base.fnfl.prompt_cache_dir.empty() && engine != nullptr) {
            uint8_t fp_bytes[32] = {};
            if (!fnfl_state_fingerprint(engine, fp_bytes, &pc_model_fp) || pc_model_fp == 0) {
                SRV_WRN("fnfl-pc-disk: disabled for %s (engine does not support fingerprinted FSB1 state blobs)\n",
                        params_base.fnfl.prompt_cache_dir.c_str());
            } else {
                const uint64_t quota_bytes = params_base.fnfl.prompt_cache_disk_gb > 0
                                                 ? uint64_t(params_base.fnfl.prompt_cache_disk_gb) << 30
                                                 : 0;
                const bool     durable     = env_on("CHINOOK_PC_DISK_SYNC");
                std::string    derr;
                pc_store = fnfl_pc_store_open(params_base.fnfl.prompt_cache_dir.c_str(), quota_bytes,
                                              pc_model_fp, durable, derr);
                if (pc_store == nullptr) {
                    SRV_WRN("fnfl-pc-disk: disabled (%s)\n", derr.c_str());
                } else {
                    fnfl_pc_store_stats st;
                    fnfl_pc_store_stats_get(pc_store, st);
                    SRV_INF("fnfl-pc-disk: enabled at %s (quota %d GiB, durable %s, fp %016llx, "
                            "%lld entries, %lld MiB on disk, %lld quarantined, %lld stale tmp removed)\n",
                            params_base.fnfl.prompt_cache_dir.c_str(), params_base.fnfl.prompt_cache_disk_gb,
                            durable ? "on" : "off", (unsigned long long) pc_model_fp,
                            (long long) st.entries, (long long) (st.used_bytes / (1024 * 1024)),
                            (long long) st.n_quarantined, (long long) st.n_tmp_removed);
                }
            }
        }
        const bool base = params_base.fnfl.prompt_cache && engine != nullptr && fnfl_pc_budget() != 0 &&
                          !fnfl_is_split(engine);
        pc_ckpt_on     = base && env_on("CHINOOK_PREFIX_CHECKPOINTS");
        pc_coalesce_on = base && params_base.n_parallel > 1 && env_on("CHINOOK_PREFIX_COALESCE");
        pc_min_tokens  = std::max<int32_t>(params_base.fnfl.prompt_cache_min_tokens, 1024);
        if (const char * v = getenv("CHINOOK_COALESCE_MIN_TOKENS"); v != nullptr && atoi(v) > 0) {
            // never below the cache's own floor: fnfl_pc_dump would refuse the dump
            pc_min_tokens = std::max<int32_t>(atoi(v), std::max<int32_t>(params_base.fnfl.prompt_cache_min_tokens, 1));
        }
        if (!pc_ckpt_on && !pc_coalesce_on) {
            return;
        }
        // the engine's blob support, without state: a slot that holds nothing refuses the dump before it writes, and
        // an engine without blobs says FNFL_NOT_BUILT (the dump of one byte never writes more than that byte)
        uint8_t     probe[64] = {};
        std::string err;
        if (fnfl_state_dump(engine, 0, probe, 1, err) == FNFL_NOT_BUILT) {
            pc_blob_off = true;
            SRV_INF("fnfl_pc: shared-prefix checkpoints and coalescing off: no state blobs (%s)\n", err.c_str());
            return;
        }
        SRV_INF("fnfl_pc: shared-prefix checkpoints %s, in-flight coalescing %s, from %d shared tokens\n",
                pc_ckpt_on ? "on" : "off", pc_coalesce_on ? "on" : "off", pc_min_tokens);
    }

    // the cache's entry for exactly t's first n tokens
    const fnfl_pc_entry * pc_entry_at(const llama_tokens & t, size_t n) const {
        for (const fnfl_pc_entry & e : fnfl_pc) {
            if (e.tokens.size() == n && n <= t.size() && std::equal(e.tokens.begin(), e.tokens.end(), t.begin())) {
                return &e;
            }
        }
        return nullptr;
    }

    // the deepest cache entry a prompt can adopt (a strict prefix of it); 0: none
    size_t pc_cached_depth(const llama_tokens & t) const {
        size_t best = 0;
        for (const fnfl_pc_entry & e : fnfl_pc) {
            if (!e.tokens.empty() && e.tokens.size() < t.size() && e.tokens.size() > best &&
                server_common_prefix(e.tokens, t) == e.tokens.size()) {
                best = e.tokens.size();
            }
        }
        return best;
    }

    // a checkpoint at `at` for a read of t from n_from: past the read's start, long enough, a real phase after it,
    // and not cached already
    bool pc_target_ok(const llama_tokens & t, int32_t n_from, int32_t at) const {
        return at > n_from && at >= pc_min_tokens && (int64_t) at + pc_tail < (int64_t) t.size() &&
               pc_entry_at(t, (size_t) at) == nullptr;
    }

    static std::string pc_targets_str(const std::vector<int32_t> & v) {
        std::string s;
        for (const int32_t x : v) {
            s += (s.empty() ? "" : ", ") + std::to_string(x);
        }
        return s;
    }

    // the read's checkpoints, at its first admission (n_from: the tokens it reuses): the coalesced arrivals' targets
    // registered on it (still valid), then the deepest divergence points against the recent prompts, the cache's
    // entries and the other slots' tasks. A prefix that no other prompt has left (the conversation's own previous turn
    // extends into this one) is no divergence, so a lone conversation's turns never phase (0 ms a turn)
    void pc_plan(server_slot & slot, int32_t n_from) {
        const llama_tokens & t = slot.task->tokens.get_tokens();
        if (pc_blob_off || (!pc_ckpt_on && !pc_coalesce_on) || !slot.task->images.empty()) {
            slot.pc_targets.clear(); // text-only blobs (v1): a prompt with images is never phased
            return;
        }
        std::vector<int32_t> keep;
        for (const int32_t at : slot.pc_targets) {
            if (pc_target_ok(t, n_from, at) && std::find(keep.begin(), keep.end(), at) == keep.end()) {
                keep.push_back(at);
            }
        }
        if (pc_ckpt_on) {
            std::vector<int32_t> div;
            const auto consider = [&](const llama_tokens & src) {
                const size_t l = server_common_prefix(src, t);
                if (l < src.size() && l <= (size_t) INT32_MAX && pc_target_ok(t, n_from, (int32_t) l)) {
                    div.push_back((int32_t) l);
                }
            };
            for (const fnfl_pc_entry & e : fnfl_pc) {
                consider(e.tokens);
            }
            for (const llama_tokens & r : pc_recent) {
                consider(r);
            }
            for (const server_slot & o : slots) {
                if (&o != &slot && o.task) {
                    consider(o.task->tokens.get_tokens());
                }
            }
            std::sort(div.begin(), div.end());
            std::vector<int32_t> lowest; // each cluster's lowest point serves every prompt of the cluster
            for (const int32_t at : div) {
                if (lowest.empty() || at - lowest.back() >= pc_cluster) {
                    lowest.push_back(at);
                }
            }
            for (auto it = lowest.rbegin(); it != lowest.rend() && keep.size() < pc_max_targets; ++it) {
                const bool near = std::any_of(keep.begin(), keep.end(),
                                              [&](int32_t k) { return std::abs(k - *it) < pc_cluster; });
                if (!near) {
                    keep.push_back(*it);
                }
            }
        }
        std::sort(keep.begin(), keep.end());
        slot.pc_targets = std::move(keep);
        if (!slot.pc_targets.empty()) {
            SLT_INF(slot, "fnfl_pc: the read of %zu tokens (from %d) runs in %zu phases, checkpoints at [%s]\n", t.size(),
                    n_from, slot.pc_targets.size() + 1, pc_targets_str(slot.pc_targets).c_str());
        }
    }

    // the state at `at` (the engine holds exactly that, the slot's tokens cover it) into the cache; the targets up to
    // `at` are resolved either way
    void pc_checkpoint(server_slot & slot, int32_t at) {
        while (!slot.pc_targets.empty() && slot.pc_targets.front() <= at) {
            slot.pc_targets.erase(slot.pc_targets.begin());
        }
        if (pc_blob_off || engine == nullptr || !slot.task) {
            return;
        }
        const llama_tokens & t    = slot.task->tokens.get_tokens();
        const int32_t        held = fnfl_slot_held(engine, slot.id);
        if (held != at || (int32_t) slot.prompt.tokens.size() < at) {
            SLT_INF(slot, "fnfl_pc: no checkpoint at %d tokens (the engine holds %d, the slot %zu)\n", at, held,
                    slot.prompt.tokens.size());
            return;
        }
        if (pc_entry_at(t, (size_t) at) != nullptr) {
            return; // saved meanwhile (another read of the same prefix)
        }
        const int64_t t0 = ggml_time_us();
        fnfl_status   st = FNFL_ERROR;
        const bool    ok = fnfl_pc_dump(slot, "checkpoint", &st);
        if (st == FNFL_NOT_BUILT) {
            pc_blob_off = true;
            SRV_INF("%s", "fnfl_pc: shared-prefix checkpoints and coalescing off: the engine has no state blobs\n");
        }
        const fnfl_pc_entry * e = ok ? pc_entry_at(t, (size_t) at) : nullptr;
        if (e != nullptr) {
            SRV_INF("fnfl_pc: shared-prefix checkpoint at %zu tokens (slot %d, %.1f ms, %lld MiB)\n", (size_t) at,
                    slot.id, (ggml_time_us() - t0) / 1000.0, (long long) (e->blob->size() / (1024 * 1024)));
        }
    }

    // a new task whose prompt shares a longer prefix with a read in progress (or about to begin) than anything it could
    // reuse itself: the read gets a checkpoint there and the task waits for it. True: the task is held (moved)
    bool pc_try_hold(server_task & task) {
        if (!pc_coalesce_on || pc_blob_off || pc_holds.size() >= pc_holds_max || !task.images.empty() ||
            !task.params.cache_prompt ||
            (task.type != SERVER_TASK_TYPE_COMPLETION && task.type != SERVER_TASK_TYPE_INFILL)) {
            return false;
        }
        const auto unheld = std::find(pc_unheld.begin(), pc_unheld.end(), task.id);
        if (unheld != pc_unheld.end()) {
            return false; // released from a hold once: stays unheld until launched (launch_slot_with_task)
        }
        const llama_tokens & b = task.tokens.get_tokens();
        if ((int64_t) b.size() < (int64_t) pc_min_tokens + pc_tail) {
            return false;
        }
        // what the task reuses without waiting: the cache, or an idle slot's tokens in place
        size_t have = pc_cached_depth(b);
        for (const server_slot & s : slots) {
            if (!s.is_processing() && !s.prompt.tokens.empty()) {
                have = std::max(have, s.prompt.tokens.get_common_prefix(task.tokens));
            }
        }
        server_slot * owner = nullptr;
        int32_t       l_best = 0;
        for (server_slot & a : slots) {
            if (!a.task || !tu_eligible(a) || a.tu_cancel || a.tu_finishing || !a.task->images.empty() ||
                (a.state != SLOT_STATE_STARTED && a.state != SLOT_STATE_PROCESSING_PROMPT)) {
                continue;
            }
            const llama_tokens & ta = a.task->tokens.get_tokens();
            const size_t         l  = server_common_prefix(ta, b);
            if (l <= have || l < (size_t) pc_min_tokens || l + pc_tail >= b.size() || l + pc_tail >= ta.size() ||
                l > (size_t) INT32_MAX) {
                continue;
            }
            const bool has = std::find(a.pc_targets.begin(), a.pc_targets.end(), (int32_t) l) != a.pc_targets.end() ||
                             a.pc_dump_at == (int32_t) l;
            if (!has && a.pc_targets.size() >= pc_max_targets) {
                continue;
            }
            // where a's read is (or begins), and where it can stop at the earliest (a cancel waits for the chunk in
            // progress): a read that would pass the shared prefix before it could stop is skipped
            int32_t pos = 0, stop = 0;
            if (a.state == SLOT_STATE_STARTED) {
                pos = a.pc_cont ? (int32_t) a.prompt.tokens.size()
                                : (a.task->params.cache_prompt ? (int32_t) a.prompt.tokens.get_common_prefix(a.task->tokens) : 0);
                stop = pos;
            } else {
                fnfl_read_report r;
                if (!fnfl_read_info(engine, a.id, r) || !r.live || (r.cancel && !a.pc_retarget)) {
                    continue; // not a live read, or the client's cancel pending
                }
                pos  = r.committed;
                stop = r.in_chunk ? r.committed + r.next_rows : r.committed;
                if (!has && a.pc_phase_end > (int32_t) l && stop > (int32_t) l) {
                    continue;
                }
            }
            if (pos >= (int32_t) l) {
                continue; // a's read is past the shared prefix already
            }
            if ((int32_t) l > l_best) {
                owner  = &a;
                l_best = (int32_t) l;
            }
        }
        if (owner == nullptr) {
            return false;
        }
        server_slot & a = *owner;
        if (std::find(a.pc_targets.begin(), a.pc_targets.end(), l_best) == a.pc_targets.end() && a.pc_dump_at != l_best) {
            a.pc_targets.insert(std::upper_bound(a.pc_targets.begin(), a.pc_targets.end(), l_best), l_best);
            // a read begun to a later end stops at its chunk's end and resumes in phases (pc_tu_resume)
            if (a.state == SLOT_STATE_PROCESSING_PROMPT && a.pc_phase_end > l_best && !a.pc_retarget) {
                fnfl_read_cancel(engine, a.id);
                a.pc_retarget = true;
            }
        }
        const int id_task = task.id;
        pc_holds.push_back(pc_hold{ std::move(task), a.id, a.task->id, l_best, ggml_time_us() });
        SRV_INF("fnfl_pc: coalesced task %d onto slot %d shared prefix (%zu tokens)\n", id_task, a.id, (size_t) l_best);
        return true;
    }

    // each turn: a held task goes back to the queue once its owner's read has resolved the shared prefix (saved,
    // skipped or passed), the read ended (done, cancelled, failed, released), or the cap passed. Never blocks
    void pc_poll_holds() {
        if (pc_holds.empty()) {
            return;
        }
        const int64_t            now = ggml_time_us();
        std::vector<pc_hold>     keep;
        std::vector<server_task> out;
        for (pc_hold & h : pc_holds) {
            const server_slot * a = get_slot_by_id(h.id_slot);
            const bool waiting = a != nullptr && a->task && a->task->id == h.id_owner &&
                                 (a->state == SLOT_STATE_STARTED || a->state == SLOT_STATE_PROCESSING_PROMPT) &&
                                 (std::find(a->pc_targets.begin(), a->pc_targets.end(), h.n_shared) != a->pc_targets.end() ||
                                  a->pc_dump_at == h.n_shared);
            const bool late = now - h.t_start_us > pc_hold_cap_us;
            if (waiting && !late) {
                keep.push_back(std::move(h));
                continue;
            }
            if (pc_entry_at(h.task.tokens.get_tokens(), (size_t) h.n_shared) != nullptr) {
                SRV_INF("fnfl_pc: coalesced task %d released -> adopting %zu tokens\n", h.task.id, (size_t) h.n_shared);
            } else {
                SRV_INF("fnfl_pc: coalesced task %d released without a checkpoint at %zu tokens (%s, %.1f s held)\n",
                        h.task.id, (size_t) h.n_shared, late ? "the hold's cap" : "the shared read did not save it",
                        (now - h.t_start_us) / 1e6);
            }
            pc_unheld.push_back(h.task.id);
            while (pc_unheld.size() > 64) {
                pc_unheld.pop_front();
            }
            out.push_back(std::move(h.task));
        }
        pc_holds = std::move(keep);
        if (!out.empty()) {
            std::reverse(out.begin(), out.end()); // each goes to the front: the arrival order is kept
            queue_tasks.post(std::move(out), true);
        }
    }

    // a held task the client left: dropped (as the queue drops a deferred one)
    bool pc_drop_held(int id_task) {
        for (auto it = pc_holds.begin(); it != pc_holds.end(); ++it) {
            if (it->task.id == id_task) {
                SRV_INF("fnfl_pc: coalesced task %d cancelled while held\n", id_task);
                std::vector<pc_hold> keep;
                for (pc_hold & h : pc_holds) {
                    if (h.task.id != id_task) {
                        keep.push_back(std::move(h));
                    }
                }
                pc_holds = std::move(keep);
                return true;
            }
        }
        return false;
    }

    // TU: a phase's read is done short of the prompt: the slot takes the phase's tokens, its checkpoint waits for an
    // idle prefiller (tu_admit), and the slot is admitted again for the next phase. False: the read is whole (finish)
    bool pc_tu_phase_done(server_slot & slot) {
        slot.pc_retarget = false;
        const int32_t n   = slot.task->n_tokens();
        const int32_t end = slot.pc_phase_end;
        if (end <= 0 || end >= n || end <= slot.tu_n_past) {
            return false;
        }
        const llama_tokens & all = slot.task->tokens.get_tokens();
        slot.prompt.tokens.insert(llama_tokens(all.begin() + slot.tu_n_past, all.begin() + end));
        slot.pc_np_acc       += slot.pc_phase_np;
        slot.tu_n_processed   = slot.pc_np_acc;
        slot.pc_dump_at       = end;
        slot.pc_dump_until_us = ggml_time_us() + pc_dump_wait_us;
        slot.pc_cont          = true;
        slot.tu_prefix        = end;
        slot.state            = SLOT_STATE_STARTED;
        return true;
    }

    // TU: the read was cancelled to stop at a coalesced arrival's shared prefix (its chunk in progress finished first):
    // the slot keeps what the engine committed and is admitted again in phases; a target it passed is missed
    void pc_tu_resume(server_slot & slot) {
        slot.pc_retarget         = false;
        const llama_tokens & all = slot.task->tokens.get_tokens();
        const int32_t        kept = std::min(fnfl_slot_held(engine, slot.id), slot.task->n_tokens());
        if (kept <= slot.tu_n_past) {
            prompt_keep_first(slot, kept);
        } else {
            slot.prompt.tokens.insert(llama_tokens(all.begin() + slot.tu_n_past, all.begin() + kept));
        }
        slot.pc_np_acc     += std::max<int32_t>(0, slot.pc_phase_np - std::max<int32_t>(0, slot.pc_phase_end - kept));
        slot.tu_n_processed = slot.pc_np_acc;
        while (!slot.pc_targets.empty() && slot.pc_targets.front() < kept) {
            SLT_INF(slot, "fnfl_pc: the read passed %d tokens before it stopped (at %d): no checkpoint there\n",
                    slot.pc_targets.front(), kept);
            slot.pc_targets.erase(slot.pc_targets.begin());
        }
        if (!slot.pc_targets.empty() && slot.pc_targets.front() == kept) {
            slot.pc_dump_at       = kept;
            slot.pc_dump_until_us = ggml_time_us() + pc_dump_wait_us;
        }
        slot.pc_cont   = true;
        slot.tu_prefix = kept;
        slot.state     = SLOT_STATE_STARTED;
        SLT_INF(slot, "fnfl_pc: the read stopped at %d tokens for a coalesced shared prefix; it resumes in phases [%s]\n",
                kept, pc_targets_str(slot.pc_targets).c_str());
    }

    mutable std::mutex tu_props_mutex;
    json               tu_props = json::object(); // the effective values (tu_publish)

    // (ticket TU2) the reader to serve next, at the start of every iteration (tu_order)
    server_slot * tu_pick      = nullptr;
    server_slot * tu_pick_prev = nullptr;
    int64_t       tu_read_seq  = 0;
    std::vector<tu_reader> tu_readers; // FMU1: the iteration's readers (tu_order), for the next reader (tu_follow)

    // the jobs: [0] the live reader's chunk in the main arena; [1] (TU2's tu_read_other) a reader served out of turn,
    // its chunk in the other-reader lane while job 0's stays suspended. A job is one turn: its chunk, start to end
    struct tu_job_t {
        bool          active = false;
        server_slot * slot   = nullptr;

        int32_t n_rounds_pending = 0; // decode rounds since the job's last step
        int32_t peer_rounds      = 0; // decode rounds between the job's consecutive steps
        bool    overshoot_logged = false;

        double  service_ms       = 0.0; // the job's own wall time (its steps)
        double  longest_slice_ms = 0.0;
        double  last_group_ms    = -1.0; // the chunk's last measured group (-1 at its start)
        int32_t steps            = 0;
        int64_t groups_at_start  = 0;
        int64_t units_at_start   = 0;  // PRD1 item 13: this box's units run when the turn began (the TU job line)
        int32_t chunk            = 0, rows = 0, lane = -1;
    } tu_job[2];

    int slots_debug = 0; // env: LLAMA_SERVER_SLOTS_DEBUG

    server_metrics metrics;

    json json_ui_settings = json::object();

    // Necessary similarity of prompt for slot selection
    float slot_prompt_similarity = 0.0f;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    void destroy() {
        if (pc_store != nullptr) {
            fnfl_pc_store_close(pc_store);
            pc_store    = nullptr;
            pc_model_fp = 0;
        }
        metrics.fnfl_pc.disk_active = false;

        fnfl_release(engine);
        engine = nullptr;

        llama_vocab_free(vocab_own);
        vocab_own = nullptr;
        vocab     = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    void report_load_progress(float progress) {
        if (callback_state) {
            callback_state(SERVER_STATE_LOADING, {
                {"stages", std::vector<std::string>{"text_model"}},
                {"current", "text_model"},
                {"value", progress},
            });
        }
    }

    // the launch options FNFL does not serve stop the load with a clear message
    bool check_unsupported(const common_params & params) const {
        std::string what;
        if (params.embedding) {
            what = "embeddings and reranking (--embedding, --rerank)";
        } else if (!params.mmproj.url.empty()) {
            // VIS1 Stage B: --mmproj PATH is FNFL's projector (the engine refuses any other at load)
            what = "a downloaded projector (--mmproj-url; give --mmproj PATH)";
        } else if (params.lora_init_without_apply) {
            what = "deferred LoRA activations (--lora-init-without-apply; Chinook merges --lora at load time)";
        }
        if (!what.empty()) {
            SRV_ERR("%s are not supported by FNFL\n", what.c_str());
            return false;
        }
        return true;
    }

    // load the tokenizer and the engine
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        const bool is_resume = sleeping;

        params_base = params;

        if (!check_unsupported(params_base)) {
            return false;
        }

        report_load_progress(0.0f);

        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        vocab_own = llama_vocab_load_from_file(params_base.model.path.c_str());
        if (vocab_own == nullptr) {
            SRV_ERR("failed to load the tokenizer of '%s'\n", params_base.model.path.c_str());
            return false;
        }
        vocab = vocab_own;

        // the end-of-generation biases a request's ignore_eos applies
        params_base.sampling.logit_bias_eog.clear();
        for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
            if (llama_vocab_is_eog(vocab, i)) {
                params_base.sampling.logit_bias_eog.push_back({i, -INFINITY});
            }
        }
        if (params_base.sampling.ignore_eos) {
            params_base.sampling.logit_bias.insert(params_base.sampling.logit_bias.end(),
                    params_base.sampling.logit_bias_eog.begin(), params_base.sampling.logit_bias_eog.end());
        }

        fnfl_load_params lp;
        lp.model_path = params_base.model.path;
        lp.draft_path = params_base.speculative.draft.mparams.path;
        lp.lora_adapters.reserve(params_base.lora_adapters.size());
        for (const auto & la : params_base.lora_adapters) {
            lp.lora_adapters.push_back({la.path, la.scale});
        }
        lp.n_ctx      = params_base.n_ctx;
        lp.n_parallel = params_base.n_parallel;
        lp.n_batch    = params_base.n_batch;
        lp.n_ubatch   = params_base.n_ubatch;
        // TK1: the engine launches with the server's sampling arguments
        lp.temperature     = params_base.sampling.temp;
        lp.top_k           = params_base.sampling.top_k;
        lp.top_p           = params_base.sampling.top_p;
        lp.min_p           = params_base.sampling.min_p;
        lp.penalty_last_n  = params_base.sampling.penalty_last_n;
        lp.penalty_repeat  = params_base.sampling.penalty_repeat;
        lp.penalty_freq    = params_base.sampling.penalty_freq;
        lp.penalty_present = params_base.sampling.penalty_present;
        // SV1: every end-of-generation token of the vocabulary ends generation in the engine
        std::string eog_list;
        for (const auto & b : params_base.sampling.logit_bias_eog) {
            lp.eog_ids.push_back(b.token);
            eog_list += (eog_list.empty() ? "" : ",") + std::to_string(b.token);
        }
        lp.config.draft_subset   = params_base.fnfl.draft_subset;
        lp.config.ple_table      = params_base.fnfl.ple_table;
        lp.config.ple_gguf       = params_base.fnfl.ple_gguf;
        lp.config.ple_warm       = params_base.fnfl.ple_warm;
        lp.config.spec_d            = params_base.fnfl.spec_d;
        lp.config.spec_d_explicit   = params_base.fnfl.spec_d_explicit;  // Chinook autoconfig
        lp.config.spec_draft_n_max  = params_base.fnfl.spec_draft_n_max;
        lp.config.adaptive_d          = params_base.fnfl.adaptive_d;
        lp.config.adaptive_d_explicit = params_base.fnfl.adaptive_d_explicit;
        lp.config.n_parallel_auto     = params_base.fnfl.n_parallel_auto;
        lp.config.deterministic       = params_base.fnfl.deterministic;
        lp.config.route_norm_k        = params_base.fnfl.route_norm_k;
        lp.config.adaptive_window   = params_base.fnfl.adaptive_window;
        lp.config.adaptive_cooldown = params_base.fnfl.adaptive_cooldown;
        lp.config.adaptive_margin   = params_base.fnfl.adaptive_margin;
        lp.config.dflash2_path      = params_base.fnfl.dflash2_path;
        lp.config.dflash2_tap_pre   = params_base.fnfl.dflash2_tap_pre;
        lp.config.dflash2_tau       = params_base.fnfl.dflash2_tau;
        lp.config.mtp_tau           = params_base.fnfl.mtp_tau;
        lp.config.dflash2_retrieve  = params_base.fnfl.dflash2_retrieve;
        lp.config.dflash2_far_cap   = params_base.fnfl.dflash2_far_cap;
        lp.config.rope_scale        = params_base.fnfl.rope_scale;
        lp.config.rope_factor       = params_base.fnfl.rope_factor;
        lp.config.rope_orig_ctx     = params_base.fnfl.rope_orig_ctx;
        lp.config.rope_dca_chunk    = params_base.fnfl.rope_dca_chunk;
        lp.config.rope_dca_local    = params_base.fnfl.rope_dca_local;
        lp.config.hybrid            = params_base.fnfl.hybrid;
        lp.config.small_read_rows     = params_base.fnfl.small_read_rows;  // MUP1
        lp.config.draft_attention = params_base.fnfl.draft_attention;
        lp.config.hmix_route      = params_base.fnfl.hmix_route;
        lp.config.hc_packed       = params_base.fnfl.hc_packed;
        lp.config.hc_route        = params_base.fnfl.hc_route;
        lp.config.lookup          = params_base.fnfl.lookup;
        lp.config.symbolic_draft  = params_base.fnfl.symbolic_draft;
        {
            const llama_vocab * const v = vocab;
            lp.tokenizer.token_to_piece = [v](int32_t tok) -> std::string {
                return common_token_to_piece(v, static_cast<llama_token>(tok), false);
            };
            lp.tokenizer.encode = [v](const std::string & text) -> std::vector<int32_t> {
                std::vector<llama_token> toks = common_tokenize(v, text, false, false);
                return std::vector<int32_t>(toks.begin(), toks.end());
            };
        }
        lp.config.graph_copy_skip = params_base.fnfl.graph_copy_skip;
        lp.config.prompt_graphs   = params_base.fnfl.prompt_graphs;
        lp.config.hc_up_staged    = params_base.fnfl.hc_up_staged;
        lp.config.dense_grouped   = params_base.fnfl.dense_grouped;
        lp.config.check_state    = params_base.fnfl.check_state;
        lp.config.test_eog       = params_base.fnfl.test_eog;
        lp.config.test_fail_step = params_base.fnfl.test_fail_step;
        lp.config.single_card     = params_base.fnfl.single_card;
        lp.config.single_resident = params_base.fnfl.single_resident; // SR1
        lp.config.expert_pool_mib = params_base.fnfl.expert_pool_mib;
        lp.config.expert_cpu      = params_base.fnfl.expert_cpu;
        lp.config.cached_tp       = params_base.fnfl.cached_tp;
        lp.config.kv_host         = params_base.fnfl.kv_host;
        lp.config.vision_host         = params_base.fnfl.vision_host;              // VISH: host CPU projector
        lp.config.vision_host_threads = params_base.fnfl.vision_host_threads;      // VISH: its worker threads
        lp.config.vision_host_slice   = params_base.fnfl.vision_host_slice;        // VISH: blocks per read step
        lp.config.vision_host_cpus    = params_base.fnfl.vision_host_cpus;         // VISH: cores to confine them to
        lp.config.vision_host_f16     = params_base.fnfl.vision_host_f16;          // VISH: half-width weights
        lp.config.vision_host_cache_mb = params_base.fnfl.vision_host_cache_mb;    // VISH: host embedding LRU cache
        lp.config.device_cap_mib  = params_base.fnfl.device_cap_mib;
        lp.config.expert_profile      = params_base.fnfl.expert_profile;
        lp.config.expert_profile_save = params_base.fnfl.expert_profile_save;
        lp.config.expert_swap_overlap = params_base.fnfl.expert_swap_overlap;
        lp.config.settings            = params_base.fnfl.settings; // ME3
        lp.config.expert_reserve_mib  = params_base.fnfl.expert_reserve_mib;
        lp.config.kv_format           = params_base.fnfl.kv_format; // KV8
        if (params_base.cache_type_k != GGML_TYPE_F16) {
            lp.config.cache_type_k = ggml_type_name(params_base.cache_type_k);
        }
        lp.config.split_layer         = params_base.fnfl.split_layer;  // TTTS1
        lp.config.split_addr          = params_base.fnfl.split_addr;
        lp.config.split_port          = params_base.fnfl.split_port;
        lp.config.split_commit        = params_base.fnfl.split_commit;
        lp.config.split_digest        = params_base.fnfl.split_digest;
        lp.config.mmproj              = params_base.mmproj.path;  // VIS1 Stage B
        lp.config.host_embd           = params_base.fnfl.host_embd;      // Chinook: qwen35 host token_embd
        lp.config.no_autoconfig       = params_base.fnfl.no_autoconfig;  // Chinook: --fnfl-no-autoconfig
        lp.config.qsa_cert            = params_base.fnfl.qsa_cert;       // Chinook: --fnfl-qsa-cert
        lp.config.prompt_chunk_rows   = params_base.fnfl.prompt_chunk_rows; // Chinook: --fnfl-prompt-chunk
        SRV_INF("FNFL end-of-generation IDs: %s\n", eog_list.c_str());

        std::string err;
        engine = fnfl_load(lp, model_meta, err);
        if (engine == nullptr) {
            SRV_ERR("FNFL failed to load '%s': %s\n", params_base.model.path.c_str(), err.c_str());
            return false;
        }

        report_load_progress(1.0f);

        if (model_meta.n_slots > 0 && model_meta.n_slots != params_base.n_parallel) {
            SRV_INF("FNFL autoconfig adjusted n_slots from %d to %d\n", params_base.n_parallel, model_meta.n_slots);
            params_base.n_parallel = model_meta.n_slots;
        }

        n_ctx_slot_val = model_meta.n_ctx_slot;
        if (params_base.kv_unified_per_slot > 0) {
            n_ctx_slot_val = std::min(n_ctx_slot_val, params_base.kv_unified_per_slot);
        }

        // Necessary similarity of prompt for slot selection
        slot_prompt_similarity = params_base.slot_prompt_similarity;

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d\n", params_base.n_parallel, n_ctx_slot());

        slots.clear();
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id    = i;
            slot.vocab = vocab;
            slot.n_ctx = n_ctx_slot();

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                // MU1: the engine's slot is idle (its pages reclaimable); one slot keeps today's calls
                if (params_base.n_parallel > 1) {
                    fnfl_release_slot(engine, id_slot);
                }
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            // PC1: the release path snapshots the answered prompt's state before anything resets it
            // (omitted under --fnfl-pc-evict-only, where only diverging-prompt evictions snapshot the slot)
            if (!params_base.fnfl.prompt_cache_evict_only) {
                slot.cache_pc_dump = [this](const server_slot & s, const char * why) { fnfl_pc_dump(s, why); };
            }

            slot.reset();
        }

        // (MU1) two-user scheduling: engaged with more than one slot; the engine's group is the policy's
        tu_engaged = params_base.n_parallel > 1;
        // APF1; WP1 (PR E): unset (0) takes 100 ms, or on one card's single resident (one stream, decode and reads
        // interleaved on it) the one-card default, resolved from model_meta after chinook_autoconfig
        {
            constexpr int32_t one_card_pause_ms = 20;
            tu_policy.writer_pause_ms = params_base.fnfl.writer_pause_ms > 0 ? params_base.fnfl.writer_pause_ms
                                        : model_meta.single_resident         ? one_card_pause_ms
                                                                             : 100;
        }
        if (!fnfl_set_writer_pause(engine, tu_policy.writer_pause_ms)) {
            SRV_ERR("FNFL refused the writer pause of %d ms (10 .. 1000)\n", tu_policy.writer_pause_ms);
            return false;
        }
        if (tu_engaged && !fnfl_set_read_group(engine, tu_policy.group)) {
            SRV_ERR("FNFL refused the read group of %d layers\n", tu_policy.group);
            return false;
        }
        tu_resident = tu_engaged && fnfl_resident_tp(engine);
        tu_publish();
        if (tu_engaged) {
            SRV_INF("multi-user scheduling (FMU1): %s\n",
                    tu_resident ? "resident TP, the path chosen from the active slots (lone writer, lone reader, "
                                  "writers beside a reader, readers)"
                                : "MU1's turn-taking (not resident TP)");
            SRV_INF(
                "two-user scheduling (MU1, TU6's port): engaged, %d slots, slice %d ms, group %d layers, short "
                "reads up to %d uncached tokens (TU6's n_batch), a turn one chunk (main lane %d rows), "
                "other-reader lane %d rows; KV pool %lld cells in pages of %d, each slot's context %d; writer "
                "pause %d ms (APF1: beside writers each box's read units run before the latest start that keeps "
                "every writer group's next step within P of its last)\n",
                params_base.n_parallel, tu_policy.slice_ms, tu_policy.group, tu_policy.fast_limit,
                fnfl_lane_rows(engine, 0), fnfl_lane_rows(engine, 1), (long long) model_meta.pool_cells,
                model_meta.pool_page_cells, n_ctx_slot(), tu_policy.writer_pause_ms);
        }

        pc_init(); // PCK1: shared-prefix checkpoints and coalescing over --fnfl-pc

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        if (!params_base.model_alias.empty()) {
            // backward compat: use first alias as model name
            model_name = *params_base.model_alias.begin();
        } else if (!params_base.model.get_name().empty()) {
            model_name = params_base.model.get_name();
        } else {
            // fallback: derive model name from file name
            auto model_path = std::filesystem::path(params_base.model.path);
            model_name = model_path.filename().string();
        }

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(engine != nullptr);
        GGML_ASSERT(vocab  != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.set_results(&queue_results); // FBH1 B1: a wrapped id counter skips ids waiting for a result
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        // SSF1: the engine's slow-wait trace lines go to this log (its timestamps, as stall_scan.py reads them)
        fnfl_trace_sink([](const char * line) { LOG_WRN("%s\n", line); });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(vocab,
                        model_meta.chat_template.empty()          ? nullptr : model_meta.chat_template.c_str(),
                        model_meta.chat_template_tool_use.empty() ? nullptr : model_meta.chat_template_tool_use.c_str(),
                        params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store engine or tokenizer pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* allow_image           */ fnfl_vision(engine), // VIS1 Stage B
                /* max_images            */ params_base.fnfl.max_images
            };

            if (chat_params.allow_image &&
                (params_base.fnfl.max_images != max_request_images || params_base.fnfl.max_image_body_mb > 0)) {
                if (has_image_body_override(!params_base.mmproj.path.empty(), params_base.fnfl.max_images, params_base.fnfl.max_image_body_mb)) {
                    SRV_INF("FNFL vision request limits: --fnfl-max-images %d, HTTP body limit %.1f MiB\n",
                            chat_params.max_images,
                            double(resolve_image_body_bytes(params_base.fnfl.max_images, params_base.fnfl.max_image_body_mb)) / (1024.0 * 1024.0));
                } else {
                    SRV_INF("FNFL vision request limits: --fnfl-max-images %d, HTTP body limit default (httplib)\n",
                            chat_params.max_images);
                }
            }

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning");
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        if (!think_tags()) {
            return false;
        }

        return true;
    }

    // GLFL16 thinking budget: the reasoning tags the chat template's analysis finds (the parser's own: a thinking
    // request's thinking_start_tag and thinking_end_tags, the first the forced close, any others natural endings),
    // tokenized with special tokens; the server's default budget checked against them. False: a setting the engine
    // cannot honor
    bool think_tags() {
        std::string              open_tag;
        std::vector<std::string> end_tags;
        if (params_base.use_jinja && chat_params.tmpls) {
            std::string err;
            if (!think_tag_texts(chat_params, open_tag, end_tags, err)) {
                SRV_WRN("thinking budget: the chat template's reasoning tags are unknown (%s)\n", err.c_str());
            }
        }
        think_open = think_tag_ids(vocab, open_tag);
        think_close.clear();
        think_ends.clear();
        const auto str = [](const std::vector<int32_t> & v) {
            std::string s;
            for (const int32_t x : v) {
                s += (s.empty() ? "" : " ") + std::to_string(x);
            }
            return s;
        };
        std::string ends_log;
        for (size_t i = 0; i < end_tags.size(); ++i) {
            std::vector<int32_t> ids = think_tag_ids(vocab, end_tags[i]);
            if (i > 0) {
                ends_log += ", '" + end_tags[i] + "' [" + str(ids) + "]";
            }
            (i == 0 ? think_close : think_ends.emplace_back()) = std::move(ids);
        }
        const std::string close_tag = end_tags.empty() ? std::string() : end_tags.front();
        SRV_INF("thinking budget: reasoning opens with '%s' [%s] and closes with '%s' [%s]; it also ends with%s; the "
                "server's default budget is %d (-1 unlimited)\n", open_tag.c_str(), str(think_open).c_str(),
                close_tag.c_str(), str(think_close).c_str(), ends_log.empty() ? " nothing else" : ends_log.c_str() + 1,
                params_base.sampling.reasoning_budget_tokens);
        // FBH1 A2: the server's budget message (a request's reasoning_budget_message replaces it)
        think_tag_list = end_tags;
        think_tag_list.push_back(open_tag);
        std::string msg_err;
        if (!think_message_ids(vocab, params_base.sampling.reasoning_budget_message, think_tag_list, think_message,
                               msg_err)) {
            SRV_ERR("--reasoning-budget-message: %s\n", msg_err.c_str());
            return false;
        }
        SRV_INF("thinking budget: the budget message is %zu tokens [%s], fed before the close and reserved inside a "
                "budget of at least %zu (4 x its tokens); a smaller budget closes alone\n", think_message.size(),
                str(think_message).c_str(), 4 * think_message.size());
        // FBH1 K1: a forced close takes the model's own form
        think_form_ids(vocab, think_open, think_close, think_ends, think_lead, think_tail);
        SRV_INF("thinking budget: a forced close is a newline [%s], the closing sequence, then a blank line [%s], as "
                "the model writes its own; the newline is reasoning, reserved inside the budget\n",
                str(think_lead).c_str(), str(think_tail).c_str());
        if ((params_base.sampling.reasoning_budget_tokens >= 0 || params_base.sampling.reasoning_loop_detect) &&
            think_close.empty()) {
            SRV_ERR("%s", "--reasoning-budget / --reasoning-loop-detect needs the model's reasoning closing sequence; "
                          "the chat template has none\n");
            return false;
        }
        think_utf8 = think_utf8_table(vocab, params_base.special, fnfl_think_utf8_entry);
        SRV_INF("thinking budget: %zu of %d tokens are listed (not whole UTF-8 characters, or ending a sentence); a "
                "budget spent inside a character waits for its bytes, at most 3 tokens; the budget message starts at "
                "a sentence's end inside its window\n", think_utf8->size(), llama_vocab_n_tokens(vocab));
        return true;
    }

    // GLFL16 thinking budget: the request's budget and sequences, and whether its prompt ends inside reasoning (its
    // last opening sequence after its last closing one, as a template that opens reasoning renders it)
    // FBH1 A3: without a budget the sequences go too, so the engine still counts the reasoning for the usage report.
    // FBH1 A2: with a budget, the request's message (fnfl_refused checked it at admission), else the server's.
    // FBH1 K1: with a budget, the forced close's lead and tail. K2: the slot's filter for the model's own closing tag
    // after a forced close, on the routes that parse the reply into a message
    void think_sampling(server_slot & slot, fnfl_sampling & fs) const {
        const common_params_sampling & sp = slot.task->params.sampling;
        const task_response_type       rt = slot.task->params.res_type;
        slot.think_hide.reset(think_close, rt != TASK_RESPONSE_TYPE_NONE && rt != TASK_RESPONSE_TYPE_OAI_CMPL);
        fs.reasoning_budget      = sp.reasoning_budget_tokens;
        fs.reasoning_loop_detect = sp.reasoning_loop_detect;
        if (fs.reasoning_budget < 0 && !fs.reasoning_loop_detect && think_close.empty()) {
            return;
        }
        fs.think_open  = think_open;
        fs.think_close = think_close;
        fs.think_ends  = think_ends;
        std::vector<std::vector<int32_t>> all = think_ends;
        all.push_back(think_close);
        fs.think_open_at_start = prompt_opens_reasoning(slot.task->tokens.get_tokens(), think_open, all);
        if (fs.reasoning_budget < 0 && !fs.reasoning_loop_detect) {
            return;
        }
        fs.think_utf8 = think_utf8;
        fs.think_lead = think_lead;
        fs.think_tail = think_tail;
        if (sp.reasoning_budget_message == params_base.sampling.reasoning_budget_message) {
            fs.think_message = think_message;
        } else {
            std::string err;
            think_message_ids(vocab, sp.reasoning_budget_message, think_tag_list, fs.think_message, err);
        }
    }

    server_slot * get_slot_by_id(int id_slot) {
        // SSF1: no wrap; both client paths validate first, and this guard keeps an invalid ID from naming a slot
        if (!slot_id_valid(id_slot, static_cast<int32_t>(slots.size()), false)) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_available_slot(const server_task & task) {
        server_slot * ret = nullptr;

        // if a specific slot is requested, use it
        if (task.id_slot != -1) {
            ret = get_slot_by_id(task.id_slot);
            if (ret) {
                SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
                return ret;
            }
        }

        // find the slot that has at least n% prompt similarity
        if (slot_prompt_similarity != 0.0f) {
            float f_sim_best = 0;

            for (server_slot & slot : slots) {
                // skip the slot if it is not available
                if (slot.is_processing()) {
                    SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing());
                    continue;
                }

                const auto & tokens = slot.prompt.tokens;

                // skip the slot if it does not contains cached tokens
                if (tokens.empty()) {
                    SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                    continue;
                }

                // fraction of the Longest Common Prefix length with respect to the input prompt length
                const size_t lcp_len = tokens.get_common_prefix(task.tokens);
                const float f_sim_cur = float(lcp_len) / task.tokens.size();

                SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

                // select the current slot if the criteria match
                if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                    f_sim_best = f_sim_cur;

                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                // (ticket TU6) the common prefix over the slot's tokens
                const float f_keep = ret->prompt.tokens.empty()
                    ? 1.0f
                    : float(ret->prompt.tokens.get_common_prefix(task.tokens)) / float(ret->prompt.tokens.size());
                (void) f_sim_best;

                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }
        }

        // find the slot that has been least recently used
        if (ret == nullptr) {
            int64_t t_last = -1;

            for (server_slot & slot : slots) {
                // skip the slot if it is not available
                if (slot.is_processing()) {
                    continue;
                }

                // select the current slot if the criteria match ((ticket TU6) idle ties go to the lowest slot)
                if (!ret || slot.t_last_used < t_last) {
                    t_last = slot.t_last_used;
                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                SLT_INF(*ret, "selected slot by LRU, t_last = %" PRId64 "\n", t_last);
            }
        }

        return ret;
    }

    // SV1: the sampling options FNFL does not serve, each named when set to a non-neutral value; empty when none
    std::string fnfl_refused(const task_params & p) const {
        const common_params_sampling & s = p.sampling;
        std::vector<std::string> v;
        if (!model_meta.full_vocab_sampling && s.temp > 0.0f && (s.top_k <= 0 || s.top_k > 256)) {
            v.push_back("top_k " + std::to_string(s.top_k) + " (at temperature > 0 FNFL serves top-k 1 .. 256: the "
                        "full-vocabulary pick is not built)");
        }
        const size_t n_eog_bias = s.ignore_eos ? params_base.sampling.logit_bias_eog.size() : 0;
        if (s.logit_bias.size() > n_eog_bias) {
            v.push_back("logit_bias");
        }
        if (s.n_probs > 0) {
            v.push_back("n_probs (logprobs)");
        }
        if (s.dry_multiplier != 0.0f) {
            v.push_back("dry_multiplier (DRY)");
        }
        if (s.xtc_probability > 0.0f) {
            v.push_back("xtc_probability (XTC)");
        }
        if (s.typ_p != 1.0f) {
            v.push_back("typical_p");
        }
        if (s.top_n_sigma >= 0.0f) {
            v.push_back("top_n_sigma");
        }
        if (s.mirostat != 0) {
            v.push_back("mirostat");
        }
        if (s.dynatemp_range != 0.0f) {
            v.push_back("dynatemp_range (dynamic temperature)");
        }
        if (s.adaptive_target >= 0.0f) {
            v.push_back("adaptive_target");
        }
        if (s.min_keep != 0) {
            v.push_back("min_keep");
        }
        if (s.samplers != params_base.sampling.samplers) {
            v.push_back("samplers (a non-default sampler order)");
        }
        if (s.reasoning_control) {
            v.push_back("reasoning_control (ending reasoning at runtime)");
        }
        if (!s.reasoning_budget_start.empty() || !s.reasoning_budget_end.empty() ||
            !s.reasoning_budget_forced.empty()) {
            v.push_back("reasoning_budget_start_tag / reasoning_budget_end_tags (the engine uses the model's own "
                        "reasoning sequences)");
        }
        if (p.n_cmpl > 1) {
            v.push_back("n (" + std::to_string(p.n_cmpl) + " completions)");
        }
        // FBH1 A2: a request's own budget message that holds a reasoning tag
        if (s.reasoning_budget_message != params_base.sampling.reasoning_budget_message) {
            std::vector<int32_t> ids;
            std::string          why;
            if (!think_message_ids(vocab, s.reasoning_budget_message, think_tag_list, ids, why)) {
                v.push_back("reasoning_budget_message (" + why + ")");
            }
        }
        std::string msg;
        for (const auto & f : v) {
            msg += (msg.empty() ? "" : ", ") + f;
        }
        return msg.empty() ? msg : "not supported by FNFL: " + msg;
    }

    // SV1 (--fnfl-check-state): the engine's tokens against the slot's after an engine call; false on a mismatch
    bool fnfl_check_state(server_slot & slot, const char * call) {
        if (!params_base.fnfl.check_state) {
            return true;
        }
        std::vector<int32_t> toks;
        int32_t pending = -1;
        const fnfl_status st = fnfl_slot_tokens(engine, slot.id, toks, pending);
        const llama_tokens & mine = slot.prompt.tokens.get_tokens();
        size_t i = 0;
        while (i < toks.size() && i < mine.size() && toks[i] == mine[i]) {
            ++i;
        }
        const bool same_pending = slot.state != SLOT_STATE_GENERATING || slot.sampled == LLAMA_TOKEN_NULL ||
                                  pending == slot.sampled;
        if (st == FNFL_OK && i == toks.size() && i == mine.size() && same_pending) {
            SLT_INF(slot, "FNFL state check: OK n=%zu (after %s)\n", toks.size(), call);
            return true;
        }
        SLT_ERR(slot, "FNFL state check: MISMATCH after %s: engine %zu tokens, slot %zu, first difference at %zu; pending "
                "engine %d slot %d\n", call, toks.size(), mine.size(), i, pending, slot.sampled);
        return false;
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        if (!task.tokens.validate(vocab)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        const std::string refused = fnfl_refused(task.params);
        if (!refused.empty()) {
            send_error(task, refused, ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        splice_answers(slot, task);

        // PC1: a diverged task will wipe this idle slot's engine state at begin; snapshot it
        // first unless the task extends it (checked after validation and splice_answers)
        if (params_base.fnfl.prompt_cache && !slot.prompt.tokens.empty()
                && fnfl_slot_held(engine, slot.id) > 0) {
            const size_t held_n = slot.prompt.tokens.size();
            const size_t lcp    = task.params.cache_prompt ? slot.prompt.tokens.get_common_prefix(task.tokens) : 0;
            // Skip blocking evict dumps on same-conversation near-extensions that only drop a short
            // generated suffix (e.g. a stripped <think> block) without cutting below the previous
            // prompt-end boundary. Preserve eviction dumps in evict-only mode, when cache_prompt is
            // disabled, or on conversation switches that cut into an earlier prompt turn.
            static const bool evict_all = [] {
                const char * e = std::getenv("CHINOOK_PC_EVICT_ALL");
                return e != nullptr && *e != '\0' && std::strcmp(e, "0") != 0;
            }();
            const size_t prev_gen      = slot.pc_last_gen_n;
            const size_t prev_prompt_n = slot.pc_last_prompt_n;
            const size_t drop_n        = lcp < held_n ? (held_n - lcp) : 0;
            const bool   near_ext      = !evict_all &&
                                         task.params.cache_prompt &&
                                         prev_gen > 0 &&
                                         prev_prompt_n <= held_n &&
                                         lcp >= prev_prompt_n &&
                                         lcp >= size_t(std::max(1, params_base.fnfl.prompt_cache_min_tokens)) &&
                                         drop_n <= 1024 &&
                                         lcp * 10 >= held_n * 9;
            if (lcp < held_n && !near_ext) {
                fnfl_pc_dump(slot, "evict");
            }
        }

        slot.task  = std::make_unique<const server_task>(std::move(task));
        slot.state = SLOT_STATE_STARTED;
        // (ticket TU2, Amendment 1) the prefix its read will reuse, once per task; no turn yet
        slot.tu_prefix_id_task = slot.task->id;
        slot.tu_prefix         = slot.task->params.cache_prompt ? (int32_t) slot.prompt.tokens.get_common_prefix(slot.task->tokens) : 0;
        slot.tu_last_read_seq  = 0;
        slot.tu_cancel         = false;
        slot.tu_finishing      = false;
        slot.tu_kv_wait           = false;
        slot.tu_kv_wait_min_avail = 0;

        // PC1: deepest first; the engine resumes from the blob's n, no server-side reuse plumbing
        fnfl_pc_adopt(slot);

        // PCK1: the task's checkpoints are planned at its admission (and coalesced arrivals add theirs before it)
        if (const auto unheld = std::find(pc_unheld.begin(), pc_unheld.end(), slot.task->id); unheld != pc_unheld.end()) {
            pc_unheld.erase(unheld);
        }
        slot.pc_targets.clear();
        slot.pc_phase_end     = 0;
        slot.pc_phase_np      = 0;
        slot.pc_np_acc        = 0;
        slot.pc_dump_at       = 0;
        slot.pc_dump_until_us = 0;
        slot.pc_cont          = false;
        slot.pc_retarget      = false;
        if ((pc_ckpt_on || pc_coalesce_on) && !pc_blob_off && slot.task->n_tokens() >= pc_min_tokens) {
            pc_recent.push_back(slot.task->tokens.get_tokens());
            while (pc_recent.size() > pc_recent_max) {
                pc_recent.pop_front();
            }
        }

        SLT_INF(slot, "%s", "processing task\n");
        return true;
    }

    // BG1: a chat follow-up re-renders the slot's answers through the chat template, which need not give back the
    // tokens the model generated: the parser drops the whitespace around </think> and the tool calls and the template
    // re-inserts it as fixed strings, and the model may split a text into tokens other than the tokenizer's way. The
    // engine cannot rewind its state inside a turn, so such a follow-up re-prefilled from the prompt's checkpoint. When
    // the new prompt carries an answer unchanged in substance (its text, or failing that the message it parses to, is
    // the generated one's), the generated tokens replace the re-rendered ones. BG2: the client re-sends every earlier
    // answer in every request, so each answer the slot still holds is spliced, not only the last.
    void splice_answers(const server_slot & slot, server_task & task) {
        if (!task.params.cache_prompt || slot.prompt.tokens.empty()) {
            return;
        }
        const llama_tokens & held = slot.prompt.tokens.get_tokens();
        const llama_tokens & next = task.tokens.get_tokens();
        const size_t lcp = slot.prompt.tokens.get_common_prefix(task.tokens);
        if (lcp >= held.size() || lcp >= next.size()) {
            return; // an extension (or a prefix) of the slot
        }
        const auto piece = [this](const llama_tokens & t, size_t i) {
            return i < t.size() ? std::to_string(t[i]) + " '" + common_token_to_piece(vocab, t[i], true) + "'"
                                : std::string("(end)");
        };
        SLT_INF(slot, "BG1: the prompt leaves the slot at %zu of %zu: slot %s %s | prompt %s %s\n", lcp, held.size(),
                piece(held, lcp).c_str(), piece(held, lcp + 1).c_str(), piece(next, lcp).c_str(),
                piece(next, lcp + 1).c_str());

        const common_chat_parser_params & parser = task.params.chat_parser_params;
        std::string                       parse_error;
        const server_answer_same          same = [this, &parser, &parse_error](const llama_tokens & gen,
                                                                               const llama_tokens & ren) {
            const std::string gen_text = common_detokenize(vocab, gen, true);
            const std::string ren_text = common_detokenize(vocab, ren, true);
            if (gen_text == ren_text) {
                return true;
            }
            try {
                const common_chat_msg a = common_chat_parse(gen_text, false, parser);
                const common_chat_msg b = common_chat_parse(ren_text, false, parser);
                return !a.empty() && a.to_json_oaicompat().dump() == b.to_json_oaicompat().dump();
            } catch (const std::exception & e) {
                parse_error = e.what();
                return false;
            }
        };
        std::vector<server_splice_step>  steps;
        std::vector<server_splice_shift> shifts;
        const llama_tokens              out = server_splice_answers(held, next, slot.answers, same, steps, &shifts);
        for (const server_splice_step & st : steps) {
            const server_answer & a    = slot.answers[st.index];
            std::string           what = "the prompt's copy differs from it; not spliced";
            if (st.spliced) {
                what = "its " + std::to_string(st.n_gen) + " generated tokens replace its " + std::to_string(st.n_ren) +
                       " re-rendered ones";
            } else if (st.n_ren == 0) {
                what = "no end-of-generation after it in the prompt; not spliced";
            } else if (!parse_error.empty()) {
                what = "the answer did not parse (" + parse_error + "); not spliced";
            }
            SLT_INF(slot, "BG2: answer %zu of %zu (slot %zu-%zu): %s\n", st.index + 1, slot.answers.size(), a.start,
                    a.end, what.c_str());
        }
        const size_t lcp_out = server_common_prefix(held, out, lcp);
        SLT_INF(slot, "BG2: %zu of %zu recorded answers reached; the prompt (%zu -> %zu tokens) %s at %zu of %zu\n",
                steps.size(), slot.answers.size(), next.size(), out.size(),
                lcp_out >= held.size() ? "extends the slot" : "leaves the slot", lcp_out, held.size());
        if (!shifts.empty() && !task.images.empty()) {
            // task.tokens is about to be replaced by `out`, so every cell into the prompt moves with it. Each shift is
            // stated against the ORIGINAL cell, so compare before adding and sum the deltas.
            for (auto & im : task.images) {
                const int64_t cell = im.first;
                int64_t       move = 0;
                for (const server_splice_shift & sh : shifts) {
                    if (cell >= sh.at) {
                        move += sh.delta;
                    }
                }
                im.first = cell + move;
            }
            SLT_INF(slot, "BG2: %zu splice(s) moved the prompt's %zu image(s); first image now at cell %lld\n",
                    shifts.size(), task.images.size(),
                    task.images.empty() ? -1LL : static_cast<long long>(task.images.front().first));
        }
        if (out != next) {
            task.tokens = server_tokens(out);
        }
        // issue #4's alternative guard, kept as a check rather than as a skip: skipping an answer that starts before the
        // first image would give up the splice's prefill saving on every turn that carries an image, and a re-prefill is
        // exactly the pool and time the checkpoint exists to save. So the saving stays, and the cells the tokenizer
        // computed are verified against `out` here: any path that renumbers the prompt without reporting it lands in the
        // log instead of failing later at the read's validation with "holds token N, not the image token".
        for (const auto & im : task.images) {
            const int64_t cell = im.first;
            if (cell < 0 || cell >= static_cast<int64_t>(out.size()) ||
                out[static_cast<size_t>(cell)] != fnfl_engine_image_token(engine)) {
                SLT_ERR(slot, "BG2: after %zu splice(s) the prompt has %zu tokens and image %lld's cell %lld %s\n",
                        shifts.size(), out.size(), static_cast<long long>(&im - task.images.data()),
                        static_cast<long long>(cell),
                        cell < 0 || cell >= static_cast<int64_t>(out.size()) ? "is past the prompt"
                                                                             : "does not hold the image token");
            }
        }
    }

    // BG2: the slot's answer ended at end-of-generation: record it for the following turns' splices
    void record_answer(server_slot & slot) {
        const size_t start = (size_t) slot.task->n_tokens();
        const size_t end   = slot.prompt.tokens.size();
        if (slot.sampled == LLAMA_TOKEN_NULL || !llama_vocab_is_eog(vocab, slot.sampled) || start >= end ||
            slot.task->params.sampling.ignore_eos) {
            return;
        }
        server_answers_keep_first(slot.answers, start);
        slot.answers.push_back({ start, end, slot.sampled });
    }

    // the slot keeps its first n tokens, and the answers it still holds whole
    void prompt_keep_first(server_slot & slot, size_t n) {
        slot.prompt.tokens.keep_first(n);
        server_answers_keep_first(slot.answers, n);
    }

    // FBH1 C2: a request's admission in one line, so a reply that looks like another conversation's can be traced from
    // the log: what the slot kept, where the engine's read starts (the restored checkpoint; -1: not known, the read
    // ended early) and an FNV-1a hash of the first 16 new tokens (their int32 values, low byte first)
    void log_admission(server_slot & slot, int32_t n_kept, int32_t from, int32_t n_read, const llama_token * fresh,
                       int32_t n_fresh, bool is_cont = false) {
        if (!is_cont) {
            metrics.fnfl_pc.n_admissions++;
            if (n_kept > 0) {
                metrics.fnfl_pc.token_lcp_tokens += uint64_t(n_kept);
            }
            if (from > 0) {
                metrics.fnfl_pc.restored_ckpt_tokens += uint64_t(from);
            }
            const int32_t skipped_ram = std::exchange(slot.pc_best_skipped_ram, 0);
            if (from >= 0 && skipped_ram > from) {
                metrics.fnfl_pc.ram_skipped_above_ckpt++;
                metrics.fnfl_pc.ram_skipped_above_ckpt_tokens += uint64_t(skipped_ram - from);
            }
        }
        if (n_read > 0) {
            metrics.fnfl_pc.processed_tokens += uint64_t(n_read);
        }
        const int32_t n_hash = std::min<int32_t>(n_fresh, 16);
        uint64_t      h      = 1469598103934665603ull;
        for (int32_t i = 0; i < n_hash; ++i) {
            const uint32_t t = (uint32_t) fresh[i];
            for (int32_t b = 0; b < 4; ++b) {
                h = (h ^ ((t >> (8 * b)) & 0xffu)) * 1099511628211ull;
            }
        }
        const char * how = from < 0 ? "not known" : from == 0 ? "token 0" : from >= n_kept ? "in place" : "a checkpoint";
        SLT_INF(slot,
                "admission: slot %d, %d tokens kept, read from %d (%s), %d tokens to read, first %d new tokens' hash "
                "%016llx\n",
                slot.id, n_kept, from, how, n_read, n_hash, (unsigned long long) h);
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        const std::string token_str = result.text_to_send;

        slot.generated_text += token_str;
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated_text) < slot.generated_text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated_text.size());

            const std::string str_test = slot.generated_text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated_text.erase(
                    slot.generated_text.begin() + pos + stop_pos,
                    slot.generated_text.end());
                pos = std::min(slot.n_sent_text, slot.generated_text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated_text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // FNFL has no context shift: stop before the slot's context is full (SV1: at this token's position)
        if (slot.prompt.n_tokens() - slot.n_step_ahead + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated_text.size() && (slot.generated_text[pos] == ' ' || slot.generated_text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated_text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated_text.erase(pos, std::string::npos);

                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated_text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        // VBENCH: with ignore_eos the engine returns end-of-generation tokens and goes on (vLLM's ignore_eos)
        if (!slot.task->params.sampling.ignore_eos && llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    // BG1: a prompt-progress event during the prefill: cache tokens kept, processed tokens held so far (cache included)
    void send_progress(server_slot & slot, int32_t cache, int32_t processed) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id                    = slot.task->id;
        res->index                 = slot.task->index;
        res->is_progress           = true;
        res->progress.total        = slot.task->n_tokens();
        res->progress.cache        = cache;
        res->progress.processed    = processed;
        res->progress.time_ms      = slot.stats.t_elapsed_us() / 1000;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = cache;
        res->verbose               = slot.task->params.verbose;
        res->res_type              = slot.task->params.res_type;
        res->oaicompat_model       = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id     = slot.task->params.oaicompat_cmpl_id;

        queue_results.send(std::move(res));
    }

    struct prefill_watch {
        server_context_impl * ctx;
        server_slot *         slot;
    };

    // BG1: fnfl_prefill's progress callback, on this thread at each chunk's end: report, and stop if the client left
    static bool on_prefill_chunk(void * user, int32_t from, int32_t done, int32_t total) {
        GGML_UNUSED(total);
        auto * w = static_cast<prefill_watch *>(user);
        server_slot & slot = *w->slot;
        if (slot.task->params.stream && slot.task->params.return_progress) {
            w->ctx->send_progress(slot, from, done);
        }
        return !w->ctx->queue_tasks.has_cancel(slot.task->id);
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = tkn.text_to_send;
            res->tokens  = { tkn.tok };
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated_text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = "";
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated_text);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(vocab, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(vocab, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // returns false to decline the task, it is offered again after the current step is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("busy, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
                {
                    const int id_task = task.id;

                    // PCK1: a task that shares a long prefix with a read in progress waits for that read's checkpoint
                    if (pc_try_hold(task)) {
                        break;
                    }

                    server_slot * slot = get_available_slot(task);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    if (pc_drop_held(task.id_target)) {
                        break; // PCK1: a held task holds no slot
                    }
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            // (ticket TU1, BG1; MU1) a reading slot: its job finishes the chunk in progress, the other
                            // slots served between its slices, then stops; the slot is released then (tu_slice)
                            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                                fnfl_read_cancel(engine, slot.id);
                                slot.tu_cancel = true;
                                SLT_INF(slot, "%s", "cancel during the read: the job stops at its chunk's end (BG1)\n");
                                break;
                            }
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_TU_POLICY:
                {
                    // (ticket TU2) POST /props, validated by the HTTP thread; applied here, between steps (never while
                    // yielding): a living job takes the new slice at its next slice, a new group the chunks begun after
                    const auto & set = task.tu_set;
                    if (!tu_engaged) {
                        send_error(task, "two-user scheduling needs more than one slot (--parallel 2 .. 4)", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (set.slice_ms > 0) {
                        tu_policy.slice_ms = set.slice_ms;
                    }
                    if (set.group > 0) {
                        const int32_t g = std::min<int32_t>(set.group, 48); // clamped to the layer count
                        if (fnfl_set_read_group(engine, g)) {
                            tu_policy.group = g;
                        }
                    }
                    if (set.writer_pause_ms > 0 && fnfl_set_writer_pause(engine, set.writer_pause_ms)) {
                        tu_policy.writer_pause_ms = set.writer_pause_ms;  // APF1: the next read-step decision's
                    }
                    tu_version++;
                    LOG_WRN("TU policy: version %d, slice %d ms, group %d layers, writer pause %d ms (POST /props)\n",
                            tu_version, tu_policy.slice_ms, tu_policy.group, tu_policy.writer_pause_ms);
                    tu_publish();

                    auto res = std::make_unique<server_task_result_tu_policy>();
                    res->id = task.id;
                    res->tu = get_tu_props();
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->n_task_ids          = queue_tasks.ids_drawn();
                    if (pc_store != nullptr) {
                        fnfl_pc_store_stats dst;
                        if (fnfl_pc_store_stats_get(pc_store, dst)) {
                            metrics.fnfl_pc.disk_active        = true;
                            metrics.fnfl_pc.disk_entries       = uint64_t(std::max<int64_t>(0, dst.entries));
                            metrics.fnfl_pc.disk_used_bytes    = dst.used_bytes;
                            metrics.fnfl_pc.disk_quota_bytes   = dst.quota_bytes;
                            metrics.fnfl_pc.disk_puts          = uint64_t(std::max<int64_t>(0, dst.n_put));
                            metrics.fnfl_pc.disk_evictions     = uint64_t(std::max<int64_t>(0, dst.n_evicted));
                            metrics.fnfl_pc.disk_quarantined   = uint64_t(std::max<int64_t>(0, dst.n_quarantined));
                            metrics.fnfl_pc.disk_write_dropped = uint64_t(std::max<int64_t>(0, dst.n_write_dropped));
                            metrics.fnfl_pc.disk_write_errors  = uint64_t(std::max<int64_t>(0, dst.n_write_errors));
                        }
                    } else {
                        metrics.fnfl_pc.disk_active = false;
                    }
                    res->metrics             = metrics;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    // KV8: the engine's own count of each slot's held cells, and the pool's mapped cells (the
                    // shell's prompt record syncs only when a task starts on the slot)
                    fnfl_pool_report pool_rep;
                    const bool have_pool = engine != nullptr && fnfl_pool(engine, pool_rep) && pool_rep.on;
                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        json js = slot.to_json(slots_debug == 0);
                        if (engine != nullptr) {
                            js["fnfl_held"] = fnfl_slot_held(engine, slot.id);
                            if (have_pool && slot.id >= 0 && slot.id < (int) std::size(pool_rep.mapped)) {
                                js["fnfl_pool_cells"] = (int64_t) pool_rep.mapped[slot.id] * pool_rep.page_cells;
                            }
                        }
                        slots_data.push_back(std::move(js));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    prompt_clear(*slot);
                    slot->t_last_used = -1; // (ticket TU6) an erased slot is the least recently used

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    // the engine and the slot forget the slot's tokens
    void prompt_clear(server_slot & slot) {
        SLT_TRC(slot, "clearing prompt with %zu tokens\n", slot.prompt.tokens.size());

        fnfl_truncate(engine, slot.id, 0);
        slot.prompt.clear();
        slot.answers.clear();
        slot.pc_last_prompt_n = 0;
        slot.pc_last_gen_n    = 0;
    }

    // an engine call failed: the request gets the engine's reason, and the slot is released
    // VIS1 Stage B: the slot's prompt's images as the engine takes them (all of them, in absolute cells)
    static std::vector<fnfl_prompt_image> prompt_images(const server_slot & slot) {
        std::vector<fnfl_prompt_image> out;
        for (const auto & im : slot.task->images) {
            out.push_back({ im.first, im.second.get() });
        }
        return out;
    }

    void engine_failed(server_slot & slot, fnfl_status status) { engine_failed(slot, status, fnfl_last_error(engine)); }

    // (FMU2) a slot's failure with its own reason (a joint step's)
    void engine_failed(server_slot & slot, fnfl_status status, const std::string & why) {
        send_error(slot, std::string(fnfl_status_str(status)) + (why.empty() ? "" : ": " + why),
                   status == FNFL_NOT_BUILT    ? ERROR_TYPE_NOT_SUPPORTED
                   : status == FNFL_NO_CONTEXT ? ERROR_TYPE_EXCEED_CONTEXT_SIZE
                                               : ERROR_TYPE_SERVER);
        prompt_clear(slot);
        slot.release();
    }

    // a started slot's prompt: reuse the cached prefix, then the engine reads the rest
    void start_prompt(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;

        slot.stats.update_prompt_start();

        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, task.n_tokens = %d\n", slot.n_ctx, slot.task->n_tokens());

        // empty prompt passed -> release the slot and send empty response
        if (input_tokens.empty()) {
            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

            slot.stats.update_prompt_last();
            slot.print_timings();
            send_final_response(slot);
            slot.release();

            return;
        }

        if (slot.task->n_tokens() >= slot.n_ctx) {
            send_error(slot,
                       string_format("request (%d tokens) exceeds the available context size (%d "
                                     "tokens), try increasing it",
                                     slot.task->n_tokens(), slot.n_ctx),
                       ERROR_TYPE_EXCEED_CONTEXT_SIZE);
            slot.release();
            return;
        }

        // SV1: the request's sampling and token budget, before its prefill; a seed of -1 draws one per request
        fnfl_sampling saved_fs;
        {
            const common_params_sampling & sp = slot.task->params.sampling;
            fnfl_sampling fs;
            fs.seed        = sp.seed == LLAMA_DEFAULT_SEED ? (uint64_t(std::random_device{}()) << 32) | std::random_device{}()
                                                           : uint64_t(sp.seed);
            fs.temperature     = sp.temp;
            fs.top_k           = sp.top_k;
            fs.top_p           = sp.top_p;
            fs.min_p           = sp.min_p;
            fs.penalty_last_n  = sp.penalty_last_n;
            fs.penalty_repeat  = sp.penalty_repeat;
            fs.penalty_freq    = sp.penalty_freq;
            fs.penalty_present = sp.penalty_present;
            fs.max_tokens      = slot.n_predict_max;
            fs.n_ctx       = slot.n_ctx;
            fs.ignore_eos  = sp.ignore_eos;
            think_sampling(slot, fs);
            slot.stats.think_budget = fs.reasoning_budget;
            saved_fs = fs;
            std::string err;
            if (fnfl_set_sampling(engine, slot.id, fs, err) != FNFL_OK) {
                send_error(slot, "FNFL: " + err, ERROR_TYPE_INVALID_REQUEST);
                slot.release();
                return;
            }
        }

        // reuse the tokens the slot already holds that are common with the new prompt
        int32_t n_past = slot.task->params.cache_prompt ? (int32_t) slot.prompt.tokens.get_common_prefix(input_tokens) : 0;

        // at least one token is read, so the step has its row
        if (n_past == slot.task->n_tokens()) {
            n_past--;
        }

        const fnfl_status st_trunc = fnfl_truncate(engine, slot.id, n_past);
        if (st_trunc != FNFL_OK) {
            engine_failed(slot, st_trunc);
            return;
        }
        prompt_keep_first(slot, n_past);
        if (!fnfl_check_state(slot, "truncate")) {
            send_error(slot, "FNFL state check: mismatch after truncate", ERROR_TYPE_SERVER);
            prompt_clear(slot);
            slot.release();
            return;
        }

        slot.stats.n_prompt_cached    = n_past;
        slot.stats.n_prompt_processed = 0;

        const llama_tokens & all = input_tokens.get_tokens();
        int32_t n_new = slot.task->n_tokens() - n_past;

        // BG1: the client hears at once that its prompt is being read (the HTTP status goes out with this first event,
        // and the SSE pings follow), then the prefill's progress at each chunk's end
        if (slot.task->params.stream) {
            if (slot.task->params.return_progress) {
                send_progress(slot, n_past, n_past);
            } else {
                // for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                send_partial_response(slot, {}, false, true);
            }
        }

        const int64_t t_start = ggml_time_us();
        int32_t n_processed = n_new;
        fnfl_status st = FNFL_OK;
        prefill_watch watch = { this, &slot };
        // PCK1: the read in phases, each ending at a shared-prefix checkpoint whose state goes into the cache before the
        // next phase continues from it (no checkpoint: one phase, the read as it always was)
        pc_plan(slot, n_past);
        int32_t n_from = n_past; // the current phase's start: the slot's tokens end there
        int32_t np_sum = 0;      // the finished phases' processed tokens
        for (;;) {
            const int32_t n_end = slot.pc_targets.empty() ? slot.task->n_tokens() : slot.pc_targets.front();
            // Re-seed before the final phase of a phased read so intermediate-phase bootstrap draws (temp > 0)
            // never shift the RNG stream relative to an unphased read.
            if (n_from > n_past && n_end >= slot.task->n_tokens()) {
                std::string serr;
                (void) fnfl_set_sampling(engine, slot.id, saved_fs, serr);
            }
            slot.pc_phase_end   = n_end;
            int32_t np          = n_end - n_from;
            // BG1: tasks that only read the server's state (/slots, /metrics) are answered during the prefill; the rest
            // wait
            queue_tasks.yield_to_queue([&]() {
                const std::vector<fnfl_prompt_image> im = prompt_images(slot);  // VIS1 Stage B
                st = fnfl_prefill_images(engine, slot.id, all.data() + n_from, n_end - n_from, n_from, im.data(),
                                         int32_t(im.size()), &np, &on_prefill_chunk, &watch);
            });
            if (st != FNFL_OK) {
                n_processed = np; // FNFL_CANCELLED: the prompt tokens the slot keeps
                break;
            }
            if (n_end >= slot.task->n_tokens()) {
                n_processed = np_sum + np;
                break;
            }
            np_sum += np;
            slot.prompt.tokens.insert(llama_tokens(all.begin() + n_from, all.begin() + n_end));
            n_from = n_end;
            pc_checkpoint(slot, n_end);
            if (queue_tasks.has_cancel(slot.task->id)) {
                st          = FNFL_CANCELLED; // the client left during the dump: the slot keeps the phase's tokens
                n_processed = n_end;
                break;
            }
        }
        slot.pc_targets.clear();
        // one slot: the read has run by now, so the line follows it
        log_admission(slot, n_past, st == FNFL_OK ? slot.task->n_tokens() - n_processed : -1,
                      st == FNFL_OK ? n_processed : 0, all.data() + n_past, n_new);
        if (st == FNFL_CANCELLED) {
            // the client left during the prefill: the slot keeps the prompt's tokens the engine kept (n_processed)
            const int32_t kept = std::min(n_processed, slot.task->n_tokens());
            if (kept <= n_from) {
                prompt_keep_first(slot, kept);
            } else {
                slot.prompt.tokens.insert(llama_tokens(all.begin() + n_from, all.begin() + kept));
            }
            SLT_INF(slot, "prefill cancelled by the client; the slot keeps %d of the prompt's %d tokens\n", kept,
                    slot.task->n_tokens());
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.release();
            return;
        }
        if (st != FNFL_OK) {
            engine_failed(slot, st);
            return;
        }
        // SV1, PF1: the engine re-prefills from its latest checkpoint at or before the kept prefix (token 0 when none
        // fits) when that prefix is not its processed length; count what it did
        if (n_processed != n_new) {
            slot.stats.n_prompt_cached = slot.task->n_tokens() - n_processed;
            n_new = n_processed;
        }
        metrics.add_prompt_cached(slot.stats.n_prompt_cached);

        slot.prompt.tokens.insert(llama_tokens(all.begin() + n_from, all.end()));
        if (!fnfl_check_state(slot, "prefill")) {
            send_error(slot, "FNFL state check: mismatch after prefill", ERROR_TYPE_SERVER);
            prompt_clear(slot);
            slot.release();
            return;
        }

        slot.stats.n_prompt_processed = n_new;
        slot.stats.update_prompt_last();
        metrics.add_prompt(n_new, ggml_time_us() - t_start);

        // the prompt's last progress event: all of it processed
        if (slot.task->params.stream && slot.task->params.return_progress) {
            send_partial_response(slot, {}, true);
        }

        finish_prompt(slot);
    }

    void finish_prompt(server_slot & slot) {
        slot.stats.n_gen = 0;
        slot.sampled     = LLAMA_TOKEN_NULL;
        if (slot.n_predict_max == 0) {
            // Cache-only requests retain the finished prompt and never enter decode.
            slot.stop = STOP_TYPE_LIMIT;
            slot.print_timings();
            send_final_response(slot);
            slot.release();
            return;
        }
        slot.state = SLOT_STATE_GENERATING;
    }

    // one engine step of a generating slot: 1-5 accepted tokens (SP2)
    void step_slot(server_slot & slot) {
        fnfl_step_result r;
        const fnfl_status st = fnfl_step(engine, slot.id, r);
        if (st != FNFL_OK) {
            engine_failed(slot, st);
            return;
        }
        apply_step(slot, r);
    }

    // a step's tokens into the slot: the state check, each token's processing and the request's end
    void apply_step(server_slot & slot, const fnfl_step_result & r) {
        fnfl_range_scope nvtx_apply("server.apply_step"); // TTTS7
        if (r.n_tokens < 1) {
            engine_failed(slot, FNFL_ERROR);
            return;
        }

        // J11-M (draft telemetry): engine's draft record for this step (MTP + lookup speculative steps)
        if (r.d > 0) {
            slot.stats.n_draft_tokens      += (uint64_t) r.d;
            slot.stats.n_draft_accepted    += (uint64_t) r.a;
            slot.stats.n_draft_verif_steps += (uint64_t) (r.a < r.d ? r.a + 1 : r.d);
            if (slot.n_accepted_per_pos.size() < (size_t) r.d) {
                slot.n_accepted_per_pos.resize((size_t) r.d, 0);
            }
            for (int32_t j = 0; j < r.d; ++j) {
                slot.n_accepted_per_pos[j] += r.a > j ? 1 : 0;
            }
            // J12 (adaptive depth): count model-draft steps only (exclude --fnfl-lookup / --fnfl-symbolic-draft steps)
            if ((params_base.fnfl.adaptive_d || model_meta.adaptive_d) && !r.lookup && !r.symbolic && r.d >= 1 && r.d <= 15) {
                slot.adaptive_d_hist[(size_t) r.d]++;
                if (slot.adaptive_prev_d != 0 && r.d != slot.adaptive_prev_d) {
                    slot.adaptive_changes++;
                }
                slot.adaptive_prev_d = r.d;
            }
        }

        // the engine state now holds every token but the last of this step, which the next step feeds
        if (slot.sampled != LLAMA_TOKEN_NULL) {
            slot.prompt.tokens.push_back(slot.sampled);
        }
        slot.prompt.tokens.insert(llama_tokens(r.tokens, r.tokens + r.n_tokens - 1));
        slot.sampled = r.tokens[r.n_tokens - 1];
        if (!fnfl_check_state(slot, "step")) {
            send_error(slot, "FNFL state check: mismatch after step", ERROR_TYPE_SERVER);
            prompt_clear(slot);
            slot.release();
            return;
        }

        const bool accept_special = params_base.special;

        for (int32_t i = 0; i < r.n_tokens; ++i) {
            const llama_token tok = r.tokens[i];
            slot.n_step_ahead = r.n_tokens - 1 - i; // the step's tokens after this one are already in the slot

            slot.stats.n_gen += 1;
            if (slot.stats.n_gen == 1) {
                slot.t_print_last = ggml_time_us();
                slot.n_gen_last   = 0;
            }
            slot.stats.update_gen_last();
            // GLFL16 thinking budget: the token's reasoning count and whether the budget forced it
            slot.stats.n_think        += (uint64_t) r.think_add[i];
            slot.stats.n_think_forced += (r.think_forced >> i) & 1u;
            slot.stats.n_think_extra  += (uint64_t) r.think_extra[i];

            completion_token_output result;
            result.tok          = tok;
            result.text_to_send = common_token_to_piece(vocab, tok,
                    accept_special || slot.task->params.sampling.preserved_tokens.count(tok) > 0);
            result.prob         = 1.0f;
            // FBH1 K2: the model's own closing tag right after a forced close is not shown
            if (slot.think_hide.hide(tok, ((r.think_forced >> i) & 1u) != 0, result.text_to_send)) {
                result.text_to_send.clear();
            }

            if (!process_token(result, slot) || (r.end && i + 1 == r.n_tokens)) {
                if (slot.stop == STOP_TYPE_NONE) {
                    slot.stop = STOP_TYPE_EOS;
                }
                record_answer(slot);
                slot.print_timings();
                send_final_response(slot);
                slot.release();
                return;
            }
        }

        slot.print_timings_tg();
    }

    // ---- (tickets TU1..TU6; MU1) two-user scheduling ----

    json get_tu_props() const {
        std::lock_guard<std::mutex> lock(tu_props_mutex);
        return tu_props;
    }

    // (ticket TU2) the effective values, for GET /props and the POST /props response
    void tu_publish() {
        fnfl_pool_report pr;
        const bool pool = engine != nullptr && fnfl_pool(engine, pr);
        std::lock_guard<std::mutex> lock(tu_props_mutex);
        tu_props = {
            { "enabled",         tu_engaged                },
            { "presence",        tu_resident               },
            { "slice_ms",        tu_policy.slice_ms        },
            { "group",           tu_policy.group           },
            { "fast_limit",      tu_policy.fast_limit      },
            { "writer_pause_ms", tu_policy.writer_pause_ms },
            { "version",         tu_version                },
            { "slots",           params_base.n_parallel    },
            { "n_ctx_slot",      n_ctx_slot()              },
            { "kv_pool",
             json{
                  { "on", pool && pr.on },
                  { "cells", pool ? pr.capacity_cells : 0 },
                  { "page_cells", pool ? pr.page_cells : 0 },
                  { "pages", pool ? pr.pages : 0 },
              }                                            },
        };
    }

    // a slot other than the job's generates (the peer whose steps run between the job's slices)
    bool tu_peer(const server_slot * job_slot) const {
        for (const auto & slot : slots) {
            if (&slot != job_slot && slot.state == SLOT_STATE_GENERATING) {
                return true;
            }
        }
        return false;
    }

    // (ticket TU2) the slot's task can be a job (TU1's rule; FNFL serves completions of one text prompt only)
    bool tu_eligible(const server_slot & slot) const {
        return slot.task && (slot.task->type == SERVER_TASK_TYPE_COMPLETION || slot.task->type == SERVER_TASK_TYPE_INFILL);
    }

    // (ticket TU2, Amendment 1) prompt tokens the reader has left: a slot not begun counts its prompt less the prefix its
    // begin will reuse (once per task); a begun read its prompt less the tokens the engine has committed
    int32_t tu_remaining(server_slot & slot) const {
        if (slot.state == SLOT_STATE_STARTED && slot.tu_prefix_id_task != slot.task->id) {
            slot.tu_prefix_id_task = slot.task->id;
            slot.tu_prefix = slot.task->params.cache_prompt ? (int32_t) slot.prompt.tokens.get_common_prefix(slot.task->tokens) : 0;
        }
        int32_t committed = 0;
        if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
            fnfl_read_report r;
            if (fnfl_read_info(engine, slot.id, r) && r.live) {
                committed = r.committed;
            }
        }
        return tu_remaining_tokens(slot.state == SLOT_STATE_PROCESSING_PROMPT, slot.task->n_tokens(), slot.tu_prefix, committed);
    }

    // (ticket TU2, TU6) the eligible readers sorted by priority, short first, then the live reader and turn order
    // (long) or remaining (short); the first is the reader to serve next. One line when the pick or the readers change
    void tu_order() {
        tu_pick = nullptr;
        const int32_t fast_limit = tu_policy.fast_limit;
        std::vector<tu_reader> readers;
        for (auto & slot : slots) {
            const bool reading = (slot.state == SLOT_STATE_STARTED && !slot.tu_kv_wait) || slot.state == SLOT_STATE_PROCESSING_PROMPT;
            if (reading && tu_eligible(slot)) {
                tu_reader r;
                r.slot      = slot.id;
                r.priority  = slot.task->params.priority;
                r.remaining = tu_remaining(slot);
                r.uncached  = tu_uncached(r.remaining, slot.task->n_tokens(), slot.tu_prefix);
                r.last_seq  = slot.tu_last_read_seq;
                r.id_task   = slot.task->id;
                r.live      = tu_job[0].active && tu_job[0].slot == &slot;
                r.begun = slot.state == SLOT_STATE_PROCESSING_PROMPT;
                r.finishing = slot.tu_finishing;
                readers.push_back(r);
            }
        }
        // PRD1 item 9: a finishing slot is not a reader here (tu_follow and tu_prefetch see the same list)
        tu_drop_finishing(readers);
        tu_readers = readers;
        if (readers.empty()) {
            tu_pick_prev = nullptr;
            return;
        }
        tu_sort(readers, fast_limit);
        tu_pick = &slots[size_t(readers[0].slot)];

        static int  last_pick_slot = -1;
        static int  last_n_readers = 0;
        static int  last_task_0    = -1;
        static int  last_task_1    = -1;
        static bool last_job_act   = false;
        const int cur_task_1 = readers.size() > 1 ? readers[1].id_task : -1;
        if (tu_pick->id != last_pick_slot || (int) readers.size() != last_n_readers || readers[0].id_task != last_task_0 ||
            cur_task_1 != last_task_1 || tu_job[0].active != last_job_act) {
            std::string r_str;
            for (size_t i = 0; i < readers.size(); ++i) {
                r_str += (i > 0 ? ";" : "") + std::string("s") + std::to_string(readers[i].slot) +
                         "(t=" + std::to_string(readers[i].id_task) + ",p=" + std::to_string(readers[i].priority) +
                         ",rem=" + std::to_string(readers[i].remaining) + ",unc=" + std::to_string(readers[i].uncached) +
                         ",seq=" + std::to_string(readers[i].last_seq) + ")";
            }
            LOG_WRN("TU order: t_us=%" PRId64 " job0=%d job1=%d pick=%d readers=[%s]\n", ggml_time_us(),
                    tu_job[0].active ? tu_job[0].slot->id : -1, tu_job[1].active ? tu_job[1].slot->id : -1,
                    tu_pick->id, r_str.c_str());
            last_pick_slot = tu_pick->id;
            last_n_readers = (int) readers.size();
            last_task_0    = readers[0].id_task;
            last_task_1    = cur_task_1;
            last_job_act   = tu_job[0].active;
        }
        if (tu_pick_prev != nullptr && tu_pick_prev != tu_pick) {
            for (const auto & r : readers) {
                if (r.slot == tu_pick_prev->id) {
                    LOG_WRN("TU pick: slot %d (priority %d, remaining %d) ahead of %sslot %d (remaining %d)\n",
                            tu_pick->id, readers[0].priority, readers[0].remaining,
                            tu_job[0].active && tu_job[0].slot == tu_pick_prev ? "the job's " : "", r.slot, r.remaining);
                    break;
                }
            }
        }
        tu_pick_prev = tu_pick;
    }

    enum class tu_admit_res { admitted, deferred, finished };

    // Check whether the KV pool can currently hold this slot's prompt (without failing on transient contention).
    tu_kv_check tu_kv_check_slot(const server_slot & slot) const {
        fnfl_pool_report pr;
        if (engine == nullptr || !fnfl_pool(engine, pr) || !pr.on || pr.page_cells <= 0) {
            return {};
        }
        tu_kv_pool_view v;
        v.total_pages = pr.pages;
        v.page_cells  = pr.page_cells;
        v.free_pages  = pr.free_pages;
        v.n_slots     = std::min<int32_t>(static_cast<int32_t>(slots.size()), 8);
        for (int32_t i = 0; i < v.n_slots; ++i) {
            v.mapped[i] = pr.mapped[i];
            v.busy[i]   = pr.busy[i];
        }
        // runtime.cpp: step_cells = max_step_tokens (5) + 64 = 69
        constexpr int64_t step_cells = 69;
        const int64_t need_cells = slot.task ? static_cast<int64_t>(slot.task->n_tokens()) + step_cells : 0;
        return tu_kv_can_admit(v, slot.id, need_cells, slot.tu_kv_wait_min_avail);
    }

    // a started slot's read begun as a job (start_prompt's first half): the request's sampling, the reused prefix
    // (capped at what the engine still holds: a reclaimed slot holds nothing), fnfl_read_begin, then progress headers.
    tu_admit_res tu_admit(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        if (input_tokens.empty()) {
            slot.stats.update_prompt_start();
            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");
            slot.stats.update_prompt_last();
            slot.print_timings();
            send_final_response(slot);
            slot.release();
            return tu_admit_res::finished;
        }
        if (slot.task->n_tokens() >= slot.n_ctx) {
            slot.stats.update_prompt_start();
            send_error(slot,
                       string_format("request (%d tokens) exceeds the available context size (%d "
                                     "tokens), try increasing it",
                                     slot.task->n_tokens(), slot.n_ctx),
                       ERROR_TYPE_EXCEED_CONTEXT_SIZE);
            slot.release();
            return tu_admit_res::finished;
        }
        // PCK1: a phase's checkpoint first, once the prefiller is idle (a dump refuses while any chunk is in progress);
        // past the wait it is skipped, and the read goes on either way
        if (slot.pc_cont && slot.pc_dump_at > 0) {
            const bool busy_pf = tu_job[0].active || tu_job[1].active;
            if (busy_pf && ggml_time_us() < slot.pc_dump_until_us) {
                return tu_admit_res::deferred;
            }
            const int32_t at = slot.pc_dump_at;
            slot.pc_dump_at  = 0;
            if (busy_pf) {
                SLT_INF(slot, "fnfl_pc: no checkpoint at %d tokens (the prefiller stayed busy)\n", at);
                while (!slot.pc_targets.empty() && slot.pc_targets.front() <= at) {
                    slot.pc_targets.erase(slot.pc_targets.begin());
                }
            } else {
                pc_checkpoint(slot, at);
                // Yield one turn when coalesced followers are waiting on this exact checkpoint so pc_poll_holds
                // releases them and they can fnfl_pc_adopt while the prefiller is still idle.
                const bool has_waiter = std::any_of(pc_holds.begin(), pc_holds.end(), [&](const pc_hold & h) {
                    return h.id_slot == slot.id && h.id_owner == slot.task->id && h.n_shared == at;
                });
                if (has_waiter) {
                    return tu_admit_res::deferred;
                }
            }
        }
        const tu_kv_check kv = tu_kv_check_slot(slot);
        if (kv.decision == tu_kv_decision::wait) {
            if (!slot.tu_kv_wait) {
                slot.tu_kv_wait = true;
                SLT_INF(slot,
                        "KV pool busy: needs %d pages (%d extra for %d tokens), %d available (%d active slot(s)); "
                        "waiting to admit\n",
                        kv.need_pages, kv.extra_pages, slot.task->n_tokens(), kv.avail_pages, kv.active_others);
            }
            return tu_admit_res::deferred;
        }
        if (slot.tu_kv_wait) {
            SLT_INF(slot, "KV pool ready: admitting waiting slot (%d pages needed, %d available)\n",
                    kv.need_pages, kv.avail_pages);
            slot.tu_kv_wait           = false;
            slot.tu_kv_wait_min_avail = 0;
        }
        const bool cont = slot.pc_cont; // PCK1: the read's next phase: its sampling, headers and stats stand
        if (!cont) {
            slot.stats.update_prompt_start();
            const common_params_sampling & sp = slot.task->params.sampling;
            fnfl_sampling fs;
            fs.seed        = sp.seed == LLAMA_DEFAULT_SEED ? (uint64_t(std::random_device{}()) << 32) | std::random_device{}()
                                                           : uint64_t(sp.seed);
            fs.temperature     = sp.temp;
            fs.top_k           = sp.top_k;
            fs.top_p           = sp.top_p;
            fs.min_p           = sp.min_p;
            fs.penalty_last_n  = sp.penalty_last_n;
            fs.penalty_repeat  = sp.penalty_repeat;
            fs.penalty_freq    = sp.penalty_freq;
            fs.penalty_present = sp.penalty_present;
            fs.max_tokens      = slot.n_predict_max;
            fs.n_ctx       = slot.n_ctx;
            fs.ignore_eos  = sp.ignore_eos;
            think_sampling(slot, fs);
            slot.stats.think_budget = fs.reasoning_budget;
            std::string err;
            if (fnfl_set_sampling(engine, slot.id, fs, err) != FNFL_OK) {
                send_error(slot, "FNFL: " + err, ERROR_TYPE_INVALID_REQUEST);
                slot.release();
                return tu_admit_res::finished;
            }
        }
        // MU1: the engine may hold fewer tokens than the slot's record (its pages were reclaimed while it was idle)
        const int32_t held = fnfl_slot_held(engine, slot.id);
        if (held < (int32_t) slot.prompt.tokens.size()) {
            SLT_INF(slot, "the KV pool reclaimed the slot's cached prompt: the engine holds %d of its %zu tokens\n", held,
                    slot.prompt.tokens.size());
            prompt_keep_first(slot, held);
            slot.answers.clear();
        }
        int32_t n_past = slot.task->params.cache_prompt || cont ? (int32_t) slot.prompt.tokens.get_common_prefix(input_tokens) : 0;
        if (n_past == slot.task->n_tokens()) {
            n_past--;
        }
        const fnfl_status st_trunc = fnfl_truncate(engine, slot.id, n_past);
        if (st_trunc != FNFL_OK) {
            engine_failed(slot, st_trunc);
            return tu_admit_res::finished;
        }
        prompt_keep_first(slot, n_past);
        if (!fnfl_check_state(slot, "truncate")) {
            send_error(slot, "FNFL state check: mismatch after truncate", ERROR_TYPE_SERVER);
            prompt_clear(slot);
            slot.release();
            return tu_admit_res::finished;
        }
        if (!cont) {
            slot.stats.n_prompt_cached    = n_past;
            slot.stats.n_prompt_processed = 0;
            pc_plan(slot, n_past); // PCK1: the read's checkpoints (none: one phase)
        } else {
            while (!slot.pc_targets.empty() && !pc_target_ok(input_tokens.get_tokens(), n_past, slot.pc_targets.front())) {
                slot.pc_targets.erase(slot.pc_targets.begin()); // passed or saved meanwhile
            }
        }
        const llama_tokens & all = input_tokens.get_tokens();
        // PCK1: this phase ends at the next checkpoint, else at the prompt's end
        const int32_t n_end = slot.pc_targets.empty() ? slot.task->n_tokens() : slot.pc_targets.front();
        const int32_t n_new = n_end - n_past;
        int32_t n_processed = n_new;
        const std::vector<fnfl_prompt_image> im          = prompt_images(slot);  // VIS1 Stage B
        const int32_t r = fnfl_read_begin_images(engine, slot.id, all.data() + n_past, n_new, n_past, im.data(),
                                                 int32_t(im.size()), &n_processed);
        if (r == 1) {
            const tu_kv_check kv_after = tu_kv_check_slot(slot);
            if (kv_after.active_others > 0 && kv_after.decision != tu_kv_decision::too_big) {
                slot.tu_kv_wait_min_avail = kv_after.avail_pages + 1;
                if (!slot.tu_kv_wait) {
                    slot.tu_kv_wait = true;
                    SLT_INF(slot, "KV pool busy on read_begin (%s); waiting for >= %d available pages (%d active slot(s))\n",
                            fnfl_last_error(engine).c_str(), slot.tu_kv_wait_min_avail, kv_after.active_others);
                }
                return tu_admit_res::deferred;
            }
            send_error(slot, "FNFL: " + fnfl_last_error(engine) + " (the KV pool or the context cannot hold the request)",
                       ERROR_TYPE_EXCEED_CONTEXT_SIZE);
            slot.release();
            return tu_admit_res::finished;
        }
        if (r != 0) {
            engine_failed(slot, FNFL_ERROR);
            return tu_admit_res::finished;
        }
        if (slot.task->params.stream && !cont) {
            if (slot.task->params.return_progress) {
                send_progress(slot, n_past, n_past);
            } else {
                send_partial_response(slot, {}, false, true);
            }
        }
        if (!cont) {
            slot.tu_n_new   = slot.task->n_tokens() - n_past; // the whole read's new tokens, over its phases
            slot.tu_t_start = ggml_time_us();
            slot.pc_np_acc  = 0;
        }
        slot.tu_n_past      = n_past; // the phase's start: the slot's tokens end there
        slot.pc_phase_end   = n_end;
        slot.pc_phase_np    = n_processed;
        slot.tu_n_processed = slot.pc_np_acc + n_processed;
        slot.pc_cont        = false;
        slot.state          = SLOT_STATE_PROCESSING_PROMPT;
        SLT_INF(slot, "read job begun: %d tokens kept, %d new, %d to process%s\n", n_past, n_new, n_processed,
                n_end < slot.task->n_tokens() ? " (a phase, to a shared-prefix checkpoint)" : "");
        log_admission(slot, n_past, n_end - n_processed, n_processed, all.data() + n_past, n_new, cont);
        return tu_admit_res::admitted;
    }

    // the generating slots' steps, each once, in slot order (decode first: TU1's round before any slice)
    std::string tu_stepped; // the iteration's stepped slots, for its line (tu_update)
    void tu_decode() {
        int32_t n = 0;
        tu_stepped.clear();
        // (FMU2) two or more generating slots step together: one call, the engine's joint round for those it can take
        std::vector<server_slot *> gen;
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_GENERATING) {
                gen.push_back(&slot);
            }
        }
        // TTTS1: the split's two pipelined groups, one turn a call (each idle group begins, the older one ends); a
        // slot whose group stays in flight has no result this iteration
        if (fnfl_is_split(engine) && !gen.empty()) {
            int32_t          ids[8] = {};
            fnfl_step_result res[8];
            fnfl_status      st[8] = {};
            std::string      why[8];
            bool             done[8] = {};
            const int32_t    ng      = int32_t(std::min<size_t>(gen.size(), 8));
            for (int32_t k = 0; k < ng; ++k) {
                ids[k] = gen[k]->id;
            }
            const fnfl_status call = fnfl_step_pipe(engine, ids, ng, res, st, why, done);
            for (int32_t k = 0; k < ng; ++k) {
                server_slot & slot = *gen[k];
                if (call == FNFL_OK && !done[k]) {
                    continue;
                }
                try {
                    metrics_on_step();
                    if (call != FNFL_OK || st[k] != FNFL_OK) {
                        engine_failed(slot, call != FNFL_OK ? call : st[k], call != FNFL_OK ? "step_pipe" : why[k]);
                    } else {
                        apply_step(slot, res[k]);
                    }
                    tu_stepped += (n > 0 ? "," : "") + std::to_string(slot.id);
                    ++n;
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
            gen.clear();
        }
        if (gen.size() >= 2 && gen.size() <= 4) {
            int32_t ids[4] = {};
            fnfl_step_result res[4];
            fnfl_status st[4] = {};
            std::string why[4];
            for (size_t k = 0; k < gen.size(); ++k) {
                ids[k] = gen[k]->id;
                metrics_on_step();
            }
            const fnfl_status call = fnfl_step_joint(engine, ids, int32_t(gen.size()), res, st, why);
            for (size_t k = 0; k < gen.size(); ++k) {
                server_slot & slot = *gen[k];
                try {
                    if (call != FNFL_OK || st[k] != FNFL_OK) {
                        engine_failed(slot, call != FNFL_OK ? call : st[k], call != FNFL_OK ? "step_joint" : why[k]);
                    } else {
                        apply_step(slot, res[k]);
                    }
                    tu_stepped += (n > 0 ? "," : "") + std::to_string(slot.id);
                    ++n;
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
            gen.clear();
        }
        for (server_slot * sp : gen) {
            server_slot & slot = *sp;
            try {
                metrics_on_step();
                step_slot(slot);
                tu_stepped += (n > 0 ? "," : "") + std::to_string(slot.id);
                ++n;
            } catch (const std::exception & e) {
                SLT_ERR(slot, "got exception: %s\n", e.what());
                send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot.release();
            }
        }
        for (auto & j : tu_job) {
            if (j.active) {
                j.n_rounds_pending += n;
            }
        }
    }

    // (ticket TU1) a job (one turn: the reader's next chunk) begins on slot k's lane and runs its first slice;
    // (ticket TU2) the turn's order counter is taken when its rows begin
    void tu_start(server_slot & slot, int k) {
        tu_job_t & j = tu_job[k];
        j = tu_job_t();
        j.active = true;
        j.slot   = &slot;
        fnfl_read_report r;
        fnfl_read_info(engine, slot.id, r);
        j.groups_at_start = r.groups_done;
        j.units_at_start      = r.here.units;
        j.chunk           = r.chunk;
        j.rows            = r.next_rows;
        slot.tu_last_read_seq = ++tu_read_seq;
        tu_slice(k);
    }

    // one slice of job k: groups while the slice's time so far plus the next step's predicted time stays within it
    // (TU3's one-sync loop: a step's groups synchronize once at its end), at least one group
    void tu_slice(int k) {
        tu_job_t & j = tu_job[k];
        server_slot & slot = *j.slot;
        const bool peer = tu_peer(&slot);
        // FMU1: the presence rule (resident TP): writers beside a reader one step a slice, its units under the read
        // budget (FMU2's reader rule, MUP2); MU1's shared slices otherwise. FMU2's correction: a lone reader runs main's
        // geometry, one step a call, so an arrival waits one step, not the chunk (FMU1's lone chunk was one step)
        const tu_mode mode = tu_resident ? tu_slot_mode(slot) : tu_mode::shared;
        const fnfl_read_mode rmode = mode == tu_mode::writers ? FNFL_READ_WRITERS : FNFL_READ_SHARED;
        const double budget = tu_mode_budget(mode, tu_policy.slice_ms);
        double  t_slice      = 0.0;
        int32_t n_run        = 0;
        int64_t n_groups_run = 0;
        fnfl_read_status ret = FNFL_READ_YIELDED;
        while (true) {
            // FMU2's reader rule: beside writers, one step a slice (its units under the budget, MUP2)
            const int32_t n_groups = mode == tu_mode::writers ? (n_run > 0 ? 0 : 1) :
                                                                tu_next_groups(budget, t_slice, j.last_group_ms, n_run);
            if (n_groups < 1) {
                break;
            }
            fnfl_read_report before;
            fnfl_read_info(engine, slot.id, before);
            if (before.groups_done > j.groups_at_start) {
                j.peer_rounds += j.n_rounds_pending;
            }
            j.n_rounds_pending = 0;
            const int64_t t0 = ggml_time_us();
            // APF1: beside writers one step of units under this box's writer-pause deadline (the follower budgets the
            // back by its own deadline under the same P)
            queue_tasks.yield_to_queue([&]() {
                ret = mode == tu_mode::writers ? fnfl_read_step_paced(engine, slot.id) :
                                                 fnfl_read_step(engine, slot.id, n_groups, rmode);
            });
            const double     dt = (ggml_time_us() - t0) / 1000.0;
            fnfl_read_report after;
            fnfl_read_info(engine, slot.id, after);
            const int64_t ran = std::max<int64_t>(0, after.groups_done - before.groups_done);
            if (j.lane < 0) {
                j.lane = before.in_chunk ? before.lane : after.lane;
            }
            t_slice += dt;
            n_run++;
            n_groups_run += ran;
            j.steps++;
            j.service_ms += dt;
            j.last_group_ms = ret == FNFL_READ_YIELDED && ran > 0 ? dt / ran : -1.0;
            if (ret != FNFL_READ_YIELDED || mode == tu_mode::lone) {
                break;
            }
        }
        j.longest_slice_ms = std::max(j.longest_slice_ms, t_slice);
        if (peer && n_run == 1 && n_groups_run == 1 && t_slice > budget && !j.overshoot_logged) {
            j.overshoot_logged = true;
            LOG_WRN("TU job: slot %d, a group of %.1f ms overshoots the %d ms slice\n", slot.id, t_slice, tu_policy.slice_ms);
        }
        switch (ret) {
            case FNFL_READ_YIELDED:
                break;
            case FNFL_READ_CHUNK_DONE:
                {
                    // BG1: the prompt's progress at the chunk's end (where the read started, what the slot holds)
                    fnfl_read_report r;
                    if (slot.task->params.stream && slot.task->params.return_progress && fnfl_read_info(engine, slot.id, r)) {
                        send_progress(slot, r.from, r.committed);
                    }
                    tu_turn_end(k, "chunk");
                } break;
            case FNFL_READ_DONE:
                tu_turn_end(k, "read");
                // PRD1 item 14: a cancel the client asked for during the read is honoured at its end too
                if (tu_read_end(tu_read_out::done, slot.tu_cancel) == tu_end::generate) {
                    if (!pc_tu_phase_done(slot)) { // PCK1: a phase short of the prompt continues after its checkpoint
                        tu_finish(slot);
                    }
                } else {
                    tu_cancelled(slot);
                }
                break;
            case FNFL_READ_FRONT_DONE:
                // PRD1 item 9: the front is free: the job ends and the next reader starts; the slot is polled
                tu_turn_end(k, "front done");
                slot.tu_finishing = true;
                break;
            case FNFL_READ_CANCELLED:
                {
                    tu_turn_end(k, "cancelled");
                    if (slot.pc_retarget && !slot.tu_cancel) {
                        pc_tu_resume(slot); // PCK1: stopped for a coalesced arrival's shared prefix, not by the client
                        break;
                    }
                    LOG_WRN("TU job: slot %d cancelled at its chunk's end\n", slot.id);
                    tu_cancelled(slot);
                } break;
            default:
                {
                    tu_turn_end(k, "failed");
                    SLT_ERR(slot, "%s", "two-user scheduling: a step of the read job failed\n");
                    engine_failed(slot, FNFL_ERROR);
                } break;
        }
    }

    // FMU1: the presence rule for slot's read step: the generating slots, and the other slots reading or admitted
    tu_mode tu_slot_mode(const server_slot & reader) const {
        int32_t n_writers = 0, n_readers = 0;
        for (const auto & slot : slots) {
            if (&slot == &reader) {
                continue;
            }
            n_writers += slot.state == SLOT_STATE_GENERATING ? 1 : 0;
            n_readers +=
                ((slot.state == SLOT_STATE_STARTED && !slot.tu_kv_wait) || slot.state == SLOT_STATE_PROCESSING_PROMPT) && !slot.tu_finishing ?
                    1 :
                    0;
        }
        return tu_presence(n_writers, n_readers);
    }

    // FMU1 (P): the reader whose turn follows the main lane's current one (in progress, or the pick's about to start)
    // has its next chunk staged ahead while the turn and the writers' rounds run
    void tu_prefetch() {
        server_slot * now = tu_job[0].active                                                       ? tu_job[0].slot
                            : tu_pick != nullptr && tu_pick->state == SLOT_STATE_PROCESSING_PROMPT ? tu_pick
                                                                                                   : nullptr;
        const int next = tu_follow(tu_readers, now != nullptr ? now->id : -1, tu_policy.fast_limit);
        if (!fnfl_read_prefetch(engine, now != nullptr ? now->id : -1, next)) {
            SRV_WRN("FNFL read prefetch failed: %s\n", fnfl_last_error(engine).c_str());
        }
    }

    // MUP2 piece 4: a box's units account (writers mode) for the TU lines: units in steps (most a step), piece rows,
    // the mean known budget B and P, the budgets zero and unknown, the engine's service, the units run with no writer
    // step pending. APF1: the box's pacing over the read: the writers' completion gaps (longest, over P with each
    // overrun's reason, their excess over P), separate from the client's streamed-token gaps
    static std::string tu_units_str(const char * box, const fnfl_read_units & u) {
        if (u.units <= 0) {
            return "";
        }
        char b[720];
        snprintf(b, sizeof b,
                 "; %s units %lld in %d steps (%.1f a step, most %d), pieces %d..%d rows, B ms %.1f, P ms %d, "
                 "budgets zero %d unknown %d, service ms %.1f, floor %d units %.1f ms, budget misses %d%s; %s pacing: "
                 "decisions %lld (known %lld, zero %lld, unknown %lld), writer completions %lld, gaps %lld, longest "
                 "gap ms %.1f, over P %lld (no read here %lld, budgeted %lld, minimum unit %lld, small read %lld, idle "
                 "drain %lld), excess ms %.1f",
                 box, (long long) u.units, u.steps, u.steps > 0 ? double(u.units) / u.steps : 0.0, u.most, u.piece_min,
                 u.piece_max, u.budget_ms, u.pause_ms, u.budget_zero, u.budget_unknown, u.service_ms, u.floor_units,
                 u.floor_ms, u.budget_misses, u.below_floor ? ", pieces at the floor above B" : "", box,
                 (long long) u.pace_steps, (long long) u.pace_known, (long long) u.pace_zero,
                 (long long) u.pace_unknown, (long long) u.completions, (long long) u.gaps, u.longest_gap_ms,
                 (long long) u.over, (long long) u.over_none, (long long) u.over_budgeted, (long long) u.over_minimum,
                 (long long) u.over_small, (long long) u.over_idle, u.over_ms);
        return b;
    }

    // the turn's line (the job's identity, chunk, groups or units, peer rounds, service and longest slice), and the
    // job's end. PRD1 item 13: a turn that ran units (writers mode, MUP2) names them as units, this box's
    void tu_turn_end(int k, const char * how) {
        tu_job_t & j = tu_job[k];
        fnfl_read_report r;
        fnfl_read_info(engine, j.slot->id, r);
        char          work[64];
        const int64_t units = r.here.units - j.units_at_start;
        if (units > 0) {
            snprintf(work, sizeof work, "units %lld", (long long) units);
        } else {
            snprintf(work, sizeof work, "groups %lld of %d layers", (long long) (r.groups_done - j.groups_at_start),
                     r.layers);
        }
        LOG_WRN(
            "TU job: slot %d, task %d, %s: chunk %d (%d rows), lane %d, %s, peer rounds %d, "
            "steps %d, service ms %.1f, longest slice ms %.1f (slice %d ms); read %d of %d tokens committed%s%s\n",
            j.slot->id, j.slot->task ? j.slot->task->id : -1, how, j.chunk, j.rows, j.lane, work, j.peer_rounds,
            j.steps, j.service_ms, j.longest_slice_ms, tu_policy.slice_ms, r.committed, r.total,
            tu_units_str("front", r.here).c_str(), tu_units_str("back", r.back).c_str());
        j.active = false;
        j.slot   = nullptr;
    }

    // the read is done: start_prompt's second half (the slot's tokens, stats, the last progress event), then generating
    void tu_finish(server_slot & slot) {
        {
            // MUP2 piece 4: the read's line: its wall time, the engine's service (FNFL read job, not the TU turns' sum)
            // and each box's units account
            fnfl_read_report r;
            fnfl_read_info(engine, slot.id, r);
            LOG_WRN(
                "TU read: slot %d, task %d, %d tokens (from %d), wall ms %.1f, engine service ms %.1f, writer pause "
                "%d ms%s%s\n",
                slot.id, slot.task ? slot.task->id : -1, r.total - r.from, r.from,
                (ggml_time_us() - slot.tu_t_start) / 1000.0, r.service_ms, tu_policy.writer_pause_ms,
                tu_units_str("front", r.here).c_str(), tu_units_str("back", r.back).c_str());
        }
        const llama_tokens & all = slot.task->tokens.get_tokens();
        int32_t n_new = slot.tu_n_new;
        if (slot.tu_n_processed != n_new) {
            slot.stats.n_prompt_cached = slot.task->n_tokens() - slot.tu_n_processed;
            n_new = slot.tu_n_processed;
        }
        metrics.add_prompt_cached(slot.stats.n_prompt_cached);
        slot.prompt.tokens.insert(llama_tokens(all.begin() + slot.tu_n_past, all.end()));
        if (!fnfl_check_state(slot, "prefill")) {
            send_error(slot, "FNFL state check: mismatch after prefill", ERROR_TYPE_SERVER);
            prompt_clear(slot);
            slot.release();
            return;
        }
        slot.stats.n_prompt_processed = n_new;
        slot.stats.update_prompt_last();
        metrics.add_prompt(n_new, ggml_time_us() - slot.tu_t_start);
        if (slot.task->params.stream && slot.task->params.return_progress) {
            send_partial_response(slot, {}, true);
        }
        finish_prompt(slot);
    }

    // BG1: the client left during the read: the slot keeps the prompt's tokens the engine kept
    void tu_cancelled(server_slot & slot) {
        const llama_tokens & all = slot.task->tokens.get_tokens();
        const int32_t kept = std::min(fnfl_slot_held(engine, slot.id), slot.task->n_tokens());
        if (kept <= slot.tu_n_past) {
            prompt_keep_first(slot, kept);
        } else {
            slot.prompt.tokens.insert(llama_tokens(all.begin() + slot.tu_n_past, all.begin() + kept));
        }
        SLT_INF(slot, "prefill cancelled by the client; the slot keeps %d of the prompt's %d tokens\n", kept,
                slot.task->n_tokens());
        slot.sampled = LLAMA_TOKEN_NULL;
        slot.release();
    }

    // (ticket TU2) another reader is to be served next while job 0's chunk is suspended: its next chunk in the
    // other-reader lane when it fits (else it waits for job 0's turn to end: the lane holds chunks of at most
    // fnfl_lane_rows(1) rows, and FNFL's chunk partition is the read's numerics)
    bool tu_other_fits(server_slot & slot) {
        if (slot.state == SLOT_STATE_STARTED) {
            return false; // begun by tu_admit first
        }
        fnfl_read_report r;
        if (!fnfl_read_info(engine, slot.id, r) || !r.live || r.in_chunk) {
            return false;
        }
        const bool fits = r.next_rows <= fnfl_lane_rows(engine, 1) && fnfl_lane_owner(engine, 1) < 0;
        static int last_logged = -1;
        if (!fits && last_logged != slot.task->id) {
            last_logged = slot.task->id;
            LOG_WRN("TU pick: slot %d's next chunk (%d rows) exceeds the other-reader lane (%d rows): it waits for slot %d's "
                    "turn to end\n", slot.id, r.next_rows, fnfl_lane_rows(engine, 1), tu_job[0].slot ? tu_job[0].slot->id : -1);
        }
        return fits;
    }

    // (tickets TU1, TU2, TU6) one iteration: begin the started reads; order the readers; then a nested job's slice
    // (decode first), or the live job's slice or another reader's chunk out of turn (decode first), or the decode
    // steps and the pick's next turn. Returns to the queue loop between slices, so new and cancelled requests are seen
    // one line an iteration while a reader's chunk and at least one writer share it (the writers' service between
    // a job's slices); none for a lone reader or lone writers
    int64_t tu_iter = 0;
    void tu_iter_line(int k) {
        if (tu_stepped.empty()) {
            return;
        }
        const tu_job_t & j = tu_job[k];
        // APF1: this box's last read-step decision: P, the budget (known or unknown, and why), the constraining group,
        // its phase, and its inputs (C as the time since it, F and B; -1 unknown); a projected input is marked
        char             pace[256] = "";
        fnfl_pace_report pr;
        if (fnfl_pace_last(engine, pr)) {
            snprintf(
                pace, sizeof pace,
                "; the last read step's pace: P %d ms, budget %s %.1f ms (slack %.1f), group %d %s%s, since C %.1f ms, "
                "F %.1f, B %.1f%s%s",
                pr.pause_ms, pr.known ? "known" : "unknown", pr.budget_ms, pr.slack_ms, pr.group, pr.phase,
                pr.projected ? " (projected)" : "", pr.since_c_ms, pr.f_ms, pr.b_ms, pr.known ? "" : ": ", pr.why);
        }
        LOG_INF("TU iteration %lld: t_us=%" PRId64 " writers stepped [%s]; then job %d (slot %d, %s)%s\n",
                (long long) ++tu_iter, ggml_time_us(), tu_stepped.c_str(), k, j.slot ? j.slot->id : -1,
                j.active ? "slice" : "turn ended", pace);
    }

    // PRD1 item 9: each finishing slot whose back halves have all answered ends now (no wait): generating, or
    // released at a cancel the client asked for meanwhile, or failed. Its TU read line is written at that end
    void tu_poll_finishing() {
        for (auto & slot : slots) {
            if (slot.state != SLOT_STATE_PROCESSING_PROMPT || !slot.tu_finishing || !fnfl_read_ready(engine, slot.id)) {
                continue;
            }
            const fnfl_read_status st = fnfl_read_poll(engine, slot.id);
            if (st == FNFL_READ_FRONT_DONE) {
                continue;
            }
            slot.tu_finishing     = false;
            const tu_read_out out = st == FNFL_READ_DONE      ? tu_read_out::done :
                                    st == FNFL_READ_CANCELLED ? tu_read_out::cancelled :
                                                                tu_read_out::failed;
            switch (tu_read_end(out, slot.tu_cancel)) {
                case tu_end::generate:
                    tu_finish(slot);
                    break;
                case tu_end::release:
                    tu_cancelled(slot);  // PRD1 item 14: no generated token; the slot keeps the prompt it read
                    break;
                case tu_end::fail:
                    SLT_ERR(slot, "%s", "two-user scheduling: the read's back half failed\n");
                    engine_failed(slot, FNFL_ERROR);
                    break;
            }
        }
    }

    void tu_update() {
        tu_timed(tp_cancel, [&]() { tu_poll_finishing(); });
        // FMU1 (resident TP): who has model work this iteration (PRD1 item 9: a finishing slot has none on the front)
        int32_t n_writers = 0, n_reading = 0, n_started = 0;
        server_slot * writer = nullptr;
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_GENERATING) {
                ++n_writers;
                writer = &slot;
            }
            n_reading += slot.state == SLOT_STATE_PROCESSING_PROMPT && !slot.tu_finishing ? 1 : 0;
            if (slot.state == SLOT_STATE_STARTED) {
                if (!slot.tu_kv_wait || tu_kv_check_slot(slot).decision != tu_kv_decision::wait) {
                    ++n_started;
                }
            }
        }
        if (tu_resident && tu_lone_writer(n_writers, n_reading + n_started, tu_job[0].active || tu_job[1].active)) {
            // a lone writer: the one-slot loop's body (I2)
            try {
                metrics_on_step();
                tu_timed(tp_writers, [&]() { step_slot(*writer); });
                tu_stepped = std::to_string(writer->id);
            } catch (const std::exception & e) {
                SLT_ERR(*writer, "got exception: %s\n", e.what());
                send_error(*writer, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                writer->release();
            }
            return;
        }
        // admissions: FMU1, one an iteration while other slots have model work, and with writers present their
        // rounds follow it before any slice (an admission's truncate, restore and page mapping are a slice's work)
        const bool busy = n_writers > 0 || n_reading > 0;
        int32_t n_admitted = 0;
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_STARTED) {
                if (tu_resident && !tu_admit_more(busy, n_admitted)) {
                    break;
                }
                tu_admit_res res = tu_admit_res::finished;
                tu_timed(tp_admit, [&]() { res = tu_admit(slot); });
                if (res == tu_admit_res::admitted) {
                    ++n_admitted;
                }
            }
        }
        // a cancelled read with no chunk in progress stops now (BG1: no chunk started for it)
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT && (slot.tu_cancel || slot.pc_retarget) && !slot.tu_finishing &&
                !(tu_job[0].active && tu_job[0].slot == &slot) && !(tu_job[1].active && tu_job[1].slot == &slot)) {
                fnfl_read_report r;
                if (fnfl_read_info(engine, slot.id, r) && !r.in_chunk && (slot.tu_cancel || r.cancel)) {
                    fnfl_read_status st = FNFL_READ_ERROR;
                    tu_timed(tp_cancel, [&]() { st = fnfl_read_step(engine, slot.id, 1); });
                    if (st == FNFL_READ_CANCELLED && slot.pc_retarget && !slot.tu_cancel) {
                        pc_tu_resume(slot); // PCK1: stopped for a coalesced arrival's shared prefix
                    } else if (st == FNFL_READ_CANCELLED) {
                        tu_cancelled(slot);
                    } else if (st == FNFL_READ_FRONT_DONE) {
                        slot.tu_finishing =
                            true;  // PRD1 items 9 and 14: the back's halves out: tu_poll_finishing ends it
                    } else if (st == FNFL_READ_ERROR) {
                        engine_failed(slot, FNFL_ERROR);
                    }
                }
            }
        }
        tu_timed(tp_order, [&]() { tu_order(); });
        if (tu_resident) {
            tu_timed(tp_prefetch, [&]() { tu_prefetch(); });
            if (busy && n_admitted > 0 && n_writers > 0) {
                tu_timed(tp_writers, [&]() { tu_decode(); });
                return;
            }
        }
        if (tu_job[1].active) {
            tu_timed(tp_writers, [&]() { tu_decode(); });
            tu_iter_line(1);
            tu_timed(tp_slice, [&]() { tu_slice(1); });
            return;
        }
        if (tu_job[0].active) {
            tu_timed(tp_writers, [&]() { tu_decode(); });
            if (!tu_job[0].active) {
                return;
            }
            if (tu_pick != nullptr && tu_pick != tu_job[0].slot && tu_other_fits(*tu_pick)) {
                tu_iter_line(0);
                tu_timed(tp_slice, [&]() { tu_start(*tu_pick, 1); });
                return;
            }
            tu_iter_line(0);
            tu_timed(tp_slice, [&]() { tu_slice(0); });
            return;
        }
        tu_timed(tp_writers, [&]() { tu_decode(); });
        if (tu_pick != nullptr && tu_pick->state == SLOT_STATE_PROCESSING_PROMPT) {
            tu_timed(tp_slice, [&]() { tu_start(*tu_pick, 0); });
        }
    }

    // SSF1: a turn's parts for the slow-turn line (seconds), reset each turn
    enum { tp_admit, tp_cancel, tp_order, tp_prefetch, tp_writers, tp_slice, tp_n };

    double  tu_part[tp_n]    = {};
    int64_t t_turn_end_us    = 0;  // the previous turn's end
    bool    turn_had_writers = false;

    template <class F> void tu_timed(int part, F && f) {
        const int64_t t0 = ggml_time_us();
        f();
        tu_part[part] += (ggml_time_us() - t0) / 1e6;
    }

    // one turn of the server loop, with the slow-wait trace's gate (the generating slots) and its slow-turn line: a
    // turn plus the queue's time before it of slow::threshold_s (0.5 s) or more while writers generate
    void update_slots() {
        const int64_t t0      = ggml_time_us();
        uint64_t      writers = 0;
        for (const auto & slot : slots) {
            if (slot.state == SLOT_STATE_GENERATING && slot.id >= 0 && slot.id < 64) {
                writers |= uint64_t(1) << slot.id;
            }
        }
        fnfl_trace_writers(writers);
        for (double & p : tu_part) {
            p = 0.0;
        }
        tu_stepped.clear();
        update_slots_turn();
        const int64_t t1          = ggml_time_us();
        const double  queue_s     = t_turn_end_us > 0 ? (t0 - t_turn_end_us) / 1e6 : 0.0;
        const double  turn_s      = (t1 - t0) / 1e6;
        // a writer held up: generating before and after the turn (the last writer's own end beside a read is not one)
        uint64_t      writers_end = 0;
        for (const auto & slot : slots) {
            if (slot.state == SLOT_STATE_GENERATING && slot.id >= 0 && slot.id < 64) {
                writers_end |= uint64_t(1) << slot.id;
            }
        }
        if (turn_had_writers && (writers & writers_end) != 0 && queue_s + turn_s >= 0.5) {
            double parts = 0.0;
            for (const double p : tu_part) {
                parts += p;
            }
            const tu_job_t & j0 = tu_job[0];
            const tu_job_t & j1 = tu_job[1];
            LOG_WRN(
                "FNFL slow: leader turn %.3f s, queue before it %.3f s: admissions %.3f s, read cancels %.3f s, "
                "order %.3f s, prefetch %.3f s, writers %.3f s [%s], read slice %.3f s (jobs: slot %d, slot %d), "
                "other %.3f s; t_us=%" PRId64 "\n",
                turn_s, queue_s, tu_part[tp_admit], tu_part[tp_cancel], tu_part[tp_order], tu_part[tp_prefetch],
                tu_part[tp_writers], tu_stepped.c_str(), tu_part[tp_slice], j0.slot ? j0.slot->id : -1,
                j1.slot ? j1.slot->id : -1, turn_s - parts, t1);
        }
        t_turn_end_us    = t1;
        turn_had_writers = writers_end != 0;
        // the loop's task wait follows this turn
        queue_tasks.slots_processing.store(
            std::any_of(slots.begin(), slots.end(), [](const server_slot & s) { return s.is_processing(); }),
            std::memory_order_relaxed);
    }

    void update_slots_turn() {
        fnfl_range_scope nvtx_turn("server.update_slots"); // TTTS7: the shell's turn in an nsys capture
        // PCK1: held tasks whose shared read has resolved (or ended, or passed the cap) go back to the queue first
        pc_poll_holds();
        // check if all slots are idle
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing()) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");
                return; // skip further processing
            }

            SRV_DBG("%s", "posting NEXT_RESPONSE\n");

            // FBH1 B2: the turn's own wake-up has no result and is never cancelled, so it takes no new id (a finishing
            // slot's poll posts one a turn, hundreds of thousands a second, which ran the counter out)
            server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
            task.id = server_queue::id_no_result;
            queue_tasks.post(std::move(task));
        }

        // (MU1) more than one slot: two-user scheduling (the one-slot loop below is unchanged)
        if (tu_engaged) {
            tu_update();
            return;
        }

        for (auto & slot : slots) {
            try {
                if (slot.state == SLOT_STATE_STARTED) {
                    start_prompt(slot);
                } else if (slot.state == SLOT_STATE_GENERATING) {
                    metrics_on_step();
                    step_slot(slot);
                }
            } catch (const std::exception & e) {
                SLT_ERR(slot, "got exception: %s\n", e.what());
                send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    // context size of a single slot: the engine's, capped by --kv-unified-per-slot
    int n_ctx_slot() const {
        return n_ctx_slot_val;
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    void metrics_on_step() {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;
        if (!slot.n_accepted_per_pos.empty()) {
            if (metrics.n_accepted_per_pos.size() < slot.n_accepted_per_pos.size()) {
                metrics.n_accepted_per_pos.resize(slot.n_accepted_per_pos.size(), 0);
            }
            for (size_t i = 0; i < slot.n_accepted_per_pos.size(); ++i) {
                metrics.n_accepted_per_pos[i] += slot.n_accepted_per_pos[i];
            }
        }
        for (int i = 1; i <= 15; ++i) {
            metrics.fnfl_adaptive_d_hist[i] += slot.adaptive_d_hist[i];
        }
        metrics.fnfl_adaptive_changes += slot.adaptive_changes;
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->vocab, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->vocab, eos_id, true) : "";

    const auto & mm = impl->model_meta;

    return server_context_meta {
        /* build_info             */ std::string(llama_build_info()),
        /* model_name             */ impl->model_name,
        /* model_aliases          */ impl->model_aliases,
        /* model_tags             */ impl->model_tags,
        /* model_path             */ impl->params_base.model.path,
        /* json_ui_settings       */ impl->json_ui_settings,
        /* slot_n_ctx             */ impl->n_ctx_slot(),

        /* chat_params            */ impl->chat_params,
        /* chat_template_caps     */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str          */ bos_token_str,
        /* eos_token_str          */ eos_token_str,
        /* fim_pre_token          */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token          */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token          */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token          */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token          */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token          */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog         */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type       */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens   */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train      */ mm.n_ctx_train,
        /* model_n_embd_inp       */ mm.n_embd,
        /* model_n_params         */ mm.n_params,
        /* model_size             */ mm.size,
        /* model_ftype            */ mm.format_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(const server_http_req & req,
                                                                             server_task_type        type,
                                                                             const json &            data,
                                                                             task_response_type      res_type,
                                                                             std::vector<raw_buffer> files) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;
        // VIS1 Stage B: the chat's images prepared by the engine (decode, resize, cut; the request limits), then the
        // prompt tokenized as the reference engine does, each image a run of image tokens
        std::vector<std::pair<int64_t, std::shared_ptr<fnfl_image>>> images;
        if (!files.empty()) {
            if (!prompt.is_string()) {
                throw std::invalid_argument("images need a chat prompt");
            }
            std::vector<std::pair<int32_t, int32_t>> grids;
            for (size_t i = 0; i < files.size(); ++i) {
                fnfl_image_info info;
                std::string     err;
                fnfl_image * im = fnfl_engine_image_prepare(ctx_server.get_engine(), files[i].data(), files[i].size(), fnfl_image_limits(), info, err);
                if (im == nullptr) {
                    throw std::invalid_argument("image " + std::to_string(i + 1) + ": " + err);
                }
                images.emplace_back(0, std::shared_ptr<fnfl_image>(im, fnfl_image_free));
                grids.emplace_back(info.nx, info.ny);
            }
            files.clear();
            std::vector<int64_t> cells;
            inputs.emplace_back(
                tokenize_with_images(ctx_server.vocab, prompt.get<std::string>(), grids,
                                     fnfl_engine_image_token(ctx_server.get_engine()), cells,
                                     fnfl_engine_image_start_tag(ctx_server.get_engine()),
                                     fnfl_engine_image_end_tag(ctx_server.get_engine())));
            for (size_t i = 0; i < images.size(); ++i) {
                images[i].first = cells[i];
            }
        } else {
            inputs = tokenize_input_prompts(ctx_server.vocab, prompt, true, true);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        // message delimiters for checkpointing
        json delims = json_value(data, "message_delimiters", json::array());
        auto delimiters = common_chat_msg_delimiters_parse(delims);
        delimiters.tokenize(ctx_server.vocab);

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.images = images;  // VIS1 Stage B (one prompt when it has images)
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.params.message_spans = task.tokens.find_message_spans(delimiters);

            // SSF1: a slot that does not exist is refused here; the lookup's null would fall through to any free slot
            const int64_t id_slot = json_value(data, "id_slot", int64_t(-1));
            if (!slot_id_valid(id_slot, params.n_parallel, true)) {
                throw std::invalid_argument("Invalid slot ID");
            }
            task.id_slot      = static_cast<int>(id_slot);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks));
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }
                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

void server_print_fnfl_build(FILE * out) {
    fprintf(out, "fnfl: commit %s\n", fnfl_build_commit());
    fflush(out);
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping,
                          const json & tu = json::object()) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.chat_params.allow_image},
            {"video",  false},
            {"audio",  false},
        } },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
        { "tu",                          tu }, // (ticket TU2; MU1) two-user scheduling, the effective values
    };
    props["prompt_graphs"] = fnfl_prompt_graphs();  // APF2: the prompt path's unit graphs switch
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        std::string id_slot_str = req.get_param("id_slot");

        // SSF1: the whole string, in range (stoi took a numeric prefix, so "3abc" erased slot 3)
        int32_t id_slot = -1;
        if (!slot_id_parse(id_slot_str, params.n_parallel, id_slot)) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save" || action == "restore") {
            res->error(format_error_response("slot " + action + " is not supported by FNFL", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false, ctx_server.tu_props_json()));
        }
        return res;
    };

    this->post_props = [this](const server_http_req & req) {
        auto res = create_response();
        json body;
        try {
            body = req.body.empty() ? json::object() : json::parse(req.body);
        } catch (const std::exception & e) {
            res->error(format_error_response(std::string("invalid JSON: ") + e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        // APF2: a body of {"prompt_graphs": true|false} alone is taken without --props (the production launch has none):
        // it changes no output, only whether the prompt path's units replay as graphs or run eagerly
        const bool graphs_only = body.is_object() && body.size() == 1 && body.contains("prompt_graphs");
        if (!params.endpoint_props && !graphs_only) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        // (ticket TU2; MU1) two-user scheduling: {"tu": {"slice_ms": 10..10000, "group": layers}}. Validated here, and a
        // rejected request changes nothing; the owner thread applies it between steps and answers with the effective
        // values. FNFL's TU is engaged whenever the server has more than one slot, and TU6's fix and fair_read are its
        // permanent behavior: every other tu. field is rejected
        // APF2: {"prompt_graphs": true|false}, the prompt path's unit graphs (fnfl_set_prompt_graphs: process-wide, on
        // the split the back follows at its next read). Applied at once: a chunk begun after it takes the switch
        if (body.is_object() && body.contains("prompt_graphs")) {
            const json & pg = body.at("prompt_graphs");
            if (!pg.is_boolean()) {
                res->error(format_error_response("prompt_graphs must be true or false", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            fnfl_set_prompt_graphs(pg.get<bool>());
            LOG_WRN("prompt graphs %s (POST /props)\n", pg.get<bool>() ? "on" : "off");
            if (!body.contains("tu")) {
                res->ok({
                    { "success",       true                 },
                    { "prompt_graphs", fnfl_prompt_graphs() }
                });
                return res;
            }
        }
        if (body.is_object() && body.contains("tu")) {
            const json & tu = body.at("tu");
            server_task task(SERVER_TASK_TYPE_TU_POLICY);
            std::string err;
            if (!tu.is_object()) {
                err = "\"tu\" must be an object";
            }
            for (auto it = tu.begin(); err.empty() && it != tu.end(); ++it) {
                const std::string & key = it.key();
                const json & v = it.value();
                if (key == "slice_ms") {
                    if (!v.is_number_integer() || v.get<int64_t>() < 10 || v.get<int64_t>() > 10000) {
                        err = "tu.slice_ms must be an integer from 10 to 10000";
                    } else {
                        task.tu_set.slice_ms = v.get<int32_t>();
                    }
                } else if (key == "group") {
                    if (!v.is_number_integer() || v.get<int64_t>() < 1) {
                        err = "tu.group must be a positive integer (layers per group)";
                    } else {
                        task.tu_set.group = (int32_t) std::min<int64_t>(v.get<int64_t>(), INT32_MAX);
                    }
                } else if (key == "writer_pause_ms") {
                    // APF1: the writers' pause target beside any read, an integer from 10 to 1,000 ms (a rejected
                    // request changes nothing: the valid P stays)
                    tu_pause_parse(v, task.tu_set.writer_pause_ms, err);
                } else if (key == "enabled" || key == "fix" || key == "fair_read") {
                    err = "tu." + key + " is not a setting on FNFL: two-user scheduling is engaged with more than one "
                          "slot, and TU6's fix and fair read are its permanent behavior";
                } else if (key == "force" || key == "diag" || key == "peer_rows" || key == "version") {
                    err = "tu." + key + " is not a setting on FNFL";
                } else {
                    err = "unknown field tu." + key;
                }
            }
            if (!err.empty()) {
                res->error(format_error_response(err, ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            auto & rd = res->rd;
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
            auto result = rd.next(req.should_stop);
            if (!result) {
                GGML_ASSERT(req.should_stop());
                return res;
            }
            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }
            res->ok(result->to_json());
            return res;
        }

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, prompt, false, true);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        json body = json::parse(req.body);
        std::vector<raw_buffer> files;  // VIS1 Stage B
        json                    body_parsed = oaicompat_chat_params_parse(body, meta->chat_params, &files);
        return handle_completions_impl(req, SERVER_TASK_TYPE_COMPLETION, body_parsed, TASK_RESPONSE_TYPE_OAI_CHAT,
                                       std::move(files));
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(ctx_server.vocab, req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        std::vector<raw_buffer> files;  // VIS1 Stage B
        json                    body_parsed = oaicompat_chat_params_parse(body, meta->chat_params, &files);
        return handle_completions_impl(req, SERVER_TASK_TYPE_COMPLETION, body_parsed, TASK_RESPONSE_TYPE_OAI_RESP,
                                       std::move(files));
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(ctx_server.vocab, req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        std::vector<raw_buffer> files;  // VIS1 Stage B
        json                    body_parsed = oaicompat_chat_params_parse(body, meta->chat_params, &files);
        return handle_completions_impl(req, SERVER_TASK_TYPE_COMPLETION, body_parsed, TASK_RESPONSE_TYPE_ANTHROPIC,
                                       std::move(files));
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(ctx_server.vocab, req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        json body = json::parse(req.body);
        std::vector<raw_buffer> files;  // VIS1 Stage B: the template shows the media markers
        json                    data = oaicompat_chat_params_parse(body, meta->chat_params, &files);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const llama_vocab * vocab, const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    const size_t n_tokens = tokenize_mixed(vocab, prompt, true, true).size();

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true, ctx_server.tu_props_json());
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
