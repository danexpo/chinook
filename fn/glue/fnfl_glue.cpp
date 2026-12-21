// fnfl.h for the server: checks the GGUF against FNFL's model, loads it on both cards (the loader fnfl-drive uses) and
// drives the runtime's engine (fn/runtime/runtime.h, SV1).

#include "fn/borrowed/gguf_meta.h"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/fnfl.h"
#include "fn/kernels/qsa/qsa.h"
#include "fn/loader/loader.h"
#include "fn/loader/run_load.h"
#include "fn/loader/sha256.h"
#include "fn/kernels/dense/dense_prompt.h"
#include "fn/kernels/experts/experts.h"
#include "fn/kernels/hc/hc.h"
#include "fn/kernels/hc/hc_prompt.h"
#include "fn/model/graph_rec.h"
#include "fn/model/kv_pool.h"
#include "fn/model/model.h"
#include "fn/model/prompt.h"
#include "fn/model/shapes.h"
#include "fn/model/state.h"
#include "fn/qwen35/qwen35.h"
#include "fn/qwen35moe/qwen35moe.h"
#include "fn/gemma4/gemma4.h"
#include "fn/glm4moe/glm4moe.h"
#include "fn/bailingmoe3/bailingmoe3.h"
#include "fn/inkling2/inkling2.h"
#include "fn/muse_glimmer/muse_glimmer.h"
#ifdef FNFL_HAVE_NEMOCHONK
#include "fn/nemochonk/nemochonk_fnfl.h"
#endif
#include "fn/runtime/cartridge_store.h"
#include "fn/runtime/expert_cache.h"
#include "fn/runtime/mem_admission.h"
#include "fn/runtime/nvtx.h"
#include "fn/runtime/ple_host.h"
#include "fn/runtime/runtime.h"
#include "fn/runtime/stage.h"
#include "fn/runtime/state_blob.h"
#include "fn/vision/image.h"
#include "fn/vision/muse_vision.h"
#include "fn/xchg/link.h"
#include "fn/xchg/slow.h"
#include "fn/xchg/xchg.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include <sys/stat.h>

#include "fn/kernels/common/arch_caps.h"

static_assert(sizeof(fnfl_step_result::tokens) / sizeof(int32_t) >= fn::runtime::max_step_tokens,
              "fnfl.h's step result must hold a step");
static_assert(sizeof(fnfl_step_result::think_add) == sizeof(fnfl_step_result::tokens),
              "fnfl.h's step result: a reasoning count a token");
static_assert(sizeof(fnfl_step_result::think_extra) == sizeof(fnfl_step_result::tokens),
              "fnfl.h's step result: an extra reasoning count a token");

namespace {

// the draft subset when the server names none: prefer the bundled repo file (CWD or relative to the binary),
// then fall back to the historical DR1 Stage C path
constexpr const char * bundled_subset = "models/draft-vocab-qwen3.8-flash-next.txt";
constexpr const char * default_subset = "~/src/flashnext/work/DR1/stageC/subset/draft-subset.ids";

std::string resolve_default_subset(bool allow_empty) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path rel(bundled_subset);
    if (fs::is_regular_file(rel, ec)) {
        return fs::weakly_canonical(rel, ec).string();
    }
    // Check relative to the llama-server binary (e.g., build-chinook-hip/bin/llama-server -> ../../models/...)
    const fs::path exe = fs::read_symlink("/proc/self/exe", ec);
    if (!ec && !exe.empty()) {
        fs::path dir = exe.parent_path();
        for (int up = 0; up < 4 && !dir.empty(); ++up) {
            const fs::path cand = dir / rel;
            if (fs::is_regular_file(cand, ec)) {
                return cand.string();
            }
            dir = dir.parent_path();
        }
    }
    return allow_empty ? std::string() : std::string(default_subset);
}

void hash_sampled_bytes(fn::loader::sha256 & h, const uint8_t * data, uint64_t size) {
    h.update(&size, sizeof(size));
    if (data == nullptr || size == 0) {
        return;
    }
    constexpr uint64_t kFullMax = 2ull << 20;
    if (size <= kFullMax) {
        h.update(data, size_t(size));
        return;
    }
    constexpr uint64_t kEdge   = 1ull << 20;
    constexpr uint64_t kSlice  = 4096;
    constexpr int32_t  kSlices = 64;
    h.update(data, size_t(kEdge));
    const uint64_t mid_lo = kEdge;
    const uint64_t mid_hi = size - kEdge;
    if (mid_hi > mid_lo + kSlice) {
        const uint64_t span = mid_hi - mid_lo - kSlice;
        for (int32_t i = 0; i < kSlices; ++i) {
            const uint64_t off = mid_lo + (span * uint64_t(i)) / uint64_t(kSlices - 1);
            h.update(data + off, size_t(kSlice));
        }
    }
    h.update(data + (size - kEdge), size_t(kEdge));
}

void compute_engine_state_fp(fn::model::model & m, const fn::runtime::engine_config & c,
                             const fnfl_load_params & params, uint8_t out[fn::runtime::ctx_fp_bytes]) {
    fn::loader::sha256 h;
    const auto tag = [&](const char * s) { h.update(s, std::strlen(s) + 1); };
    tag("chinook-state-fp-v2");
    const uint32_t blob_ver = fn::runtime::ctx_blob_version;
    h.update(&blob_ver, sizeof(blob_ver));
    tag(fn::arch);
    const int64_t shapes[] = {
        fn::n_layer, fn::n_embd, fn::n_head, fn::n_head_kv,
        fn::n_expert, fn::n_expert_used, fn::n_hc, fn::n_ctx_train,
    };
    h.update(shapes, sizeof(shapes));

    // Build and backend identity
    const char * commit = fnfl_build_commit();
    tag(commit != nullptr ? commit : "unknown");
#ifdef FNFL_HIP
    tag("hip");
#else
    tag("cuda");
#endif
    for (int32_t card = 0; card < 2; ++card) {
        h.update(&m.device[card], sizeof(m.device[card]));
        cudaDeviceProp prop{};
        if (m.device[card] >= 0 && cudaGetDeviceProperties(&prop, m.device[card]) == cudaSuccess) {
            tag(prop.name);
            h.update(&prop.major, sizeof(prop.major));
            h.update(&prop.minor, sizeof(prop.minor));
            h.update(&prop.multiProcessorCount, sizeof(prop.multiProcessorCount));
#ifdef FNFL_HIP
            tag(prop.gcnArchName);
#endif
        }
    }

    // Model source metadata + file content samples + merged LoRA tensors
    const std::string src_fp = fn::loader::source_fingerprint(m);
    h.update(src_fp.data(), src_fp.size());
    const uint64_t n_files = m.files.size();
    h.update(&n_files, sizeof(n_files));
    for (const auto & f : m.files) {
        if (f) {
            hash_sampled_bytes(h, f->data(), f->size());
        }
    }
    const uint64_t n_lora_owned = m.lora_owned.size();
    h.update(&n_lora_owned, sizeof(n_lora_owned));
    for (const auto & buf : m.lora_owned) {
        if (buf) {
            hash_sampled_bytes(h, buf->data(), buf->size());
        }
    }
    if (m.ple_owned.data() != nullptr && m.ple_owned.size() > 0) {
        hash_sampled_bytes(h, m.ple_owned.data(), m.ple_owned.size());
    }

    // Runtime state and numerical execution configuration (hash fields individually; never hash struct padding)
    h.update(&m.n_cells, sizeof(m.n_cells));
    h.update(&m.prompt_chunk_rows, sizeof(m.prompt_chunk_rows));
    const uint8_t flags[] = {
        uint8_t(m.kv_q8 ? 1 : 0),
        uint8_t(m.qsa_cert ? 1 : 0),
        uint8_t(m.skip_draft ? 1 : 0),
        uint8_t(m.single ? 1 : 0),
        uint8_t(m.expert_cache ? 1 : 0),
        uint8_t(m.kv_host ? 1 : 0),
        uint8_t(m.win.head ? 1 : 0),
        uint8_t(m.pool != nullptr ? 1 : 0),
        uint8_t(c.draft.on ? 1 : 0),
        uint8_t(c.hybrid ? 1 : 0),
        uint8_t(params.config.deterministic ? 1 : 0),
    };
    h.update(flags, sizeof(flags));
    h.update(&m.kv_window, sizeof(m.kv_window));
    h.update(&m.win.lo, sizeof(m.win.lo));
    h.update(&m.win.hi, sizeof(m.win.hi));
    tag(m.ple_source_path.c_str());
    h.update(&m.ple_bytes, sizeof(m.ple_bytes));
    tag(m.draft_expert_format != nullptr ? m.draft_expert_format : "");
    tag(c.draft.attention.c_str());
    tag(c.draft.subset.c_str());
    if (c.draft.on && !c.draft.subset.empty()) {
        struct stat ssb {};
        if (::stat(c.draft.subset.c_str(), &ssb) == 0) {
            const int64_t sid[3] = {int64_t(ssb.st_size), int64_t(ssb.st_mtim.tv_sec), int64_t(ssb.st_mtim.tv_nsec)};
            h.update(sid, sizeof(sid));
        }
    }
    tag(c.dflash2_path.c_str());
    tag(params.config.kv_format.c_str());
    h.update(&params.config.route_norm_k, sizeof(params.config.route_norm_k));
    const uint64_t n_settings = params.config.settings.size();
    h.update(&n_settings, sizeof(n_settings));
    for (const auto & kv : params.config.settings) {
        tag(kv.first.c_str());
        tag(kv.second.c_str());
    }

    // Canonical state class/part layout capacities for slot 0
    {
        const fn::model::slot_scope bind(m, 0);
        for (const char * cname : fn::runtime::ctx_class_names()) {
            const fn::model::reserved_class * rc = m.state_class(cname);
            const uint8_t present = rc != nullptr ? 1 : 0;
            h.update(&present, sizeof(present));
            if (rc != nullptr) {
                const uint64_t np = rc->plan.parts.size();
                h.update(&np, sizeof(np));
                for (const auto & pt : rc->plan.parts) {
                    tag(pt.name.c_str());
                    h.update(pt.bytes, sizeof(pt.bytes));
                }
            }
        }
    }

    const fn::loader::digest dig = h.finish();
    std::memcpy(out, dig.data(), fn::runtime::ctx_fp_bytes);
    if (!fn::runtime::ctx_fp_nonzero(out)) {
        out[0] = 1;
    }
}

} // namespace

// TTTS1: the split's leader side: the link, its port, the boundary buffers, the prompt crossing, the leader and its
// pipeline (fn/runtime/stage.h). Declared after rt in fnfl_engine, so it goes first (X-BYE, the link closed)
struct fnfl_split_side {
    fn::xchg::link::link                          link;
    std::unique_ptr<fn::runtime::stage::port>     port;
    fn::runtime::stage::buffers                   buf;
    fn::runtime::stage::crossing                  cross;
    fn::runtime::stage::leader                    lead;
    std::unique_ptr<fn::runtime::stage::pipeline> pipe;

    ~fnfl_split_side() {
        if (pipe != nullptr) {
            pipe->settle_all();
            lead.bye();
        }
        // TTTSBS: the link stops before the members go (every operation ended, the ranges unmapped after the
        // transport's quiescence): the crossing's and the slots' pinned buffers are freed with no operation on them
        link.stop();
    }
};

struct fnfl_engine {
    fn::runtime::engine rt;
    std::unique_ptr<fn::qwen35::engine>      q35;  // general.architecture "qwen35" (fn/qwen35/)
    std::unique_ptr<fn::qwen35moe::engine>   q35m; // general.architecture "qwen35moe" (fn/qwen35moe/)
    std::unique_ptr<fn::gemma4::engine>      g4;   // general.architecture "gemma4" (fn/gemma4/)
    std::unique_ptr<fn::glm4moe::engine>     glm4; // general.architecture "glm4moe" (fn/glm4moe/)
    std::unique_ptr<fn::bailingmoe3::engine> bm3;  // general.architecture "bailingmoe3" (fn/bailingmoe3/)
    std::unique_ptr<fn::inkling2::engine>           ink2; // general.architecture "inkling2" / "inkling2_loop" (fn/inkling2/)
    std::unique_ptr<fn::muse_glimmer::engine>       mg;   // general.architecture "muse-glimmer" (fn/muse_glimmer/)
    std::unique_ptr<fn::vision::muse::host_encoder> mg_vision; // host-CPU ViT-G/14 + LRU cache (0 MiB VRAM)
#ifdef FNFL_HAVE_NEMOCHONK
    std::unique_ptr<fn::nemochonk::engine>          nc;   // general.architecture "nemochonk" (fn/nemochonk/, Volta sm_70)
#endif
    std::unique_ptr<fnfl_split_side> split;

    bool standalone() const {
        return q35 != nullptr || q35m != nullptr || g4 != nullptr || glm4 != nullptr || bm3 != nullptr ||
               ink2 != nullptr || mg != nullptr
#ifdef FNFL_HAVE_NEMOCHONK
               || nc != nullptr
#endif
            ;
    }
    // APF1: the last paced read step's decision (fnfl_pace_last), and when it was taken (the books' clock)
    fn::runtime::pace::decision      last_pace;
    double                           last_pace_t = -1;
    // Chinook admission: the loaded engine's context per slot and slot count (fnfl_model_meta's, kept at load), its
    // name for context_over_budget, and the glue's own last error (a typed refusal or an enriched engine error),
    // preferred by fnfl_last_error until the next request call (prefill, read_begin, set_sampling, step, truncate)
    int32_t                          n_ctx_slot = 0;
    int32_t                          n_slots    = 1;
    std::string                      name;
    std::string                      glue_err;
};

// the glue's last error is the failing call's only: each request call starts without one
static void glue_err_reset(fnfl_engine * engine) {
    if (engine != nullptr) {
        engine->glue_err.clear();
    }
}

static fnfl_status to_status(fn::runtime::run_status s) {
    switch (s) {
        case fn::runtime::run_status::ok:
            return FNFL_OK;
        case fn::runtime::run_status::not_built:
            return FNFL_NOT_BUILT;
        case fn::runtime::run_status::bad_request:
            return FNFL_BAD_REQUEST;
        case fn::runtime::run_status::error:
            return FNFL_ERROR;
        case fn::runtime::run_status::cancelled:
            return FNFL_CANCELLED;
        case fn::runtime::run_status::no_context:
            return FNFL_NO_CONTEXT;
    }
    return FNFL_ERROR;
}

const char * fnfl_status_str(fnfl_status status) {
    switch (status) {
        case FNFL_OK:
            return "ok";
        case FNFL_NOT_BUILT:
            return "FNFL engine not built";
        case FNFL_BAD_REQUEST:
            return "FNFL: invalid request";
        case FNFL_ERROR:
            return "FNFL: engine error";
        case FNFL_CANCELLED:
            return "FNFL: prefill cancelled";
        case FNFL_NO_CONTEXT:
            return "FNFL: no context room (the KV pool or the slot's context)";
    }
    return "FNFL: unknown status";
}

// the file must be the model shapes.h describes; returns an empty string when it is
static std::string check_shapes(const fnfl_gguf_meta & m) {
    struct key {
        const char * name;
        int64_t got;
        int64_t want;
    };
    const key keys[] = {
        {"embedding_length", m.n_embd, fn::n_embd},
        {"context_length", m.n_ctx_train, fn::n_ctx_train},
        {"attention.head_count", m.n_head, fn::n_head},
        {"attention.head_count_kv", m.n_head_kv, fn::n_head_kv},
        {"expert_count", m.n_expert, fn::n_expert},
        {"hyper_connection.count", m.n_hc, fn::n_hc},
    };
    if (m.arch != fn::arch) {
        return "FNFL serves " + std::string(fn::arch) + " only; this GGUF is '" + m.arch + "'";
    }
    if (m.n_layer != fn::n_layer && m.n_layer != fn::n_layer + 1) {
        return std::string("GGUF key ") + fn::arch + ".block_count is " + std::to_string(m.n_layer) +
               ", FNFL is built for " + std::to_string(fn::n_layer) + " (or " + std::to_string(fn::n_layer + 1) + " with MTP)";
    }
    for (const auto & k : keys) {
        if (k.got != k.want) {
            return std::string("GGUF key ") + fn::arch + "." + k.name + " is " + std::to_string(k.got) +
                   ", FNFL is built for " + std::to_string(k.want);
        }
    }
    return std::string();
}

bool fnfl_settings(const fnfl_config & c, fn::settings::values & v, std::string & text, std::string & err) {
    v = fn::settings::values();
    for (const auto & kv : c.settings) {
        const int32_t i = fn::settings::find(kv.first.c_str());
        std::string e;
        if (i < 0 || !fn::settings::parse(i, kv.second, v, e)) {
            err = kv.first + " " + kv.second + ": " + (i < 0 ? "not a setting" : e);
            return false;
        }
    }
    const bool cached = (c.single_card >= 0 && c.single_resident != 1) || c.cached_tp;
    if (cached && fn::experts::max_slots > 64) { // the expert cache's CPU slot mask (experts.h down_args::ext_slots) is 64 bits
        err = "a test-time routed top-k exceeding 64 routing slots (-DFNFL_QWEN4_TOPK) needs a resident mode "
              "(--fnfl-single-resident on, or resident TP): the expert cache's CPU slot mask holds 64 routed slots";
        return false;
    }
    if (!cached && v.any(1)) {
        err = c.single_card >= 0 && c.single_resident == 1
                  ? "an expert cache setting cannot be used with --fnfl-single-resident on (no expert cache); "
                    "drop it or pass --fnfl-single-resident off"
                  : "an expert cache setting needs --fnfl-single-card or --fnfl-cached-tp, a K/V one --fnfl-kv-host";
        return false;
    }
    if (!c.kv_host && v.any(2)) {
        err = "an expert cache setting needs --fnfl-single-card or --fnfl-cached-tp, a K/V one --fnfl-kv-host";
        return false;
    }
    text = "ME3 settings (executor): " + fn::settings::readback(v, 0) + "\n";
    if (cached) {
        text += "ME3 settings (cache): " + fn::settings::readback(v, 1) + "; reserve " +
                std::to_string(c.expert_reserve_mib) + " MiB\n";
    }
    if (c.kv_host) {
        text += "ME3 settings (K/V): " + fn::settings::readback(v, 2) + "\n";
    }
    text += "ME3 settings (request JSON): " + fn::settings::json(v) + "\n";
    return true;
}

// MU1: the multi-slot startup ledger, per card: the pool, each slot's own classes, the engine's, the lanes, every
// slot's graphs, and the device's free memory after the load and after the engine (the graphs' capture)
static void startup_ledger(const fn::model::model & m, const fn::runtime::engine & rt,
                           const fn::loader::run_load_report & lr) {
    for (const std::string & line : m.pool->ledger()) {
        fprintf(stderr, "FNFL: %s\n", line.c_str());
    }
    int64_t slot_b[2] = {0, 0}, engine_b[2] = {0, 0}, lane_b[2] = {0, 0}, pooled_tail[2] = {0, 0};
    // JF3 (PR E, diagnostic): FNFL_LEDGER_CLASSES=1 lists every state class's device bytes (the headroom work)
    const char * lc = std::getenv("FNFL_LEDGER_CLASSES");
    if (lc != nullptr && lc[0] == '1') {
        for (const auto & rc : m.state) {
            fprintf(stderr, "FNFL: ledger class %s%s: %.2f / %.2f MiB on cards 0 / 1\n", rc->plan.name.c_str(),
                    rc->pool != nullptr ? " (pooled)" : "", double(rc->plan.allocation(0)) / 1048576.0,
                    double(rc->plan.allocation(1)) / 1048576.0);
        }
    }
    for (const auto & rc : m.state) {
        for (int32_t c = 0; c < 2; ++c) {
            const int64_t b = rc->plan.allocation(c);
            if (rc->pool != nullptr) {
                continue;
            }
            if (fn::model::slot_class(rc->plan.name)) {
                slot_b[c] += b;
            } else if (rc->plan.name.find("(MU1)") != std::string::npos) {
                lane_b[c] += b;
            } else {
                engine_b[c] += b;
            }
        }
    }
    (void)pooled_tail;
    const int32_t l1_rows = fn::model::resolve_lane1_rows(m.prompt_chunk_rows);
    fprintf(stderr,
            "FNFL: MU1 ledger: %d slots; a slot's own classes (GDN state and histories, round and pass, draft round, "
            "sampler) %.2f / %.2f MiB on cards 0 / 1, %d copies; the engine's classes %.2f / %.2f MiB; the "
            "other-reader lane (its arena for %d-row chunks in %d-row halves and its staging) %.2f / %.2f MiB\n",
            m.n_slots, double(slot_b[0]) / 1048576.0, double(slot_b[1]) / 1048576.0, m.n_slots,
            double(engine_b[0]) / 1048576.0, double(engine_b[1]) / 1048576.0, l1_rows,
            l1_rows / 2, double(lane_b[0]) / 1048576.0, double(lane_b[1]) / 1048576.0);
    int64_t graphs[2] = {0, 0};
    for (int32_t s = 0; s < rt.n_slots(); ++s) {
        for (int32_t c = 0; c < 2; ++c) {
            graphs[c] += const_cast<fn::runtime::engine &>(rt).test_target(s).graph_bytes(c);
        }
    }
    size_t f[2] = {0, 0}, tot = 0;
    for (int32_t c = 0; c < 2; ++c) {
        cudaSetDevice(m.device[c]);
        cudaMemGetInfo(&f[c], &tot);
    }
    fprintf(stderr,
            "FNFL: MU1 ledger: graphs (every slot's, measured at capture) %.1f / %.1f MiB; free after the load %.3f / "
            "%.3f GiB, after the engine (frames, lanes, graphs) %.3f / %.3f GiB; no allocation follows at a job's "
            "begin or end (the pool maps its pages, created at load)\n",
            double(graphs[0]) / 1048576.0, double(graphs[1]) / 1048576.0, double(lr.free_after[0]) / 1073741824.0,
            double(lr.free_after[1]) / 1073741824.0, double(f[0]) / 1073741824.0, double(f[1]) / 1073741824.0);
}

bool fnfl_kv_format(const fnfl_config & c, fnfl_kv_choice & out, std::string & err) {
    out = fnfl_kv_choice();
    const std::string & f = c.kv_format;
    if (!f.empty() && f != "bf16" && f != "q8") {
        err = "--fnfl-kv-format is bf16 or q8, not '" + f + "'";
        return false;
    }
    // the configurations without q8 (the expert-cached ones and the host KV), named as given. KV8-1: one card with the
    // experts resident (SR1) is resident TP on one device and takes q8 like two cards, its default too
    std::string other;
    for (const auto & [on, name] : {std::pair<bool, const char *>{c.single_card >= 0 && c.single_resident != 1,
                                                                  "--fnfl-single-card (expert cache)"},
                                    {c.cached_tp, "--fnfl-cached-tp"},
                                    {c.kv_host, "--fnfl-kv-host"}}) {
        if (on) {
            other += (other.empty() ? "" : " with ") + std::string(name);
        }
    }
    if (f == "q8" && !other.empty()) {
        err = "--fnfl-kv-format q8 serves resident TP (two cards, or one with --fnfl-single-resident on): not with "
              "the expert cache (--fnfl-single-card without --fnfl-single-resident, --fnfl-cached-tp) or --fnfl-kv-host";
        return false;
    }
    out.q8 = f == "q8" || (f.empty() && other.empty());
    out.line = !f.empty() ? f : out.q8 ? "q8 (default)" : "bf16 (default: " + other + " has no q8)";
    return true;
}

// MXMU1: the two-slot one-card startup ledger: the host's pinned histories, each slot's device classes (its frame and
// window) and graphs, the engine's classes, the expert cache's bytes and pool, and the free memory. The pool is sized
// from the free memory after every slot's classes and graphs, so a one-slot launch's pool is larger by slot 1's
// device classes and graphs (counted here, not measured)
static void startup_ledger_one_card(const fn::model::model & m, const fn::runtime::engine & rt,
                                    const fn::loader::run_load_report & lr) {
    const int32_t n = rt.n_slots();
    std::vector<int64_t> dev(size_t(n), 0), host(size_t(n), 0), graphs(size_t(n), 0);
    int64_t engine_dev = 0, engine_host = 0;
    const auto add = [&](const fn::model::reserved_class & rc, int32_t s) {
        const int64_t b = rc.plan.allocation(0) + rc.plan.allocation(1); // both logical cards (one device)
        const bool on_host = rc.buf[0].host();
        if (s < 0) {
            (on_host ? engine_host : engine_dev) += b;
        } else {
            (on_host ? host : dev)[size_t(s)] += b;
        }
    };
    for (const auto & rc : m.state) {
        add(*rc, fn::model::slot_class(rc->plan.name) ? 0 : -1);
    }
    for (size_t s = 0; s < m.slot_state.size(); ++s) {
        for (const auto & rc : m.slot_state[s]) {
            add(*rc, int32_t(s) + 1);
        }
    }
    for (int32_t s = 0; s < n; ++s) {
        const fn::runtime::target & t = const_cast<fn::runtime::engine &>(rt).test_target(s);
        graphs[size_t(s)] = t.graph_bytes(0) + t.graph_bytes(1);
    }
    for (int32_t s = 0; s < n; ++s) {
        fprintf(stderr,
                "FNFL: MXMU1 ledger: slot %d: host %.2f MiB (pinned: its whole history: target and draft KV, index "
                "keys); device %.2f MiB (its frame: GDN state and histories, round and pass, draft round, sampler, "
                "summaries, draft index; its window: the KV tier and the index key windows); graphs %.1f MiB\n",
                s, double(host[size_t(s)]) / 1048576.0, double(dev[size_t(s)]) / 1048576.0,
                double(graphs[size_t(s)]) / 1048576.0);
    }
    const auto * xc = dynamic_cast<const fn::runtime::expert_cache *>(rt.experts());
    size_t f = 0, tot = 0;
    cudaSetDevice(m.device[0]);
    cudaMemGetInfo(&f, &tot);
    const int64_t slot1 = n > 1 ? dev[1] + graphs[1] : 0;
    fprintf(stderr,
            "FNFL: MXMU1 ledger: %d slots on device %d; the engine's classes %.2f MiB device, %.2f MiB host; the "
            "expert cache %.2f MiB on the device (its pool %.2f MiB); free after the load %.3f GiB, after the engine "
            "%.3f GiB; the pool is %.2f MiB smaller than a one-slot launch's (slot 1's device classes and graphs, "
            "counted); no allocation follows at a job's begin or end\n",
            n, m.device[0], double(engine_dev) / 1048576.0, double(engine_host) / 1048576.0,
            xc != nullptr ? double(xc->device_bytes(0)) / 1048576.0 : 0.0,
            xc != nullptr ? double(xc->pool_bytes()) / 1048576.0 : 0.0, double(lr.free_after[0]) / 1073741824.0,
            double(f) / 1073741824.0, double(slot1) / 1048576.0);
}

namespace {

// Chinook's zero-flag autoconfig (fnfl_load): fills only what the launch left unset, from the GGUF header and the
// visible cards, and prints one CHINOOK_PLAN line. CHINOOK_EXPLAIN=1 prints the plan and exits before any load.

bool env_is(const char * name, const char * value) {
    const char * e = std::getenv(name);
    return e != nullptr && std::strcmp(e, value) == 0;
}

std::string lower(std::string v) {
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char ch) { return char(std::tolower(ch)); });
    return v;
}

#ifndef FNFL_HIP
// the visible NVIDIA cards before CUDA starts (CUDA_VISIBLE_DEVICES, else the driver's list): the expert cache's
// eager module loading must be set before the first runtime call; -1 when unknown
int32_t visible_gpus_before_init() {
    if (const char * v = std::getenv("CUDA_VISIBLE_DEVICES"); v != nullptr) {
        int32_t n = 0;
        for (const char * q = v; *q != '\0';) {
            const char * end = std::strchr(q, ',');
            const size_t len = end != nullptr ? size_t(end - q) : std::strlen(q);
            n += len > 0 ? 1 : 0;
            q += len + (end != nullptr ? 1 : 0);
        }
        return n;
    }
    std::error_code ec;
    int32_t n = 0;
    for (std::filesystem::directory_iterator it("/proc/driver/nvidia/gpus", ec), end; !ec && it != end;
         it.increment(ec)) {
        n++;
    }
    return ec ? -1 : n;
}
#endif

// a sibling MTP draft for Gemma 4: mtp-*gemma*.gguf beside the model, Q8_0 preferred, else the first by name
std::string find_gemma4_mtp(const std::filesystem::path & model) {
    std::error_code ec;
    std::vector<std::filesystem::path> found;
    const std::filesystem::path dir = model.parent_path().empty() ? std::filesystem::path(".") : model.parent_path();
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = lower(it->path().filename().string());
        if (it->is_regular_file(ec) && name.rfind("mtp-", 0) == 0 && name.find("gemma") != std::string::npos &&
            name.size() > 5 && name.compare(name.size() - 5, 5, ".gguf") == 0 && it->path() != model) {
            found.push_back(it->path());
        }
    }
    std::sort(found.begin(), found.end());
    for (const auto & f : found) {
        if (lower(f.filename().string()).find("q8_0") != std::string::npos) {
            return f.string();
        }
    }
    return found.empty() ? std::string() : found.front().string();
}

// a sibling DSpark draft for Inkling 2: dspark-*.gguf beside the model, non-*_old and Q8_0 preferred
std::string find_inkling2_dspark(const std::filesystem::path & model) {
    std::error_code ec;
    std::vector<std::filesystem::path> found;
    const std::filesystem::path dir = model.parent_path().empty() ? std::filesystem::path(".") : model.parent_path();
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = lower(it->path().filename().string());
        if (it->is_regular_file(ec) && name.rfind("dspark-", 0) == 0 && name.size() > 5 &&
            name.compare(name.size() - 5, 5, ".gguf") == 0 && it->path() != model) {
            found.push_back(it->path());
        }
    }
    std::sort(found.begin(), found.end());
    for (const auto & f : found) {
        const std::string n = lower(f.filename().string());
        if (n.find("_old") == std::string::npos && n.find("q8_0") != std::string::npos) {
            return f.string();
        }
    }
    for (const auto & f : found) {
        if (lower(f.filename().string()).find("_old") == std::string::npos) {
            return f.string();
        }
    }
    return found.empty() ? std::string() : found.front().string();
}

// a sibling DFlash-2 draft for Muse Glimmer: dflash-*.gguf beside the model (Q4_K preferred for speed/VRAM, then Q8_0)
std::string find_muse_dflash(const std::filesystem::path & model) {
    std::error_code ec;
    std::vector<std::filesystem::path> found;
    const std::filesystem::path dir = model.parent_path().empty() ? std::filesystem::path(".") : model.parent_path();
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = lower(it->path().filename().string());
        if (it->is_regular_file(ec) && name.rfind("dflash-", 0) == 0 && name.size() > 5 &&
            name.compare(name.size() - 5, 5, ".gguf") == 0 && it->path() != model) {
            found.push_back(it->path());
        }
    }
    std::sort(found.begin(), found.end());
    for (const auto & f : found) {
        if (lower(f.filename().string()).find("q4_k") != std::string::npos) {
            return f.string();
        }
    }
    for (const auto & f : found) {
        if (lower(f.filename().string()).find("q8_0") != std::string::npos) {
            return f.string();
        }
    }
    return found.empty() ? std::string() : found.front().string();
}

// a sibling mmproj for Muse Glimmer: mmproj-*muse*.gguf (or mmproj-*.gguf) beside the model
std::string find_muse_mmproj(const std::filesystem::path & model) {
    std::error_code ec;
    std::vector<std::filesystem::path> found;
    const std::filesystem::path dir = model.parent_path().empty() ? std::filesystem::path(".") : model.parent_path();
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = lower(it->path().filename().string());
        if (it->is_regular_file(ec) && name.rfind("mmproj-", 0) == 0 && name.size() > 5 &&
            name.compare(name.size() - 5, 5, ".gguf") == 0 && it->path() != model) {
            found.push_back(it->path());
        }
    }
    std::sort(found.begin(), found.end());
    for (const auto & f : found) {
        if (lower(f.filename().string()).find("muse") != std::string::npos) {
            return f.string();
        }
    }
    return found.empty() ? std::string() : found.front().string();
}

// a sibling MTP draft GGUF for NemoChonk: mtp-*.gguf with arch "nemochonk", nextn_predict_layers == 1,
// and matching embedding_length / vocab_size beside the trunk. Returns empty if ambiguous or none match.
std::string find_nemochonk_mtp(const std::filesystem::path & model) {
    std::error_code ec;
    std::vector<std::filesystem::path> found;
    const int64_t trunk_embd  = fnfl_gguf_read_int(model.string(), "nemochonk.embedding_length");
    const int64_t trunk_vocab = fnfl_gguf_read_int(model.string(), "nemochonk.vocab_size");
    const std::filesystem::path dir = model.parent_path().empty() ? std::filesystem::path(".") : model.parent_path();
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = lower(it->path().filename().string());
        if (it->is_regular_file(ec) && name.rfind("mtp-", 0) == 0 && name.size() > 5 &&
            name.compare(name.size() - 5, 5, ".gguf") == 0 && it->path() != model) {
            const std::string cand = it->path().string();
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
            found.push_back(it->path());
        }
    }
    std::sort(found.begin(), found.end());
    if (found.size() > 1) {
        std::fprintf(stderr,
                     "CHINOOK_PLAN: warning: multiple compatible sibling NemoChonk MTP GGUFs found (%zu); "
                     "pass -md explicitly to select one\n",
                     found.size());
        return std::string();
    }
    return found.empty() ? std::string() : found.front().string();
}
// when a GGUF cannot be read. Terms: every model tensor except host-only tensors (per_layer_token_embd), using each
// format's packed device size (matching fn/loader/loader.cpp); a separate draft file as stored; device-side mmproj if
// not --fnfl-vision-host; the KV cache at the configured context; plus fixed context/graph/workspace/state overhead.
constexpr int64_t  sr1_work_bytes   = (fn::n_expert_used > fn::n_expert_used_train ? 4ll : 3ll) << 30;    // 1 card: both logical cards' state, prompt arena, graphs, context (+1 GiB for extended top-k scratch)
constexpr uint64_t sr1_margin_bytes = 1ull << 30;   // 1 card: headroom left free at the estimate
constexpr int64_t  tp_work_bytes    = (2ll << 30) + (fn::n_expert_used > fn::n_expert_used_train ? (512ll << 20) : 0ll); // 2-card TP: per-card state, prompt arena, graphs, context (~2 GiB measured)
constexpr uint64_t tp_margin_bytes  = 512ull << 20; // 2-card TP: per-card headroom left free at the estimate
// MS1: each slot past the first: its own classes (GDN state and histories, round and pass, draft round, sampler: 2 x
// 108.6 MiB) and its graphs; measured 323 MiB a slot on one V100 (Qwen4-35B-A3B, 229376 cells, KV8, 1 vs 4 slots)
constexpr int64_t  sr1_slot_bytes   = 336ll << 20;

int64_t core_tensor_device_bytes(const fnfl_gguf_tensor & t, bool is_draft, bool draft_q5k) {
    const auto ends_with = [](const std::string & s, const char * suf) {
        const size_t sl = std::strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    };
    constexpr bool dn256_ok = (fn::n_ff_expert / 2) % 256 == 0;
    const std::string & ty  = t.type_name;
    const int64_t n         = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
    const bool kq           = ty == "q4_K" || ty == "q5_K" || ty == "q6_K";
    const bool iq1          = ty == "iq1_s" || ty == "iq1_m";
    const bool is_down      = t.name.find("ffn_down_exps") != std::string::npos;
    const bool is_gu        = t.name.find("ffn_gate_exps") != std::string::npos ||
                              t.name.find("ffn_up_exps") != std::string::npos;
    const bool is_shexp     = ends_with(t.name, ".ffn_gate_shexp.weight") ||
                              ends_with(t.name, ".ffn_up_shexp.weight") ||
                              ends_with(t.name, ".ffn_down_shexp.weight");
    if (is_down) {
        if (ty == "q2_0" || ty == "iq4_nl" || ty == "q5_1") {
            return int64_t(t.bytes);
        }
        if (ty == "q8_0") {
            if (is_draft && draft_q5k && dn256_ok && t.ne[0] % 256 == 0) {
                return (n / 256) * 224;
            }
            return (n / 32) * 34;
        }
        if (ty == "q4_K") {
            return (!is_draft && dn256_ok) ? (n / 256) * 160 : (n / 32) * 34;
        }
        if (ty == "q5_K") {
            return dn256_ok ? (n / 256) * 224 : (n / 32) * 34;
        }
        if (ty == "q6_K") {
            return (!is_draft && dn256_ok) ? (n / 256) * 224 : (n / 32) * 34;
        }
        if (ty == "iq3_s") {
            return (!is_draft && dn256_ok) ? (n / 256) * 128 : (n / 32) * 34;
        }
        if (ty == "iq4_xs") {
            return (!is_draft && dn256_ok) ? (n / 256) * 144 : (n / 32) * 34;
        }
        return (n / 32) * 34;
    }
    if (is_gu) {
        if (ty == "q8_0") {
            if (is_draft && draft_q5k && dn256_ok && t.ne[0] % 256 == 0) {
                return (n / 256) * 180;
            }
            return (n / 32) * 34;
        }
        if (ty == "q4_K") {
            return !is_draft ? (n / 256) * 148 : (n / 32) * 34;
        }
        if (ty == "q5_K") {
            return (n / 256) * 180;
        }
        if (ty == "q6_K") {
            return !is_draft ? int64_t(t.bytes) : (n / 32) * 34;
        }
        if (ty == "iq4_xs") {
            return !is_draft ? (n / 256) * 138 : (n / 32) * 34;
        }
        if (iq1 || ty == "bf16") {
            return (n / 32) * 34;
        }
        return int64_t(t.bytes);
    }
    if ((t.name == "token_embd.weight" && kq) ||
        (t.name == "output.weight" && (ty == "q4_K" || ty == "iq4_xs")) ||
        (is_shexp && (kq || ty == "iq4_xs" || ty == "bf16"))) {
        return (n / 32) * 34;
    }
    return int64_t(t.bytes);
}

bool core_device_estimate(const fnfl_load_params & p, const fnfl_gguf_meta & g, bool kv_q8, bool single_card,
                          int64_t est[2], std::string & err) {
    est[0] = est[1] = 0;
    std::vector<std::string> shards;
    if (!fnfl_gguf_shard_paths(p.model_path, shards, err)) {
        return false;
    }
    const bool skip_draft         = p.config.spec_d == 0 || (!p.config.dflash2_path.empty() && !p.config.hybrid);
    const bool has_separate_draft = !skip_draft && !p.draft_path.empty() && p.draft_path != p.model_path;
    const bool draft_q5k          = env_is("FNFL_DRAFT_EXPERTS_Q5K", "1");
    const std::string draft_pfx   = "blk." + std::to_string(fn::n_layer) + ".";
    std::unordered_map<std::string_view, const fn::model::tensor_place *> place_map;
    if (!single_card) {
        place_map.reserve(size_t(fn::model::n_tensors));
        for (int32_t i = 0; i < fn::model::n_tensors; ++i) {
            place_map.emplace(fn::model::tensors[i].name, &fn::model::tensors[i]);
        }
    }
    int64_t wbytes[2] = {0, 0};
    for (const std::string & path : shards) {
        if (!p.config.ple_gguf.empty() && &path != &shards.front()) {
            std::error_code ec;
            if (!std::filesystem::exists(path, ec)) {
                continue;
            }
        }
        fnfl_gguf_dir dir;
        if (!fnfl_gguf_read_dir(path, dir, err)) {
            return false;
        }
        for (const fnfl_gguf_tensor & t : dir.tensors) {
            if (t.name == "per_layer_token_embd.weight") {
                continue;
            }
            const bool is_draft = t.name.rfind(draft_pfx, 0) == 0;
            if ((skip_draft || has_separate_draft) && is_draft) {
                continue;
            }
            const int64_t tb = core_tensor_device_bytes(t, is_draft, draft_q5k);
            if (single_card) {
                wbytes[0] += tb;
            } else {
                const auto it = place_map.find(t.name);
                if (it != place_map.end()) {
                    const fn::model::tensor_place & tp = *it->second;
                    if (tp.card[0].bytes == 0 && tp.card[1].bytes == 0) {
                        continue;
                    }
                    if (tp.card[0].bytes == tp.stored_bytes && tp.card[1].bytes == tp.stored_bytes) {
                        wbytes[0] += tb;
                        wbytes[1] += tb;
                    } else if (tp.card[1].bytes == 0) {
                        wbytes[0] += tb;
                    } else if (tp.card[0].bytes == 0) {
                        wbytes[1] += tb;
                    } else {
                        wbytes[0] += (tb + 1) / 2;
                        wbytes[1] += (tb + 1) / 2;
                    }
                } else {
                    wbytes[0] += (tb + 1) / 2;
                    wbytes[1] += (tb + 1) / 2;
                }
            }
        }
    }
    if (has_separate_draft) {
        std::error_code ec;
        const auto n = std::filesystem::file_size(std::filesystem::path(p.draft_path), ec);
        const int64_t db = ec ? 0 : int64_t(n);
        if (single_card) {
            wbytes[0] += db;
        } else {
            wbytes[0] += (db + 1) / 2;
            wbytes[1] += (db + 1) / 2;
        }
    }
    if (!p.config.mmproj.empty() && !p.config.vision_host) {
        std::error_code ec;
        const auto n = std::filesystem::file_size(std::filesystem::path(p.config.mmproj), ec);
        const int64_t mb = ec ? 0 : int64_t(n);
        wbytes[0] += mb;
        if (!single_card) {
            wbytes[1] += mb;
        }
    }
    // match fnfl_load_impl: clamp the slot context to min(n_ctx_train, fn::qsa::max_cells)
    const int64_t max_slot_ctx = g.n_ctx_train > 0 ? std::min<int64_t>(g.n_ctx_train, fn::qsa::max_cells)
                                                   : int64_t(fn::qsa::max_cells);
    const int64_t n_ctx        = p.n_ctx > 0 ? std::min<int64_t>(p.n_ctx, max_slot_ctx) : max_slot_ctx;
    const int64_t kv_cells     = (kv_q8 && p.n_parallel > 1 && p.n_ctx > 0) ? int64_t(p.n_ctx) : n_ctx;
    const int64_t extra_slots  = int64_t(std::max(p.n_parallel, 1) - 1);
    const bool    cert_on      = p.config.qsa_cert || fn::qsa::cert_enabled();
    const int64_t n_slots_est  = int64_t(std::max(p.n_parallel, 1));
    int64_t cert_card_bytes[2] = {0, 0};
    if (cert_on) {
        const int32_t blk_slot = fn::qsa::blocks_complete(int32_t(n_ctx));
        const int64_t cbytes   = int64_t(fn::qsa::coarse_bytes(blk_slot));
        const int64_t ws_delta = int64_t(fn::qsa::workspace_bytes(int32_t(n_ctx), true)) -
                                 int64_t(fn::qsa::workspace_bytes(int32_t(n_ctx), false));
        for (int32_t c = 0; c < 2; ++c) {
            int32_t owned = 0;
            for (int32_t l = fn::full_attn_interval - 1; l < fn::n_layer; l += fn::full_attn_interval) {
                owned += ((l / fn::full_attn_interval) % 2) == c ? 1 : 0;
            }
            // Non-pooled per-slot target + draft coarse buffers + per-slot QSA cert workspace delta
            cert_card_bytes[c] = n_slots_est * ((int64_t(owned) + 1) * cbytes + ws_delta);
        }
    }
    const int32_t def_chunk = fn::model::prompt_chunk_rows;
    const int32_t rc        = fn::model::resolve_prompt_chunk_rows(p.config.prompt_chunk_rows, single_card, false);
    if (single_card) {
        const int64_t cell = fn::model::bytes_per_cell(0, kv_q8) + fn::model::bytes_per_cell(1, kv_q8);
        int64_t chunk_save = 0;
        if (rc < def_chunk) {
            const int64_t arena_def = fn::model::prompt_arena_bytes(def_chunk, def_chunk / 2, true, 0, int32_t(n_ctx)) +
                                      fn::model::prompt_arena_bytes(def_chunk, def_chunk / 2, true, 1, int32_t(n_ctx));
            const int64_t arena_rc  = fn::model::prompt_arena_bytes(rc, rc / 2, true, 0, int32_t(n_ctx)) +
                                      fn::model::prompt_arena_bytes(rc, rc / 2, true, 1, int32_t(n_ctx));
            chunk_save = std::max<int64_t>(0, arena_def - arena_rc) + 2LL * int64_t(def_chunk - rc) * fn::n_embd * 4;
        }
        est[0] = std::max<int64_t>(0, wbytes[0] + kv_cells * cell + sr1_work_bytes + extra_slots * sr1_slot_bytes +
                                          cert_card_bytes[0] + cert_card_bytes[1] - chunk_save);
        est[1] = est[0];
    } else {
        for (int32_t c = 0; c < 2; ++c) {
            int64_t chunk_save = 0;
            if (rc < def_chunk) {
                const int64_t arena_def = fn::model::prompt_arena_bytes(def_chunk, def_chunk / 2, false, c, int32_t(n_ctx));
                const int64_t arena_rc  = fn::model::prompt_arena_bytes(rc, rc / 2, false, c, int32_t(n_ctx));
                chunk_save = std::max<int64_t>(0, arena_def - arena_rc) + 2LL * int64_t(def_chunk - rc) * fn::n_embd * 4;
            }
            est[c] = std::max<int64_t>(0, wbytes[c] + kv_cells * fn::model::bytes_per_cell(c, kv_q8) + tp_work_bytes +
                                              extra_slots * (sr1_slot_bytes / 2) + cert_card_bytes[c] - chunk_save);
        }
    }
    return true;
}

int64_t sr1_device_estimate(const fnfl_load_params & p, const fnfl_gguf_meta & g, bool kv_q8, std::string & err) {
    int64_t est[2] = {0, 0};
    return core_device_estimate(p, g, kv_q8, /*single_card=*/true, est, err) ? est[0] : -1;
}

// ADM2: the host bytes the expert cache holds for the core engine (fn/runtime/cache_residency.cpp): the pinned
// backing of every routed expert in the cache's formats and the native views' file pages (held resident only for
// unconverted tensors; converted tensors serve CPU misses from the pinned backing). -1 (err set) when a GGUF cannot
// be read
int64_t cache_host_bytes(const fnfl_load_params & p, int64_t & backing, int64_t & native, std::string & err) {
    backing = native = 0;
    std::vector<std::string> shards;
    if (!fnfl_gguf_shard_paths(p.model_path, shards, err)) {
        return -1;
    }
    const std::string draft_pfx = "blk." + std::to_string(fn::n_layer) + ".";
    constexpr bool k_down_ok = (fn::n_ff_expert / 2) % 256 == 0;
    for (const std::string & path : shards) {
        if (!p.config.ple_gguf.empty() && &path != &shards.front()) {
            std::error_code ec;
            if (!std::filesystem::exists(path, ec)) {
                continue;
            }
        }
        fnfl_gguf_dir dir;
        if (!fnfl_gguf_read_dir(path, dir, err)) {
            return -1;
        }
        for (const fnfl_gguf_tensor & t : dir.tensors) {
            if (t.name.rfind("blk.", 0) != 0 || t.name.rfind(draft_pfx, 0) == 0 ||
                t.name.find("_exps.") == std::string::npos) {
                continue;
            }
            const bool down = t.name.find("ffn_down_exps") != std::string::npos;
            const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            const bool dn_small = down && (t.type_name == "q8_0" || t.type_name == "q5_1" ||
                                           t.type_name == "iq4_nl" || t.type_name == "q2_0");
            const bool dn_256_native = down && k_down_ok &&
                                       (t.type_name == "q4_K" || t.type_name == "q5_K" || t.type_name == "q6_K" ||
                                        t.type_name == "iq3_s" || t.type_name == "iq4_xs");
            const bool dn_to_q8 = down && !dn_small && !dn_256_native;
            const bool gu_to_q8 = !down && (t.type_name == "iq1_s" || t.type_name == "iq1_m" ||
                                            t.type_name == "bf16");
            if (!dn_to_q8 && !gu_to_q8) {
                native += int64_t(t.bytes);
            }
            if (dn_to_q8 || gu_to_q8) {
                backing += (n / 32) * 34;
            } else if (down && k_down_ok && t.type_name == "q4_K") {
                backing += (n / 256) * 160;
            } else if (down && k_down_ok && (t.type_name == "q5_K" || t.type_name == "q6_K")) {
                // Packed Q5_K / Q6_K down: 56 bytes per 64 weights = 224 bytes per 256
                backing += (n / 256) * 224;
            } else if (down && k_down_ok && t.type_name == "iq3_s") {
                backing += (n / 256) * 128;
            } else if (down && k_down_ok && t.type_name == "iq4_xs") {
                backing += (n / 256) * 144;
            } else if (!down && (t.type_name == "q4_K" || t.type_name == "q5_K")) {
                // Packed Q4_K / Q5_K gate/up adds 4 bytes per 256-weight super-block (unpacked scales)
                backing += int64_t(t.bytes) + (n / 256) * 4;
            } else if (!down && t.type_name == "iq4_xs") {
                // Packed IQ4_XS gate/up adds 2 bytes per 256-weight super-block
                backing += int64_t(t.bytes) + (n / 256) * 2;
            } else {
                backing += int64_t(t.bytes);
            }
        }
    }
    return backing + native;
}

// VRAM admission for the standalone engines (gemma4, qwen35, qwen35moe, glm4moe, bailingmoe3, inkling2): a lower
// bound on the weight bytes each card must hold, so a launch that cannot fit is refused before any cudaMalloc.
// Counted: the trunk layers' tensors (blk.i with i < block_count - nextn_predict_layers; the bundled NextN/MTP
// blocks are left out since some engines skip them), split evenly over the cards (TP=2 shards most of them and
// replicates the rest, so the larger card holds at least half). Float tensors count at their Q8_0 size (qwen35moe
// converts float experts to Q8_0). Not counted, so the bound stays low: token_embd (sharded, or on the host with
// --fnfl-host-embd), output, the norms outside the layers, the KV cache, activations and graphs. inkling2 also leaves
// out the routed experts (_exps), which its loader can spill to host RAM. A separate draft (-md) adds its tensors less
// its token table, split the same way. -1 (err set) when a GGUF cannot be read.
constexpr int64_t vram_floor_bytes = 256ll << 20; // per card: CUDA context plus a minimal KV and workspace

int64_t standalone_weight_floor(const std::string & path, const std::string & arch, bool skip_experts,
                                bool trunk_only, std::string & err) {
    std::vector<std::string> shards;
    if (!fnfl_gguf_shard_paths(path, shards, err)) {
        return -1;
    }
    int64_t trunk = -1;
    if (trunk_only) {
        const int64_t blocks = fnfl_gguf_read_int(shards[0], arch + ".block_count");
        const int64_t nextn  = std::max<int64_t>(0, fnfl_gguf_read_int(shards[0], arch + ".nextn_predict_layers"));
        trunk                = blocks > 0 ? blocks - nextn : -1;
    }
    int64_t sum = 0;
    for (const std::string & sp : shards) {
        fnfl_gguf_dir dir;
        if (!fnfl_gguf_read_dir(sp, dir, err)) {
            return -1;
        }
        for (const fnfl_gguf_tensor & t : dir.tensors) {
            if (trunk_only) {
                if (trunk <= 0 || t.name.rfind("blk.", 0) != 0) {
                    continue;
                }
                const int64_t il = std::strtoll(t.name.c_str() + 4, nullptr, 10);
                if (il < 0 || il >= trunk) {
                    continue;
                }
            } else if (t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight") {
                continue;
            }
            if (skip_experts && t.name.find("_exps") != std::string::npos) {
                continue;
            }
            const int64_t n   = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            const bool    flt = t.type_name == "f32" || t.type_name == "f16" || t.type_name == "bf16";
            sum += flt ? std::min<int64_t>(int64_t(t.bytes), (n / 32) * 34) : int64_t(t.bytes);
        }
    }
    return sum;
}

// the plan's adjustments on a copy of the launch parameters; false (err set) on unreadable GGUF, invalid config, or
// admission refusal
bool chinook_autoconfig(fnfl_load_params & p, std::string & err) {
    namespace fs = std::filesystem;
    fnfl_config & c = p.config;
    const bool auto_on = !c.no_autoconfig && !env_is("CHINOOK_AUTOCONFIG", "0");
    fnfl_gguf_meta g;
    if (!fnfl_gguf_read_meta(p.model_path, g, err, p.config.ple_gguf)) {
        return false;
    }
    const bool core = g.arch == fn::arch;
    const bool mg   = g.arch == "muse-glimmer";
    if (c.prompt_chunk_rows != 0) {
        if (!core && !mg) {
            std::fprintf(stderr,
                         "CHINOOK_PLAN: note: --fnfl-prompt-chunk %d applies to %s / muse-glimmer only (ignored for %s)\n",
                         c.prompt_chunk_rows, fn::arch, g.arch.c_str());
        } else if (core && !fn::model::valid_prompt_chunk_rows(c.prompt_chunk_rows)) {
            err = "FNFL: --fnfl-prompt-chunk must be " + std::to_string(fn::model::min_prompt_chunk_rows) + ".." +
                  std::to_string(fn::model::prompt_chunk_rows) + " in multiples of 256";
            return false;
        } else if (core && c.split_layer != 0) {
            err = "FNFL: --fnfl-prompt-chunk is not supported with --fnfl-split-layer";
            return false;
        }
    }
    const bool q35  = g.arch == "qwen35";
    const bool q35m = g.arch == "qwen35moe";
    const bool g4   = g.arch == "gemma4";
    const bool glm4 = g.arch == "glm4moe";
    const bool bm3  = g.arch == "bailingmoe3";
    const bool ink2 = g.arch == "inkling2" || g.arch == "inkling2_loop";
    const bool nc   = g.arch == "nemochonk";
    const bool no_mtp_subset = g4 || glm4 || bm3 || ink2 || mg || nc;
    std::string why; // the reasons, for CHINOOK_EXPLAIN
    // host-RAM admission: what the launch asked for itself (explicit features are refused when over budget; the
    // plan's own additions are skipped instead)
    const bool vision_host_in = c.vision_host;

#ifndef FNFL_HIP
    // ME1 (single-card or auto cached-TP) needs eager module loading, set before CUDA starts
    // (arg.cpp does it for explicit flags)
    if (auto_on && core && c.single_card < 0 && !c.cached_tp && c.split_layer == 0 &&
        std::getenv("CUDA_MODULE_LOADING") == nullptr) {
        const int32_t vis = visible_gpus_before_init();
        const bool slots_allow_cached = p.n_parallel <= 1 || c.n_parallel_auto;
        if (vis == 1 || (vis != 0 && slots_allow_cached && c.kv_format != "q8")) {
            setenv("CUDA_MODULE_LOADING", "EAGER", 0);
        }
    }
#endif
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        n_dev = 0;
    }
    // the cards' names and total memory (properties only: no context is made on a card the launch does not use)
    std::string gpus;
    std::vector<uint64_t> total(size_t(std::max(n_dev, 0)), 0);
    std::vector<bool>     is_uma(size_t(std::max(n_dev, 0)), false);
    for (int d = 0; d < n_dev; d++) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        total[size_t(d)]  = uint64_t(prop.totalGlobalMem);
        is_uma[size_t(d)] = fn::arch_caps::is_unified_memory_apu(d);
        char buf[320];
        std::snprintf(buf, sizeof(buf), "%s%d:%s %.1fGiB%s", gpus.empty() ? "" : ",", d, prop.name,
                      double(prop.totalGlobalMem) / 1073741824.0, is_uma[size_t(d)] ? " [UMA]" : "");
        gpus += buf;
    }

    const auto card_cap = [&](int32_t d) -> uint64_t {
        uint64_t t = (d >= 0 && d < n_dev) ? total[size_t(d)] : 0;
        if (c.device_cap_mib > 0) {
            const uint64_t cap = uint64_t(c.device_cap_mib) << 20;
            t = t > 0 ? std::min(t, cap) : cap;
        }
        return t;
    };

    if (auto_on && core && n_dev == 1 && c.single_card < 0 && !c.cached_tp && c.split_layer == 0) {
        c.single_card = 0;
        why += " single_card=0 (one visible GPU);";
    }
    // SR1: one card with every routed expert resident (no expert cache) when the estimate fits the card: the weights
    // the device holds (the GGUF's tensors less the host token table, the draft) + the KV and state at the context +
    // the engine's workspace, against the card's total less a margin
    std::string sr1_txt = "n/a";
    if (core && c.single_card >= 0) {
        // the KV resident would run (KV8-1: q8 unless bf16 is named; the host KV is never resident)
        const bool    q8  = c.kv_format == "q8" || (c.kv_format.empty() && !c.kv_host);
        const int64_t est = sr1_device_estimate(p, g, q8, err);
        if (est < 0) {
            return false;
        }
        const uint64_t t     = card_cap(c.single_card);
        const bool     fits  = t > 0 && uint64_t(est) + sr1_margin_bytes <= t;
        char           buf[192];
        std::snprintf(buf, sizeof(buf), "%s est=%.2fGiB of %.1fGiB",
                      c.single_resident == 1 ? "on" : c.single_resident == 0 ? "off" : fits ? "on (auto)" : "off (auto)",
                      double(est) / 1073741824.0, double(t) / 1073741824.0);
        sr1_txt = buf;
        if (c.single_resident < 0) {
            bool has_cache_opts = c.expert_pool_mib >= 0 || c.expert_cpu >= 0 || !c.expert_profile.empty();
            for (const auto & kv : c.settings) {
                const int32_t i = fn::settings::find(kv.first.c_str());
                if (i >= 0 && fn::settings::table[i].scope == 1) {
                    has_cache_opts = true;
                    break;
                }
            }
            if (c.kv_host || c.cached_tp || has_cache_opts || !auto_on) {
                c.single_resident = 0;
                sr1_txt = c.kv_host       ? "off (--fnfl-kv-host)"
                        : c.cached_tp     ? "off (--fnfl-cached-tp)"
                        : has_cache_opts  ? "off (expert cache settings)"
                                          : "off (autoconfig off)";
            } else {
                c.single_resident = fits ? 1 : 0;
                why += fits ? " single_resident (the estimate fits the card);"
                            : " expert cache (the resident estimate does not fit the card);";
            }
        }
        if (auto_on && c.single_resident == 0 && c.n_parallel_auto) {
            const int32_t max_one_slots = c.kv_host ? 2 : 1;
            if (p.n_parallel > max_one_slots) {
                p.n_parallel = max_one_slots;
                why += " n_parallel=" + std::to_string(max_one_slots) + " (single-card expert cache);";
            }
        }
    }
    // 2-card resident TP fit check: when 2+ GPUs are visible and resident TP does not fit on card 0 or card 1
    // (for example 2x 11 GB 1080 Ti with Qwen4-35B-A3B IQ4_NL), fall back to --fnfl-cached-tp automatically when
    // eligible (-np 1 or auto -np, and not --fnfl-kv-format q8).
    std::string tp_txt = "n/a";
    if (core && c.single_card < 0 && c.split_layer == 0 && n_dev >= 2) {
        if (c.cached_tp) {
            tp_txt = "off (--fnfl-cached-tp)";
            if (auto_on && c.n_parallel_auto && p.n_parallel > 1) {
                p.n_parallel = 1;
                why += " n_parallel=1 (--fnfl-cached-tp);";
            }
        } else {
            const bool q8 = c.kv_format != "bf16" && !c.kv_host;
            int64_t est[2] = {0, 0};
            if (!core_device_estimate(p, g, q8, /*single_card=*/false, est, err)) {
                return false;
            }
            const uint64_t cap0 = card_cap(0);
            const uint64_t cap1 = card_cap(1);
            auto cards_fit = [&](const int64_t e[2]) {
                return cap0 > 0 && cap1 > 0 &&
                       uint64_t(e[0]) + tp_margin_bytes <= cap0 &&
                       uint64_t(e[1]) + tp_margin_bytes <= cap1;
            };
            bool fits = cards_fit(est);
            // If -np was auto-defaulted to 4 and barely exceeds card VRAM, try resident TP with 1 slot first
            // before dropping all the way to cached TP.
            if (auto_on && !fits && c.n_parallel_auto && p.n_parallel > 1) {
                fnfl_load_params p1 = p;
                p1.n_parallel = 1;
                int64_t est1[2] = {0, 0};
                if (!core_device_estimate(p1, g, q8, /*single_card=*/false, est1, err)) {
                    return false;
                }
                if (cards_fit(est1)) {
                    p.n_parallel = 1;
                    est[0] = est1[0];
                    est[1] = est1[1];
                    fits   = true;
                    why += " n_parallel=1 (fits resident TP);";
                }
            }
            const bool explicit_multi = p.n_parallel > 1 && !c.n_parallel_auto;
#ifdef FNFL_HIP
            const bool hip_no_cache = true;
#else
            const bool hip_no_cache = false;
#endif
            const char * mode = !auto_on ? "on (autoconfig off)"
                              : fits     ? "on (auto)"
                              : hip_no_cache        ? "on (HIP: no expert cache)"
                              : explicit_multi      ? "on (n_parallel > 1)"
                              : c.kv_format == "q8" ? "on (--fnfl-kv-format q8)"
                                                    : "off (auto)";
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s est=%.2f/%.2fGiB of %.1f/%.1fGiB", mode,
                          double(est[0]) / 1073741824.0, double(est[1]) / 1073741824.0,
                          double(cap0) / 1073741824.0, double(cap1) / 1073741824.0);
            tp_txt = buf;
            if (auto_on && !fits) {
                if (hip_no_cache) {
                    std::fprintf(stderr,
                                 "CHINOOK_PLAN: warning: resident TP estimate %.2f/%.2f GiB may not fit on %.1f/%.1f GiB cards; "
                                 "lower -c%s or use a smaller quant (expert cache is not available on HIP)\n",
                                 double(est[0]) / 1073741824.0, double(est[1]) / 1073741824.0,
                                 double(cap0) / 1073741824.0, double(cap1) / 1073741824.0,
                                 c.prompt_chunk_rows == 0 && fn::model::prompt_chunk_rows > 4096
                                     ? ", pass --fnfl-prompt-chunk 4096,"
                                     : "");
                } else if (explicit_multi) {
                    std::fprintf(stderr,
                                 "CHINOOK_PLAN: warning: resident TP estimate %.2f/%.2f GiB may not fit on %.1f/%.1f GiB cards; "
                                 "auto --fnfl-cached-tp requires -np 1 (or lower -c)\n",
                                 double(est[0]) / 1073741824.0, double(est[1]) / 1073741824.0,
                                 double(cap0) / 1073741824.0, double(cap1) / 1073741824.0);
                } else if (c.kv_format == "q8") {
                    std::fprintf(stderr,
                                 "CHINOOK_PLAN: warning: resident TP estimate %.2f/%.2f GiB may not fit on %.1f/%.1f GiB cards; "
                                 "auto --fnfl-cached-tp requires bf16 KV (drop --fnfl-kv-format q8 or lower -c)\n",
                                 double(est[0]) / 1073741824.0, double(est[1]) / 1073741824.0,
                                 double(cap0) / 1073741824.0, double(cap1) / 1073741824.0);
                } else {
                    c.cached_tp = true;
                    why += " cached_tp (the resident TP estimate does not fit on the cards);";
                    if (p.n_parallel > 1) {
                        p.n_parallel = 1;
                        why += " n_parallel=1 (cached_tp);";
                    }
                }
            }
        }
    }
    const bool spec_off = c.spec_d == 0;
    bool md_auto = false;
    if (auto_on && !spec_off && g4 && p.draft_path.empty()) {
        p.draft_path = find_gemma4_mtp(fs::path(p.model_path));
        md_auto      = !p.draft_path.empty();
        if (md_auto) {
            why += " -md sibling MTP found;";
        }
    }
    if (auto_on && !spec_off && ink2 && p.draft_path.empty() && !env_is("CHINOOK_NO_AUTO_DRAFT", "1")) {
        p.draft_path = find_inkling2_dspark(fs::path(p.model_path));
        md_auto      = !p.draft_path.empty();
        if (md_auto) {
            why += " -md sibling DSpark found;";
        }
    }
    if (nc && p.n_parallel > 1 && c.n_parallel_auto) {
        p.n_parallel = 1;
        why += " n_parallel=1 (auto, single-slot engine);";
    }
    if (auto_on && !spec_off && nc && p.draft_path.empty() && !env_is("CHINOOK_NO_AUTO_DRAFT", "1")) {
        const int64_t nextn = fnfl_gguf_read_int(p.model_path, "nemochonk.nextn_predict_layers");
        if (nextn <= 0) {
            p.draft_path = find_nemochonk_mtp(fs::path(p.model_path));
            md_auto      = !p.draft_path.empty();
            if (md_auto) {
                why += " -md sibling NemoChonk MTP found;";
            }
        }
    }
    // Route -md / --model-draft pointing at a DFlash-2 GGUF (general.architecture == "dflash") into dflash2_path
    if (!spec_off && c.dflash2_path.empty() && !p.draft_path.empty()) {
        std::string darch;
        if (fnfl_gguf_read_string(p.draft_path, "general.architecture", darch) && darch == "dflash") {
            c.dflash2_path = p.draft_path;
            p.draft_path.clear();
            why += " -md routed to DFlash-2 GGUF;";
        }
    }
    if (auto_on && !spec_off && mg && c.dflash2_path.empty() && !env_is("CHINOOK_NO_AUTO_DRAFT", "1")) {
        c.dflash2_path = find_muse_dflash(fs::path(p.model_path));
        md_auto        = !c.dflash2_path.empty();
        if (md_auto) {
            why += " sibling DFlash-2 GGUF found;";
        }
    }
    if (mg && c.kv_format.empty() && !c.cache_type_k.empty()) {
        const std::string ctk = lower(c.cache_type_k);
        if (ctk == "q8_0") {
            c.kv_format = "q8";
            why += " -ctk q8_0 -> Global KV q8;";
        } else if (ctk == "q4_0" || ctk == "q4_1") {
            c.kv_format = "fwht_q4";
            why += " -ctk " + ctk + " -> Global KV fwht_q4;";
        }
    }
    // CPU vision (0 GiB VRAM) from a sibling projector: the core engine on resident TP, one box
    bool mmproj_auto = false;
    if (auto_on && core && c.mmproj.empty() && !env_is("CHINOOK_NO_AUTO_MMPROJ", "1") && c.split_layer == 0 &&
        c.single_card < 0 && !c.cached_tp && !c.kv_host) {
        std::error_code ec;
        const fs::path mp = fs::path(p.model_path).parent_path() / "mmproj-BF16.gguf";
        if (fs::is_regular_file(mp, ec)) {
            c.mmproj      = mp.string();
            c.vision_host = true;
            mmproj_auto   = true;
            why += " mmproj-BF16.gguf sibling, CPU vision;";
        }
    }
    if (auto_on && mg && c.mmproj.empty() && !env_is("CHINOOK_NO_AUTO_MMPROJ", "1")) {
        const std::string mp = find_muse_mmproj(fs::path(p.model_path));
        if (!mp.empty()) {
            c.mmproj      = mp;
            c.vision_host = true;
            mmproj_auto   = true;
            why += " sibling mmproj, CPU ViT-G/14 vision;";
        }
    }
    const bool cached_core = core && ((c.single_card >= 0 && c.single_resident != 1) || c.cached_tp);
    if (auto_on && !c.spec_d_explicit) {
#ifdef FNFL_HIP
        const int32_t d = g4 ? (p.draft_path.empty() ? c.spec_d : 4)
                             : (ink2 && !p.draft_path.empty()) ? 3
                             : (q35 || q35m) ? 3
                             : (core && fn::n_layer == 40) ? (cached_core ? 2 : 4)
                                    : c.spec_d;
#else
        const int32_t d = g4 ? (p.draft_path.empty() ? c.spec_d : 3)
                             : (ink2 && !p.draft_path.empty()) ? 4
                             : nc ? 3
                             : (q35 || q35m) ? 4
                             : (core && fn::n_layer == 40) ? (cached_core ? 2 : 3)
                                             : c.spec_d;
#endif
        if (d != c.spec_d) {
            c.spec_d = d;
            why += " spec_d per arch/backend;";
        } else if (cached_core && fn::n_layer == 40) {
            why += " spec_d=2 (expert cache);";
        }
    }
    bool adaptive_d_auto = false;
    const bool has_spec_draft = !spec_off && (
        (core && (!p.draft_path.empty() || fn::n_layer == 40)) ||
        ((g4 || ink2) && !p.draft_path.empty()) ||
        (nc && (!p.draft_path.empty() || fnfl_gguf_read_int(p.model_path, "nemochonk.nextn_predict_layers") > 0)) ||
        (mg && !c.dflash2_path.empty()) ||
        q35 || q35m || bm3 || glm4);
    const bool df2_tau_active = !c.dflash2_path.empty() && !c.hybrid && c.dflash2_tau != 0.0f;
    if (spec_off) {
        c.adaptive_d = false;
    } else if (auto_on && has_spec_draft && !c.adaptive_d_explicit && !c.adaptive_d && !df2_tau_active) {
        c.adaptive_d    = true;
        adaptive_d_auto = true;
        why += cached_core ? " adaptive_d (expert cache);" : " adaptive_d (auto);";
    }
    // qwen35 / qwen35moe / muse-glimmer + --fnfl-dflash2: the engine drafts a whole block (spec_d = k_dflash2_spec_d)
    // unless --fnfl-spec-d is explicit; --spec-draft-n-max resolves here per architecture without regressing Qwen4.
    const int32_t df2_d = mg   ? fn::muse_glimmer::k_dflash2_spec_d :
                          q35m ? fn::qwen35moe::k_dflash2_spec_d :
                                 fn::qwen35::k_dflash2_spec_d;
    const bool spec_d_df2 = !spec_off && (q35 || q35m || mg) && !c.dflash2_path.empty() && !c.spec_d_explicit;
    if (!c.spec_d_explicit && c.spec_draft_n_max >= 0 && (mg || ((q35 || q35m) && !c.dflash2_path.empty()))) {
        c.spec_d          = std::min(df2_d, c.spec_draft_n_max);
        c.spec_d_explicit = true;
        why += " spec_d from --spec-draft-n-max;";
    } else if (spec_d_df2 && c.spec_d != df2_d) {
        c.spec_d = df2_d;
        why += " spec_d per dflash2 block;";
    }
    const bool lookup_env = std::getenv("FNFL_LOOKUP") != nullptr;
    bool lookup_auto = false;
    if (spec_off && c.lookup < 0 && !lookup_env) {
        c.lookup = 0;
    } else if (auto_on && !spec_off && c.lookup < 0 && !lookup_env && (core || q35 || q35m || g4 || glm4 || bm3 || ink2 || mg || nc)) {
        c.lookup    = 6;
        lookup_auto = true;
    }
    if (!c.symbolic_draft && env_is("CHINOOK_SYMBOLIC_DRAFT", "1")) {
        c.symbolic_draft = true;
    }
    // qwen35 on 16 GB cards: the untied token_embd to pinned host RAM when the weights take over 65% of a card
    bool embd_auto = false;
    bool embd_env  = false; // CHINOOK_HOST_EMBD=1: an explicit request through the environment
    if (auto_on && q35 && !c.host_embd && !env_is("CHINOOK_HOST_EMBD", "0")) {
        const int32_t n_cards = c.single_card >= 0 ? 1 : std::max(1, std::min(2, n_dev));
        const uint64_t per_card = g.size / uint64_t(n_cards);
        uint64_t min_total = 0; // the smallest card the engine uses (0: unknown)
        bool     any_uma   = false;
        for (int32_t k = 0; k < n_cards; k++) {
            const int32_t d = c.single_card >= 0 ? c.single_card : k;
            const uint64_t t = d < n_dev ? total[size_t(d)] : 0;
            min_total = t == 0 ? min_total : min_total == 0 ? t : std::min(min_total, t);
            if (d >= 0 && d < n_dev && is_uma[size_t(d)]) {
                any_uma = true;
            }
        }
        if (env_is("CHINOOK_HOST_EMBD", "1")) {
            c.host_embd = embd_auto = embd_env = true;
            why += " host_embd (CHINOOK_HOST_EMBD=1);";
        } else if (!any_uma && min_total > 0 && min_total <= (16ull << 30) && double(per_card) > 0.65 * double(min_total)) {
            c.host_embd = embd_auto = true;
            char buf[160];
            std::snprintf(buf, sizeof(buf), " host_embd (%.1f GiB weights/card > 65%% of %.1f GiB: KV headroom);",
                          double(per_card) / 1073741824.0, double(min_total) / 1073741824.0);
            why += buf;
        }
    }

    // Chinook host-RAM admission (fn/runtime/mem_admission.h): the features that pin or hold host RAM against
    // MemAvailable less the reserve, so a tight host refuses them here instead of the OOM killer taking the server
    // mid-load. Explicit requests over budget fail the load with the numbers; the plan's own additions are skipped
    namespace adm = fn::admission;
    const int64_t host_avail   = adm::read_host_mem_available_mib();
    const int64_t host_reserve = adm::host_reserve_mib();
    const bool    host_admit   = adm::host_admit_enabled();
    const auto    file_mib     = [](const std::string & path, int64_t fallback) {
        std::error_code ec;
        const auto      n = path.empty() ? std::uintmax_t(0) : fs::file_size(fs::path(path), ec);
        return ec || n == 0 ? fallback : int64_t((n + (1u << 20) - 1) >> 20);
    };
    constexpr int64_t need_staging = 256;  // the pinned staging buffers
    constexpr int64_t need_embd    = 1229; // --fnfl-host-embd: the untied token_embd (~1.2 GiB)
    constexpr int64_t need_dflash2 = 260;  // --fnfl-dflash2: the selector's host side
    const int64_t     need_mmproj  = file_mib(c.mmproj, 1229); // CPU vision: the projector (mmproj-BF16 ~1.2 GiB)
    int64_t           host_need    = need_staging;
    std::string       host_what    = "pinned staging " + std::to_string(need_staging) + " MiB";
    const auto        add_need     = [&](int64_t mib, const char * what) {
        host_need += mib;
        host_what += std::string(" + ") + what + " " + std::to_string(mib) + " MiB";
    };
    if (q35 && c.host_embd && (!embd_auto || embd_env)) {
        add_need(need_embd, embd_env ? "host_embd (CHINOOK_HOST_EMBD=1)" : "--fnfl-host-embd");
    }
    if (!mmproj_auto && !c.mmproj.empty() && c.vision_host) {
        add_need(need_mmproj, "CPU vision (--mmproj, --fnfl-vision-host)");
    }
    if (!spec_off && !c.dflash2_path.empty()) {
        add_need(need_dflash2, "--fnfl-dflash2 selector");
    }
    // ADM2: the expert cache's pinned backing and held native pages (the core engine's single card and cached TP)
    if (core && ((c.single_card >= 0 && c.single_resident != 1) || c.cached_tp)) {
        int64_t backing = 0, native = 0;
        if (cache_host_bytes(p, backing, native, err) < 0) {
            return false;
        }
        add_need((backing + (1 << 20) - 1) >> 20, "expert cache backing (pinned)");
        add_need((native + (1 << 20) - 1) >> 20, "expert native pages (held)");
    }
    // PN1: --fnfl-ple-table full pins the entire host PLE table in RAM via cudaHostRegister (up to ~38.15 GiB for Qwen4 BF16)
    if (core && c.ple_table == "full") {
        fn::runtime::ple_params pp;
        if (!fn::runtime::read_ple_params(p.model_path, pp, err, c.ple_gguf)) {
            err = "PLE: " + err;
            return false;
        }
        const int64_t ple_bytes = pp.table_rows * int64_t(pp.row_bytes);
        add_need((ple_bytes + (1 << 20) - 1) >> 20, "--fnfl-ple-table full (pinned PLE)");
    }
    {
        std::string amsg;
        if (!adm::check_host_budget_with(host_avail, host_need, host_what.c_str(), amsg)) {
            err = "Chinook host-RAM admission refused the launch: " + amsg +
                  "; drop an explicit host-RAM feature, free host memory, or set CHINOOK_HOST_ADMIT=0";
            return false;
        }
    }
    // the plan's own additions, the token table first (it is what makes the weights fit), then CPU vision
    const auto auto_fits = [&](int64_t mib, const char * what) {
        if (!host_admit || host_avail < 0 || host_avail - host_reserve - host_need >= mib) {
            host_need += mib;
            return true;
        }
        std::fprintf(stderr,
                     "CHINOOK_ADMIT: warning: auto %s skipped: needs %lld MiB, host has %lld MiB available - %lld MiB "
                     "reserve - %lld MiB already planned = %lld MiB (enable it explicitly, or set "
                     "CHINOOK_HOST_RESERVE_MIB / CHINOOK_HOST_ADMIT=0)\n",
                     what, (long long) mib, (long long) host_avail, (long long) host_reserve, (long long) host_need,
                     (long long) (host_avail - host_reserve - host_need));
        why += std::string(" auto ") + what + " skipped (host RAM);";
        return false;
    };
    if (embd_auto && !embd_env && !auto_fits(need_embd, "host_embd")) {
        c.host_embd = false;
        embd_auto   = false;
    }
    if (mmproj_auto && c.vision_host && !auto_fits(need_mmproj, "mmproj (CPU vision)")) {
        c.mmproj.clear();
        c.vision_host = vision_host_in;
        mmproj_auto   = false;
    }
    std::string host_txt = host_avail >= 0 ? std::to_string(host_avail) + "MiB" : std::string("unknown");
    host_txt += " host_need=" + std::to_string(host_need) + "MiB host_reserve=" + std::to_string(host_reserve) +
                "MiB" + (host_admit ? "" : " host_admit=off");

    // Chinook VRAM admission (standalone engines): refuse a launch whose weight floor per card (see
    // standalone_weight_floor) plus vram_floor_bytes is over the smallest card it uses (total memory, capped by
    // --fnfl-device-cap-mib). The card count matches the engines' loaders: --fnfl-single-card N runs on card N, else
    // cards 0 and 1 when 2+ are visible, else card 0. UMA APUs share system RAM and are not checked.
    // CHINOOK_VRAM_ADMIT=0 turns it off
    std::string vram_txt;
    std::string vram_err;
    if ((q35 || q35m || g4 || glm4 || bm3 || ink2 || mg || nc) && n_dev > 0 && !env_is("CHINOOK_VRAM_ADMIT", "0")) {
        const int32_t n_cards   = c.single_card >= 0 ? 1 : (n_dev >= 2 ? 2 : 1);
        const int32_t first     = c.single_card >= 0 ? c.single_card : 0;
        uint64_t      cap       = 0;
        bool          any_uma   = false;
        for (int32_t k = 0; k < n_cards; k++) {
            const int32_t  d = first + k;
            const uint64_t t = d < n_dev ? card_cap(d) : 0;
            cap              = k == 0 ? t : std::min(cap, t);
            any_uma          = any_uma || (d < n_dev && is_uma[size_t(d)]);
        }
        if (cap > 0 && !any_uma) {
            int64_t wb = standalone_weight_floor(p.model_path, g.arch, ink2, /*trunk_only=*/true, err);
            if (wb < 0) {
                return false;
            }
            if (!spec_off && !p.draft_path.empty() && p.draft_path != p.model_path) {
                fnfl_gguf_meta dg;
                std::string    derr;
                if (fnfl_gguf_read_meta(p.draft_path, dg, derr)) {
                    const int64_t db = standalone_weight_floor(p.draft_path, dg.arch, ink2, /*trunk_only=*/false, derr);
                    wb += db > 0 ? db : 0;
                }
            }
            const int64_t per_card = (wb + n_cards - 1) / n_cards + vram_floor_bytes;
            char buf[160];
            std::snprintf(buf, sizeof(buf), "est>=%.2fGiB/card (weights %.2f + floor %.2f) of %.1fGiB on %d card(s)",
                          double(per_card) / 1073741824.0, double(per_card - vram_floor_bytes) / 1073741824.0,
                          double(vram_floor_bytes) / 1073741824.0, double(cap) / 1073741824.0, n_cards);
            vram_txt = buf;
            if (uint64_t(per_card) > cap) {
                std::string fix;
                if (c.single_card >= 0 && n_dev >= 2) {
                    fix += "drop --fnfl-single-card to split over 2 cards, ";
                }
                fix += "use a smaller quant, ";
                if (q35 && !c.host_embd) {
                    fix += "pass --fnfl-host-embd, ";
                }
                if (c.device_cap_mib > 0) {
                    fix += "raise --fnfl-device-cap-mib, ";
                }
                char msg[384];
                std::snprintf(msg, sizeof(msg),
                              "Chinook VRAM admission refused the launch: %s on %d GPU%s needs at least %.2f GiB per "
                              "card (weights %.2f GiB + %.2f GiB floor, before KV) but %s %.1f GiB; ",
                              g.arch.c_str(), n_cards, n_cards == 1 ? "" : "s", double(per_card) / 1073741824.0,
                              double(per_card - vram_floor_bytes) / 1073741824.0,
                              double(vram_floor_bytes) / 1073741824.0,
                              n_cards == 1 ? "the card has" : "the smallest card has", double(cap) / 1073741824.0);
                vram_err = std::string(msg) + fix + "or set CHINOOK_VRAM_ADMIT=0 to load anyway";
            }
        }
    }
    if (!vram_err.empty() && !env_is("CHINOOK_EXPLAIN", "1")) {
        err = vram_err;
        return false;
    }

    const char * engine = q35 ? "qwen35" : q35m ? "qwen35moe" : g4 ? "gemma4" : glm4 ? "glm4moe" :
                          bm3 ? "bailingmoe3" : ink2 ? g.arch.c_str() : mg ? "muse-glimmer" : nc ? "nemochonk" : !core ? "unsupported" :
                          c.single_card >= 0 ? (c.single_resident == 1 ? "core single-card resident" : "core single-card") : c.cached_tp ? "core cached-TP" :
                          c.split_layer != 0 ? "core split" : "core resident-TP";
    std::string subset = c.draft_subset;
    if (no_mtp_subset) {
        subset = "n/a";
    } else if (spec_off || subset == "none") {
        subset = "off";
    } else if (subset.empty()) {
        subset = resolve_default_subset(/*allow_empty=*/!core);
        subset = subset.empty() ? "off" : subset + " (default)";
    }
    std::string lookup_txt = c.lookup >= 0 ? std::to_string(c.lookup) + (lookup_auto ? " (auto)" : " (explicit)")
                                           : std::string(lookup_env ? "FNFL_LOOKUP" : "engine default");
    std::string lora_txt = p.lora_adapters.empty() ? "none" : std::to_string(p.lora_adapters.size());
    std::string chunk_txt = "n/a";
    if (core) {
        const int32_t rc = fn::model::resolve_prompt_chunk_rows(c.prompt_chunk_rows, c.single_card >= 0, cached_core);
        chunk_txt        = std::to_string(rc) +
                    (c.prompt_chunk_rows > 0 ? " (explicit)"
                     : rc != fn::model::prompt_chunk_rows ? " (FNFL_SINGLE_CHUNK)"
                                                          : " (default)");
    }
    std::fprintf(stderr,
                 "CHINOOK_PLAN: gpus=%d [%s] arch=%s ftype=%s size=%.1fGiB engine=%s%s spec_d=%d (%s) adaptive_d=%s lookup=%s "
                 "host_embd=%s prompt_chunk=%s md=%s%s mmproj=%s%s lora=%s draft_subset=%s single_resident=%s resident_tp=%s host_avail=%s autoconfig=%s\n",
                 n_dev, gpus.c_str(), g.arch.c_str(), g.format_name.c_str(), double(g.size) / 1073741824.0, engine,
                 c.single_card >= 0 ? (" card " + std::to_string(c.single_card)).c_str() : "", c.spec_d,
                 spec_off ? "off" : c.spec_d_explicit ? "explicit" : spec_d_df2 ? "auto: dflash2" : auto_on ? "auto" : "default",
                 c.adaptive_d ? (adaptive_d_auto ? "on (auto)" : "on") : "off",
                 lookup_txt.c_str(),
                 c.host_embd ? (embd_auto ? "on (auto)" : "on") : "off",
                 chunk_txt.c_str(),
                 spec_off ? "off" : p.draft_path.empty() ? (no_mtp_subset ? "none" : "bundled/none") : p.draft_path.c_str(),
                 md_auto ? " (auto)" : "",
                 c.mmproj.empty() ? "none" : c.mmproj.c_str(), mmproj_auto ? " (auto, vision_host)" : "",
                 lora_txt.c_str(),
                 subset.c_str(), sr1_txt.c_str(), tp_txt.c_str(), host_txt.c_str(), auto_on ? "on" : "off");
    if (env_is("CHINOOK_EXPLAIN", "1")) {
        std::fprintf(stderr, "CHINOOK_EXPLAIN: auto changes:%s\n", why.empty() ? " none" : why.c_str());
        if (!vram_txt.empty()) {
            std::fprintf(stderr, "CHINOOK_EXPLAIN: vram admission: %s\n",
                         vram_err.empty() ? vram_txt.c_str() : vram_err.c_str());
        }
        std::fprintf(stderr, "CHINOOK_EXPLAIN: dry run, exiting before any weight is loaded\n");
        std::fflush(stderr);
        std::exit(0);
    }
    return true;
}

} // namespace

static fnfl_engine * fnfl_load_impl(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) {
    // refused before anything is read or loaded. MU1: 2..4 slots on resident TP (Config A); the expert-cached
    if (params.config.dflash2_far_cap > 0 && params.config.dflash2_retrieve == 0) {
        err = "FNFL: --fnfl-dflash2-far-cap requires --fnfl-dflash2-retrieve > 0";
        return nullptr;
    }
    fnfl_gguf_meta g;
    if (!fnfl_gguf_read_meta(params.model_path, g, err, params.config.ple_gguf)) {
        return nullptr;
    }
    if (!params.config.ple_gguf.empty() && g.arch != fn::arch) {
        err = "FNFL: --fnfl-ple-gguf is only supported on " + std::string(fn::arch) +
              " models (this model arch is " + g.arch + ")";
        return nullptr;
    }
    if (params.config.route_norm_k > 0 && g.arch != fn::arch) {
        err = "FNFL: --fnfl-route-norm-k is only supported on " + std::string(fn::arch) +
              " models (this model arch is " + g.arch + ")";
        return nullptr;
    }
    if (params.config.prompt_chunk_rows != 0 && g.arch == fn::arch) {
        if (!fn::model::valid_prompt_chunk_rows(params.config.prompt_chunk_rows)) {
            err = "FNFL: --fnfl-prompt-chunk must be " + std::to_string(fn::model::min_prompt_chunk_rows) + ".." +
                  std::to_string(fn::model::prompt_chunk_rows) + " in multiples of 256";
            return nullptr;
        }
        if (params.config.split_layer != 0) {
            err = "FNFL: --fnfl-prompt-chunk is not supported with --fnfl-split-layer";
            return nullptr;
        }
    }
    if (g.arch == "qwen35") {
        fnfl_load_params q35_params = params;
        if (params.config.spec_d == 0 || q35_params.config.draft_subset == "none") {
            q35_params.config.draft_subset.clear();
        } else if (q35_params.config.draft_subset.empty()) {
            q35_params.config.draft_subset = resolve_default_subset(/*allow_empty=*/true);
        }
        auto * eng = new fnfl_engine();
        eng->q35 = std::make_unique<fn::qwen35::engine>();
        if (!eng->q35->load(q35_params, meta, err)) {
            delete eng;
            return nullptr;
        }
        return eng;
    }
    if ((!params.config.rope_scale.empty() && params.config.rope_scale != "none") ||
        params.config.rope_factor > 0.0f || params.config.rope_orig_ctx > 0 ||
        params.config.rope_dca_chunk > 0 || params.config.rope_dca_local >= 0) {
        err = "FNFL: --fnfl-rope-* flags are only supported on qwen35 models (this model arch is " + g.arch + ")";
        return nullptr;
    }
    if (g.arch == "qwen35moe") {
        if (params.n_parallel != 1) {
            err = "qwen35moe: the Qwen3.5/3.6 MoE engine serves one slot (-np 1); the slot count is " +
                  std::to_string(params.n_parallel);
            return nullptr;
        }
        fnfl_load_params q35m_params = params;
        if (params.config.spec_d == 0 || q35m_params.config.draft_subset == "none") {
            q35m_params.config.draft_subset.clear();
        } else if (q35m_params.config.draft_subset.empty()) {
            q35m_params.config.draft_subset = resolve_default_subset(/*allow_empty=*/true);
        }
        auto * eng = new fnfl_engine();
        eng->q35m = std::make_unique<fn::qwen35moe::engine>();
        if (!eng->q35m->load(q35m_params, meta, err)) {
            delete eng;
            return nullptr;
        }
        return eng;
    }
    if (g.arch == "gemma4") {
        if (params.n_parallel != 1) {
            err = "gemma4: the Gemma 4 engine serves one slot (-np 1); the slot count is " +
                  std::to_string(params.n_parallel);
            return nullptr;
        }
        auto * eng = new fnfl_engine();
        eng->g4 = std::make_unique<fn::gemma4::engine>();
        if (!eng->g4->load(params, meta, err)) {
            delete eng;
            return nullptr;
        }
        return eng;
    }
    if (g.arch == "glm4moe") {
        if (!params.lora_adapters.empty()) {
            err = "glm4moe: LoRA adapters (--lora) are not yet supported on glm4moe";
            return nullptr;
        }
        if (params.n_parallel != 1) {
            err = "glm4moe: the GLM-4.5 MoE engine serves one slot (-np 1); the slot count is " +
                  std::to_string(params.n_parallel);
            return nullptr;
        }
        auto * eng = new fnfl_engine();
        eng->glm4 = std::make_unique<fn::glm4moe::engine>();
        if (!eng->glm4->load(params, meta, err)) {
            delete eng;
            return nullptr;
        }
        return eng;
    }
    if (g.arch == "bailingmoe3") {
        if (!params.lora_adapters.empty()) {
            err = "bailingmoe3: LoRA adapters (--lora) are not yet supported on bailingmoe3";
            return nullptr;
        }
        if (params.n_parallel != 1) {
            err = "bailingmoe3: the BailingMoE3 engine serves one slot (-np 1); the slot count is " +
                  std::to_string(params.n_parallel);
            return nullptr;
        }
        auto * eng = new fnfl_engine();
        eng->bm3 = std::make_unique<fn::bailingmoe3::engine>();
        if (!eng->bm3->load(params, meta, err)) {
            delete eng;
            return nullptr;
        }
        return eng;
    }
    if (g.arch == "inkling2" || g.arch == "inkling2_loop") {
        if (params.n_parallel != 1) {
            err = "inkling2: the Inkling 2 engine serves one slot (-np 1); the slot count is " +
                  std::to_string(params.n_parallel);
            return nullptr;
        }
        auto * eng = new fnfl_engine();
        eng->ink2 = std::make_unique<fn::inkling2::engine>();
        if (!eng->ink2->load(params, meta, err)) {
            delete eng;
            return nullptr;
        }
        return eng;
    }
    if (g.arch == "muse-glimmer") {
        if (params.n_parallel != 1) {
            err = "muse_glimmer: the Muse Glimmer engine serves one slot (-np 1); the slot count is " +
                  std::to_string(params.n_parallel);
            return nullptr;
        }
        auto * eng = new fnfl_engine();
        eng->mg = std::make_unique<fn::muse_glimmer::engine>();
        if (!eng->mg->load(params, meta, err)) {
            delete eng;
            return nullptr;
        }
        if (!params.config.mmproj.empty()) {
            eng->mg_vision = std::make_unique<fn::vision::muse::host_encoder>();
            if (!eng->mg_vision->load(params.config.mmproj,
                                      params.config.vision_host_threads,
                                      params.config.vision_host_cpus,
                                      params.config.vision_host_cache_mb,
                                      err)) {
                delete eng;
                return nullptr;
            }
            if (eng->mg_vision->proj_dim() != meta.n_embd) {
                err = "muse_glimmer: mmproj projection_dim (" + std::to_string(eng->mg_vision->proj_dim()) +
                      ") != target n_embd (" + std::to_string(meta.n_embd) + ")";
                delete eng;
                return nullptr;
            }
        }
        return eng;
    }
    if (g.arch == "nemochonk") {
#ifdef FNFL_HAVE_NEMOCHONK
        if (!params.lora_adapters.empty()) {
            err = "nemochonk: --lora adapters are not supported by the NemoChonk-Volta engine";
            return nullptr;
        }
        if (params.n_parallel != 1) {
            err = "nemochonk: the NemoChonk-Volta engine serves one slot (-np 1); the slot count is " +
                  std::to_string(params.n_parallel);
            return nullptr;
        }
        auto * eng = new fnfl_engine();
        eng->nc = std::make_unique<fn::nemochonk::engine>();
        if (!eng->nc->load(params, meta, err)) {
            delete eng;
            return nullptr;
        }
        return eng;
#else
        err = "nemochonk: this Chinook binary was built without NemoChonk-Volta CUDA sm_70 support "
              "(rebuild on NVIDIA CUDA with -DCHINOOK_NEMOCHONK=ON -DCMAKE_CUDA_ARCHITECTURES=70)";
        return nullptr;
#endif
    }
    // Core Qwen4 / Flash-Next engine checks (split-layer, single-resident, expert-cache, KV format)
    const bool cached_cfg = params.config.single_card >= 0 || params.config.cached_tp || params.config.kv_host;
    // MS1: one card with the experts resident pools its slots' KV like resident TP (MU1)
    const bool pooled_one = params.config.single_card >= 0 && params.config.single_resident == 1 &&
                            !params.config.kv_host;
    // TTTS1: the split (--fnfl-split-layer K) serves 1 to 8 slots on resident TP on each box
    const int32_t split_k    = params.config.split_layer;
    if (split_k != 0 && (split_k < 2 || split_k > fn::n_layer - 1 || cached_cfg)) {
        err = "--fnfl-split-layer is 2 .. " + std::to_string(fn::n_layer - 1) +
              " on resident TP (not with --fnfl-single-card, --fnfl-cached-tp or --fnfl-kv-host); it is " +
              std::to_string(split_k);
        return nullptr;
    }
    if (split_k != 0 && params.config.route_norm_k > 0) {
        err = "--fnfl-route-norm-k is not supported with --fnfl-split-layer (follower stage does not propagate "
              "router norm calibration)";
        return nullptr;
    }
    const int32_t max_slots = split_k != 0 ? fn::runtime::max_split_slots : 4;
    if (params.n_parallel < 1 || params.n_parallel > max_slots) {
        err = "FNFL serves 1 to " + std::to_string(max_slots) + " slots" + (split_k != 0 ? " on the split" : "") +
              ": the slot count is " + std::to_string(params.n_parallel) + " (-np / --parallel)";
        return nullptr;
    }
    // SR1/MS1: one card with the experts resident serves 1 to 4 slots, with the device's KV (no host tier, no expert cache)
    if (params.config.single_card >= 0 && params.config.single_resident == 1) {
        if (params.config.cached_tp) {
            err = "--fnfl-single-resident on runs without the expert cache: not with --fnfl-cached-tp";
            return nullptr;
        }
        if (params.config.kv_host) {
            err = "--fnfl-single-resident on keeps the KV on the device: not with --fnfl-kv-host";
            return nullptr;
        }
        if (params.n_parallel > 4) {
            err = "FNFL serves 1 to 4 slots on one card with the experts resident (MS1: the shared KV pool); the "
                  "slot count is " + std::to_string(params.n_parallel);
            return nullptr;
        }
    }
    // MXMU1: two slots on one card with the host-backed KV; every other cached or host-KV launch serves one slot
    if (params.n_parallel > 1 && cached_cfg && !pooled_one) {
        const fnfl_config & cf = params.config;
        if (cf.cached_tp) {
            err =
                "FNFL serves one slot with --fnfl-cached-tp (multi-user cached TP is not built); launch it with -np 1";
        } else if (cf.single_card < 0) {
            err = "FNFL serves one slot with --fnfl-kv-host on resident TP; launch it with -np 1";
        } else if (!cf.kv_host) {
            err = "FNFL serves two slots on one card only with --fnfl-kv-host (each slot's history in host memory); "
                  "add it or launch with -np 1";
        } else if (params.n_parallel > 2) {
            err = "FNFL serves at most two slots on one card (MXMU1): the slot count is " +
                  std::to_string(params.n_parallel) + " (-np / --parallel)";
        }
        if (!err.empty()) {
            return nullptr;
        }
    }
    // Bundled MTP (e.g., Qwen4 UD-Q4_K_XL) carries blk.40.* in the main shards; if absent, open_model refuses missing draft tensors.
    // KV8: the 8-bit KV on resident TP (Config A, and KV8-1: one card with the experts resident), and its default
    // there (Amendment 1); the expert-cached configurations and the host KV keep BF16
    fnfl_kv_choice kvc;
    if (!fnfl_kv_format(params.config, kvc, err)) {
        return nullptr;
    }
    const bool kv_q8 = kvc.q8;
    err = check_shapes(g);
    if (!err.empty()) {
        return nullptr;
    }
#ifndef FNFL_HIP
    {
        const int32_t check_devs[2] = {
            params.config.single_card >= 0 ? params.config.single_card : 0,
            params.config.single_card >= 0 ? params.config.single_card : 1,
        };
        const int32_t n_check = params.config.single_card >= 0 ? 1 : 2;
#ifdef FNFL_PASCAL
        // a Pascal build (sm_61 or -DFNFL_PASCAL=ON): 48 KiB shared-memory selects, cooperative grids capped at the
        // device's resident CTAs (at most 30 SMs), wall-clock poll timeouts; sm_60+ runs it
        for (int32_t i = 0; i < n_check; ++i) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, check_devs[i]) == cudaSuccess && prop.major < 6) {
                err = std::string("qwen4exp: device ") + std::to_string(check_devs[i]) + " (" + prop.name +
                      ", sm_" + std::to_string(prop.major) + std::to_string(prop.minor) +
                      ") is older than Pascal; the Qwen4 kernels need sm_60+ (this build is the Pascal one).";
                return nullptr;
            }
            (void) cudaGetLastError();
        }
        fprintf(stderr, "FNFL: Pascal (sm_61) 30-SM / 48 KiB mode active\n");
#else
        for (int32_t i = 0; i < n_check; ++i) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, check_devs[i]) == cudaSuccess) {
                if (prop.major < 7) {
                    err = std::string("qwen4exp: device ") + std::to_string(check_devs[i]) + " (" + prop.name +
                          ", sm_" + std::to_string(prop.major) + std::to_string(prop.minor) +
                          ") has 48 KiB max shared memory per block and " + std::to_string(prop.multiProcessorCount) +
                          " SMs; this build's Qwen4 persistent kernels require sm_70+ (>=64 KiB dynamic shared memory). "
                          "To run qwen4exp on Pascal, rebuild with ./tools/install.sh --cuda --arch 61 (or cmake "
                          "-DFNFL_PASCAL=ON). On Pascal, Chinook also supports Qwen3.5/Qwen3.8 (qwen35 + DFlash2) and "
                          "Gemma 4 (gemma4 + MTP).";
                    return nullptr;
                }
#if !defined(FNFL_SMEM_64K)
                if (prop.sharedMemPerBlockOptin < size_t(96) * 1024) {
                    err = std::string("qwen4exp: device ") + std::to_string(check_devs[i]) + " (" + prop.name +
                          ", sm_" + std::to_string(prop.major) + std::to_string(prop.minor) +
                          ") supports at most " + std::to_string(prop.sharedMemPerBlockOptin / 1024) +
                          " KiB dynamic shared memory per block, but this build uses 96 KiB Volta/Ampere/Ada layouts. "
                          "Rebuild for Turing with ./tools/install.sh --cuda --arch 75 (or cmake -DFNFL_TURING=ON).";
                    return nullptr;
                }
#endif
            }
            (void) cudaGetLastError();
        }
#ifdef FNFL_TURING
        fprintf(stderr, "FNFL: Turing (sm_75) 64 KiB shared-memory mode active\n");
#endif
#endif
    }
#endif
    meta = fnfl_model_meta();
    meta.arch = g.arch;
    meta.name = g.name;
    meta.chat_template = g.chat_template;
    meta.chat_template_tool_use = g.chat_template_tool_use;
    meta.format_name = g.format_name;
    meta.n_ctx_train = (int32_t)g.n_ctx_train;
    meta.n_embd = (int32_t)g.n_embd;
    meta.n_params = g.n_params;
    meta.size = g.size;

    // one slot: the context, at most the training context. MU1: with more slots no split: the context is the shared
    // KV pool's cells and every slot's logical context, so a lone user has all of it
    const int32_t max_slot_ctx = std::min(meta.n_ctx_train, fn::qsa::max_cells);
    const int32_t n_ctx = params.n_ctx > 0 ? params.n_ctx : max_slot_ctx;
    meta.n_ctx_slot = std::min(n_ctx, max_slot_ctx);
    meta.n_slots = params.n_parallel;
    if (params.n_parallel > 1 && (!cached_cfg || pooled_one) && meta.n_ctx_slot % fn::model::kv_page_cells != 0) {
        err = "FNFL with more than one slot (MU1) needs a context (-c) that is a multiple of " +
              std::to_string(fn::model::kv_page_cells) + " cells (the KV pool's page); it is " +
              std::to_string(meta.n_ctx_slot);
        return nullptr;
    }
    // KV8: in q8 the shared pool is the whole -c (up to the 8-bit cells' room), each slot's context still at most
    // the training context; in bf16 the pool stays a slot's
    const int32_t pool_cells = kv_q8 && params.n_parallel > 1 ? n_ctx : 0;
    if (pool_cells % fn::model::kv_page_cells != 0) {
        err = "--fnfl-kv-format q8 with more than one slot needs a context (-c) that is a multiple of " +
              std::to_string(fn::model::kv_page_cells) + " cells (the KV pool's page); it is " + std::to_string(n_ctx);
        return nullptr;
    }

    fn::runtime::engine_config c;
    c.model_path = params.model_path;
    c.ple_gguf   = params.config.ple_gguf;
    const int32_t one = params.config.single_card;
    // SR1: one card with the routed experts resident (both logical cards on the device, no expert cache)
    const bool resident_one = one >= 0 && params.config.single_resident == 1;
    meta.single_resident    = resident_one;
    meta.adaptive_d         = params.config.adaptive_d;
    const bool cached = (one >= 0 && !resident_one) || params.config.cached_tp;
    // ME3: the settings table (fn/cache_settings.h), as the driver parses it, read back at startup
    fn::settings::values sv;
    std::string sv_text;
    if (!fnfl_settings(params.config, sv, sv_text, err)) {
        return nullptr;
    }
    fprintf(stderr, "FNFL: %s", sv_text.c_str());
    c.eager = sv.executor == "eager"; // ME3: --fnfl-expert-executor (the graphs unless eager)
    // FNFL_JOINT_ROUTER_TC=0 (test switch): the joint rounds' router as the lone launch (bitwise), so every joint lane's
    // tokens are its lone run's and outputs do not depend on which rounds ran jointly
    if (const char * e = std::getenv("FNFL_JOINT_ROUTER_TC"); e != nullptr && e[0] == '0') {
        c.joint_router_tc = false;
        fprintf(stderr, "FNFL: joint router on the lone (bitwise) launch (FNFL_JOINT_ROUTER_TC=0)\n");
    }
    fn::dense::set_route_norm_k(params.config.route_norm_k);
    if (fn::dense::route_norm_k() > 0) {
        fprintf(stderr, "FNFL: routed top-k %d (trained %d); --fnfl-route-norm-k %d: Eq. 4 token_alpha, weights p_i / "
                        "sum(top-%d p)\n", fn::dense::route_used, fn::n_expert_used_train, fn::dense::route_norm_k(),
                fn::dense::route_norm_k());
        if (fn::dense::route_norm_k() != fn::n_expert_used_train) {
            fprintf(stderr, "FNFL: warning: --fnfl-route-norm-k %d differs from checkpoint trained top-k %d\n",
                    fn::dense::route_norm_k(), fn::n_expert_used_train);
        }
    } else {
        fprintf(stderr, "FNFL: routed top-k %d (trained %d)%s\n", fn::dense::route_used, fn::n_expert_used_train,
                params.config.route_norm_k > 0 ? "; --fnfl-route-norm-k at or above the routed top-k: off" : "");
    }
    if (params.config.deterministic) {
        c.joint_router_tc = false;
        if (cached) {
            sv.split_fixed      = 1.0;
            sv.split_auto       = 0;
            sv.prompt_cpu_share = 0.0;
            fprintf(stderr,
                    "FNFL: deterministic mode (--fnfl-deterministic): GPU-only expert misses "
                    "(split_fixed=1, prompt_cpu_share=0), lone joint router\n");
        } else {
            fprintf(stderr, "FNFL: deterministic mode (--fnfl-deterministic): lone joint router\n");
        }
    }
    const int32_t resolved_chunk =
        fn::model::resolve_prompt_chunk_rows(params.config.prompt_chunk_rows, one >= 0, cached);
    c.short_read = cached ? sv.short_read : 0;
    if (cached && sv.prompt_chunk > resolved_chunk) {
        fprintf(stderr, "FNFL: clamping --fnfl-expert-prompt-chunk %d to --fnfl-prompt-chunk %d\n",
                sv.prompt_chunk, resolved_chunk);
    }
    c.prompt_chunk = std::min(sv.prompt_chunk, resolved_chunk);
    if (cached) { // ME1: one device or cached TP, the routed experts from the expert cache
        const fnfl_config cf = params.config;
        c.experts = [cf, sv](fn::model::model & mm, const fn::model::service_hook & hook,
                             std::string & e2) -> std::unique_ptr<fn::model::expert_service> {
            fn::runtime::expert_cache_options o;
            o.reserve_bytes = int64_t(cf.expert_reserve_mib) << 20; // ME3: --fnfl-expert-reserve-mib
            fn::runtime::apply_settings(sv, o);
            o.pool_bytes = cf.expert_pool_mib >= 0 ? int64_t(cf.expert_pool_mib) << 20 : -1;
            o.device_cap_bytes = cf.device_cap_mib >= 0 ? int64_t(cf.device_cap_mib) << 20 : -1;
            o.cpu_workers = (cf.deterministic && cf.expert_cpu < 0 && o.worker_cpus.empty()) ? 0 : cf.expert_cpu;
            o.profile = cf.expert_profile;
            o.profile_save = cf.expert_profile_save;
            o.swap_overlap = cf.expert_swap_overlap;
            o.before_pool = hook;
            auto x = std::make_unique<fn::runtime::expert_cache>();
            if (!x->init(mm, o, e2)) {
                return nullptr;
            }
            x->set_settings_json(fn::settings::json(sv));
            fprintf(stderr, "FNFL: %s: %s", cf.single_card >= 0 ? "--fnfl-single-card" : "--fnfl-cached-tp",
                    x->plan_text().c_str());
            return x;
        };
    }
    c.n_ctx_slot = meta.n_ctx_slot;
    const bool mtp_on = params.config.spec_d > 0 && (params.config.dflash2_path.empty() || params.config.hybrid);
    c.draft.on = mtp_on;
    // SP2's switch: dense (DA-TC) unless the server names sparse
    c.draft.attention = params.config.draft_attention.empty() ? "dense" : params.config.draft_attention;
    c.spec_d = params.config.spec_d;
    c.adaptive_d        = params.config.adaptive_d;
    c.adaptive_window   = params.config.adaptive_window;
    c.adaptive_cooldown = params.config.adaptive_cooldown;
    c.adaptive_margin   = params.config.adaptive_margin;
    c.dflash2_path      = params.config.dflash2_path;
    c.dflash2_tap_pre   = params.config.dflash2_tap_pre;
    c.dflash2_tau       = params.config.dflash2_tau;
    c.mtp_tau           = params.config.mtp_tau;
    c.dflash2_retrieve  = params.config.dflash2_retrieve;
    c.dflash2_far_cap   = params.config.dflash2_far_cap;
    c.hybrid            = params.config.hybrid;
    c.symbolic_draft    = params.config.symbolic_draft || env_is("CHINOOK_SYMBOLIC_DRAFT", "1");
    c.symbolic_tok.token_to_piece = params.tokenizer.token_to_piece;
    c.symbolic_tok.encode         = params.tokenizer.encode;
    c.small_read_rows = params.config.small_read_rows;  // MUP1
    c.draft.subset = params.config.draft_subset.empty()
                         ? resolve_default_subset(/*allow_empty=*/!mtp_on)
                         : params.config.draft_subset;
    c.eog = params.eog_ids;
    for (const int32_t id : params.config.test_eog) {
        if (std::find(c.eog.begin(), c.eog.end(), id) == c.eog.end()) {
            c.eog.push_back(id);
        }
    }
    c.test_fail_step = params.config.test_fail_step;
    c.temp = params.temperature;
    c.top_k = params.top_k;
    c.top_p = params.top_p;
    c.min_p = params.min_p;
    c.penalty_last_n = (params.penalty_last_n > 0 && c.n_ctx_slot > 0 && params.penalty_last_n > c.n_ctx_slot)
                           ? c.n_ctx_slot
                           : params.penalty_last_n;
    c.penalty_repeat = params.penalty_repeat;
    c.penalty_freq = params.penalty_freq;
    c.penalty_present = params.penalty_present;
    c.log_steps = params.config.check_state;

    fn::loader::load_params lp;
    lp.model_path    = params.model_path;
    lp.draft_path    = params.draft_path;
    lp.ple_gguf      = params.config.ple_gguf;
    lp.lora_adapters = params.lora_adapters;
    lp.skip_draft    = !mtp_on;
    if (one >= 0) {
        lp.device[0] = one;
        lp.device[1] = one;
    }
    lp.expert_cache = cached;
    lp.kv_host = params.config.kv_host;
    lp.vision_host = params.config.vision_host;                  // VISH: the host CPU projector encoder
    lp.vision_host_threads = params.config.vision_host_threads;
    lp.vision_host_slice   = params.config.vision_host_slice;   // VISH
    lp.vision_host_cpus    = params.config.vision_host_cpus;    // VISH
    lp.vision_host_f16     = params.config.vision_host_f16;     // VISH
    lp.vision_host_cache_mb = params.config.vision_host_cache_mb; // VISH
    lp.n_slots = params.n_parallel; // MU1
    lp.prompt_chunk_rows = params.config.prompt_chunk_rows;
    lp.kv_window = sv.kv_window; // ME3: --fnfl-kv-window
    lp.kv_q8 = kv_q8;            // KV8
    if (params.config.qsa_cert) {
        fn::qsa::set_cert_enabled(true);
    }
    lp.qsa_cert = fn::qsa::cert_enabled(); // Feature #13: --fnfl-qsa-cert / CHINOOK_QSA_CERT=1
    if (lp.qsa_cert) {
        fprintf(stderr, "FNFL: --fnfl-qsa-cert on (SYM_INT8 + seeded 16-subset certified exact QSA rejection)\n");
    }
    lp.pool_cells = pool_cells;
    lp.mmproj       = params.config.mmproj;  // VIS1 Stage B
    c.mmproj        = params.config.mmproj;
    auto e          = std::make_unique<fnfl_engine>();
    if (split_k != 0) {
        // TTTS1: this box the front: layers 0 .. k - 1 (with the embeddings; the head and the draft are the back's)
        lp.win.lo   = 0;
        lp.win.hi   = split_k - 1;
        lp.win.head = false;
        e->split    = std::make_unique<fnfl_split_side>();
        if (!e->split->buf.alloc(params.n_parallel, nullptr, err)) {
            err = "the split's boundary buffers: " + err;
            return nullptr;
        }
        c.stage     = 1;
        c.stage_buf = e->split->buf.slot;
    }
    fprintf(stderr, "FNFL: --fnfl-kv-format %s%s\n", kvc.line.c_str(),
            kv_q8 ? "; KV8: int8 K and V codes, an FP16 scale a group of 64; the draft KV and index keys BF16/F16"
                  : "");
    fprintf(stderr, "FNFL: --fnfl-prompt-chunk %d%s\n", resolved_chunk,
            params.config.prompt_chunk_rows > 0 ? ""
            : resolved_chunk != fn::model::prompt_chunk_rows ? " (FNFL_SINGLE_CHUNK)"
                                                             : " (default)");
    if (!params.config.ple_table.empty() && !fn::runtime::ple_residency_parse(params.config.ple_table, lp.ple_table)) {
        err = "--fnfl-ple-table is lazy or full, not '" + params.config.ple_table + "'";
        return nullptr;
    }
    // the exchange switches, before the rings are made (fn/xchg/xchg.h)
    if (!params.config.hmix_route.empty() && params.config.hmix_route != "peer" && params.config.hmix_route != "host") {
        err = "--fnfl-hmix-route is peer or host, not '" + params.config.hmix_route + "'";
        return nullptr;
    }
    fn::xchg::set_hmix_host(params.config.hmix_route == "host");
    fn::xchg::set_hc_packed(params.config.hc_packed);
    const std::string & hc_route = params.config.hc_route;
    if (!hc_route.empty() && hc_route != "peer" && hc_route != "pull" && hc_route != "host") {
        err = "--fnfl-hc-route is peer, pull or host, not '" + hc_route + "'";
        return nullptr;
    }
    if (!hc_route.empty() && hc_route != "peer" && !params.config.hc_packed) {
        err = "--fnfl-hc-route " + hc_route + " needs --fnfl-hc-packed on";
        return nullptr;
    }
    fn::xchg::set_hc_host(hc_route == "host");
    fn::hc::set_hc_pull(hc_route == "pull");
    if (params.config.lookup >= 0) {
        fn::runtime::set_lookup(params.config.lookup);
    }
    fprintf(stderr, "FNFL: --fnfl-lookup %d (lookup drafts: %s)\n", fn::runtime::lookup_min_match(),
            fn::runtime::lookup_min_match() > 0 ? "on" : "off");
    fprintf(stderr, "FNFL: --fnfl-symbolic-draft %s (W<=7 symbolic refactor drafter; tokenizer %s)\n",
            c.symbolic_draft ? "on" : "off (default)",
            c.symbolic_tok.valid() ? "ready" : "none");
    fn::model::graph_copy_skip(params.config.graph_copy_skip);
#ifdef FNFL_HIP
    // ROCm does not support capturing cross-device streams into a single multi-GPU prompt graph.
    const bool use_prompt_graphs = false;
#else
    const bool use_prompt_graphs = params.config.prompt_graphs;
#endif
    fn::model::prompt_graphs(use_prompt_graphs);
    fn::hc::set_hc_up_staged(params.config.hc_up_staged);
    fn::dense::set_dense_grouped(params.config.dense_grouped);
    fprintf(stderr,
            "FNFL: --fnfl-hmix-route %s; --fnfl-hc-packed %s; --fnfl-hc-route %s; --fnfl-graph-copy-skip %s; "
            "--fnfl-prompt-graphs %s; --fnfl-hc-up-staged %s; --fnfl-dense-grouped %s\n",
            params.config.hmix_route.empty() ? "peer (default)" : params.config.hmix_route.c_str(),
            params.config.hc_packed ? "on" : "off (default)", hc_route.empty() ? "peer (default)" : hc_route.c_str(), params.config.graph_copy_skip ? "on" : "off (default)",
            use_prompt_graphs ? "on (default)" : "off (HIP default)", params.config.hc_up_staged ? "on" : "off (default)",
            params.config.dense_grouped ? "on" : "off (default)");
    if (!params.config.ple_gguf.empty()) {
        fprintf(stderr, "FNFL: --fnfl-ple-gguf %s\n", params.config.ple_gguf.c_str());
    }
    {
        fn::runtime::ple_params ple_check;
        if (!fn::runtime::read_ple_params(lp.model_path, ple_check, err, lp.ple_gguf)) {
            err = "PLE: " + err;
            return nullptr;
        }
    }
    fn::loader::run_load_report lr;
    auto m = std::make_unique<fn::model::model>();
    if (!fn::loader::load_for_run(lp, c.n_ctx_slot, *m, lr, err)) {
        err = "load: " + err;
        return nullptr;
    }
    fprintf(stderr,
            "FNFL: model loaded in %.2f s (open %.2f, fill %.2f, reserve %.2f) at %d cells; free %.3f / %.3f GiB\n",
            lr.total_s, lr.open_s, lr.fill_s, lr.reserve_s, c.n_ctx_slot, double(lr.free_after[0]) / 1073741824.0,
            double(lr.free_after[1]) / 1073741824.0);
    fprintf(stderr, "FNFL: --fnfl-ple-table %s%s\n", fn::runtime::ple_residency_name(lp.ple_table),
            params.config.ple_table.empty() ? " (default)" : "");
    {
        const int32_t t_ple = fn::model::model::find("per_layer_token_embd.weight");
        if (t_ple >= 0 && m->ple_table != nullptr && m->ple_bytes > 0) {
            fprintf(stderr, "FNFL: PLE table format: %s (%.2f GiB, %s)\n", m->tp(t_ple).format,
                    double(m->ple_bytes) / 1073741824.0,
                    m->ple_owned.data() == nullptr ? "in-place mmap" : "owned host buffer");
        }
    }
    for (const std::string & line : fn::loader::ple_table_lines(lr)) {
        fprintf(stderr, "FNFL: %s\n", line.c_str());
    }
    // STALL: a lazy table is read in behind the server, so a prompt's gather does not wait on the disk
    fprintf(stderr, "FNFL: --fnfl-ple-warm %s\n", params.config.ple_warm ? "on (default)" : "off");
    if (lp.ple_table == fn::runtime::ple_residency::lazy && params.config.ple_warm && m->ple_table != nullptr &&
        m->ple_bytes > 0) {
        auto warm = std::make_shared<fn::runtime::ple_warm>();
        if (warm->start(m->ple_table, m->ple_bytes, true)) {
            m->ple_warm = warm;
        }
    }
    fprintf(stderr, "FNFL: %s\n", fn::loader::draft_expert_line(*m).c_str()); // ME7
    for (const std::string & line : fn::loader::conversion_lines(*m)) {
        fprintf(stderr, "FNFL: %s\n", line.c_str());
    }
    fprintf(stderr, "FNFL: %s\n", fn::loader::router_f16_line(*m).c_str());   // FMS5
    if (!e->rt.init(std::move(m), c, err)) {
        err = "engine: " + err;
        return nullptr;
    }
    {
        uint8_t fp[fn::runtime::ctx_fp_bytes] = {};
        compute_engine_state_fp(e->rt.test_model(), c, params, fp);
        e->rt.set_state_fingerprint(fp);
        fprintf(stderr, "FNFL: state blob fingerprint %s (v%u)\n",
                fn::runtime::ctx_fp_hex(fp, 8).c_str(), fn::runtime::ctx_blob_version);
    }
    if (split_k != 0) {
        // TTTS1: X-HELLO with the follower (connecting while it loads), the buffers mapped, the crossing on the
        // prefiller, the leader and its pipeline
        fnfl_split_side & s = *e->split;
        namespace lk        = fn::xchg::link;
        namespace st        = fn::runtime::stage;
        lk::options lo;
        lo.leader    = true;
        lo.addr      = params.config.split_addr;
        lo.port      = static_cast<uint16_t>(params.config.split_port);
        lo.timeout_s = 60.0;
        lo.connect_s = 1800.0;
        lk::set_text(lo.me.commit, sizeof lo.me.commit, params.config.split_commit);
        lk::set_text(lo.me.digest, sizeof lo.me.digest, params.config.split_digest);
        const std::string settings = st::hello_settings(split_k, params.n_parallel, c.n_ctx_slot, pool_cells, kv_q8,
                                                        c.spec_d, c.draft.attention, c.eog, !c.mmproj.empty());
        lk::set_text(lo.me.model, sizeof lo.me.model,
                     st::hello_files(e->rt.test_model()) + "/" + st::hello_hash(settings));
        lo.me.split = split_k;
        lo.me.slots = params.n_parallel;
        fprintf(stderr,
                "FNFL: TTTS1 split at k %d: this box the front (layers 0 .. %d), the follower the back at %s:%d; the "
                "shared settings: %s; UCX_TLS=%s UCX_NET_DEVICES=%s\n",
                split_k, split_k - 1, lo.addr.c_str(), int(lo.port), settings.c_str(),
                getenv("UCX_TLS") ? getenv("UCX_TLS") : "(unset)",
                getenv("UCX_NET_DEVICES") ? getenv("UCX_NET_DEVICES") : "(unset)");
        fflush(stderr);
        if (!s.link.start(lo, err)) {
            err = "the split's link: " + err;
            return nullptr;
        }
        s.port = st::link_port(s.link);
        for (auto & sl : s.buf.slot) {
            for (uint8_t * p : sl) {
                if (!s.port->map(p, size_t(fn::model::stage_bytes(fn::round::max_rows)), err)) {
                    err = "the split's buffers: " + err;
                    return nullptr;
                }
            }
        }
        if (!s.cross.init(*s.port, true, split_k, err)) {
            err = "the split's crossing: " + err;
            return nullptr;
        }
        e->rt.prefill_driver().set_stage(&s.cross);
        if (!s.lead.init(e->rt, *s.port, s.cross, err)) {
            err = "the split's leader: " + err;
            return nullptr;
        }
        s.pipe = std::make_unique<st::pipeline>(s.lead);
        fprintf(stderr,
                "FNFL: TTTS1 split: connected (X-HELLO: commit %s, device code %s); transport %s; two pipelined "
                "groups of up to four; one read at a time (no other-reader lane on the split)\n",
                params.config.split_commit.empty() ? "(none given)" : params.config.split_commit.c_str(),
                params.config.split_digest.empty() ? "(none given)" : params.config.split_digest.c_str(),
                s.link.transport().c_str());
    }
    fprintf(stderr, "%s; state check %s (SV1 test switch)\n", e->rt.settings().c_str(),
            params.config.check_state ? "on" : "off");
    if (params.n_parallel > 1 && e->rt.test_model().pool != nullptr) {
        startup_ledger(e->rt.test_model(), e->rt, lr);
        meta.pool_cells = e->rt.test_model().pool->capacity_cells();
        meta.pool_page_cells = e->rt.test_model().pool->page_cells();
    } else if (params.n_parallel > 1) {
        startup_ledger_one_card(e->rt.test_model(), e->rt, lr); // MXMU1: no pool (each slot's KV its own)
    }
    fflush(stderr);
    return e.release();
}

// Chinook: the autoconfig's adjustments on a copy (explicit flags win), then the engine for the GGUF's arch
fnfl_engine * fnfl_load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) {
    if (params.config.split_layer != 0 && !params.lora_adapters.empty()) {
        err = "FNFL: --lora and --lora-scaled cannot be used with --fnfl-split-layer because the follower does not load adapters";
        return nullptr;
    }
    fnfl_load_params p = params;
    if (!chinook_autoconfig(p, err)) {
        return nullptr;
    }
    fnfl_engine * e = fnfl_load_impl(p, meta, err);
    if (e != nullptr) {
        meta.full_vocab_sampling = e->standalone();
        // the context_over_budget check's numbers (each engine's loader fills its meta)
        e->n_ctx_slot = meta.n_ctx_slot > 0 ? meta.n_ctx_slot : !e->standalone() ? e->rt.config().n_ctx_slot : 0;
        e->n_slots    = std::max(1, meta.n_slots);
        e->name       = e->q35 != nullptr  ? "qwen35" :
                        e->q35m != nullptr ? "qwen35moe" :
                        e->g4 != nullptr   ? "gemma4" :
                        e->glm4 != nullptr ? "glm4moe" :
                        e->bm3 != nullptr  ? "bailingmoe3" :
                        e->mg != nullptr   ? "muse-glimmer" :
#ifdef FNFL_HAVE_NEMOCHONK
                        e->nc != nullptr   ? "nemochonk" :
#endif
                                             meta.arch;
        if (e->split != nullptr) {
            e->name += "-split";
        }
    }
    return e;
}

fnfl_status fnfl_set_sampling(fnfl_engine * engine, int32_t slot, const fnfl_sampling & params, std::string & err) {
    glue_err_reset(engine);
    if (engine == nullptr) {
        err = "no engine";
        return FNFL_BAD_REQUEST;
    }
    if (engine->g4 != nullptr)   return engine->g4->set_sampling(slot, params, err);
    if (engine->q35 != nullptr)  return engine->q35->set_sampling(slot, params, err);
    if (engine->q35m != nullptr) return engine->q35m->set_sampling(slot, params, err);
    if (engine->glm4 != nullptr) return engine->glm4->set_sampling(slot, params, err);
    if (engine->bm3 != nullptr)  return engine->bm3->set_sampling(slot, params, err);
    if (engine->ink2 != nullptr) return engine->ink2->set_sampling(slot, params, err);
    if (engine->mg != nullptr)   return engine->mg->set_sampling(slot, params, err);
#ifdef FNFL_HAVE_NEMOCHONK
    if (engine->nc != nullptr)   return engine->nc->set_sampling(slot, params, err);
#endif
    fn::runtime::request_options o;
    o.sampling.temp = params.temperature;
    o.sampling.top_k = params.top_k;
    o.sampling.top_p = params.top_p;
    o.sampling.min_p = params.min_p;
    const int32_t max_pen_n = engine->n_ctx_slot > 0 ? engine->n_ctx_slot : params.n_ctx;
    o.sampling.penalty_last_n = (params.penalty_last_n > 0 && max_pen_n > 0 && params.penalty_last_n > max_pen_n)
                                    ? max_pen_n
                                    : params.penalty_last_n;
    o.sampling.penalty_repeat = params.penalty_repeat;
    o.sampling.penalty_freq = params.penalty_freq;
    o.sampling.penalty_present = params.penalty_present;
    o.sampling.seed = params.seed;
    o.sampling.request = 0;
    o.max_tokens = params.max_tokens;
    o.n_ctx = params.n_ctx;
    o.ignore_eos = params.ignore_eos;
    o.think.budget = params.reasoning_budget;
    o.think.loop_detect = params.reasoning_loop_detect;
    o.think.open = params.think_open;
    o.think.close = params.think_close;
    o.think.ends = params.think_ends;
    o.think.open_at_start = params.think_open_at_start;
    o.think.utf8 = params.think_utf8;
    o.think.message = params.think_message;
    o.think.lead = params.think_lead;
    o.think.tail = params.think_tail;
    if (engine->split != nullptr) {
        const fnfl_status st = to_status(engine->split->pipe->set_sampling(slot, o));
        if (st != FNFL_OK) {
            err = engine->split->lead.error();
        }
        return st;
    }
    const fnfl_status st = to_status(engine->rt.set_sampling(slot, o));
    if (st != FNFL_OK) {
        err = engine->rt.error();
    }
    return st;
}

struct fnfl_image {
    std::shared_ptr<const fn::vision::prepared>             p;
    std::shared_ptr<const fn::vision::muse::prepared_image> mp;
};

int32_t fnfl_image_token() {
    return fn::runtime::image_token;
}

int32_t fnfl_engine_image_token(const fnfl_engine * engine) {
    if (engine != nullptr && engine->mg != nullptr) {
        return fn::vision::muse::k_patch_token_id;
    }
    return fn::runtime::image_token;
}

const char * fnfl_engine_image_start_tag(const fnfl_engine * engine) {
    if (engine != nullptr && engine->mg != nullptr) {
        return fn::vision::muse::k_image_start;
    }
    return "<|vision_start|>";
}

const char * fnfl_engine_image_end_tag(const fnfl_engine * engine) {
    if (engine != nullptr && engine->mg != nullptr) {
        return fn::vision::muse::k_image_end;
    }
    return "<|vision_end|>";
}

fnfl_image * fnfl_image_prepare(const uint8_t *           data,
                                size_t                    n,
                                const fnfl_image_limits & limits,
                                fnfl_image_info &         info,
                                std::string &             err) {
    info = fnfl_image_info();
    fn::vision::limits lim;
    lim.max_bytes              = limits.max_bytes;
    lim.max_decoded            = limits.max_decoded;
    lim.max_side               = limits.max_side;
    lim.max_images             = limits.max_images;
    auto                     p = std::make_shared<fn::vision::prepared>();
    const fn::vision::status s = fn::vision::prepare(data, n, lim, *p);
    if (s != fn::vision::status::ok) {
        err = fn::vision::status_text(s);
        return nullptr;
    }
    info.nx        = p->nx;
    info.ny        = p->ny;
    info.width     = p->src.w;
    info.height    = p->src.h;
    info.resized_w = p->size.w;
    info.resized_h = p->size.h;
    auto * out     = new fnfl_image;
    out->p         = std::move(p);
    return out;
}

fnfl_image * fnfl_engine_image_prepare(const fnfl_engine *       engine,
                                       const uint8_t *           data,
                                       size_t                    n,
                                       const fnfl_image_limits & limits,
                                       fnfl_image_info &         info,
                                       std::string &             err) {
    if (engine != nullptr && engine->mg != nullptr) {
        info = fnfl_image_info();
        fn::vision::limits lim;
        lim.max_bytes   = limits.max_bytes;
        lim.max_decoded = limits.max_decoded;
        lim.max_side    = limits.max_side;
        lim.max_images  = limits.max_images;
        const int32_t max_tok = (engine->mg_vision != nullptr) ? engine->mg_vision->max_tokens() : 1024;
        auto mp = std::make_shared<fn::vision::muse::prepared_image>();
        const fn::vision::status s = fn::vision::muse::prepare_image(data, n, lim, max_tok, *mp);
        if (s != fn::vision::status::ok) {
            err = fn::vision::status_text(s);
            return nullptr;
        }
        info.nx        = mp->nx;
        info.ny        = mp->ny;
        info.width     = mp->src.w;
        info.height    = mp->src.h;
        info.resized_w = mp->size.w;
        info.resized_h = mp->size.h;
        auto * out     = new fnfl_image;
        out->mp        = std::move(mp);
        return out;
    }
    return fnfl_image_prepare(data, n, limits, info, err);
}

void fnfl_image_free(fnfl_image * image) {
    delete image;
}

bool fnfl_vision(const fnfl_engine * engine) {
    if (engine == nullptr) return false;
    if (engine->mg != nullptr) {
        return engine->mg_vision != nullptr && engine->mg_vision->ready();
    }
    return !engine->standalone() && !engine->rt.config().mmproj.empty();
}

namespace {

// the read's images as the engine takes them (null: none)
bool prompt_images(const fnfl_prompt_image * images, int32_t n_images, std::vector<fn::runtime::prompt_image> & out) {
    out.clear();
    if (n_images < 0 || (n_images > 0 && images == nullptr)) {
        return false;
    }
    for (int32_t i = 0; i < n_images; ++i) {
        if (images[i].image == nullptr) {
            return false;
        }
        fn::runtime::prompt_image pi;
        pi.span.cell = images[i].cell;
        pi.img       = images[i].image->p;
        out.push_back(std::move(pi));
    }
    return true;
}

}  // namespace

// Chinook context_over_budget: the slot's whole prompt (the reused prefix and the new tokens) against the loaded
// engine's context per slot (fnfl_model_meta::n_ctx_slot; 0: unknown, not checked). Over it: the typed error kept as
// the glue's last error, true. active_slots is the engine's slot count (MU1's shared pool: every slot's logical
// context is the whole pool)
static bool context_over(fnfl_engine * engine, int32_t n_tokens, int32_t n_reuse) {
    const int64_t total = int64_t(std::max(n_reuse, 0)) + int64_t(std::max(n_tokens, 0));
    if (engine->n_ctx_slot <= 0 || total <= engine->n_ctx_slot) {
        return false;
    }
    engine->glue_err = fn::admission::format_context_over_budget(int32_t(std::min<int64_t>(total, INT32_MAX)),
                                                                 engine->n_ctx_slot, engine->n_slots,
                                                                 engine->name.c_str());
    return true;
}

// an engine's own FNFL_NO_CONTEXT (the pool or the slot's room): the typed numbers first, the engine's reason after
static void enrich_no_context(fnfl_engine * engine, int32_t n_tokens, int32_t n_reuse) {
    const std::string why = fnfl_last_error(engine);
    if (fn::admission::is_context_over_budget(why)) {
        return;
    }
    const int64_t total = int64_t(std::max(n_reuse, 0)) + int64_t(std::max(n_tokens, 0));
    engine->glue_err = fn::admission::format_context_over_budget(int32_t(std::min<int64_t>(total, INT32_MAX)),
                                                                 engine->n_ctx_slot, engine->n_slots,
                                                                 engine->name.c_str()) +
                       (why.empty() ? std::string() : "; engine: " + why);
}

static fnfl_status prefill_core(fnfl_engine *                                  engine,
                                int32_t                                        slot,
                                const int32_t *                                tokens,
                                int32_t                                        n_tokens,
                                int32_t                                        n_reuse,
                                const std::vector<fn::runtime::prompt_image> & im,
                                int32_t *                                      n_processed,
                                fnfl_progress                                  progress,
                                void *                                         user);

fnfl_status fnfl_prefill(fnfl_engine * engine, int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                         int32_t * n_processed, fnfl_progress progress, void * user) {
    return fnfl_prefill_images(engine, slot, tokens, n_tokens, n_reuse, nullptr, 0, n_processed, progress, user);
}

fnfl_status fnfl_prefill_images(fnfl_engine *             engine,
                                int32_t                   slot,
                                const int32_t *           tokens,
                                int32_t                   n_tokens,
                                int32_t                   n_reuse,
                                const fnfl_prompt_image * images,
                                int32_t                   n_images,
                                int32_t *                 n_processed,
                                fnfl_progress             progress,
                                void *                    user) {
    glue_err_reset(engine);
    std::vector<fn::runtime::prompt_image> im;
    if (engine == nullptr || !prompt_images(images, n_images, im)) {
        return FNFL_BAD_REQUEST;
    }
    // Chinook: a prompt over the slot's context is refused before any engine work, with the typed numbers (the server
    // maps FNFL_NO_CONTEXT to its exceed-context error); the engine's own FNFL_NO_CONTEXT gets them too
    if (context_over(engine, n_tokens, n_reuse)) {
        return FNFL_NO_CONTEXT;
    }
    fnfl_status st = FNFL_OK;
    if (engine->g4 != nullptr) {
        st = engine->g4->prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
    } else if (engine->q35 != nullptr) {
        st = engine->q35->prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
    } else if (engine->q35m != nullptr) {
        st = engine->q35m->prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
    } else if (engine->glm4 != nullptr) {
        st = engine->glm4->prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
    } else if (engine->bm3 != nullptr) {
        st = engine->bm3->prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
    } else if (engine->ink2 != nullptr) {
        st = engine->ink2->prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
    } else if (engine->mg != nullptr) {
        if (n_images > 0) {
            if (engine->mg_vision == nullptr || !engine->mg_vision->ready()) {
                engine->glue_err = "muse_glimmer: image input requires --mmproj";
                return FNFL_BAD_REQUEST;
            }
            std::vector<int32_t>                                   offs(static_cast<size_t>(n_images));
            std::vector<int32_t>                                   ntoks(static_cast<size_t>(n_images));
            std::vector<std::shared_ptr<const std::vector<float>>> owned(static_cast<size_t>(n_images));
            std::vector<const float *>                             ptrs(static_cast<size_t>(n_images));
            for (int32_t i = 0; i < n_images; ++i) {
                if (images[i].image == nullptr || images[i].image->mp == nullptr) {
                    engine->glue_err = "muse_glimmer: invalid image handle";
                    return FNFL_BAD_REQUEST;
                }
                std::string verr;
                if (!engine->mg_vision->encode(*images[i].image->mp, owned[static_cast<size_t>(i)], verr)) {
                    engine->glue_err = verr;
                    return FNFL_ERROR;
                }
                offs[static_cast<size_t>(i)]  = static_cast<int32_t>(images[i].cell);
                ntoks[static_cast<size_t>(i)] = images[i].image->mp->nx * images[i].image->mp->ny;
                const size_t need_el = static_cast<size_t>(ntoks[static_cast<size_t>(i)]) *
                                       static_cast<size_t>(engine->mg_vision->proj_dim());
                if (owned[static_cast<size_t>(i)] == nullptr || owned[static_cast<size_t>(i)]->size() != need_el) {
                    engine->glue_err = "muse_glimmer: vision encoder returned mismatched embedding size";
                    return FNFL_ERROR;
                }
                ptrs[static_cast<size_t>(i)]  = owned[static_cast<size_t>(i)]->data();
            }
            st = engine->mg->prefill_with_embeds(slot, tokens, n_tokens, n_reuse,
                                                 offs.data(), ptrs.data(), ntoks.data(), n_images,
                                                 n_processed, progress, user);
        } else {
            st = engine->mg->prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
        }
#ifdef FNFL_HAVE_NEMOCHONK
    } else if (engine->nc != nullptr) {
        if (n_images > 0) {
            engine->glue_err = "nemochonk: image input is not supported yet";
            return FNFL_BAD_REQUEST;
        }
        st = engine->nc->prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
#endif
    } else {
        st = prefill_core(engine, slot, tokens, n_tokens, n_reuse, im, n_processed, progress, user);
    }
    if (st == FNFL_NO_CONTEXT) {
        enrich_no_context(engine, n_tokens, n_reuse);
    }
    return st;
}

// the core engine's prefill (resident TP, cached, or the split's leader)
static fnfl_status prefill_core(fnfl_engine *                                  engine,
                                int32_t                                        slot,
                                const int32_t *                                tokens,
                                int32_t                                        n_tokens,
                                int32_t                                        n_reuse,
                                const std::vector<fn::runtime::prompt_image> & im,
                                int32_t *                                      n_processed,
                                fnfl_progress                                  progress,
                                void *                                         user) {
    const std::vector<fn::runtime::prompt_image> * imp = im.empty() ? nullptr : &im;
    int32_t n = 0;
    fn::runtime::prefill_progress on_chunk;
    if (progress != nullptr) {
        on_chunk = [progress, user](int64_t from, int64_t done, int64_t total) {
            return progress(user, static_cast<int32_t>(from), static_cast<int32_t>(done), static_cast<int32_t>(total));
        };
    }
    // TTTS1: the split reads the prompt on both boxes (no progress calls: its chunks cross to the follower)
    const fnfl_status st = engine->split != nullptr ?
                               to_status(engine->split->pipe->prefill(slot, tokens, n_tokens, n_reuse, n, imp)) :
                               to_status(engine->rt.prefill(slot, tokens, n_tokens, n_reuse, n, on_chunk, imp));
    if (n_processed != nullptr) {
        *n_processed = n;
    }
    return st;
}

// GLFL16 thinking budget: the slot's last step's accounting (the split's leader engine records its steps too)
static void think_of(const fnfl_engine * engine, int32_t slot, fnfl_step_result & result) {
    if (slot >= 0 && slot < engine->rt.n_slots()) {
        engine->rt.think_step(slot, result.think_add, result.think_forced, result.think_extra);
    }
}

uint32_t fnfl_think_utf8_entry(int32_t token, const char * bytes, size_t n) {
    return fn::think::utf8_entry(token, bytes, n);
}

// P1: the state blob for the server's prompt cache; the split pipe (TTTS1) does not carry blobs
int64_t fnfl_state_bytes(fnfl_engine * engine, int32_t slot, std::string & err) {
    if (engine != nullptr) {
        if (engine->q35 != nullptr)  return engine->q35->state_size(slot, err);
        if (engine->q35m != nullptr) return engine->q35m->state_size(slot, err);
        if (engine->g4 != nullptr)   return engine->g4->state_size(slot, err);
        if (engine->glm4 != nullptr) return engine->glm4->state_size(slot, err);
        if (engine->bm3 != nullptr)  return engine->bm3->state_size(slot, err);
        if (engine->ink2 != nullptr) return engine->ink2->state_size(slot, err);
        if (engine->mg != nullptr)   return engine->mg->state_size(slot, err);
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr)   { err = "nemochonk: external state blobs not supported (uses internal prefix checkpoints)"; return -1; }
#endif
    }
    if (engine == nullptr || slot < 0 || slot >= engine->rt.n_slots()) {
        err = "state bytes: no such slot";
        return -1;
    }
    if (engine->split != nullptr) {
        err = "state blob: the split pipe (TTTS1) does not carry blobs";
        return -1;
    }
    return engine->rt.prefill_driver().state_bytes(engine->rt.test_target(slot), err);
}

fnfl_status fnfl_state_dump(fnfl_engine * engine, int32_t slot, void * dst, int64_t bytes, std::string & err) {
    if (engine != nullptr) {
        if (engine->q35 != nullptr)  return engine->q35->state_dump(slot, dst, bytes, err);
        if (engine->q35m != nullptr) return engine->q35m->state_dump(slot, dst, bytes, err);
        if (engine->g4 != nullptr)   return engine->g4->state_save(slot, dst, bytes, err);
        if (engine->glm4 != nullptr) return engine->glm4->state_save(slot, dst, bytes, err);
        if (engine->bm3 != nullptr)  return engine->bm3->state_save(slot, dst, bytes, err);
        if (engine->ink2 != nullptr) return engine->ink2->state_save(slot, dst, bytes, err);
        if (engine->mg != nullptr)   return engine->mg->state_dump(slot, dst, bytes, err);
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr)   { err = "nemochonk: external state blobs not supported"; return FNFL_NOT_BUILT; }
#endif
    }
    if (engine == nullptr || slot < 0 || slot >= engine->rt.n_slots() || dst == nullptr || bytes < 1) {
        err = "state dump: no such slot or buffer";
        return FNFL_BAD_REQUEST;
    }
    if (engine->split != nullptr) {
        err = "state blob: the split pipe (TTTS1) does not carry blobs";
        return FNFL_NOT_BUILT;
    }
    return engine->rt.prefill_driver().state_dump(engine->rt.test_target(slot),
                                                  static_cast<uint8_t *>(dst), bytes, err)
               ? FNFL_OK
               : FNFL_ERROR;
}

fnfl_status fnfl_state_adopt(fnfl_engine * engine, int32_t slot, const void * src, int64_t bytes,
                             const int32_t * pfx, int64_t n_pfx, std::string & err) {
    if (engine != nullptr) {
        if (engine->q35 != nullptr)  return engine->q35->state_adopt(slot, src, bytes, pfx, n_pfx, err);
        if (engine->q35m != nullptr) return engine->q35m->state_adopt(slot, src, bytes, pfx, n_pfx, err);
        if (engine->g4 != nullptr)   return engine->g4->state_load(slot, src, bytes, pfx, n_pfx, err);
        if (engine->glm4 != nullptr) return engine->glm4->state_load(slot, src, bytes, pfx, n_pfx, err);
        if (engine->bm3 != nullptr)  return engine->bm3->state_load(slot, src, bytes, pfx, n_pfx, err);
        if (engine->ink2 != nullptr) return engine->ink2->state_load(slot, src, bytes, pfx, n_pfx, err);
        if (engine->mg != nullptr)   return engine->mg->state_adopt(slot, src, bytes, pfx, n_pfx, err);
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr)   { err = "nemochonk: external state blobs not supported"; return FNFL_NOT_BUILT; }
#endif
    }
    if (engine == nullptr || slot < 0 || slot >= engine->rt.n_slots() || src == nullptr || bytes < 1 ||
        pfx == nullptr || n_pfx < 1) {
        err = "state adopt: no such slot, blob or prefix";
        return FNFL_BAD_REQUEST;
    }
    if (engine->split != nullptr) {
        err = "state blob: the split pipe (TTTS1) does not carry blobs";
        return FNFL_NOT_BUILT;
    }
    const fnfl_status st =
        to_status(engine->rt.state_adopt(slot, src, bytes, std::vector<int32_t>(pfx, pfx + n_pfx)));
    if (st != FNFL_OK) {
        err = engine->rt.error();
    }
    return st;
}

bool fnfl_state_adoptable(fnfl_engine * engine, int32_t slot) {
    if (engine == nullptr || engine->split != nullptr) {
        return false;
    }
    if (engine->mg != nullptr) {
        if (slot != 0) return false;
        fnfl_pool_report pr;
        return engine->mg->pool(pr) && !pr.busy[0];
    }
    if (engine->standalone()) {
        return false;
    }
    return engine->rt.state_adoptable(slot);
}

bool fnfl_state_fingerprint(fnfl_engine * engine, uint8_t out[32], uint64_t * out_u64) {
    if (engine == nullptr || engine->split != nullptr) {
        return false;
    }
    uint8_t tmp[fn::runtime::ctx_fp_bytes] = {};
    if (engine->mg != nullptr) {
        if (!engine->mg->state_fingerprint(tmp)) {
            return false;
        }
    } else if (engine->standalone()) {
        return false;
    } else if (!engine->rt.state_fingerprint(tmp)) {
        return false;
    }
    if (out != nullptr) {
        std::memcpy(out, tmp, fn::runtime::ctx_fp_bytes);
    }
    if (out_u64 != nullptr) {
        *out_u64 = fn::runtime::ctx_fp_u64(tmp);
    }
    return true;
}

uint64_t fnfl_prompt_key(const int32_t * tokens, int64_t n_tokens) {
    if (tokens == nullptr || n_tokens <= 0) {
        return 0;
    }
    return fn::runtime::token_key(tokens, n_tokens);
}

struct fnfl_pc_store {
    struct write_job {
        uint64_t                                    prefix_hash = 0;
        int64_t                                     n_tokens    = 0;
        std::shared_ptr<const std::vector<uint8_t>> blob;
    };
    struct verified_id {
        fn::runtime::cart_key key;
        int64_t               created_ns = 0;
        bool operator==(const verified_id & o) const { return key == o.key && created_ns == o.created_ns; }
    };

    static constexpr size_t   kMaxQueueItems = 2;
    static constexpr uint64_t kMaxQueueBytes = 4ull << 30;
    static constexpr size_t   kMaxVerified   = 256;

    fn::runtime::cartridge_store store;
    uint64_t                     model_fp = 0;
    mutable std::mutex           mu;
    std::condition_variable      cv;
    std::deque<write_job>        queue;
    uint64_t                     queued_bytes    = 0;
    uint64_t                     in_flight_bytes = 0;
    bool                         has_in_flight   = false;
    fn::runtime::cart_key        in_flight_key{};
    std::deque<verified_id>      verified; // already XXH64-verified in this process lifetime (while flock is held)
    bool                         stopping = false;
    int64_t                      n_write_dropped = 0;
    int64_t                      n_write_errors  = 0;
    std::thread                  writer;

    bool is_verified_locked(const fn::runtime::cart_key & k, int64_t created_ns) const {
        const verified_id id{k, created_ns};
        return std::find(verified.begin(), verified.end(), id) != verified.end();
    }

    void mark_verified_locked(const fn::runtime::cart_key & k, int64_t created_ns) {
        const verified_id id{k, created_ns};
        if (std::find(verified.begin(), verified.end(), id) != verified.end()) {
            return;
        }
        verified.push_back(id);
        while (verified.size() > kMaxVerified) {
            verified.pop_front();
        }
    }

    void writer_loop() {
        for (;;) {
            write_job             job;
            fn::runtime::cart_key key{};
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return stopping || !queue.empty(); });
                if (queue.empty()) {
                    return; // stopping && queue drained
                }
                job = std::move(queue.front());
                queue.pop_front();
                const uint64_t jbytes = uint64_t(job.blob->size());
                queued_bytes -= jbytes;
                key = fn::runtime::cart_key{model_fp, job.prefix_hash, job.n_tokens};
                if (store.contains(key)) {
                    store.touch_key(key);
                    continue;
                }
                has_in_flight   = true;
                in_flight_key   = key;
                in_flight_bytes = jbytes;
            }
            // Write temp file, hash, and fsync outside the index lock so adopt_best() never stalls on disk I/O.
            fn::runtime::cart_staged staged;
            std::string              werr;
            const bool               prep_ok = store.prepare_put(
                key, job.blob->data(), int64_t(job.blob->size()), staged, werr);
            std::vector<std::string> victims;
            std::string              committed_path;
            int64_t                  atime_ns  = 0;
            bool                     commit_ok = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                has_in_flight   = false;
                in_flight_bytes = 0;
                if (prep_ok) {
                    const int64_t created_ns = staged.created_ns;
                    commit_ok = store.commit_put_locked(staged, victims, committed_path, atime_ns, werr);
                    if (commit_ok) {
                        mark_verified_locked(key, created_ns);
                    } else {
                        ++n_write_errors;
                        fprintf(stderr, "fnfl-pc-disk: commit failed for %lld tokens (%s)\n",
                                (long long) key.n_tokens, werr.c_str());
                    }
                } else {
                    ++n_write_errors;
                    fprintf(stderr, "fnfl-pc-disk: write failed for %lld tokens (%s)\n",
                            (long long) key.n_tokens, werr.c_str());
                }
            }
            // Unlink evicted multi-GB victims, fsync directory, and stamp atime outside the index lock.
            if (commit_ok) {
                store.finish_put(victims, committed_path, atime_ns);
            }
        }
    }
};

fnfl_pc_store * fnfl_pc_store_open(const char * dir, uint64_t quota_bytes, uint64_t model_fp,
                                   bool durable, std::string & err) {
    if (dir == nullptr || dir[0] == '\0' || model_fp == 0) {
        err = "fnfl-pc-disk: empty directory or unset model fingerprint";
        return nullptr;
    }
    auto s = std::make_unique<fnfl_pc_store>();
    s->model_fp = model_fp;
    fn::runtime::cartridge_store_cfg cfg;
    cfg.dir            = dir;
    cfg.quota_bytes    = quota_bytes;
    cfg.durable        = durable;
    cfg.require_fsb1   = true;
    cfg.exclusive_lock = true;
    if (!s->store.init(cfg, err)) {
        return nullptr;
    }
    try {
        s->writer = std::thread([raw = s.get()]() { raw->writer_loop(); });
    } catch (const std::exception & ex) {
        s->store.close();
        err = std::string("fnfl-pc-disk: failed to start writer thread: ") + ex.what();
        return nullptr;
    }
    return s.release();
}

void fnfl_pc_store_close(fnfl_pc_store * store) {
    if (store == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(store->mu);
        store->stopping = true;
    }
    store->cv.notify_all();
    if (store->writer.joinable()) {
        store->writer.join();
    }
    store->store.close();
    delete store;
}

bool fnfl_pc_store_would_accept(fnfl_pc_store * store, uint64_t prefix_hash, int64_t n_tokens,
                                int64_t blob_bytes, std::string & err) {
    err.clear();
    if (store == nullptr || n_tokens <= 0 || blob_bytes <= 0) {
        err = "fnfl-pc-disk: bad arguments";
        return false;
    }
    const fn::runtime::cart_key key{store->model_fp, prefix_hash, n_tokens};
    std::lock_guard<std::mutex> lk(store->mu);
    if (store->stopping) {
        err = "fnfl-pc-disk: store closing";
        return false;
    }
    const uint64_t quota  = store->store.cfg().quota_bytes;
    const uint64_t fbytes = uint64_t(fn::runtime::cart_payload_off) + uint64_t(blob_bytes);
    if (quota != 0 && fbytes > quota) {
        err = "fnfl-pc-disk: blob exceeds disk quota";
        return false;
    }
    if (store->store.contains(key)) {
        store->store.touch_key(key);
        err = "already persisted";
        return false; // no GPU dump needed
    }
    if (store->has_in_flight && store->in_flight_key == key) {
        err = "already in flight";
        return false;
    }
    for (const auto & q : store->queue) {
        if (q.prefix_hash == prefix_hash && q.n_tokens == n_tokens) {
            err = "already queued";
            return false;
        }
    }
    const uint64_t pending = store->queued_bytes + store->in_flight_bytes;
    if (store->queue.size() >= fnfl_pc_store::kMaxQueueItems ||
        (pending > 0 && pending + uint64_t(blob_bytes) > fnfl_pc_store::kMaxQueueBytes)) {
        ++store->n_write_dropped;
        err = "fnfl-pc-disk: async write queue full";
        return false;
    }
    return true;
}

bool fnfl_pc_store_put_async(fnfl_pc_store * store, uint64_t prefix_hash, int64_t n_tokens,
                             std::shared_ptr<const std::vector<uint8_t>> blob, std::string & err) {
    if (store == nullptr || !blob || blob->empty() || n_tokens <= 0) {
        err = "fnfl-pc-disk: bad put arguments";
        return false;
    }
    // Validate that the FSB1 header agrees with the disk key before persisting.
    {
        fn::runtime::ctx_blob_head             bh;
        std::vector<fn::runtime::ctx_blob_sec> bs;
        std::string                            berr;
        if (!fn::runtime::ctx_blob_read(blob->data(), int64_t(blob->size()), bh, bs, berr)) {
            err = "fnfl-pc-disk: invalid FSB1 blob (" + berr + ")";
            return false;
        }
        if (bh.n != n_tokens || bh.key != prefix_hash) {
            err = "fnfl-pc-disk: blob header (n=" + std::to_string(bh.n) + ") disagrees with key (n=" +
                  std::to_string(n_tokens) + ")";
            return false;
        }
    }
    const fn::runtime::cart_key key{store->model_fp, prefix_hash, n_tokens};
    std::lock_guard<std::mutex> lk(store->mu);
    if (store->stopping) {
        err = "fnfl-pc-disk: store closing";
        return false;
    }
    const uint64_t quota  = store->store.cfg().quota_bytes;
    const uint64_t fbytes = uint64_t(fn::runtime::cart_payload_off) + uint64_t(blob->size());
    if (quota != 0 && fbytes > quota) {
        err = "fnfl-pc-disk: blob exceeds disk quota";
        return false;
    }
    if (store->store.contains(key)) {
        store->store.touch_key(key);
        return true; // already persisted; LRU refreshed with zero disk write
    }
    if (store->has_in_flight && store->in_flight_key == key) {
        return true;
    }
    for (const auto & q : store->queue) {
        if (q.prefix_hash == prefix_hash && q.n_tokens == n_tokens) {
            return true;
        }
    }
    const uint64_t pending = store->queued_bytes + store->in_flight_bytes;
    if (store->queue.size() >= fnfl_pc_store::kMaxQueueItems ||
        (pending > 0 && pending + uint64_t(blob->size()) > fnfl_pc_store::kMaxQueueBytes)) {
        ++store->n_write_dropped;
        err = "fnfl-pc-disk: async write queue full";
        return false;
    }
    store->queued_bytes += uint64_t(blob->size());
    store->queue.push_back(fnfl_pc_store::write_job{prefix_hash, n_tokens, std::move(blob)});
    store->cv.notify_one();
    return true;
}

int64_t fnfl_pc_store_adopt_best(fnfl_pc_store * store, fnfl_engine * engine, int32_t slot,
                                 const int32_t * task_tokens, int64_t n_task_tokens,
                                 int64_t min_n_tokens, int64_t max_n_tokens,
                                 int64_t & out_bytes, double & out_verify_ms,
                                 double & out_adopt_ms, std::string & err) {
    out_bytes     = 0;
    out_verify_ms = 0.0;
    out_adopt_ms  = 0.0;
    err.clear();
    if (store == nullptr || engine == nullptr || task_tokens == nullptr || n_task_tokens <= 1) {
        return -1;
    }
    const int64_t cap_n = std::min(n_task_tokens - 1, max_n_tokens);
    if (cap_n <= min_n_tokens) {
        return -1;
    }
    // Cheap idle preflight BEFORE touching disk or hashing multi-GB payloads on the task thread.
    if (!fnfl_state_adoptable(engine, slot)) {
        return -1;
    }

    // Collect distinct candidate token lengths stored for this model_fp under the index lock.
    std::vector<int64_t> lengths;
    {
        std::lock_guard<std::mutex> lk(store->mu);
        for (const auto & e : store->store.entries()) {
            if (e.key.model_fp == store->model_fp && e.key.n_tokens > min_n_tokens && e.key.n_tokens <= cap_n) {
                lengths.push_back(e.key.n_tokens);
            }
        }
    }
    if (lengths.empty()) {
        return 0;
    }
    std::sort(lengths.begin(), lengths.end());
    lengths.erase(std::unique(lengths.begin(), lengths.end()), lengths.end());

    // Single linear FNV-1a pass over task_tokens[0..lengths.back()) matching fn::runtime::token_key().
    std::vector<std::pair<int64_t, uint64_t>> candidates;
    candidates.reserve(lengths.size());
    uint64_t h = 0xcbf29ce484222325ull;
    int64_t  i = 0;
    for (const int64_t target_n : lengths) {
        for (; i < target_n; ++i) {
            const uint32_t v = static_cast<uint32_t>(task_tokens[i]);
            for (int32_t b = 0; b < 4; ++b) {
                h = (h ^ ((v >> (8 * b)) & 0xffu)) * 0x100000001b3ull;
            }
        }
        candidates.emplace_back(target_n, h);
    }

    // Filter to keys actually present, deepest first.
    std::vector<fn::runtime::cart_key> hits;
    {
        std::lock_guard<std::mutex> lk(store->mu);
        for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
            const fn::runtime::cart_key k{store->model_fp, it->second, it->first};
            if (store->store.contains(k)) {
                hits.push_back(k);
            }
        }
        if (hits.empty()) {
            store->store.record_miss();
            return 0;
        }
    }

    uint8_t engine_fp[fn::runtime::ctx_fp_bytes] = {};
    const bool have_fp = fnfl_state_fingerprint(engine, engine_fp, nullptr);

    using clk = std::chrono::steady_clock;
    for (const fn::runtime::cart_key & k : hits) {
        fn::runtime::mapped_cartridge mapped;
        std::string                   oerr;
        bool                          already_verified = false;
        {
            std::lock_guard<std::mutex> lk(store->mu);
            if (!store->store.open_mapped(k, mapped, oerr)) {
                err = oerr;
                continue;
            }
            already_verified = store->is_verified_locked(k, mapped.head().created_ns);
        }
        const int64_t created_ns = mapped.head().created_ns;

        // Cheap FSB1 header, 256-bit engine_fp, and 128-bit prefix checks BEFORE hashing the full payload.
        fn::runtime::ctx_blob_head             bh;
        std::vector<fn::runtime::ctx_blob_sec> bs;
        std::string                            berr;
        if (!mapped.blob(bh, bs, berr) || fn::runtime::ctx_blob_extent(bh, bs) > mapped.size() ||
            bh.n != k.n_tokens || bh.key != k.prefix_hash ||
            (have_fp && std::memcmp(bh.engine_fp, engine_fp, fn::runtime::ctx_fp_bytes) != 0)) {
            mapped.reset();
            std::lock_guard<std::mutex> lk(store->mu);
            store->store.quarantine_entry(k, created_ns, /*adjust_hit_to_miss=*/true);
            err = !berr.empty() ? berr
                  : (bh.n != k.n_tokens || bh.key != k.prefix_hash)
                        ? "fnfl-pc-disk: FSB1 header disagrees with cartridge key"
                        : "fnfl-pc-disk: 256-bit engine fingerprint mismatch";
            fprintf(stderr, "fnfl-pc-disk: quarantined incompatible cartridge at %lld tokens (%s)\n",
                    (long long) k.n_tokens, err.c_str());
            continue;
        }
        const uint64_t pfx_xxh = fn::runtime::xxh64(task_tokens, size_t(k.n_tokens) * sizeof(int32_t));
        if (bh.tok_xxh64 != pfx_xxh) {
            // Different prompt colliding on 64-bit FNV-1a: valid cartridge for another prompt, do not quarantine.
            mapped.reset();
            continue;
        }

        if (!already_verified) {
            const auto  t_v0 = clk::now();
            std::string verr;
            const bool  vok = store->store.verify_mapped(mapped, verr);
            out_verify_ms   = std::chrono::duration<double, std::milli>(clk::now() - t_v0).count();
            if (!vok) {
                mapped.reset();
                std::lock_guard<std::mutex> lk(store->mu);
                store->store.quarantine_entry(k, created_ns, /*adjust_hit_to_miss=*/true);
                err = verr;
                fprintf(stderr, "fnfl-pc-disk: quarantined corrupt cartridge at %lld tokens (%s)\n",
                        (long long) k.n_tokens, verr.c_str());
                continue;
            }
            std::lock_guard<std::mutex> lk(store->mu);
            store->mark_verified_locked(k, created_ns);
        } else {
            out_verify_ms = 0.0;
        }

        const auto        t_a0 = clk::now();
        std::string       aerr;
        const fnfl_status st = fnfl_state_adopt(engine, slot, mapped.data(), mapped.size(),
                                                task_tokens, k.n_tokens, aerr);
        out_adopt_ms = std::chrono::duration<double, std::milli>(clk::now() - t_a0).count();
        if (st == FNFL_OK) {
            out_bytes = mapped.size();
            return k.n_tokens;
        }
        err = aerr;
        // Stop on the first engine-level adopt refusal (busy, NO_CONTEXT, or geometry error) so we never
        // burn seconds hashing shallower candidates on the server task thread.
        fprintf(stderr, "fnfl-pc-disk: adopt stopped at %lld tokens (%s); falling back\n",
                (long long) k.n_tokens, aerr.c_str());
        return -1;
    }
    return 0;
}

bool fnfl_pc_store_stats_get(const fnfl_pc_store * store, fnfl_pc_store_stats & out) {
    out = fnfl_pc_store_stats{};
    if (store == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lk(store->mu);
    const auto & st     = store->store.stats();
    out.entries         = int64_t(store->store.entries().size());
    out.used_bytes      = store->store.used_bytes();
    out.quota_bytes     = store->store.cfg().quota_bytes;
    out.n_put           = st.n_put;
    out.n_hit           = st.n_hit;
    out.n_miss          = st.n_miss;
    out.n_evicted       = st.n_evicted;
    out.n_quarantined   = st.n_quarantined;
    out.n_tmp_removed   = st.n_tmp_removed;
    out.n_write_dropped = store->n_write_dropped;
    out.n_write_errors  = store->n_write_errors;
    return true;
}

fnfl_status fnfl_step(fnfl_engine * engine, int32_t slot, fnfl_step_result & result) {
    glue_err_reset(engine);
    result = fnfl_step_result();
    if (engine == nullptr) {
        return FNFL_BAD_REQUEST;
    }
    if (engine->g4 != nullptr)   return engine->g4->step(slot, result);
    if (engine->q35 != nullptr)  return engine->q35->step(slot, result);
    if (engine->q35m != nullptr) return engine->q35m->step(slot, result);
    if (engine->glm4 != nullptr) return engine->glm4->step(slot, result);
    if (engine->bm3 != nullptr)  return engine->bm3->step(slot, result);
    if (engine->ink2 != nullptr) return engine->ink2->step(slot, result);
    if (engine->mg != nullptr)   return engine->mg->step(slot, result);
#ifdef FNFL_HAVE_NEMOCHONK
    if (engine->nc != nullptr)   return engine->nc->step(slot, result);
#endif
    if (engine->split != nullptr) {
        // one slot's step on the split: a group of one, synchronous
        fn::runtime::joint_step_out out;
        engine->split->pipe->step_one(slot, out);
        for (int32_t j = 0; j < out.n_out; ++j) {
            result.tokens[j] = out.out[j];
        }
        result.n_tokens = out.n_out;
        result.end      = out.end;
        result.d        = out.d;
        result.a        = out.a;
        result.lookup   = out.lookup;
        result.symbolic = out.symbolic;
        think_of(engine, slot, result);
        return to_status(out.st);
    }
    const fnfl_status st = to_status(engine->rt.step(slot, result.tokens, result.n_tokens, result.end,
                                                     &result.d, &result.a, &result.lookup, &result.symbolic));
    think_of(engine, slot, result);
    return st;
}

fnfl_status fnfl_step_joint(fnfl_engine * engine, const int32_t * slots, int32_t n, fnfl_step_result * results,
                            fnfl_status * status, std::string * errors) {
    glue_err_reset(engine);
    if (engine == nullptr || slots == nullptr || results == nullptr || status == nullptr || errors == nullptr ||
        n < 1 || n > 4) {
        return FNFL_BAD_REQUEST;
    }
    if (engine->standalone()) {
        for (int32_t k = 0; k < n; ++k) {
            if (engine->g4 != nullptr) {
                status[k] = engine->g4->step(slots[k], results[k]);
                errors[k] = status[k] == FNFL_OK ? std::string() : engine->g4->last_error();
            } else if (engine->q35 != nullptr) {
                status[k] = engine->q35->step(slots[k], results[k]);
                errors[k] = status[k] == FNFL_OK ? std::string() : engine->q35->last_error();
            } else if (engine->q35m != nullptr) {
                status[k] = engine->q35m->step(slots[k], results[k]);
                errors[k] = status[k] == FNFL_OK ? std::string() : engine->q35m->last_error();
            } else if (engine->glm4 != nullptr) {
                status[k] = engine->glm4->step(slots[k], results[k]);
                errors[k] = status[k] == FNFL_OK ? std::string() : engine->glm4->last_error();
            } else if (engine->bm3 != nullptr) {
                status[k] = engine->bm3->step(slots[k], results[k]);
                errors[k] = status[k] == FNFL_OK ? std::string() : engine->bm3->last_error();
            } else if (engine->ink2 != nullptr) {
                status[k] = engine->ink2->step(slots[k], results[k]);
                errors[k] = status[k] == FNFL_OK ? std::string() : engine->ink2->last_error();
            } else if (engine->mg != nullptr) {
                status[k] = engine->mg->step(slots[k], results[k]);
                errors[k] = status[k] == FNFL_OK ? std::string() : engine->mg->last_error();
#ifdef FNFL_HAVE_NEMOCHONK
            } else {
                status[k] = engine->nc->step(slots[k], results[k]);
                errors[k] = status[k] == FNFL_OK ? std::string() : engine->nc->last_error();
#endif
            }
        }
        return FNFL_OK;
    }
    if (engine->split != nullptr) {
        // TTTS8: the split steps its writers through fnfl_step_pipe (and a lone one through fnfl_step); a joint call
        // here would bypass the pipeline's finished steps, so it is refused, never run
        for (int32_t k = 0; k < n; ++k) {
            results[k] = fnfl_step_result();
            status[k]  = FNFL_BAD_REQUEST;
            errors[k]  = "fnfl_step_joint on the split: its writers step through fnfl_step_pipe";
        }
        return FNFL_BAD_REQUEST;
    }
    fn::runtime::joint_step_out out[4];
#ifdef FNFL_PASCAL
    // Check duplicate slots across the whole call before chunking (matches step_joint_body's non-Pascal contract).
    for (int32_t k = 0; k < n; ++k) {
        for (int32_t q = 0; q < k; ++q) {
            if (slots[q] == slots[k]) {
                for (int32_t i = 0; i < n; ++i) {
                    results[i] = fnfl_step_result();
                    status[i]  = FNFL_BAD_REQUEST;
                    errors[i]  = "step_joint: duplicate slot " + std::to_string(slots[k]);
                }
                return FNFL_BAD_REQUEST;
            }
        }
    }
    // Pascal 48 KiB shared-memory cap: dense joint_kernel fits <= 2 lanes (R <= 10 at K <= 3072).
    // Step 3-4 active slots in chunks of <= 2 so -np 4 works seamlessly on Pascal.
    for (int32_t off = 0; off < n; off += 2) {
        const int32_t cnt = std::min<int32_t>(2, n - off);
        engine->rt.step_joint(slots + off, cnt, out + off);
    }
#else
    engine->rt.step_joint(slots, n, out);
#endif
    for (int32_t k = 0; k < n; ++k) {
        results[k] = fnfl_step_result();
        for (int32_t j = 0; j < out[k].n_out; ++j) {
            results[k].tokens[j] = out[k].out[j];
        }
        results[k].n_tokens = out[k].n_out;
        results[k].end      = out[k].end;
        results[k].d        = out[k].d;
        results[k].a        = out[k].a;
        results[k].lookup   = out[k].lookup;
        results[k].symbolic = out[k].symbolic;
        status[k]           = to_status(out[k].st);
        errors[k]           = out[k].why;
        think_of(engine, slots[k], results[k]);
    }
    return FNFL_OK;
}

void fnfl_range_push(const char * name) {
    nvtxRangePushA(name);
}

void fnfl_range_pop() {
    nvtxRangePop();
}

bool fnfl_is_split(const fnfl_engine * engine) {
    return engine != nullptr && engine->split != nullptr;
}

fnfl_status fnfl_step_pipe(fnfl_engine *      engine,
                           const int32_t *    slots,
                           int32_t            n,
                           fnfl_step_result * results,
                           fnfl_status *      status,
                           std::string *      errors,
                           bool *             done) {
    glue_err_reset(engine);
    if (engine == nullptr || engine->split == nullptr || slots == nullptr || results == nullptr || status == nullptr ||
        errors == nullptr || done == nullptr || n < 1 || n > fn::runtime::max_split_slots) {
        return FNFL_BAD_REQUEST;
    }
    fn::runtime::nvtx_range     nr("fnfl.step_pipe");
    fn::runtime::joint_step_out out[fn::runtime::max_split_slots];
    bool                        fin[fn::runtime::max_split_slots] = {};
    engine->split->pipe->step(slots, n, out, fin);
    for (int32_t k = 0; k < n; ++k) {
        results[k] = fnfl_step_result();
        done[k]    = fin[k];
        status[k]  = FNFL_OK;
        errors[k].clear();
        if (!fin[k]) {
            continue;
        }
        for (int32_t j = 0; j < out[k].n_out; ++j) {
            results[k].tokens[j] = out[k].out[j];
        }
        results[k].n_tokens = out[k].n_out;
        results[k].end = out[k].end;
        results[k].d = out[k].d;
        results[k].a = out[k].a;
        results[k].lookup = out[k].lookup;
        results[k].symbolic = out[k].symbolic;
        status[k] = to_status(out[k].st);
        errors[k] = out[k].why;
        think_of(engine, slots[k], results[k]);
    }
    return FNFL_OK;
}

fnfl_status fnfl_truncate(fnfl_engine * engine, int32_t slot, int32_t n_keep) {
    glue_err_reset(engine);
    if (engine == nullptr) {
        return FNFL_BAD_REQUEST;
    }
    if (engine->g4 != nullptr)   return engine->g4->truncate(slot, n_keep);
    if (engine->q35 != nullptr)  return engine->q35->truncate(slot, n_keep);
    if (engine->q35m != nullptr) return engine->q35m->truncate(slot, n_keep);
    if (engine->glm4 != nullptr) return engine->glm4->truncate(slot, n_keep);
    if (engine->bm3 != nullptr)  return engine->bm3->truncate(slot, n_keep);
    if (engine->ink2 != nullptr) return engine->ink2->truncate(slot, n_keep);
    if (engine->mg != nullptr)   return engine->mg->truncate(slot, n_keep);
#ifdef FNFL_HAVE_NEMOCHONK
    if (engine->nc != nullptr)   return engine->nc->truncate(slot, n_keep);
#endif
    if (engine->split != nullptr) {
        return to_status(engine->split->pipe->truncate(slot, n_keep));
    }
    return to_status(engine->rt.truncate(slot, n_keep));
}

std::string fnfl_last_error(const fnfl_engine * engine) {
    if (engine != nullptr && !engine->glue_err.empty()) {
        return engine->glue_err;
    }
    if (engine != nullptr) {
        if (engine->g4 != nullptr)   return engine->g4->last_error();
        if (engine->q35 != nullptr)  return engine->q35->last_error();
        if (engine->q35m != nullptr) return engine->q35m->last_error();
        if (engine->glm4 != nullptr) return engine->glm4->last_error();
        if (engine->bm3 != nullptr)  return engine->bm3->last_error();
        if (engine->ink2 != nullptr) return engine->ink2->last_error();
        if (engine->mg != nullptr)   return engine->mg->last_error();
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr)   return engine->nc->last_error();
#endif
    }
    if (engine != nullptr && engine->split != nullptr) {
        const std::string & e = engine->split->lead.error();
        return engine->split->lead.lost() ? engine->split->lead.lost_why() : e.empty() ? engine->rt.error() : e;
    }
    return engine == nullptr ? std::string("no engine") : engine->rt.error();
}

fnfl_status fnfl_slot_tokens(const fnfl_engine * engine, int32_t slot, std::vector<int32_t> & tokens,
                             int32_t & pending) {
    if (engine == nullptr) {
        return FNFL_BAD_REQUEST;
    }
    if (engine->g4 != nullptr)   return engine->g4->slot_tokens(slot, tokens, pending);
    if (engine->q35 != nullptr)  return engine->q35->slot_tokens(slot, tokens, pending);
    if (engine->q35m != nullptr) return engine->q35m->slot_tokens(slot, tokens, pending);
    if (engine->glm4 != nullptr) return engine->glm4->slot_tokens(slot, tokens, pending);
    if (engine->bm3 != nullptr)  return engine->bm3->slot_tokens(slot, tokens, pending);
    if (engine->ink2 != nullptr) return engine->ink2->slot_tokens(slot, tokens, pending);
    if (engine->mg != nullptr)   return engine->mg->slot_tokens(slot, tokens, pending);
#ifdef FNFL_HAVE_NEMOCHONK
    if (engine->nc != nullptr)   return engine->nc->slot_tokens(slot, tokens, pending);
#endif
    if (engine->split != nullptr) {
        // the slot's group in flight ends first (the shell checks between calls)
        engine->split->pipe->settle(slot);
    }
    return to_status(engine->rt.history(slot, tokens, pending));
}

void fnfl_release(fnfl_engine * engine) {
    delete engine;
}

// ---- MU1 ----

static int32_t read_begin_any(fnfl_engine *                                  engine,
                              int32_t                                        slot,
                              const int32_t *                                tokens,
                              int32_t                                        n_tokens,
                              int32_t                                        n_reuse,
                              const std::vector<fn::runtime::prompt_image> & im,
                              int32_t *                                      n_processed);

int32_t fnfl_read_begin(fnfl_engine * engine, int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                        int32_t * n_processed) {
    return fnfl_read_begin_images(engine, slot, tokens, n_tokens, n_reuse, nullptr, 0, n_processed);
}

int32_t fnfl_read_begin_images(fnfl_engine *             engine,
                               int32_t                   slot,
                               const int32_t *           tokens,
                               int32_t                   n_tokens,
                               int32_t                   n_reuse,
                               const fnfl_prompt_image * images,
                               int32_t                   n_images,
                               int32_t *                 n_processed) {
    glue_err_reset(engine);
    if (engine != nullptr && engine->mg != nullptr && n_images > 0) {
        if (images == nullptr || engine->mg_vision == nullptr || !engine->mg_vision->ready()) {
            engine->glue_err = "muse_glimmer: image input requires --mmproj";
            return -1;
        }
        std::vector<int32_t>                                   offs(static_cast<size_t>(n_images));
        std::vector<int32_t>                                   ntoks(static_cast<size_t>(n_images));
        std::vector<std::shared_ptr<const std::vector<float>>> owned(static_cast<size_t>(n_images));
        std::vector<const float *>                             ptrs(static_cast<size_t>(n_images));
        for (int32_t i = 0; i < n_images; ++i) {
            if (images[i].image == nullptr || images[i].image->mp == nullptr) {
                engine->glue_err = "muse_glimmer: invalid image handle";
                return -1;
            }
            std::string verr;
            if (!engine->mg_vision->encode(*images[i].image->mp, owned[static_cast<size_t>(i)], verr)) {
                engine->glue_err = verr;
                return -1;
            }
            offs[static_cast<size_t>(i)]  = static_cast<int32_t>(images[i].cell);
            ntoks[static_cast<size_t>(i)] = images[i].image->mp->nx * images[i].image->mp->ny;
            const size_t need_el = static_cast<size_t>(ntoks[static_cast<size_t>(i)]) *
                                   static_cast<size_t>(engine->mg_vision->proj_dim());
            if (owned[static_cast<size_t>(i)] == nullptr || owned[static_cast<size_t>(i)]->size() != need_el) {
                engine->glue_err = "muse_glimmer: vision encoder returned mismatched embedding size";
                return -1;
            }
            ptrs[static_cast<size_t>(i)]  = owned[static_cast<size_t>(i)]->data();
        }
        std::string err;
        const fnfl_status st = engine->mg->read_begin_with_embeds(
            slot, tokens, n_tokens, n_reuse, offs.data(), ptrs.data(), ntoks.data(), n_images, n_processed, err);
        if (st != FNFL_OK && !err.empty()) engine->glue_err = err;
        const int32_t r = st == FNFL_OK ? 0 : (st == FNFL_NO_CONTEXT ? 1 : -1);
        if (r == 1 && !context_over(engine, n_tokens, n_reuse)) {
            enrich_no_context(engine, n_tokens, n_reuse);
        }
        return r;
    }
    std::vector<fn::runtime::prompt_image> im;
    if (engine == nullptr || !prompt_images(images, n_images, im)) {
        return -1;
    }
    // Chinook: 1 (no room) for a prompt over the slot's context carries the typed context_over_budget numbers in the
    // last error (a busy pool's 1, which the server may wait out, keeps the engine's own reason)
    const int32_t r = read_begin_any(engine, slot, tokens, n_tokens, n_reuse, im, n_processed);
    if (r == 1 && !context_over(engine, n_tokens, n_reuse) && engine->standalone()) {
        enrich_no_context(engine, n_tokens, n_reuse);
    }
    return r;
}

static int32_t read_begin_any(fnfl_engine *                                  engine,
                              int32_t                                        slot,
                              const int32_t *                                tokens,
                              int32_t                                        n_tokens,
                              int32_t                                        n_reuse,
                              const std::vector<fn::runtime::prompt_image> & im,
                              int32_t *                                      n_processed) {
    if (engine->standalone()) {
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr && !im.empty()) {
            engine->glue_err = "nemochonk: image input is not supported";
            return -1;
        }
#endif
        std::string err;
        const fnfl_status st =
            engine->g4 != nullptr   ? engine->g4->read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err) :
            engine->q35 != nullptr  ? engine->q35->read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err) :
            engine->q35m != nullptr ? engine->q35m->read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err) :
            engine->glm4 != nullptr ? engine->glm4->read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err) :
            engine->bm3 != nullptr  ? engine->bm3->read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err) :
            engine->ink2 != nullptr ? engine->ink2->read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err) :
#ifdef FNFL_HAVE_NEMOCHONK
            engine->nc != nullptr   ? engine->nc->read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err) :
#endif
                                      engine->mg->read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err);
        if (st != FNFL_OK && !err.empty()) {
            engine->glue_err = err;
        }
        return st == FNFL_OK ? 0 : (st == FNFL_NO_CONTEXT ? 1 : -1);
    }
    const std::vector<fn::runtime::prompt_image> * imp = im.empty() ? nullptr : &im;
    int32_t                                        n   = 0;
    const int32_t r = engine->split != nullptr ?
                          engine->split->pipe->read_begin(slot, tokens, n_tokens, n_reuse, n, imp) :
                          engine->rt.read_begin(slot, tokens, n_tokens, n_reuse, n, imp);
    if (n_processed != nullptr) {
        *n_processed = n;
    }
    return r;
}

namespace {

fnfl_read_status status_of(fn::runtime::read_status st) {
    switch (st) {
        case fn::runtime::read_status::yielded:
            return FNFL_READ_YIELDED;
        case fn::runtime::read_status::chunk_done:
            return FNFL_READ_CHUNK_DONE;
        case fn::runtime::read_status::done:
            return FNFL_READ_DONE;
        case fn::runtime::read_status::cancelled:
            return FNFL_READ_CANCELLED;
        case fn::runtime::read_status::front_done:
            return FNFL_READ_FRONT_DONE;
        case fn::runtime::read_status::error:
        default:
            return FNFL_READ_ERROR;
    }
}

fnfl_read_status read_step_of(fnfl_engine *                    engine,
                              int32_t                          slot,
                              int32_t                          n_groups,
                              fn::runtime::read_mode           m,
                              const fn::runtime::read_budget * b) {
    return status_of(engine->split != nullptr ? engine->split->lead.read_step(slot, n_groups, m, b) :
                                                engine->rt.read_step(slot, n_groups, m, b));
}

}  // namespace

fnfl_read_status fnfl_read_step(fnfl_engine * engine, int32_t slot, int32_t n_groups, fnfl_read_mode mode) {
    glue_err_reset(engine);
    if (engine == nullptr) {
        return FNFL_READ_ERROR;
    }
    if (engine->g4 != nullptr)   return engine->g4->read_step(slot, n_groups);
    if (engine->q35 != nullptr)  return engine->q35->read_step(slot, n_groups);
    if (engine->q35m != nullptr) return engine->q35m->read_step(slot, n_groups);
    if (engine->glm4 != nullptr) return engine->glm4->read_step(slot, n_groups);
    if (engine->bm3 != nullptr)  return engine->bm3->read_step(slot, n_groups);
    if (engine->ink2 != nullptr) return engine->ink2->read_step(slot, n_groups);
    if (engine->mg != nullptr)   return engine->mg->read_step(slot, n_groups);
#ifdef FNFL_HAVE_NEMOCHONK
    if (engine->nc != nullptr)   return engine->nc->read_step(slot, n_groups);
#endif
    const fn::runtime::read_mode m = mode == FNFL_READ_LONE    ? fn::runtime::read_mode::lone :
                                     mode == FNFL_READ_WRITERS ? fn::runtime::read_mode::writers :
                                                                 fn::runtime::read_mode::shared;
    return read_step_of(engine, slot, n_groups, m, nullptr);
}

bool fnfl_writer_pause_valid(int64_t pause_ms) {
    return fn::runtime::pace::pause_valid(pause_ms);
}

bool fnfl_set_writer_pause(fnfl_engine * engine, int32_t pause_ms) {
    if (engine == nullptr || !fn::runtime::pace::pause_valid(pause_ms)) {
        return false;
    }
    engine->rt.pacer().set_pause(pause_ms);
    if (engine->split != nullptr) {
        engine->split->pipe->pace().set_pause(pause_ms);  // the follower takes it from the next command
    }
    return true;
}

void fnfl_set_prompt_graphs(bool on) {
#ifdef FNFL_HIP
    if (on) {
        fprintf(stderr, "FNFL: ignoring prompt_graphs=true on HIP (cross-device prompt graph capture unsupported)\n");
    }
    fn::model::prompt_graphs(false);
#else
    fn::model::prompt_graphs(on);
#endif
}

bool fnfl_prompt_graphs() {
    return fn::model::prompt_graphs_on();
}

int32_t fnfl_writer_pause(const fnfl_engine * engine) {
    if (engine == nullptr) {
        return fn::runtime::pace::pause_default_ms;
    }
    return engine->split != nullptr ? engine->split->pipe->pace().pause() : engine->rt.pacer().pause();
}

fnfl_read_status fnfl_read_step_paced(fnfl_engine * engine, int32_t slot) {
    namespace pace = fn::runtime::pace;
    glue_err_reset(engine);
    if (engine == nullptr) {
        return FNFL_READ_ERROR;
    }
    if (engine->g4 != nullptr)   return engine->g4->read_step(slot, 1);
    if (engine->q35 != nullptr)  return engine->q35->read_step(slot, 1);
    if (engine->q35m != nullptr) return engine->q35m->read_step(slot, 1);
    if (engine->glm4 != nullptr) return engine->glm4->read_step(slot, 1);
    if (engine->bm3 != nullptr)  return engine->bm3->read_step(slot, 1);
    if (engine->ink2 != nullptr) return engine->ink2->read_step(slot, 1);
    if (engine->mg != nullptr)   return engine->mg->read_step(slot, 1);
#ifdef FNFL_HAVE_NEMOCHONK
    if (engine->nc != nullptr)   return engine->nc->read_step(slot, 1);
#endif
    // the owner's book: the split's front (its pipeline), or resident TP's engine
    pace::pacer &            p = engine->split != nullptr ? engine->split->pipe->pace() : engine->rt.pacer();
    fn::runtime::read_budget b;
    b.pace_before                = p.totals();
    const double         now     = pace::clock_ms();
    const pace::decision d       = p.decide(now);
    b.budget_ms                  = d.budget_ms;
    b.known                      = d.known;
    b.pause_ms                   = p.pause();
    b.paced                      = true;
    b.pace_after                 = p.totals();
    engine->last_pace            = d;
    engine->last_pace_t          = now;
    // the read work inserted here, by kind: a small read whole, the progress unit alone past the budget, or units
    // under it
    const bool             small = engine->rt.small_read(slot);
    const fnfl_read_status st    = read_step_of(engine, slot, 1, fn::runtime::read_mode::writers, &b);
    fn::runtime::read_info ri;
    const bool             minimum = engine->rt.get_read_info(slot, ri) && ri.last_minimum;
    p.read_ran(now, pace::clock_ms(),
               small   ? pace::read_kind::small :
               minimum ? pace::read_kind::minimum :
                         pace::read_kind::budgeted);
    return st;
}

bool fnfl_pace_last(const fnfl_engine * engine, fnfl_pace_report & out) {
    out = fnfl_pace_report();
    if (engine == nullptr || engine->last_pace_t < 0) {
        return false;
    }
    const fn::runtime::pace::decision & d = engine->last_pace;
    out.known                             = d.known;
    out.budget_ms                         = d.budget_ms;
    out.slack_ms                          = d.slack_ms;
    out.pause_ms                          = d.pause_ms;
    out.group                             = d.group;
    out.phase                             = fn::runtime::pace::phase_name(d.ph);
    out.projected                         = d.projected;
    out.since_c_ms                        = d.c_ms >= 0 ? engine->last_pace_t - d.c_ms : -1.0;
    out.f_ms                              = d.f_ms;
    out.b_ms                              = d.b_ms;
    out.why                               = d.why;
    return true;
}

bool fnfl_read_ready(fnfl_engine * engine, int32_t slot) {
    return engine == nullptr || engine->split == nullptr || engine->split->lead.read_ready(slot);
}

fnfl_read_status fnfl_read_poll(fnfl_engine * engine, int32_t slot) {
    glue_err_reset(engine);
    if (engine == nullptr || engine->split == nullptr) {
        return FNFL_READ_ERROR;  // only the split's leader returns FRONT_DONE
    }
    return status_of(engine->split->lead.read_poll(slot));
}

void fnfl_read_cancel(fnfl_engine * engine, int32_t slot) {
    if (engine != nullptr) {
        if (engine->g4 != nullptr)   { engine->g4->read_cancel(slot); return; }
        if (engine->q35 != nullptr)  { engine->q35->read_cancel(slot); return; }
        if (engine->q35m != nullptr) { engine->q35m->read_cancel(slot); return; }
        if (engine->glm4 != nullptr) { engine->glm4->read_cancel(slot); return; }
        if (engine->bm3 != nullptr)  { engine->bm3->read_cancel(slot); return; }
        if (engine->ink2 != nullptr) { engine->ink2->read_cancel(slot); return; }
        if (engine->mg != nullptr)   { engine->mg->read_cancel(slot); return; }
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr)   { engine->nc->read_cancel(slot); return; }
#endif
    }
    if (engine != nullptr && engine->split != nullptr) {
        engine->split->lead.read_cancel(slot);
    } else if (engine != nullptr) {
        engine->rt.read_cancel(slot);
    }
}

bool fnfl_read_info(const fnfl_engine * engine, int32_t slot, fnfl_read_report & info) {
    info = fnfl_read_report();
    if (engine != nullptr) {
        if (engine->g4 != nullptr)   return engine->g4->read_info(slot, info);
        if (engine->q35 != nullptr)  return engine->q35->read_info(slot, info);
        if (engine->q35m != nullptr) return engine->q35m->read_info(slot, info);
        if (engine->glm4 != nullptr) return engine->glm4->read_info(slot, info);
        if (engine->bm3 != nullptr)  return engine->bm3->read_info(slot, info);
        if (engine->ink2 != nullptr) return engine->ink2->read_info(slot, info);
        if (engine->mg != nullptr)   return engine->mg->read_info(slot, info);
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr)   return engine->nc->read_info(slot, info);
#endif
    }
    fn::runtime::read_info r;
    if (engine == nullptr || !engine->rt.get_read_info(slot, r)) {
        return false;
    }
    info.live = r.live;
    info.cancel = r.cancel;
    info.total = static_cast<int32_t>(r.total);
    info.from = static_cast<int32_t>(r.from);
    info.committed = static_cast<int32_t>(r.committed);
    info.chunk = r.chunk;
    info.chunks = r.chunks;
    info.next_rows = r.next_rows;
    info.in_chunk = r.in_chunk;
    info.lane = r.lane;
    info.group = r.group;
    info.groups = r.groups;
    info.layers = r.layers;
    info.groups_done = r.groups_done;
    info.steps = r.steps;
    info.chunks_done = r.chunks_done;
    info.checkpoints = r.checkpoints;
    info.service_ms = r.service_s * 1e3;
    info.longest_step_ms = r.longest_step_s * 1e3;
    info.last_group_ms = r.last_group_s < 0 ? -1.0 : r.last_group_s * 1e3;
    // MUP2 piece 4: the units account here (the front on the split) and the back's
    const auto units     = [](const fn::runtime::read_info & x, fnfl_read_units & u) {
        u.units       = x.units_run;
        u.steps       = x.unit_steps;
        u.most        = x.most_units;
        u.floor_units = x.floor_units;
        u.piece_min   = x.piece_min;
        u.piece_max   = x.piece_max;
        u.gpu_ms      = x.unit_ms;
        u.floor_ms    = x.floor_ms;
        u.budget_ms      = x.budget_n > 0 ? x.budget_ms_sum / x.budget_n : -1.0;
        u.service_ms  = x.service_s * 1e3;
        u.below_floor = x.below_floor;
        u.budget_misses = x.budget_misses;
        // APF1: P, the zero and unknown budgets, and the box's pacing over the read
        u.pause_ms       = x.pause_ms;
        u.budget_zero    = x.budget_zero;
        u.budget_unknown = x.budget_unknown;
        u.pace_steps     = x.pace_ns.steps;
        u.pace_known     = x.pace_ns.known;
        u.pace_zero      = x.pace_ns.zero;
        u.pace_unknown   = x.pace_ns.unknown;
        u.completions    = x.pace_ns.completions;
        u.gaps           = x.pace_ns.gaps;
        u.over           = x.pace_ns.over;
        u.over_none      = x.pace_ns.over_none;
        u.over_budgeted  = x.pace_ns.over_budgeted;
        u.over_minimum   = x.pace_ns.over_minimum;
        u.over_small     = x.pace_ns.over_small;
        u.over_idle      = x.pace_ns.over_idle;
        u.longest_gap_ms = x.pace_ns.longest_ms;
        u.over_ms        = x.pace_ns.over_ms_sum;
    };
    units(r, info.here);
    if (engine->split != nullptr) {
        fn::runtime::read_info b;
        engine->split->lead.back_info(slot, b);
        units(b, info.back);
    }
    return true;
}

bool fnfl_read_prefetch(fnfl_engine * engine, int32_t now_slot, int32_t next_slot) {
    glue_err_reset(engine);
    return engine != nullptr && !engine->standalone() && engine->rt.read_prefetch(now_slot, next_slot);
}

bool fnfl_resident_tp(const fnfl_engine * engine) {
    if (engine != nullptr) {
        if (engine->g4 != nullptr)   return engine->g4->resident_tp();
        if (engine->q35 != nullptr)  return engine->q35->resident_tp();
        if (engine->q35m != nullptr) return engine->q35m->resident_tp();
        if (engine->glm4 != nullptr) return engine->glm4->resident_tp();
        if (engine->bm3 != nullptr)  return engine->bm3->resident_tp();
        if (engine->ink2 != nullptr) return engine->ink2->resident_tp();
        if (engine->mg != nullptr)   return engine->mg->resident_tp();
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr)   return engine->nc->resident_tp();
#endif
    }
    return engine != nullptr && engine->rt.resident_sched();  // JF2 (PR E): the server's scheduling path
}

bool fnfl_set_read_group(fnfl_engine * engine, int32_t n_layers) {
    if (engine != nullptr && engine->standalone()) return true;
    return engine != nullptr && engine->rt.set_read_group(n_layers);
}

int32_t fnfl_lane_rows(const fnfl_engine * engine, int32_t lane) {
    if (engine != nullptr && engine->standalone()) return 0;
    // TTTS1: one read at a time on the split (the back runs its chunks in order, in the main lane)
    return engine == nullptr || (engine->split != nullptr && lane != 0) ? 0 : engine->rt.lane_rows(lane);
}

int32_t fnfl_lane_owner(const fnfl_engine * engine, int32_t lane) {
    if (engine != nullptr && engine->standalone()) return -1;
    return engine == nullptr ? -1 : engine->rt.lane_owner(lane);
}

fnfl_status fnfl_release_slot(fnfl_engine * engine, int32_t slot) {
    if (engine != nullptr) {
        if (engine->g4 != nullptr)   return engine->g4->release_slot(slot);
        if (engine->q35 != nullptr)  return engine->q35->release_slot(slot);
        if (engine->q35m != nullptr) return engine->q35m->release_slot(slot);
        if (engine->glm4 != nullptr) return engine->glm4->release_slot(slot);
        if (engine->bm3 != nullptr)  return engine->bm3->release_slot(slot);
        if (engine->ink2 != nullptr) return engine->ink2->release_slot(slot);
        if (engine->mg != nullptr)   return engine->mg->release_slot(slot);
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr)   return engine->nc->release_slot(slot);
#endif
    }
    if (engine != nullptr && engine->split != nullptr) {
        return to_status(engine->split->pipe->release_slot(slot));
    }
    return engine == nullptr ? FNFL_BAD_REQUEST : to_status(engine->rt.release_slot(slot));
}

fnfl_status fnfl_set_pos_offset(fnfl_engine * engine, int32_t slot, int32_t off) {
    if (engine != nullptr && engine->standalone()) return FNFL_OK;
    if (engine != nullptr && engine->split != nullptr) {
        return to_status(engine->split->pipe->set_pos_offset(slot, off));
    }
    return engine == nullptr ? FNFL_BAD_REQUEST : to_status(engine->rt.set_pos_offset(slot, off));
}

int32_t fnfl_slot_held(const fnfl_engine * engine, int32_t slot) {
    if (engine != nullptr) {
        if (engine->q35 != nullptr)  return engine->q35->held(slot);
        if (engine->q35m != nullptr) return engine->q35m->held(slot);
        if (engine->g4 != nullptr)   return engine->g4->held(slot);
        if (engine->glm4 != nullptr) return engine->glm4->held(slot);
        if (engine->bm3 != nullptr)  return engine->bm3->held(slot);
        if (engine->ink2 != nullptr) return engine->ink2->held(slot);
        if (engine->mg != nullptr)   return engine->mg->held(slot);
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr)   return engine->nc->held(slot);
#endif
    }
    return engine == nullptr ? 0 : static_cast<int32_t>(engine->rt.held(slot));
}

bool fnfl_pool(const fnfl_engine * engine, fnfl_pool_report & out) {
    out = fnfl_pool_report();
    if (engine != nullptr) {
        if (engine->g4 != nullptr)   return engine->g4->pool(out);
        if (engine->q35 != nullptr)  return engine->q35->pool(out);
        if (engine->q35m != nullptr) return engine->q35m->pool(out);
        if (engine->glm4 != nullptr) return engine->glm4->pool(out);
        if (engine->bm3 != nullptr)  return engine->bm3->pool(out);
        if (engine->ink2 != nullptr) return engine->ink2->pool(out);
        if (engine->mg != nullptr)   return engine->mg->pool(out);
#ifdef FNFL_HAVE_NEMOCHONK
        if (engine->nc != nullptr)   return engine->nc->pool(out);
#endif
    }
    fn::runtime::pool_info p;
    if (engine == nullptr || !engine->rt.get_pool_info(p)) {
        return false;
    }
    out.on = p.on;
    out.pages = p.pages;
    out.page_cells = p.page_cells;
    out.free_pages = p.free_pages;
    out.reclaims = p.reclaims;
    out.capacity_cells = p.capacity_cells;
    for (int32_t i = 0; i < fn::runtime::max_split_slots; ++i) {
        out.mapped[i] = p.mapped[i];
        out.busy[i] = p.busy[i];
    }
    return true;
}

void fnfl_trace_sink(void (*sink)(const char * line)) {
    fn::xchg::slow::set_sink(sink);
}

void fnfl_trace_writers(uint64_t mask) {
    fn::xchg::slow::set_writers(mask);
}
