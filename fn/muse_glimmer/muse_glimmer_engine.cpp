// Runtime orchestration for the self-contained Muse Glimmer 1.5 engine:
//   - TP=2 (two GPUs with P2P / mapped-host fused all-reduce) and TP=1 (--fnfl-single-card)
//   - CUDA/HIP graph capture for decode/verify batches B = 1..16 (1 anchor + up to 15 drafts)
//   - Native DFlash-2 speculative decoding up to d=15 (GGUF or HF dir), GPU candidate selector,
//     adaptive depth hysteresis, lossless rejection sampling at T > 0, plus --fnfl-symbolic-draft
//     and --fnfl-lookup priority stacking
//   - Hybrid KV cache (FP16 SWA rings + FP16/Q8_0/FWHT-Q4 Global NoPE)
//   - Chunked prefill (text and pre-encoded vision embeddings) + async read jobs for llama-server
//   - RAM and FSB1 v2 NVMe state blobs (exact Global KV + chronological SWA rings + DFlash-2 ring)

#include "fn/muse_glimmer/muse_glimmer.h"
#include "fn/muse_glimmer/muse_glimmer_kernels.cuh"
#include "fn/muse_glimmer/muse_glimmer_types.h"
#include "fn/dflash2/dflash2.h"
#include "fn/runtime/cartridge_store.h"
#include "fn/runtime/ngram_lookup.h"
#include "fn/runtime/prefill.h"
#include "fn/runtime/sampling_host.h"
#include "fn/runtime/state_blob.h"
#include "fn/runtime/symbolic_draft.h"
#include "fn/runtime/think_budget.h"
#include "fn/vision/muse_vision.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <thread>

#include <cuda_runtime.h>

namespace fn::muse_glimmer {
namespace {

using clk = std::chrono::steady_clock;

static_assert(k_max_b <= static_cast<int32_t>(sizeof(fnfl_step_result{}.tokens) / sizeof(int32_t)),
              "k_max_b exceeds fnfl_step_result::tokens");
static_assert(k_max_b <= static_cast<int32_t>(sizeof(fnfl_step_result{}.think_add) / sizeof(int32_t)) &&
              k_max_b <= static_cast<int32_t>(sizeof(fnfl_step_result{}.think_extra) / sizeof(int32_t)),
              "k_max_b exceeds fnfl_step_result think arrays");
static_assert(k_max_spec_d == k_max_b - 1, "k_max_spec_d must equal k_max_b - 1");

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

int32_t env_switch(const char * name) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') return -1;
    const std::string s = v;
    return (s == "0" || s == "off" || s == "false" || s == "no") ? 0 : 1;
}

int32_t env_int(const char * name, int32_t def) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') return def;
    char * end = nullptr;
    const long r = std::strtol(v, &end, 10);
    return (end != v) ? static_cast<int32_t>(r) : def;
}

kv_fmt parse_global_kv_fmt(const std::string & cli, std::string & err) {
    std::string s = cli;
    if (s.empty()) {
        if (const char * e = std::getenv("CHINOOK_MG_KV_FMT"); e != nullptr && *e != '\0') {
            s = e;
        }
    }
    if (s.empty() || s == "fp16" || s == "f16" || s == "bf16" || s == "auto") {
        return kv_fmt::f16;
    }
    if (s == "q8" || s == "q8_0" || s == "int8") {
        return kv_fmt::q8_0;
    }
    if (s == "fwht_q4" || s == "fwht4" || s == "q4" || s == "q4_0" || s == "q4_1") {
        return kv_fmt::fwht_q4;
    }
    err = "muse_glimmer: unsupported --fnfl-kv-format '" + s + "' (expected fp16, q8, or fwht_q4)";
    return kv_fmt::f16;
}

// 2-thread parallel launcher so TP=2 GPUs issue P2P kernels concurrently
struct tp_pool {
    int32_t                      n = 1;
    std::vector<std::thread>     threads;
    std::mutex                   mu;
    std::condition_variable      cv_go, cv_done;
    std::function<void(int32_t)> task;
    uint64_t                     gen  = 0;
    int32_t                      rem  = 0;
    bool                         stop = false;

    void init(int32_t n_cards, const int32_t * devices) {
        shutdown();
        n = n_cards;
        if (n <= 1) return;
        threads.reserve(static_cast<size_t>(n));
        for (int32_t c = 0; c < n; ++c) {
            const int32_t dev = devices[c];
            threads.emplace_back([this, c, dev]() {
                (void) cudaSetDevice(dev);
                uint64_t my_gen = 0;
                for (;;) {
                    std::function<void(int32_t)> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        fn     = task;
                    }
                    fn(c);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--rem == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    void run(const std::function<void(int32_t)> & fn) {
        if (n <= 1) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            task = fn;
            rem  = n;
            ++gen;
        }
        cv_go.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return rem == 0; });
    }

    void shutdown() {
        if (threads.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_go.notify_all();
        for (auto & t : threads) {
            if (t.joinable()) t.join();
        }
        threads.clear();
        stop = false;
        gen  = 0;
        rem  = 0;
    }

    ~tp_pool() { shutdown(); }
};

// Sample up to 3 x 64 KiB (head/mid/tail) + file size into an XXH64 content digest for FSB1 identity.
uint64_t hash_file_sample(const std::string & path) {
    if (path.empty()) return 0;
    FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return fn::runtime::xxh64(path.data(), path.size(), 0x4d4744463201ull);
    uint64_t h = 0x4d4744463201ull;
    if (std::fseek(f, 0, SEEK_END) == 0) {
        const long sz = std::ftell(f);
        if (sz > 0) {
            const uint64_t usz = static_cast<uint64_t>(sz);
            h = fn::runtime::xxh64(&usz, sizeof(usz), h);
            constexpr size_t k_chunk = 65536;
            std::vector<uint8_t> buf(std::min<size_t>(k_chunk, static_cast<size_t>(usz)));
            const uint64_t offs[3] = {
                0,
                usz > k_chunk ? (usz / 2 - k_chunk / 2) : 0,
                usz > k_chunk ? (usz - k_chunk) : 0,
            };
            for (int i = 0; i < 3; ++i) {
                if (i > 0 && offs[i] == offs[i - 1]) continue;
                if (std::fseek(f, static_cast<long>(offs[i]), SEEK_SET) == 0) {
                    const size_t n = std::fread(buf.data(), 1, buf.size(), f);
                    if (n > 0) h = fn::runtime::xxh64(buf.data(), n, h ^ (static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ull));
                }
            }
        }
    }
    std::fclose(f);
    return h;
}

// Build a 256-bit engine identity fingerprint combining model GGUF fingerprint, TP count, context,
// Global KV format, FSB1 layout revision, and DFlash-2 content/tap geometry.
void build_engine_fp(const uint8_t model_fp[32], int32_t n_cards, int32_t n_ctx, int32_t swa_cells,
                     kv_fmt gfmt, bool has_df2, int32_t df2_card, size_t df2_state_bytes,
                     uint64_t df2_content_hash, int32_t df2_ntaps, const int32_t * df2_rec_layer,
                     uint8_t out[32]) {
    struct fp_mix {
        uint8_t  base[32];
        uint32_t magic;
        int32_t  layout_rev;
        int32_t  n_cards;
        int32_t  n_ctx;
        int32_t  swa_cells;
        int32_t  gfmt;
        int32_t  has_df2;
        int32_t  df2_card;
        uint64_t df2_state_bytes;
        uint64_t df2_content_hash;
        int32_t  df2_ntaps;
        int32_t  df2_taps[fn::dflash2::max_taps];
    } m{};
    std::memcpy(m.base, model_fp, 32);
    m.magic            = 0x4d473235u; // "MG25" (FSB1 v2 layout with 16-tok SWA rewind cushion)
    m.layout_rev       = 2;
    m.n_cards          = n_cards;
    m.n_ctx            = n_ctx;
    m.swa_cells        = swa_cells;
    m.gfmt             = static_cast<int32_t>(gfmt);
    m.has_df2          = has_df2 ? 1 : 0;
    m.df2_card         = df2_card;
    m.df2_state_bytes  = static_cast<uint64_t>(df2_state_bytes);
    m.df2_content_hash = df2_content_hash;
    m.df2_ntaps        = df2_ntaps;
    for (int32_t i = 0; i < df2_ntaps && i < fn::dflash2::max_taps; ++i) {
        m.df2_taps[i] = df2_rec_layer[i];
    }

    // 4 independent XXH64 lanes seeded distinctly -> 256 bits
    const uint64_t seeds[4] = {
        0x9e3779b97f4a7c15ull,
        0xc2b2ae3d27d4eb4full,
        0x165667b19e3779f9ull,
        0x85ebca77c2b2ae63ull,
    };
    for (int i = 0; i < 4; ++i) {
        const uint64_t h = fn::runtime::xxh64(&m, sizeof(m), seeds[i]);
        std::memcpy(out + i * 8, &h, 8);
    }
}

// Compute filtered target distribution from a single logit row (matching host_sampler::sample)
// for lossless speculative rejection sampling at temperature > 0.
struct dist_entry {
    int32_t id;
    float   logit;
    double  prob;
};

bool build_target_distribution(float * logits, int32_t vocab, const fnfl_sampling & s,
                               std::vector<dist_entry> & out) {
    out.clear();
    if (s.temperature <= 0.0f || s.top_k == 1 || s.top_p <= 0.0f) {
        int32_t best = -1;
        for (int32_t i = 0; i < vocab; ++i) {
            if (std::isfinite(logits[i]) && (best < 0 || logits[i] > logits[best])) best = i;
        }
        if (best < 0) return false;
        out.push_back({best, logits[best], 1.0});
        return true;
    }

    auto better = [](const dist_entry & a, const dist_entry & b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    };

    const int32_t k = s.top_k > 0 ? std::min(vocab, s.top_k) : vocab;
    out.reserve(static_cast<size_t>(k));
    for (int32_t i = 0; i < vocab; ++i) {
        const float l = logits[i];
        if (!std::isfinite(l)) continue;
        if (static_cast<int32_t>(out.size()) == k) {
            if (l <= out.front().logit) continue;
            std::pop_heap(out.begin(), out.end(), better);
            out.pop_back();
        }
        out.push_back({i, l, 0.0});
        if (k < vocab) std::push_heap(out.begin(), out.end(), better);
    }
    if (out.empty()) return false;
    // the same lazy order as host_sampler::sample: a full-vocabulary filter reads only the head of the list
    fn::runtime::lazy_sorted order(out, better);
    if (k < vocab) {
        std::sort_heap(out.begin(), out.end(), better);
    } else {
        order.ensure(1);
    }
    if (out.size() == 1) {
        out[0].prob = 1.0;
        return true;
    }

    const float peak = out.front().logit;
    if (s.top_p < 1.0f) {
        double mass = 0.0;
        for (auto & c : out) {
            c.prob = peak - c.logit > fn::runtime::k_negligible_logit_gap
                         ? 0.0
                         : std::exp(static_cast<double>(c.logit) - peak);
            mass += c.prob;
        }
        const double cutoff = static_cast<double>(s.top_p) * mass;
        double sum = 0.0;
        size_t n = 0;
        do {
            if (k == vocab) order.ensure(n + 1);
            sum += out[n++].prob;
        } while (n < out.size() && sum < cutoff);
        out.resize(n);
    } else if (k == vocab) {
        if (s.min_p > 0.0f) {
            const float threshold = peak + std::log(s.min_p);
            out.erase(std::remove_if(out.begin() + 1, out.end(),
                                     [&](const dist_entry & c) { return c.logit < threshold; }),
                      out.end());
        }
        std::sort(out.begin(), out.end(), better);
    }
    if (s.min_p > 0.0f) {
        const float threshold = peak + std::log(s.min_p);
        while (out.size() > 1 && out.back().logit < threshold) out.pop_back();
    }
    double mass = 0.0;
    const float scaled_peak = peak / s.temperature;
    for (auto & c : out) {
        c.prob = std::exp(static_cast<double>(c.logit / s.temperature) - scaled_peak);
        mass += c.prob;
    }
    if (!(mass > 0.0)) return false;
    const double inv = 1.0 / mass;
    for (auto & c : out) c.prob *= inv;
    return true;
}

int32_t sample_from_dist(const std::vector<dist_entry> & dist, std::mt19937_64 & rng) {
    double draw = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (const auto & c : dist) {
        draw -= c.prob;
        if (draw <= 0.0) return c.id;
    }
    return dist.back().id;
}

} // namespace

struct engine::impl {
    hparams               hp;
    load_result           lr;
    int32_t               n_cards       = 1;
    int32_t               n_ctx         = 0;
    int32_t               prefill_chunk = k_def_prefill_chunk;
    kv_fmt                global_kv     = kv_fmt::f16;
    int32_t               spec_d        = 0;
    int32_t               lookup_n      = 0;
    int32_t               lookup_max    = k_max_spec_d;
    bool                  use_graph     = true;
    bool                  use_host_embd = false;
    std::vector<int32_t>  eog_ids;
    std::vector<card_ctx> cards;
    host_embd_table       host_embd;
    tp_pool               pool;
    std::string           last_err;
    uint8_t               engine_fp[32] = {};

    // DFlash-2 drafter
    std::unique_ptr<fn::dflash2::engine>            df2;
    std::unique_ptr<fn::vision::muse::host_encoder> vision;
    bool                  use_df2      = false;
    int32_t               df2_card     = 0;
    bool                  df2_selector = true;
    float                 df2_tau      = 0.0f;
    int32_t               df2_ntaps    = 0;
    int32_t               df2_rec_layer[fn::dflash2::max_taps] = {};
    fn::dflash2::depth_policy adapt_df2;

    // CPU drafters
    fn::runtime::ngram_lookup      lookup;
    fn::runtime::symbolic_drafter  symbolic;
    bool                           use_symbolic = false;

    // Active slot state (single-slot)
    fnfl_sampling             samp;
    std::mt19937_64           rng{0};
    fn::runtime::host_sampler sampler;
    fn::think::tracker        think;
    std::vector<int32_t>      tokens;
    int32_t                   pos       = 0;
    int32_t                   ring_lo   = 0;
    int32_t                   pending   = -1;
    bool                      bootstrap = false;
    int32_t                   budget    = 0;
    int32_t                   gen_count = 0;

    // Async read job state
    struct img_id {
        int32_t  offset = 0;
        int32_t  n_tok  = 0;
        uint64_t hash   = 0;
    };
    struct img_span {
        int32_t            offset = 0;
        int32_t            n_tok  = 0;
        uint64_t           hash   = 0;
        std::vector<float> embeds;
    };
    std::vector<img_id> slot_images;

    // Clamp prefix reuse to the earliest position where resident visual KV spans diverge from incoming spans.
    int32_t clamp_reuse_for_images(int32_t n_reuse, const std::vector<img_span> & incoming) const {
        int32_t limit = n_reuse;
        auto has_in = [&](const img_id & e) -> bool {
            for (const auto & sp : incoming) {
                if (sp.offset == e.offset && sp.n_tok == e.n_tok && sp.hash == e.hash) return true;
            }
            return false;
        };
        auto has_slot = [&](const img_span & sp) -> bool {
            for (const auto & e : slot_images) {
                if (e.offset == sp.offset && e.n_tok == sp.n_tok && e.hash == sp.hash) return true;
            }
            return false;
        };
        for (const auto & e : slot_images) {
            if (e.offset < limit && !has_in(e)) {
                limit = std::min(limit, e.offset);
            }
        }
        for (const auto & sp : incoming) {
            if (sp.offset < limit && !has_slot(sp)) {
                limit = std::min(limit, sp.offset);
            }
        }
        for (const auto & e : slot_images) {
            if (e.offset < limit && e.offset + e.n_tok > limit) {
                limit = std::min(limit, e.offset);
            }
        }
        for (const auto & sp : incoming) {
            if (sp.offset < limit && sp.offset + sp.n_tok > limit) {
                limit = std::min(limit, sp.offset);
            }
        }
        return std::max(0, limit);
    }

    void record_slot_images_up_to(const std::vector<img_span> & imgs, int32_t end_pos) {
        slot_images.clear();
        for (const auto & sp : imgs) {
            if (sp.offset + sp.n_tok <= end_pos) {
                slot_images.push_back({sp.offset, sp.n_tok, sp.hash});
            }
        }
    }

    struct read_state {
        bool                  active      = false;
        bool                  cancel      = false;
        std::vector<int32_t>  full;
        std::vector<img_span> images;
        int32_t               from        = 0;
        int32_t               done        = 0;
        int32_t               total       = 0;
        int32_t               chunks      = 0;
        int32_t               chunks_done = 0;
        int32_t               steps       = 0;
        double                service_ms  = 0.0;
        double                longest_ms  = 0.0;
    } rj;

    // Telemetry / profiling (FNFL_MG_PROFILE=1, FNFL_MG_PHASE_TIMING=1)
    bool    prof         = env_switch("FNFL_MG_PROFILE") == 1;
    bool    phase_timing = env_switch("FNFL_MG_PHASE_TIMING") == 1;
    int64_t st_steps     = 0;
    int64_t st_tokens    = 0;
    int64_t st_df2_steps = 0;
    int64_t st_df2_prop  = 0;
    int64_t st_df2_acc   = 0;
    int64_t st_look_prop = 0;
    int64_t st_look_acc  = 0;
    int64_t st_sym_prop  = 0;
    int64_t st_sym_acc   = 0;
    double  pr_df2_ms    = 0.0;
    double  pr_ver_ms    = 0.0;
    double  pr_com_ms    = 0.0;

    bool is_eog(int32_t tok) const {
        return std::find(eog_ids.begin(), eog_ids.end(), tok) != eog_ids.end();
    }

    const p2p_card * p2p_of(const card_ctx & cc) const {
        return n_cards == 2 ? &cc.p2p : nullptr;
    }

    int32_t choose_attn_splits(bool is_swa, int32_t /*B*/) const {
        const int32_t override_v = is_swa ? env_int("FNFL_MG_SWA_SPLITS", 0)
                                          : env_int("FNFL_MG_GLOB_SPLITS", 0);
        const int32_t cap = is_swa ? k_attn_splits_swa : k_attn_splits_glob;
        if (override_v > 0) return std::max(1, std::min(cap, override_v));
        // Batch-invariant split count so B=1 and B=2..16 produce bitwise-identical softmax reductions!
        return is_swa ? 4 : 16;
    }

    // ---- Host-RAM token embedding staging ----
    void stage_host_embd(card_ctx & cc, const int32_t * toks, int32_t n) const {
        const int32_t D = hp.n_embd;
        for (int32_t i = 0; i < n; ++i) {
            host_embd_dequant_row(host_embd, toks[i], cc.h_embd_buf + static_cast<size_t>(i) * D);
        }
    }

    // ---- Target Decode / Verify Forward Pass (B = 1..k_max_b) on card c ----
    // When use_host_embd, caller has already H2D-copied [B, D] raw embeddings into cc.host_in on cc.stream.
    void enqueue_target_decode(int32_t c, int32_t B) {
        card_ctx &       cc   = cards[static_cast<size_t>(c)];
        void *           st   = cc.stream;
        const p2p_card * p2p  = p2p_of(cc);
        const int32_t    D    = hp.n_embd;
        const int32_t    Dq   = D / 32;
        const bool       pt   = phase_timing && !use_graph && (c == 0);
        cudaEvent_t      pe[2] = {};
        double           tms[12] = {};
        if (pt) {
            (void) cudaEventCreate(&pe[0]);
            (void) cudaEventCreate(&pe[1]);
        }
        auto tick = [&](int idx, auto && fn) {
            if (!pt) { fn(); return; }
            (void) cudaEventRecord(pe[0], static_cast<cudaStream_t>(st));
            fn();
            (void) cudaEventRecord(pe[1], static_cast<cudaStream_t>(st));
            (void) cudaEventSynchronize(pe[1]);
            float ms = 0.0f;
            (void) cudaEventElapsedTime(&ms, pe[0], pe[1]);
            tms[idx] += ms;
        };

        // 1. Token embedding + unweighted embd_norm -> cc.x, fused with layer-0 attn_norm -> cc.xn / cc.q8_a
        if (use_host_embd) {
            kern::reduce_args r;
            r.D            = D;
            r.local_in     = cc.host_in;
            r.do_post_norm = true;
            r.post_w       = nullptr; // unweighted embd_norm
            r.post_eps     = hp.rms_eps;
            r.x            = cc.x;
            r.residual     = false;
            r.pre_w        = cc.layers[0].attn_norm;
            r.pre_eps      = hp.rms_eps;
            r.out_f32      = cc.xn;
            r.out_q8       = cc.q8_a;
            kern::fused_reduce(nullptr, r, B, st);
        } else {
            kern::embed_rows(cc.tok_embd, cc.vocab_off, cc.d_tokens, B, cc.part_a, D, st);
            kern::reduce_args r;
            r.D            = D;
            r.local_in     = cc.part_a;
            r.do_post_norm = true;
            r.post_w       = nullptr; // unweighted embd_norm
            r.post_eps     = hp.rms_eps;
            r.x            = cc.x;
            r.residual     = false;
            r.pre_w        = cc.layers[0].attn_norm;
            r.pre_eps      = hp.rms_eps;
            r.out_f32      = cc.xn;
            r.out_q8       = cc.q8_a;
            kern::fused_reduce(p2p, r, B, st);
        }

        // DFlash-2 decode taps on df2_card (recorded directly inside the captured graph)
        const bool do_taps = use_df2 && (c == df2_card);
        auto emit_taps = [&](int32_t il) {
            for (int32_t i = 0; i < df2_ntaps; ++i) {
                if (df2_rec_layer[i] == il) {
                    std::string terr;
                    if (!df2->decode_tap_f32(0, i, 0, B, cc.x, st, terr)) {
                        std::fprintf(stderr, "FNFL muse_glimmer: dflash2 decode tap failed: %s\n", terr.c_str());
                    }
                }
            }
        };
        if (do_taps) emit_taps(-1);

        const int32_t swa_splits  = choose_attn_splits(true, B);
        const int32_t glob_splits = choose_attn_splits(false, B);

        // 2. 52 Transformer layers
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            const layer_weights & lw = cc.layers[static_cast<size_t>(il)];
            const int32_t         hd = lw.hd;
            const int32_t         qr = lw.n_q * hd;
            const int32_t         kr = lw.n_kv * hd;
            const int32_t         ld = qr * 2 + kr * 2;
            const int32_t         g_off = qr + 2 * kr;

            // Q / K / V / Gate projections
            tick(0, [&]() {
                if (lw.qkvg_merged) {
                    kern::gemv(lw.wqkvg, cc.xn, D, cc.q8_a, Dq, cc.qkvg, ld, B, st);
                } else {
                    kern::gemv(lw.wq,    cc.xn, D, cc.q8_a, Dq, cc.qkvg,            ld, B, st);
                    kern::gemv(lw.wk,    cc.xn, D, cc.q8_a, Dq, cc.qkvg + qr,       ld, B, st);
                    kern::gemv(lw.wv,    cc.xn, D, cc.q8_a, Dq, cc.qkvg + qr + kr,  ld, B, st);
                    kern::gemv(lw.wgate, cc.xn, D, cc.q8_a, Dq, cc.qkvg + g_off,    ld, B, st);
                }
            });

            // QK-norm + SWA-only NORM RoPE + Hybrid KV write (NO norm on V)
            const kv_fmt lfmt = lw.is_swa ? kv_fmt::f16 : cc.global_kv_fmt;
            kern::prep_args pa;
            pa.qkvg      = cc.qkvg;
            pa.ld        = ld;
            pa.k_off     = qr;
            pa.v_off     = qr + kr;
            pa.n_q       = lw.n_q;
            pa.n_kv      = lw.n_kv;
            pa.hd        = hd;
            pa.has_rope  = lw.has_rope;
            pa.freq_base = lw.is_swa ? hp.freq_base_swa : hp.freq_base;
            pa.q_norm    = lw.q_norm;
            pa.k_norm    = lw.k_norm;
            pa.eps       = hp.rms_eps;
            pa.q_out     = cc.q_prep;
            pa.kc        = cc.k_cache[static_cast<size_t>(il)];
            pa.vc        = cc.v_cache[static_cast<size_t>(il)];
            pa.fmt       = lfmt;
            pa.cells     = cc.kv_cells[static_cast<size_t>(il)];
            pa.ring      = cc.kv_ring[static_cast<size_t>(il)];
            pa.d_pos     = cc.d_pos;
            tick(1, [&]() { kern::qkv_prep(pa, B, st); });

            // Grouped 16:1 GQA split-KV attention + fused sigmoid(gate) + Q8 quant
            kern::attn_args aa;
            aa.q        = cc.q_prep;
            aa.gate     = cc.qkvg + g_off;
            aa.ld_gate  = ld;
            aa.kc       = cc.k_cache[static_cast<size_t>(il)];
            aa.vc       = cc.v_cache[static_cast<size_t>(il)];
            aa.fmt      = lfmt;
            aa.cells    = cc.kv_cells[static_cast<size_t>(il)];
            aa.ring     = cc.kv_ring[static_cast<size_t>(il)];
            aa.n_q      = lw.n_q;
            aa.n_kv     = lw.n_kv;
            aa.hd       = hd;
            aa.d_pos    = cc.d_pos;
            aa.n_swa    = lw.is_swa ? hp.n_swa : 0;
            aa.scale    = 1.0f / std::sqrt(static_cast<float>(hd));
            tick(2, [&]() {
                kern::attention_decode(aa, B, lw.is_swa ? swa_splits : glob_splits,
                                       cc.attn_part, cc.attn_o, cc.q8_o, st);
            });

            // Output projection -> cc.part_a
            tick(3, [&]() { kern::gemv(lw.wo, cc.attn_o, qr, cc.q8_o, qr / 32, cc.part_a, D, B, st); });

            // Fused TP all-reduce + post_attention_norm (eps=1e-8) + residual + ffn_norm (eps=1e-5)
            tick(4, [&]() {
                kern::reduce_args r;
                r.D            = D;
                r.local_in     = cc.part_a;
                r.do_post_norm = true;
                r.post_w       = lw.post_attn_norm;
                r.post_eps     = k_post_norm_eps;
                r.x            = cc.x;
                r.residual     = true;
                r.pre_w        = lw.ffn_norm;
                r.pre_eps      = hp.rms_eps;
                r.out_f32      = cc.xn;
                r.out_q8       = cc.q8_a;
                kern::fused_reduce(p2p, r, B, st);
            });

            // Fused SwiGLU FFN gate+up -> cc.ffn_h / cc.q8_f, then ffn_down -> cc.part_f
            tick(5, [&]() {
                kern::gemv_swiglu(lw.ffn_gate, lw.ffn_up, cc.xn, D, cc.q8_a, Dq,
                                  cc.ffn_h, cc.ffn_u, cc.q8_f, B, st);
            });
            tick(6, [&]() {
                kern::gemv(lw.ffn_down, cc.ffn_h, lw.n_ff, cc.q8_f, lw.n_ff / 32, cc.part_f, D, B, st);
            });

            // Fused TP all-reduce + post_ffw_norm (eps=1e-8) + residual + next layer attn_norm (or output_norm)
            tick(7, [&]() {
                kern::reduce_args r;
                r.D            = D;
                r.local_in     = cc.part_f;
                r.do_post_norm = true;
                r.post_w       = lw.post_ffw_norm;
                r.post_eps     = k_post_norm_eps;
                r.x            = cc.x;
                r.residual     = true;
                r.pre_w        = (il + 1 < hp.n_layer) ? cc.layers[static_cast<size_t>(il + 1)].attn_norm
                                                       : cc.output_norm;
                r.pre_eps      = hp.rms_eps;
                r.out_f32      = cc.xn;
                r.out_q8       = cc.q8_a;
                kern::fused_reduce(p2p, r, B, st);
            });

            if (do_taps) emit_taps(il);
        }

        // 3. LM head -> logits [B, vocab_n], logit_scale + tanh softcap + local argmax, TP argmax exchange
        tick(8, [&]() { kern::gemv(cc.lm_head, cc.xn, D, cc.q8_a, Dq, cc.logits, cc.vocab_n, B, st); });
        tick(9, [&]() {
            kern::logit_scale_softcap_argmax(cc.logits, B, cc.vocab_n, cc.vocab_off,
                                             hp.logit_scale, hp.softcap,
                                             cc.d_argmax_id, cc.d_argmax_v, st);
            kern::argmax_exchange(p2p, cc.d_argmax_id, cc.d_argmax_v, B, cc.d_final_id, st);
        });
        if (pt) {
            (void) cudaEventDestroy(pe[0]);
            (void) cudaEventDestroy(pe[1]);
            static int printed = 0;
            if (printed++ < 3) {
                std::fprintf(stderr,
                             "MG_PHASE B=%d: qkvg=%.2f prep=%.2f attn=%.2f wo=%.2f ar_a=%.2f swiglu=%.2f down=%.2f ar_f=%.2f lm=%.2f amax=%.2f | sum=%.2f ms\n",
                             B, tms[0], tms[1], tms[2], tms[3], tms[4], tms[5], tms[6], tms[7], tms[8], tms[9],
                             tms[0]+tms[1]+tms[2]+tms[3]+tms[4]+tms[5]+tms[6]+tms[7]+tms[8]+tms[9]);
            }
        }
    }

    // ---- Capture CUDA/HIP graphs for B = 1..max_cap_b ----
    bool capture_graphs(int32_t max_cap_b, bool & warmup_failed, std::string & err) {
        warmup_failed = false;
        if (max_cap_b < 1) max_cap_b = 1;
        if (max_cap_b > k_max_b) max_cap_b = k_max_b;

        // Warm up streams once eagerly before capture (initializes HIP/CUDA runtime & P2P state)
        std::atomic<bool> ok{true};
        std::string       first_err;
        std::mutex        err_mu;
        auto set_err = [&](const std::string & m) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (first_err.empty()) first_err = m;
            ok.store(false);
        };

        // Prime device token/pos scalars safely at pos 0, token 0
        pool.run([&](int32_t c) {
            card_ctx &   cc = cards[static_cast<size_t>(c)];
            cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void) cudaSetDevice(cc.device);
            for (int32_t b = 0; b < k_max_b; ++b) cc.h_tokens[b] = 0;
            cc.h_meta[0] = 0;
            (void) cudaMemcpyAsync(cc.d_tokens, cc.h_tokens, k_max_b * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            (void) cudaMemcpyAsync(cc.d_pos, cc.h_meta, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            if (use_host_embd) {
                stage_host_embd(cc, cc.h_tokens, 1);
                (void) cudaMemcpyAsync(cc.host_in, cc.h_embd_buf, static_cast<size_t>(hp.n_embd) * sizeof(float),
                                       cudaMemcpyHostToDevice, st);
            }
            enqueue_target_decode(c, 1);
            if (cudaStreamSynchronize(st) != cudaSuccess) {
                set_err(std::string("warmup sync failed: ") + cudaGetErrorString(cudaGetLastError()));
            }
        });
        if (!ok.load()) {
            warmup_failed = true;
            err           = first_err;
            return false;
        }

        // Capture each B in 1..max_cap_b
        for (int32_t B = 1; B <= max_cap_b; ++B) {
            pool.run([&](int32_t c) {
                card_ctx &   cc = cards[static_cast<size_t>(c)];
                cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
                (void) cudaSetDevice(cc.device);
                cudaError_t ce = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
                if (ce != cudaSuccess) {
                    set_err(std::string("cudaStreamBeginCapture(B=") + std::to_string(B) + "): " +
                            cudaGetErrorString(ce));
                    return;
                }
                enqueue_target_decode(c, B);
                cudaGraph_t graph = nullptr;
                ce = cudaStreamEndCapture(st, &graph);
                if (ce != cudaSuccess || graph == nullptr) {
                    set_err(std::string("cudaStreamEndCapture(B=") + std::to_string(B) + "): " +
                            cudaGetErrorString(ce));
                    return;
                }
                cudaGraphExec_t exec = nullptr;
                ce = cudaGraphInstantiate(&exec, graph, 0);
                (void) cudaGraphDestroy(graph);
                if (ce != cudaSuccess || exec == nullptr) {
                    set_err(std::string("cudaGraphInstantiate(B=") + std::to_string(B) + "): " +
                            cudaGetErrorString(ce));
                    return;
                }
                cc.graphs[B] = exec;
            });
            if (!ok.load()) {
                // Clean up partial graphs on failure
                for (auto & cc : cards) {
                    (void) cudaSetDevice(cc.device);
                    for (int32_t b = 1; b <= k_max_b; ++b) {
                        if (cc.graphs[b] != nullptr) {
                            (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(cc.graphs[b]));
                            cc.graphs[b] = nullptr;
                        }
                    }
                }
                err = first_err;
                return false;
            }
        }
        return true;
    }

    // ---- Run Target Decode/Verify Step for B rows at position `at_pos` ----
    // Copies argmax IDs to cards[0].h_final_id[0..B-1] on stream completion.
    bool run_target_step(const int32_t * toks, int32_t B, int32_t at_pos, std::string & err) {
        if (B < 1 || B > k_max_b) {
            err = "muse_glimmer: target step B out of range";
            return false;
        }
        // Decide graph vs eager uniformly across all TP cards before launching so collectives always pair up.
        bool launch_graph = use_graph;
        for (int32_t c = 0; c < n_cards; ++c) {
            if (cards[static_cast<size_t>(c)].graphs[B] == nullptr) launch_graph = false;
        }

        std::atomic<bool> ok{true};
        std::string       first_err;
        std::mutex        err_mu;
        auto note_err = [&](const std::string & msg) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (first_err.empty()) first_err = msg;
            ok.store(false);
        };

        pool.run([&](int32_t c) {
            card_ctx &   cc = cards[static_cast<size_t>(c)];
            cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            const cudaError_t dev_e = cudaSetDevice(cc.device);
            if (dev_e != cudaSuccess) note_err(std::string("cudaSetDevice: ") + cudaGetErrorString(dev_e));

            std::memcpy(cc.h_tokens, toks, static_cast<size_t>(B) * sizeof(int32_t));
            cc.h_meta[0] = at_pos;
            cudaError_t ce = cudaMemcpyAsync(cc.d_tokens, cc.h_tokens, static_cast<size_t>(B) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, st);
            if (ce != cudaSuccess) note_err(std::string("d_tokens H2D: ") + cudaGetErrorString(ce));
            ce = cudaMemcpyAsync(cc.d_pos, cc.h_meta, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            if (ce != cudaSuccess) note_err(std::string("d_pos H2D: ") + cudaGetErrorString(ce));

            if (use_host_embd) {
                stage_host_embd(cc, toks, B);
                ce = cudaMemcpyAsync(cc.host_in, cc.h_embd_buf,
                                     static_cast<size_t>(B) * hp.n_embd * sizeof(float),
                                     cudaMemcpyHostToDevice, st);
                if (ce != cudaSuccess) note_err(std::string("host_in H2D: ") + cudaGetErrorString(ce));
            }

            if (launch_graph) {
                const cudaError_t ge = cudaGraphLaunch(static_cast<cudaGraphExec_t>(cc.graphs[B]), st);
                if (ge != cudaSuccess) {
                    note_err(std::string("cudaGraphLaunch: ") + cudaGetErrorString(ge));
                    // Fall back to eager on this card only if single-card; on TP=2 peer may still sync.
                    if (n_cards == 1) return;
                }
            } else {
                enqueue_target_decode(c, B);
                const cudaError_t ke = cudaGetLastError();
                if (ke != cudaSuccess) note_err(std::string("enqueue_target_decode: ") + cudaGetErrorString(ke));
            }

            if (c == 0) {
                ce = cudaMemcpyAsync(cc.h_final_id, cc.d_final_id, static_cast<size_t>(B) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, st);
                if (ce != cudaSuccess) note_err(std::string("h_final_id D2H: ") + cudaGetErrorString(ce));
            }
            const cudaError_t se = cudaStreamSynchronize(st);
            if (se != cudaSuccess) {
                note_err(std::string("cudaStreamSynchronize: ") + cudaGetErrorString(se));
            }
        });
        if (!ok.load()) {
            err = "muse_glimmer: target step failed: " + first_err;
            return false;
        }
        return true;
    }

    // ---- Gather full logits row [n_vocab] F32 from all cards for row `row_idx` (0..B-1) ----
    bool gather_logits_row(int32_t row_idx, std::vector<float> & out, std::string & err) {
        out.resize(static_cast<size_t>(hp.n_vocab));
        for (int32_t c = 0; c < n_cards; ++c) {
            card_ctx &   cc = cards[static_cast<size_t>(c)];
            cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void) cudaSetDevice(cc.device);
            const float * src = cc.logits + static_cast<size_t>(row_idx) * cc.vocab_n;
            const cudaError_t ce = cudaMemcpyAsync(out.data() + cc.vocab_off, src,
                                                   static_cast<size_t>(cc.vocab_n) * sizeof(float),
                                                   cudaMemcpyDeviceToHost, st);
            if (ce != cudaSuccess) {
                err = std::string("muse_glimmer: gather_logits_row D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        for (int32_t c = 0; c < n_cards; ++c) {
            (void) cudaSetDevice(cards[static_cast<size_t>(c)].device);
            if (cudaStreamSynchronize(static_cast<cudaStream_t>(cards[static_cast<size_t>(c)].stream)) != cudaSuccess) {
                err = "muse_glimmer: gather_logits_row sync failed";
                return false;
            }
        }
        return true;
    }

    // ---- Gather ONE raw token embedding [D] F32 (NO embd_norm!) onto cards[df2_card] dst_dev ----
    bool df2_embed_raw_token(int32_t tok, float * dst_dev, std::string & err) {
        const int32_t D    = hp.n_embd;
        card_ctx &    dcc  = cards[static_cast<size_t>(df2_card)];
        cudaStream_t  dst  = static_cast<cudaStream_t>(dcc.stream);

        if (use_host_embd) {
            (void) cudaSetDevice(dcc.device);
            host_embd_dequant_row(host_embd, tok, dcc.h_embd_buf);
            if (cudaMemcpyAsync(dst_dev, dcc.h_embd_buf, static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyHostToDevice, dst) != cudaSuccess) {
                err = "muse_glimmer: df2 host_embd H2D failed";
                return false;
            }
            return true;
        }

        // Vocab-row-sharded tok_embd: find the single card owning `tok`
        int32_t owner = 0;
        if (n_cards == 2 && tok >= cards[1].vocab_off) owner = 1;
        card_ctx &   occ = cards[static_cast<size_t>(owner)];
        cudaStream_t ost = static_cast<cudaStream_t>(occ.stream);

        (void) cudaSetDevice(occ.device);
        occ.h_meta[2] = tok;
        if (cudaMemcpyAsync(occ.d_tok_pf, &occ.h_meta[2], sizeof(int32_t), cudaMemcpyHostToDevice, ost) != cudaSuccess) {
            err = "muse_glimmer: df2 embed token H2D failed";
            return false;
        }

        if (owner == df2_card) {
            kern::embed_rows(occ.tok_embd, occ.vocab_off, occ.d_tok_pf, 1, dst_dev, D, ost);
            return true;
        }

        // Gather on peer card, then transfer 26 KB to df2_card
        kern::embed_rows(occ.tok_embd, occ.vocab_off, occ.d_tok_pf, 1, occ.part_a, D, ost);
        if (!occ.p2p.host_mem) {
            cudaEvent_t ev = static_cast<cudaEvent_t>(df2->sync_event_c1());
            if (cudaEventRecord(ev, ost) != cudaSuccess) {
                err = "muse_glimmer: df2 embed event record failed";
                return false;
            }
            (void) cudaSetDevice(dcc.device);
            if (cudaStreamWaitEvent(dst, ev, 0) != cudaSuccess ||
                cudaMemcpyPeerAsync(dst_dev, dcc.device, occ.part_a, occ.device,
                                    static_cast<size_t>(D) * sizeof(float), dst) != cudaSuccess) {
                err = "muse_glimmer: df2 embed peer copy failed";
                return false;
            }
        } else {
            if (cudaMemcpyAsync(occ.h_embd_buf, occ.part_a, static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyDeviceToHost, ost) != cudaSuccess ||
                cudaStreamSynchronize(ost) != cudaSuccess) {
                err = "muse_glimmer: df2 embed host staging D2H failed";
                return false;
            }
            (void) cudaSetDevice(dcc.device);
            if (cudaMemcpyAsync(dst_dev, occ.h_embd_buf, static_cast<size_t>(D) * sizeof(float),
                                cudaMemcpyHostToDevice, dst) != cudaSuccess) {
                err = "muse_glimmer: df2 embed host staging H2D failed";
                return false;
            }
        }
        return true;
    }

    // ---- DFlash-2 Draft Step (d = 1..k_max_spec_d) ----
    // For sampled=true (T > 0), also fills q_ids [d * 16], q_probs [d * 16], q_n [d] for lossless rejection.
    int32_t df2_draft(int32_t d, bool sampled, int32_t * out,
                      int32_t * q_ids, float * q_probs, int32_t * q_n, std::string & err) {
        if (!use_df2 || d <= 0) return 0;
        const auto &  dc = df2->cfg();
        d = std::min(d, std::min(k_max_spec_d, dc.block_size - 1));
        if (d <= 0) return 0;

        const int32_t D         = hp.n_embd;
        const int32_t Dq        = D / 32;
        const int32_t K         = fn::dflash2::selector_k;
        const int32_t peer_card = (n_cards == 2) ? (1 - df2_card) : df2_card;
        card_ctx &    dcc       = cards[static_cast<size_t>(df2_card)];
        cudaStream_t  dst       = static_cast<cudaStream_t>(dcc.stream);

        // 1. Write raw anchor token embedding to df2->anchor_embd_dev()
        if (!df2_embed_raw_token(pending, df2->anchor_embd_dev(), err)) {
            return -1;
        }

        // 2. Run 5-layer DFlash-2 block on df2_card
        const bool use_gpu_sel = !sampled && df2_selector && df2->gpu_selector_ready();
        const bool need_hp_host = !use_gpu_sel && df2_selector;
        if (!df2->draft_block_hidden(0, pos, d, dst, err, need_hp_host)) {
            return -1;
        }

        // 3. Replicate [d, D] F32 draft hidden to peer card when TP=2
        float * hid_ptr[2] = {};
        hid_ptr[df2_card]  = df2->draft_hidden_dev();
        if (n_cards == 2) {
            card_ctx &   pcc = cards[static_cast<size_t>(peer_card)];
            cudaStream_t pst = static_cast<cudaStream_t>(pcc.stream);
            hid_ptr[peer_card] = pcc.xn;
            const size_t hbytes = static_cast<size_t>(d) * D * sizeof(float);
            if (!dcc.p2p.host_mem) {
                cudaEvent_t ev = static_cast<cudaEvent_t>(df2->sync_event_c0());
                (void) cudaSetDevice(dcc.device);
                if (cudaEventRecord(ev, dst) != cudaSuccess) {
                    err = "muse_glimmer: df2 hidden event record failed";
                    return -1;
                }
                (void) cudaSetDevice(pcc.device);
                if (cudaStreamWaitEvent(pst, ev, 0) != cudaSuccess ||
                    cudaMemcpyPeerAsync(pcc.xn, pcc.device, df2->draft_hidden_dev(), dcc.device, hbytes, pst) !=
                        cudaSuccess) {
                    err = "muse_glimmer: df2 hidden peer copy failed";
                    return -1;
                }
            } else {
                (void) cudaSetDevice(dcc.device);
                if (cudaMemcpyAsync(dcc.h_embd_buf, df2->draft_hidden_dev(), hbytes, cudaMemcpyDeviceToHost, dst) !=
                        cudaSuccess ||
                    cudaStreamSynchronize(dst) != cudaSuccess) {
                    err = "muse_glimmer: df2 hidden host D2H failed";
                    return -1;
                }
                (void) cudaSetDevice(pcc.device);
                if (cudaMemcpyAsync(pcc.xn, dcc.h_embd_buf, hbytes, cudaMemcpyHostToDevice, pst) != cudaSuccess) {
                    err = "muse_glimmer: df2 hidden host H2D failed";
                    return -1;
                }
            }
        }

        // 4. Project through target's sharded lm_head + top-16 reduce on each card
        const float pre_softcap     = dc.softcap_post ? 0.0f : dc.softcap;
        const bool  has_draft_xform = (dc.logit_scale > 0.0f && dc.logit_scale != 1.0f) || pre_softcap > 0.0f;
        const float d_lscale        = dc.logit_scale > 0.0f ? dc.logit_scale : 1.0f;
        float   h_v[2][fn::dflash2::max_draft_out * fn::dflash2::selector_k];
        int32_t h_i[2][fn::dflash2::max_draft_out * fn::dflash2::selector_k];

        std::atomic<bool> ok{true};
        std::string       perr;
        std::mutex        err_mu;
        pool.run([&](int32_t c) {
            card_ctx &    cc      = cards[static_cast<size_t>(c)];
            cudaStream_t  st      = static_cast<cudaStream_t>(cc.stream);
            const int32_t df_slot = (c == df2_card) ? 0 : 1;
            (void) cudaSetDevice(cc.device);

            kern::quantize_q8(hid_ptr[c], D, cc.q8_a, d, D, st);
            kern::gemv(cc.lm_head, hid_ptr[c], D, cc.q8_a, Dq, cc.logits, cc.vocab_n, d, st);
            if (has_draft_xform) {
                kern::logit_scale_softcap_argmax(cc.logits, d, cc.vocab_n, cc.vocab_off,
                                                 d_lscale, pre_softcap,
                                                 cc.d_argmax_id, cc.d_argmax_v, st);
            }
            std::string terr;
            if (!fn::dflash2::engine::top16_reduce(cc.logits, d, cc.vocab_n, cc.vocab_off,
                                                   df2->lm_top16_v(df_slot), df2->lm_top16_id(df_slot), st, terr)) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (perr.empty()) perr = terr;
                ok.store(false);
                return;
            }
            if (!use_gpu_sel) {
                (void) cudaMemcpyAsync(h_v[df_slot], df2->lm_top16_v(df_slot),
                                       static_cast<size_t>(d) * K * sizeof(float), cudaMemcpyDeviceToHost, st);
                (void) cudaMemcpyAsync(h_i[df_slot], df2->lm_top16_id(df_slot),
                                       static_cast<size_t>(d) * K * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            }
        });
        if (!ok.load()) {
            err = "muse_glimmer: dflash2 lm_head/top16: " + perr;
            return -1;
        }

        int32_t prop[fn::dflash2::max_draft_out]  = {};
        float   probs[fn::dflash2::max_draft_out] = {};

        if (use_gpu_sel) {
            cudaStream_t pst = (n_cards == 2) ? static_cast<cudaStream_t>(cards[static_cast<size_t>(peer_card)].stream)
                                              : nullptr;
            if (!df2->merge_and_select_greedy_gpu(pending, d, n_cards == 2,
                                                  df2->lm_top16_v(0), df2->lm_top16_id(0),
                                                  n_cards == 2 ? df2->lm_top16_v(1) : nullptr,
                                                  n_cards == 2 ? df2->lm_top16_id(1) : nullptr,
                                                  dst, pst, prop, probs, err)) {
                // Anchor out of drafter vocab or transient selector miss: skip drafting this step cleanly
                return 0;
            }
        } else {
            for (int32_t c = 0; c < n_cards; ++c) {
                (void) cudaSetDevice(cards[static_cast<size_t>(c)].device);
                if (cudaStreamSynchronize(static_cast<cudaStream_t>(cards[static_cast<size_t>(c)].stream)) !=
                    cudaSuccess) {
                    err = "muse_glimmer: dflash2 top16 sync failed";
                    return -1;
                }
            }
            float   mv[fn::dflash2::max_draft_out * fn::dflash2::selector_k];
            int32_t mi[fn::dflash2::max_draft_out * fn::dflash2::selector_k];
            if (n_cards == 2) {
                fn::dflash2::engine::merge_top_k(d, K, h_v[0], h_i[0], h_v[1], h_i[1], mv, mi);
            } else {
                std::memcpy(mv, h_v[0], static_cast<size_t>(d) * K * sizeof(float));
                std::memcpy(mi, h_i[0], static_cast<size_t>(d) * K * sizeof(int32_t));
            }
            if (sampled) {
                if (df2_selector) {
                    uint64_t rstate = rng();
                    if (!df2->select_tokens_sampled(pending, d, df2->hp_pinned_host(), mv, mi,
                                                    samp.temperature, samp.top_p, samp.min_p, rstate,
                                                    prop, q_ids, q_probs, q_n)) {
                        return 0;
                    }
                    for (int32_t j = 0; j < d; ++j) probs[j] = 1.0f;
                } else {
                    for (int32_t j = 0; j < d; ++j) {
                        prop[j]       = mi[j * K];
                        probs[j]      = 1.0f;
                        q_ids[j * K]  = prop[j];
                        q_probs[j * K] = 1.0f;
                        q_n[j]        = 1;
                    }
                }
            } else if (df2_selector) {
                if (!df2->select_tokens(pending, d, df2->hp_pinned_host(), mv, mi, prop, probs)) {
                    return 0;
                }
            } else {
                for (int32_t j = 0; j < d; ++j) {
                    prop[j]  = mi[j * K];
                    probs[j] = 1.0f;
                }
            }
        }

        int32_t n = 0;
        for (int32_t j = 0; j < d; ++j) {
            if (!sampled && j > 0 && df2_tau > 0.0f && probs[j] < df2_tau) break;
            const int32_t t = prop[j];
            if (t < 0 || t >= hp.n_vocab) break;
            out[n++] = t;
            if (!samp.ignore_eos && is_eog(t)) break;
        }
        return n;
    }

    // ---- Prefill one chunk of T tokens (1 <= T <= prefill_chunk) starting at start_pos ----
    // Optional image spans overlapping [start_pos, start_pos + T) overwrite raw token embeddings before embd_norm.
    bool run_prefill_chunk(const int32_t * tok_chunk, int32_t T, int32_t start_pos,
                           const std::vector<img_span> * imgs,
                           bool compute_last_logits, bool df2_tap, std::string & err) {
        const int32_t D = hp.n_embd;

        // Check whether any image span overlaps [start_pos, start_pos + T)
        bool has_chunk_imgs = false;
        if (imgs != nullptr) {
            for (const auto & sp : *imgs) {
                if (sp.offset < start_pos + T && sp.offset + sp.n_tok > start_pos) {
                    has_chunk_imgs = true;
                    break;
                }
            }
        }

        std::string       df2_err;
        std::atomic<bool> gpu_ok{true};
        std::string       gpu_err;
        std::mutex        err_mu;

        pool.run([&](int32_t c) {
            card_ctx &       cc  = cards[static_cast<size_t>(c)];
            cudaStream_t     st  = static_cast<cudaStream_t>(cc.stream);
            const p2p_card * p2p = p2p_of(cc);
            (void) cudaSetDevice(cc.device);

            // 1. Embeddings + optional vision row replacement + unweighted embd_norm -> cc.x
            if (use_host_embd) {
                stage_host_embd(cc, tok_chunk, T);
                if (has_chunk_imgs) {
                    for (const auto & sp : *imgs) {
                        const int32_t lo = std::max(start_pos, sp.offset);
                        const int32_t hi = std::min(start_pos + T, sp.offset + sp.n_tok);
                        if (lo < hi) {
                            const size_t src_off = static_cast<size_t>(lo - sp.offset) * D;
                            const size_t dst_off = static_cast<size_t>(lo - start_pos) * D;
                            std::memcpy(cc.h_embd_buf + dst_off, sp.embeds.data() + src_off,
                                        static_cast<size_t>(hi - lo) * D * sizeof(float));
                        }
                    }
                }
                (void) cudaMemcpyAsync(cc.host_in, cc.h_embd_buf, static_cast<size_t>(T) * D * sizeof(float),
                                       cudaMemcpyHostToDevice, st);
                kern::rms_norm(cc.host_in, nullptr, cc.x, nullptr, T, D, hp.rms_eps, st);
            } else {
                (void) cudaMemcpyAsync(cc.d_tok_pf, tok_chunk, static_cast<size_t>(T) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st);
                kern::embed_rows(cc.tok_embd, cc.vocab_off, cc.d_tok_pf, T, cc.part_a, D, st);
                if (has_chunk_imgs) {
                    // First reduce text embeddings without post-norm into cc.x
                    kern::reduce_args r;
                    r.D            = D;
                    r.local_in     = cc.part_a;
                    r.do_post_norm = false;
                    r.x            = cc.x;
                    r.residual     = false;
                    kern::fused_reduce(p2p, r, T, st);
                    // Overlay vision embeddings directly into cc.x before unweighted embd_norm
                    for (const auto & sp : *imgs) {
                        const int32_t lo = std::max(start_pos, sp.offset);
                        const int32_t hi = std::min(start_pos + T, sp.offset + sp.n_tok);
                        if (lo < hi) {
                            const size_t src_off = static_cast<size_t>(lo - sp.offset) * D;
                            const size_t dst_off = static_cast<size_t>(lo - start_pos) * D;
                            (void) cudaMemcpyAsync(cc.x + dst_off, sp.embeds.data() + src_off,
                                                   static_cast<size_t>(hi - lo) * D * sizeof(float),
                                                   cudaMemcpyHostToDevice, st);
                        }
                    }
                    kern::rms_norm(cc.x, nullptr, cc.x, nullptr, T, D, hp.rms_eps, st);
                } else {
                    kern::reduce_args r;
                    r.D            = D;
                    r.local_in     = cc.part_a;
                    r.do_post_norm = true;
                    r.post_w       = nullptr; // unweighted embd_norm
                    r.post_eps     = hp.rms_eps;
                    r.x            = cc.x;
                    r.residual     = false;
                    kern::fused_reduce(p2p, r, T, st);
                }
            }

            // DFlash-2 prompt taps on df2_card
            const bool do_ptaps = df2_tap && (c == df2_card);
            auto emit_ptaps = [&](int32_t il) {
                for (int32_t i = 0; i < df2_ntaps; ++i) {
                    if (df2_rec_layer[i] == il && df2_err.empty()) {
                        std::string terr;
                        if (!df2->prompt_tap_f32(0, i, 0, T, cc.x, st, terr)) df2_err = terr;
                    }
                }
            };
            if (do_ptaps) {
                df2->prompt_tap_begin(0, T);
                emit_ptaps(-1);
            }

            // 2. 52 Transformer layers
            for (int32_t il = 0; il < hp.n_layer; ++il) {
                const layer_weights & lw    = cc.layers[static_cast<size_t>(il)];
                const int32_t         hd    = lw.hd;
                const int32_t         qr    = lw.n_q * hd;
                const int32_t         kr    = lw.n_kv * hd;
                const int32_t         ld    = qr * 2 + kr * 2;
                const int32_t         g_off = qr + 2 * kr;

                kern::rms_norm(cc.x, lw.attn_norm, cc.xn, nullptr, T, D, hp.rms_eps, st);

                if (lw.qkvg_merged) {
                    kern::gemm_prefill(cc.blas, lw.wqkvg, cc.xn, D, cc.qkvg, ld, T,
                                       cc.w_f16, cc.a_f16, cc.a_scale, st);
                } else {
                    kern::gemm_prefill(cc.blas, lw.wq,    cc.xn, D, cc.qkvg,           ld, T,
                                       cc.w_f16, cc.a_f16, cc.a_scale, st);
                    kern::gemm_prefill(cc.blas, lw.wk,    cc.xn, D, cc.qkvg + qr,      ld, T,
                                       cc.w_f16, cc.a_f16, cc.a_scale, st);
                    kern::gemm_prefill(cc.blas, lw.wv,    cc.xn, D, cc.qkvg + qr + kr, ld, T,
                                       cc.w_f16, cc.a_f16, cc.a_scale, st);
                    kern::gemm_prefill(cc.blas, lw.wgate, cc.xn, D, cc.qkvg + g_off,   ld, T,
                                       cc.w_f16, cc.a_f16, cc.a_scale, st);
                }

                const kv_fmt lfmt = lw.is_swa ? kv_fmt::f16 : cc.global_kv_fmt;
                kern::prep_args pa;
                pa.qkvg      = cc.qkvg;
                pa.ld        = ld;
                pa.k_off     = qr;
                pa.v_off     = qr + kr;
                pa.n_q       = lw.n_q;
                pa.n_kv      = lw.n_kv;
                pa.hd        = hd;
                pa.has_rope  = lw.has_rope;
                pa.freq_base = lw.is_swa ? hp.freq_base_swa : hp.freq_base;
                pa.q_norm    = lw.q_norm;
                pa.k_norm    = lw.k_norm;
                pa.eps       = hp.rms_eps;
                pa.q_out     = cc.q_prep;
                pa.kc        = cc.k_cache[static_cast<size_t>(il)];
                pa.vc        = cc.v_cache[static_cast<size_t>(il)];
                pa.fmt       = lfmt;
                pa.cells     = cc.kv_cells[static_cast<size_t>(il)];
                pa.ring      = cc.kv_ring[static_cast<size_t>(il)];
                pa.d_pos     = nullptr;
                pa.host_pos  = start_pos;
                kern::qkv_prep(pa, T, st);

                kern::attn_args aa;
                aa.q        = cc.q_prep;
                aa.gate     = cc.qkvg + g_off;
                aa.ld_gate  = ld;
                aa.kc       = cc.k_cache[static_cast<size_t>(il)];
                aa.vc       = cc.v_cache[static_cast<size_t>(il)];
                aa.fmt      = lfmt;
                aa.cells    = cc.kv_cells[static_cast<size_t>(il)];
                aa.ring     = cc.kv_ring[static_cast<size_t>(il)];
                aa.n_q      = lw.n_q;
                aa.n_kv     = lw.n_kv;
                aa.hd       = hd;
                aa.d_pos    = nullptr;
                aa.host_pos = start_pos;
                aa.n_swa    = lw.is_swa ? hp.n_swa : 0;
                aa.scale    = 1.0f / std::sqrt(static_cast<float>(hd));
                kern::attention_prefill(aa, T, cc.attn_o, st);

                kern::gemm_prefill(cc.blas, lw.wo, cc.attn_o, qr, cc.part_a, D, T,
                                   cc.w_f16, cc.a_f16, cc.a_scale, st);

                // Fused TP all-reduce + post_attention_norm (eps=1e-8) + residual + ffn_norm (eps=1e-5)
                {
                    kern::reduce_args r;
                    r.D            = D;
                    r.local_in     = cc.part_a;
                    r.do_post_norm = true;
                    r.post_w       = lw.post_attn_norm;
                    r.post_eps     = k_post_norm_eps;
                    r.x            = cc.x;
                    r.residual     = true;
                    r.pre_w        = lw.ffn_norm;
                    r.pre_eps      = hp.rms_eps;
                    r.out_f32      = cc.xn;
                    kern::fused_reduce(p2p, r, T, st);
                }

                // FFN gate + up + SwiGLU + down
                kern::gemm_prefill(cc.blas, lw.ffn_gate, cc.xn, D, cc.ffn_g, lw.n_ff, T,
                                   cc.w_f16, cc.a_f16, cc.a_scale, st);
                kern::gemm_prefill(cc.blas, lw.ffn_up,   cc.xn, D, cc.ffn_u, lw.n_ff, T,
                                   cc.w_f16, cc.a_f16, cc.a_scale, st);
                kern::swiglu_f32(cc.ffn_g, cc.ffn_u, cc.ffn_h, T * lw.n_ff, st);
                kern::gemm_prefill(cc.blas, lw.ffn_down, cc.ffn_h, lw.n_ff, cc.part_f, D, T,
                                   cc.w_f16, cc.a_f16, cc.a_scale, st);

                // Fused TP all-reduce + post_ffw_norm (eps=1e-8) + residual
                {
                    kern::reduce_args r;
                    r.D            = D;
                    r.local_in     = cc.part_f;
                    r.do_post_norm = true;
                    r.post_w       = lw.post_ffw_norm;
                    r.post_eps     = k_post_norm_eps;
                    r.x            = cc.x;
                    r.residual     = true;
                    kern::fused_reduce(p2p, r, T, st);
                }

                if (do_ptaps) emit_ptaps(il);
            }

            if (do_ptaps && df2_err.empty()) {
                std::string terr;
                if (!df2->prompt_tap_finish(0, 0, start_pos, T, st, terr)) df2_err = terr;
            }

            // 3. Final row logits when this is the last prompt chunk
            if (compute_last_logits) {
                const float * last_x = cc.x + static_cast<size_t>(T - 1) * D;
                kern::rms_norm(last_x, cc.output_norm, cc.xn, cc.q8_a, 1, D, hp.rms_eps, st);
                kern::gemv(cc.lm_head, cc.xn, D, cc.q8_a, D / 32, cc.logits, cc.vocab_n, 1, st);
                kern::logit_scale_softcap_argmax(cc.logits, 1, cc.vocab_n, cc.vocab_off,
                                                 hp.logit_scale, hp.softcap,
                                                 cc.d_argmax_id, cc.d_argmax_v, st);
                kern::argmax_exchange(p2p, cc.d_argmax_id, cc.d_argmax_v, 1, cc.d_final_id, st);
                if (c == 0) {
                    (void) cudaMemcpyAsync(cc.h_final_id, cc.d_final_id, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, st);
                }
            }

            const cudaError_t se = cudaStreamSynchronize(st);
            if (se != cudaSuccess) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (gpu_err.empty()) gpu_err = cudaGetErrorString(se);
                gpu_ok.store(false);
            }
        });

        if (!gpu_ok.load()) {
            err = "muse_glimmer: prefill GPU error: " + gpu_err;
            return false;
        }
        if (!df2_err.empty()) {
            // Target state is intact; disable DFlash-2 cleanly instead of failing the prompt
            std::fprintf(stderr, "FNFL muse_glimmer: dflash2 disabled after prefill tap error: %s\n", df2_err.c_str());
            use_df2 = false;
            if (df2 != nullptr) {
                std::string rerr;
                (void) df2->reset_slot(0, cards[static_cast<size_t>(df2_card)].stream, rerr);
            }
        }
        return true;
    }

    void reset_gpu_state() {
        if (use_df2 && df2 != nullptr) {
            std::string derr;
            (void) cudaSetDevice(cards[static_cast<size_t>(df2_card)].device);
            (void) df2->reset_slot(0, cards[static_cast<size_t>(df2_card)].stream, derr);
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cards[static_cast<size_t>(df2_card)].stream));
        }
        adapt_df2.reset();
        pos       = 0;
        ring_lo   = 0;
        pending   = -1;
        bootstrap = false;
        budget    = 0;
        gen_count = 0;
    }

    // ---- Finish a completed prefill: sample bootstrap token, reset drafters ----
    fnfl_status finish_prefill(std::vector<int32_t> && full, std::string & err) {
        tokens = std::move(full);
        sampler.reset();
        lookup.reset();
        if (use_symbolic) {
            symbolic.on_prompt_ready(tokens);
        }

        if (samp.max_tokens == 0) {
            pending = -1;
        } else if (samp.temperature <= 0.0f && !fn::runtime::host_penalties_active(samp)) {
            pending = cards[0].h_final_id[0];
        } else {
            std::vector<float> logits;
            if (!gather_logits_row(0, logits, err)) return FNFL_ERROR;
            pending = sampler.sample(logits.data(), hp.n_vocab, samp, rng, tokens);
            if (pending < 0) {
                err = "muse_glimmer: no finite candidate at prefill end";
                return FNFL_ERROR;
            }
        }
        bootstrap = (samp.max_tokens != 0);
        gen_count = 0;
        const int32_t slot_ctx = (samp.n_ctx > 0) ? std::min(samp.n_ctx, n_ctx) : n_ctx;
        const int32_t room     = std::max(0, slot_ctx - pos);
        budget = (samp.max_tokens >= 0) ? std::min(samp.max_tokens, room) : room;
        return FNFL_OK;
    }

    // ---- FSB1 v2 State Blob Layout ----
    int32_t blob_fmt_id() const {
        return 100 + static_cast<int32_t>(global_kv);
    }

    bool plan_state_blob(int32_t at_pos, std::vector<fn::runtime::ctx_blob_sec> & secs,
                         int64_t & total, int32_t & swa_keep, std::string & err) const {
        secs.clear();
        total = 0;
        if (at_pos < 1 || at_pos > n_ctx) {
            err = "muse_glimmer: state blob requires 1 <= pos <= n_ctx";
            return false;
        }
        // Keep a 16-token SWA cushion beyond hp.n_swa so adopted FSB1 blobs support 1-token re-eval
        // (and short rewinds up to 16 tokens) without triggering a full re-prefill.
        swa_keep = std::min(at_pos, std::min(lr.swa_cells, hp.n_swa + 16));
        const int32_t n_glob     = hp.n_global_layers();
        const int32_t n_swa_l    = hp.n_swa_layers();
        const int32_t n_kv_card  = hp.n_head_kv / n_cards;
        const int64_t glob_row_b = static_cast<int64_t>(kv_row_bytes(global_kv, hp.head_dim));
        const int64_t swa_row_b  = static_cast<int64_t>(hp.head_dim) * 2;

        const int64_t glob_cap   = static_cast<int64_t>(n_glob) * 2 * n_kv_card * n_ctx * glob_row_b;
        const int64_t glob_bytes = static_cast<int64_t>(n_glob) * 2 * n_kv_card * at_pos * glob_row_b;
        const int64_t swa_cap    = static_cast<int64_t>(n_swa_l) * 2 * n_kv_card * lr.swa_cells * swa_row_b;
        const int64_t swa_bytes  = static_cast<int64_t>(n_swa_l) * 2 * n_kv_card * swa_keep * swa_row_b;

        for (int32_t c = 0; c < n_cards; ++c) {
            if (glob_bytes > 0) {
                fn::runtime::ctx_blob_sec s;
                s.cls = 0; s.part = 0; s.card = c; s.cap = glob_cap; s.bytes = glob_bytes;
                secs.push_back(s);
            }
            if (swa_bytes > 0) {
                fn::runtime::ctx_blob_sec s;
                s.cls = 1; s.part = 0; s.card = c; s.cap = swa_cap; s.bytes = swa_bytes;
                secs.push_back(s);
            }
        }
        if (use_df2 && df2 != nullptr && df2->slot_state_bytes() > 0) {
            fn::runtime::ctx_blob_sec s;
            s.cls   = fn::runtime::ctx_cls_state;
            s.part  = 0;
            s.card  = df2_card;
            s.cap   = static_cast<int64_t>(df2->slot_state_bytes());
            s.bytes = s.cap;
            secs.push_back(s);
        }

        int64_t off = static_cast<int64_t>(fn::runtime::ctx_blob_align(
            fn::runtime::ctx_blob_table_bytes(static_cast<int32_t>(secs.size()))));
        for (auto & s : secs) {
            off      = static_cast<int64_t>(fn::runtime::ctx_blob_align(off));
            s.offset = off;
            off += s.bytes;
        }
        total = off;
        return true;
    }

    // Copy card KV sections between device and FSB1 blob (to_host = true for dump, false for adopt).
    bool transfer_kv_sections(uint8_t * blob, const std::vector<fn::runtime::ctx_blob_sec> & secs,
                              int32_t at_pos, int32_t swa_keep, bool to_host, std::string & err) {
        const int32_t n_kv_card = hp.n_head_kv / n_cards;
        const int32_t at_rlo    = at_pos - swa_keep;
        std::atomic<bool> ok{true};
        std::string       first_err;
        std::mutex        err_mu;

        pool.run([&](int32_t c) {
            card_ctx &   cc = cards[static_cast<size_t>(c)];
            cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void) cudaSetDevice(cc.device);
            bool good = (cudaStreamSynchronize(st) == cudaSuccess);

            auto copy_chunk = [&](uint8_t * host_ptr, uint8_t * dev_ptr, size_t nbytes) {
                if (!good || nbytes == 0) return;
                const cudaError_t ce = to_host
                    ? cudaMemcpyAsync(host_ptr, dev_ptr, nbytes, cudaMemcpyDeviceToHost, st)
                    : cudaMemcpyAsync(dev_ptr, host_ptr, nbytes, cudaMemcpyHostToDevice, st);
                if (ce != cudaSuccess) good = false;
            };

            for (const auto & sec : secs) {
                if (sec.card != c) continue;
                uint8_t * h = blob + sec.offset;
                if (sec.cls == 0) {
                    // Global KV: head-major [n_kv_card, n_ctx, row_b], prefix [0..at_pos)
                    for (int32_t il = 0; il < hp.n_layer; ++il) {
                        if (hp.is_swa[il]) continue;
                        const size_t row_b       = static_cast<size_t>(cc.kv_row_b[static_cast<size_t>(il)]);
                        const size_t head_stride = static_cast<size_t>(cc.kv_cells[static_cast<size_t>(il)]) * row_b;
                        const size_t copy_b      = static_cast<size_t>(at_pos) * row_b;
                        uint8_t *    kb          = cc.k_cache[static_cast<size_t>(il)];
                        uint8_t *    vb          = cc.v_cache[static_cast<size_t>(il)];
                        for (int32_t kh = 0; kh < n_kv_card; ++kh) {
                            copy_chunk(h, kb + static_cast<size_t>(kh) * head_stride, copy_b);
                            h += copy_b;
                        }
                        for (int32_t kh = 0; kh < n_kv_card; ++kh) {
                            copy_chunk(h, vb + static_cast<size_t>(kh) * head_stride, copy_b);
                            h += copy_b;
                        }
                    }
                } else if (sec.cls == 1) {
                    // SWA KV rings: chronological suffix [at_rlo..at_pos) (at most 2 wrap chunks per head)
                    for (int32_t il = 0; il < hp.n_layer; ++il) {
                        if (!hp.is_swa[il]) continue;
                        const int32_t cells       = cc.kv_cells[static_cast<size_t>(il)];
                        const size_t  row_b       = static_cast<size_t>(cc.kv_row_b[static_cast<size_t>(il)]);
                        const size_t  head_stride = static_cast<size_t>(cells) * row_b;
                        const int32_t s0          = at_rlo % cells;
                        const int32_t n0          = std::min(swa_keep, cells - s0);
                        const int32_t n1          = swa_keep - n0;
                        uint8_t *     kb          = cc.k_cache[static_cast<size_t>(il)];
                        uint8_t *     vb          = cc.v_cache[static_cast<size_t>(il)];
                        for (int32_t kh = 0; kh < n_kv_card; ++kh) {
                            uint8_t * base = kb + static_cast<size_t>(kh) * head_stride;
                            copy_chunk(h, base + static_cast<size_t>(s0) * row_b, static_cast<size_t>(n0) * row_b);
                            h += static_cast<size_t>(n0) * row_b;
                            if (n1 > 0) {
                                copy_chunk(h, base, static_cast<size_t>(n1) * row_b);
                                h += static_cast<size_t>(n1) * row_b;
                            }
                        }
                        for (int32_t kh = 0; kh < n_kv_card; ++kh) {
                            uint8_t * base = vb + static_cast<size_t>(kh) * head_stride;
                            copy_chunk(h, base + static_cast<size_t>(s0) * row_b, static_cast<size_t>(n0) * row_b);
                            h += static_cast<size_t>(n0) * row_b;
                            if (n1 > 0) {
                                copy_chunk(h, base, static_cast<size_t>(n1) * row_b);
                                h += static_cast<size_t>(n1) * row_b;
                            }
                        }
                    }
                }
            }

            if (cudaStreamSynchronize(st) != cudaSuccess) good = false;
            if (!good) {
                (void) cudaGetLastError();
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.empty()) first_err = "device KV memcpy failed on card " + std::to_string(c);
                ok.store(false);
            }
        });

        if (!ok.load()) {
            err = std::string(to_host ? "muse_glimmer: state_dump: " : "muse_glimmer: state_adopt: ") + first_err;
            return false;
        }

        // DFlash-2 slot KV ring section (if present)
        for (const auto & sec : secs) {
            if (sec.cls != fn::runtime::ctx_cls_state) continue;
            if (use_df2 && df2 != nullptr) {
                card_ctx & dcc = cards[static_cast<size_t>(df2_card)];
                (void) cudaSetDevice(dcc.device);
                const bool df_ok = to_host
                    ? df2->save_slot_state(0, blob + sec.offset, static_cast<size_t>(sec.bytes), dcc.stream, err)
                    : df2->load_slot_state(0, blob + sec.offset, static_cast<size_t>(sec.bytes), dcc.stream, err);
                if (!df_ok) return false;
            }
        }
        return true;
    }
};

// ---- Public engine API ----

engine::engine() : p_(std::make_unique<impl>()) {}

engine::~engine() {
    if (!p_) return;
    if (p_->prof && p_->st_steps > 0) {
        std::fprintf(stderr,
                     "FNFL muse_glimmer summary: steps=%lld tokens=%lld (%.2f tok/step) | "
                     "df2=%lld/%lld (%.1f%%) lookup=%lld/%lld sym=%lld/%lld | "
                     "df2=%.1fms verify=%.1fms commit=%.1fms\n",
                     (long long) p_->st_steps, (long long) p_->st_tokens,
                     static_cast<double>(p_->st_tokens) / std::max<int64_t>(1, p_->st_steps),
                     (long long) p_->st_df2_acc, (long long) p_->st_df2_prop,
                     p_->st_df2_prop > 0 ? 100.0 * p_->st_df2_acc / p_->st_df2_prop : 0.0,
                     (long long) p_->st_look_acc, (long long) p_->st_look_prop,
                     (long long) p_->st_sym_acc, (long long) p_->st_sym_prop,
                     p_->pr_df2_ms, p_->pr_ver_ms, p_->pr_com_ms);
    }
    p_->df2.reset();
    p_->pool.shutdown();
    destroy_cards(p_->cards);
}

bool engine::load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) {
    const auto t0 = clk::now();

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        err = "muse_glimmer: no GPU devices available";
        return false;
    }

    std::vector<int32_t> devices;
    if (params.config.single_card >= 0) {
        if (params.config.single_card >= dev_count) {
            err = "muse_glimmer: --fnfl-single-card index out of range";
            return false;
        }
        devices.push_back(params.config.single_card);
    } else if (dev_count >= 2) {
        devices.push_back(0);
        devices.push_back(1);
    } else {
        devices.push_back(0);
    }

    std::string kverr;
    const kv_fmt gkv = parse_global_kv_fmt(params.config.kv_format, kverr);
    if (!kverr.empty()) {
        err = kverr;
        return false;
    }

    int32_t n_ctx = params.n_ctx > 0 ? params.n_ctx : 131072;
    // --fnfl-prompt-chunk, else a -ub other than llama.cpp's own default (512, which is no request), else the engine's
    const bool ub_set = params.n_ubatch > 0 && params.n_ubatch != 512;
    int32_t pchunk = params.config.prompt_chunk_rows > 0 ? params.config.prompt_chunk_rows
                                                         : (ub_set ? params.n_ubatch : k_def_prefill_chunk);
    pchunk = std::max(256, std::min(k_max_prefill_chunk, pchunk));
    const bool want_host_embd = params.config.host_embd || env_switch("CHINOOK_HOST_EMBD") == 1;

    if (!load_model(params.model_path, params.lora_adapters, devices, n_ctx, pchunk, gkv,
                    want_host_embd, p_->hp, p_->cards, p_->host_embd, p_->lr, err)) {
        return false;
    }

    p_->n_cards       = static_cast<int32_t>(devices.size());
    p_->n_ctx         = p_->lr.n_ctx;
    p_->prefill_chunk = p_->lr.prefill_chunk;
    p_->global_kv     = p_->lr.global_kv_fmt;
    p_->use_host_embd = p_->host_embd.enabled;
    p_->df2_card      = p_->lr.draft_card;
    p_->eog_ids       = params.eog_ids;
    for (int32_t e : params.config.test_eog) p_->eog_ids.push_back(e);

    // Drafter settings
    const bool want_df2 = (params.config.spec_d != 0) && !params.config.dflash2_path.empty();
    if (want_df2) {
        p_->spec_d = params.config.spec_d_explicit
                         ? std::max(1, std::min(k_max_spec_d, params.config.spec_d))
                         : k_dflash2_spec_d;
    } else {
        p_->spec_d = 0;
    }
    p_->lookup_n   = params.config.lookup > 0 ? params.config.lookup : 0;
    p_->lookup_max = std::max(1, std::min(k_max_spec_d, env_int("FNFL_MG_LOOKUP_MAX", k_max_spec_d)));

    // Symbolic refactor drafter (CPU-only, W <= 7)
    const bool want_sym = params.config.symbolic_draft || env_switch("CHINOOK_SYMBOLIC_DRAFT") == 1;
    if (want_sym && params.tokenizer.token_to_piece && params.tokenizer.encode) {
        fn::runtime::symbolic_tokenizer st;
        st.token_to_piece = params.tokenizer.token_to_piece;
        st.encode         = params.tokenizer.encode;
        p_->symbolic.set_tokenizer(std::move(st));
        p_->symbolic.set_enabled(true);
        p_->use_symbolic = true;
    }

    // Check eager override
    p_->use_graph = env_switch("FNFL_MG_GRAPH") != 0;
    for (const auto & kv : params.config.settings) {
        if (kv.first == "expert-executor" && kv.second == "eager") {
            p_->use_graph = false;
        }
    }

    p_->pool.init(p_->n_cards, devices.data());

    // Load native DFlash-2 drafter (GGUF or HF safetensors directory) before graph capture
    if (want_df2) {
        auto & P = *p_;
        P.df2 = std::make_unique<fn::dflash2::engine>();
        const int32_t dev0 = P.cards[static_cast<size_t>(P.df2_card)].device;
        const int32_t dev1 = (P.n_cards == 2) ? P.cards[static_cast<size_t>(1 - P.df2_card)].device : dev0;
        std::string derr;
        if (!P.df2->init(params.config.dflash2_path, 1, dev0, params.config.dflash2_tap_pre, derr, dev1,
                         params.config.dflash2_retrieve, 1, params.config.dflash2_far_cap)) {
            err = "muse_glimmer: dflash2 init (" + params.config.dflash2_path + "): " + derr;
            return false;
        }
        const auto & dc = P.df2->cfg();
        if (dc.hidden_size != P.hp.n_embd) {
            err = "muse_glimmer: dflash2 hidden_size " + std::to_string(dc.hidden_size) + " != target n_embd " +
                  std::to_string(P.hp.n_embd);
            return false;
        }
        if (dc.sliding_window < P.prefill_chunk) {
            err = "muse_glimmer: dflash2 sliding_window " + std::to_string(dc.sliding_window) +
                  " < prefill chunk " + std::to_string(P.prefill_chunk);
            return false;
        }
        if (dc.mask_token_id < 0 || dc.mask_token_id >= P.hp.n_vocab) {
            err = "muse_glimmer: dflash2 mask_token_id " + std::to_string(dc.mask_token_id) +
                  " outside target vocab " + std::to_string(P.hp.n_vocab);
            return false;
        }

        P.df2_ntaps = P.df2->n_taps();
        for (int32_t i = 0; i < P.df2_ntaps; ++i) {
            const int32_t rl = P.df2->tap_record_layer(i);
            if (rl < -1 || rl >= P.hp.n_layer) {
                err = "muse_glimmer: dflash2 tap layer " + std::to_string(rl) + " outside 0.." +
                      std::to_string(P.hp.n_layer - 1);
                return false;
            }
            P.df2_rec_layer[i] = rl;
        }
        P.df2_tau      = params.config.dflash2_tau > 0.0f ? params.config.dflash2_tau : 0.0f;
        P.df2_selector = env_switch("CHINOOK_DFLASH2_SELECTOR") != 0;
        P.spec_d       = std::max(1, std::min(P.spec_d, std::min(k_max_spec_d, dc.block_size - 1)));
        P.use_df2      = true;

        // Prime mask token embedding once (RAW tok_embd, NO embd_norm!)
        if (!P.df2_embed_raw_token(dc.mask_token_id, P.df2->mask_embd_dev(), derr)) {
            err = derr;
            return false;
        }
        for (int32_t c = 0; c < P.n_cards; ++c) {
            (void) cudaSetDevice(P.cards[static_cast<size_t>(c)].device);
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(P.cards[static_cast<size_t>(c)].stream));
        }
        if (!P.df2->reset_slot(0, P.cards[static_cast<size_t>(P.df2_card)].stream, derr)) {
            err = derr;
            return false;
        }
        (void) cudaSetDevice(dev0);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(P.cards[static_cast<size_t>(P.df2_card)].stream));
    }

    if (params.config.adaptive_d && p_->use_df2 && p_->df2_tau <= 0.0f) {
        p_->adapt_df2.arm(1, p_->spec_d, std::min(p_->spec_d, 7));
    }

    // Build 256-bit FSB1 v2 engine identity fingerprint
    const size_t   df2_sb   = (p_->use_df2 && p_->df2 != nullptr) ? p_->df2->slot_state_bytes() : 0;
    const uint64_t df2_hash = p_->use_df2 ? hash_file_sample(params.config.dflash2_path) : 0;
    build_engine_fp(p_->lr.model_fp, p_->n_cards, p_->n_ctx, p_->lr.swa_cells,
                    p_->global_kv, p_->use_df2, p_->df2_card, df2_sb, df2_hash,
                    p_->df2_ntaps, p_->df2_rec_layer, p_->engine_fp);

    // Capture graphs for B = 1 .. max_active_b
    const int32_t max_active_d = std::max({p_->spec_d,
                                           p_->lookup_n > 0 ? p_->lookup_max : 0,
                                           p_->use_symbolic ? 7 : 0});
    const int32_t max_cap_b    = std::min(k_max_b, 1 + max_active_d);
    if (p_->use_graph) {
        std::string gerr;
        bool        warmup_failed = false;
        if (!p_->capture_graphs(max_cap_b, warmup_failed, gerr)) {
            if (warmup_failed) {
                err = "muse_glimmer: GPU decode warmup failed: " + gerr;
                return false;
            }
            std::fprintf(stderr, "FNFL muse_glimmer: graph capture failed (%s), falling back to eager\n", gerr.c_str());
            p_->use_graph = false;
        }
    }

    // Default launch sampling
    p_->samp.temperature     = params.temperature;
    p_->samp.top_k           = params.top_k;
    p_->samp.top_p           = params.top_p;
    p_->samp.min_p           = params.min_p;
    p_->samp.penalty_last_n  = params.penalty_last_n;
    p_->samp.penalty_repeat  = params.penalty_repeat;
    p_->samp.penalty_freq    = params.penalty_freq;
    p_->samp.penalty_present = params.penalty_present;
    p_->samp.n_ctx           = p_->n_ctx;

    // Fill metadata for llama-server
    meta.arch                   = "muse-glimmer";
    meta.name                   = p_->lr.model_name.empty() ? "Muse-Glimmer" : p_->lr.model_name;
    meta.chat_template          = p_->lr.chat_template;
    meta.chat_template_tool_use = p_->lr.chat_template_tool_use;
    meta.format_name            = p_->lr.format_name;
    meta.n_ctx_train            = p_->hp.n_ctx_train;
    meta.n_embd                 = p_->hp.n_embd;
    meta.n_params               = p_->lr.total_params;
    meta.size                   = p_->lr.file_bytes;
    meta.n_ctx_slot             = p_->n_ctx;
    meta.n_slots                = 1;
    meta.pool_cells             = 0;
    meta.pool_page_cells        = 0;
    meta.adaptive_d             = p_->adapt_df2.on;
    meta.full_vocab_sampling    = true;

    const double dt_s = std::chrono::duration<double>(clk::now() - t0).count();
    size_t f0 = 0, tot0 = 0, f1 = 0, tot1 = 0;
    (void) cudaSetDevice(devices[0]);
    (void) cudaMemGetInfo(&f0, &tot0);
    if (p_->n_cards == 2) {
        (void) cudaSetDevice(devices[1]);
        (void) cudaMemGetInfo(&f1, &tot1);
    }

    std::string df2_note = "dflash2=off";
    if (p_->use_df2) {
        const auto & dc = p_->df2->cfg();
        std::string taps;
        for (int32_t i = 0; i < p_->df2_ntaps; ++i) {
            taps += (i ? "," : "") + std::to_string(p_->df2_rec_layer[i]);
        }
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "dflash2=on (%s %dL %dQ/%dKV W=%d B=%d d=%d%s taps=[%s] %.2f GiB on GPU%d gpu_sel=%s)",
                      dc.q4_weights ? "Q4" : (dc.q8_weights ? "Q8" : "FP16"),
                      dc.n_layers, dc.n_q_heads, dc.n_kv_heads, dc.sliding_window, dc.block_size,
                      p_->spec_d, p_->adapt_df2.on ? " adaptive" : "",
                      taps.c_str(),
                      static_cast<double>(p_->df2->weight_bytes() + p_->df2->workspace_bytes()) /
                          (1024.0 * 1024.0 * 1024.0),
                      p_->cards[static_cast<size_t>(p_->df2_card)].device,
                      p_->df2->gpu_selector_ready() ? "on" : "off");
        df2_note = buf;
    }

    std::fprintf(stderr,
                 "FNFL muse_glimmer: loaded %dL (D=%d FFN=%d %dQ/%dKV HD=%d, SWA=%dL@%d Global=%dL[%s]) "
                 "on %d GPU(s) in %.2f s at %d cells (chunk=%d) | weights %.2f GiB/card kv %.2f GiB/card | "
                 "free %.2f%s GiB | graph=%s(B<=%d) lookup=%d sym=%s host_embd=%s | %s\n",
                 p_->hp.n_layer, p_->hp.n_embd, p_->hp.n_ff, p_->hp.n_head, p_->hp.n_head_kv, p_->hp.head_dim,
                 p_->hp.n_swa_layers(), p_->hp.n_swa, p_->hp.n_global_layers(), kv_fmt_name(p_->global_kv),
                 p_->n_cards, dt_s, p_->n_ctx, p_->prefill_chunk,
                 static_cast<double>(p_->cards[0].weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(p_->cards[0].kv_bytes) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(f0) / (1024.0 * 1024.0 * 1024.0),
                 p_->n_cards == 2
                     ? (" / " + std::to_string(static_cast<double>(f1) / (1024.0 * 1024.0 * 1024.0)).substr(0, 4)).c_str()
                     : "",
                 p_->use_graph ? "on" : "off", max_cap_b,
                 p_->lookup_n, p_->use_symbolic ? "on" : "off",
                 p_->use_host_embd ? "on" : "off",
                 df2_note.c_str());

    if (!params.config.mmproj.empty()) {
        p_->vision = std::make_unique<fn::vision::muse::host_encoder>();
        if (!p_->vision->load(params.config.mmproj,
                              params.config.vision_host_threads,
                              params.config.vision_host_cpus,
                              params.config.vision_host_cache_mb,
                              err)) {
            p_->vision.reset();
            return false;
        }
        if (p_->vision->proj_dim() != meta.n_embd) {
            err = "muse_glimmer: mmproj projection_dim (" + std::to_string(p_->vision->proj_dim()) +
                  ") != target n_embd (" + std::to_string(meta.n_embd) + ")";
            p_->vision.reset();
            return false;
        }
    }
    return true;
}

fnfl_status engine::set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) {
    if (slot != 0) {
        err = "muse_glimmer: only slot 0 supported";
        return FNFL_BAD_REQUEST;
    }
    if (!fn::runtime::host_penalties_check(params, err)) return FNFL_BAD_REQUEST;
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
    if (!fn::think::check(tc, err)) return FNFL_BAD_REQUEST;
    p_->samp = params;
    p_->rng.seed(params.seed);
    p_->think.reset(tc);
    return FNFL_OK;
}

fnfl_status engine::prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                            int32_t * n_processed, fnfl_progress progress, void * user) {
    return prefill_with_embeds(slot, tokens, n_tokens, n_reuse, nullptr, nullptr, nullptr, 0,
                               n_processed, progress, user);
}

fnfl_status engine::prefill_with_embeds(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                        const int32_t * image_offsets, const float * const * image_embeds,
                                        const int32_t * image_n_tokens, int32_t n_images,
                                        int32_t * n_processed, fnfl_progress progress, void * user) {
    if (slot != 0 || n_tokens < 0 || (n_tokens > 0 && tokens == nullptr)) {
        p_->last_err = "muse_glimmer: invalid prefill arguments";
        return FNFL_BAD_REQUEST;
    }
    if (p_->rj.active) {
        p_->last_err = "muse_glimmer: slot 0 has an active read job";
        return FNFL_BAD_REQUEST;
    }
    if (n_reuse < 0 || n_reuse > static_cast<int32_t>(p_->tokens.size())) {
        p_->last_err = "muse_glimmer: requested n_reuse=" + std::to_string(n_reuse) +
                       " exceeds retained token ledger (" + std::to_string(p_->tokens.size()) + ")";
        return FNFL_BAD_REQUEST;
    }
    const auto t0 = clk::now();

    std::vector<int32_t> full;
    full.reserve(static_cast<size_t>(n_reuse) + static_cast<size_t>(n_tokens));
    if (n_reuse > 0) {
        full.assign(p_->tokens.begin(), p_->tokens.begin() + n_reuse);
    }
    if (n_tokens > 0) {
        full.insert(full.end(), tokens, tokens + n_tokens);
    }
    const int32_t total = static_cast<int32_t>(full.size());
    if (total <= 0 || total >= p_->n_ctx) {
        p_->last_err = "muse_glimmer: prompt length " + std::to_string(total) + " outside 1.." +
                       std::to_string(p_->n_ctx - 1);
        return FNFL_NO_CONTEXT;
    }

    std::vector<impl::img_span> imgs;
    if (n_images > 0) {
        if (image_offsets == nullptr || image_embeds == nullptr || image_n_tokens == nullptr) {
            p_->last_err = "muse_glimmer: null image arrays";
            return FNFL_BAD_REQUEST;
        }
        imgs.reserve(static_cast<size_t>(n_images));
        for (int32_t k = 0; k < n_images; ++k) {
            const int32_t off = image_offsets[k];
            const int32_t nt  = image_n_tokens[k];
            if (off < 0 || nt <= 0 || image_embeds[k] == nullptr) {
                p_->last_err = "muse_glimmer: invalid image span";
                return FNFL_BAD_REQUEST;
            }
            if (off >= total) continue; // later phase of a phased read
            if (off + nt > total) {
                p_->last_err = "muse_glimmer: image span exceeds prompt length";
                return FNFL_BAD_REQUEST;
            }
            impl::img_span sp;
            sp.offset = off;
            sp.n_tok  = nt;
            sp.embeds.assign(image_embeds[k], image_embeds[k] + static_cast<size_t>(nt) * p_->hp.n_embd);
            sp.hash = fn::runtime::xxh64(sp.embeds.data(), sp.embeds.size() * sizeof(float), 0x4d47494d473135ull);
            imgs.push_back(std::move(sp));
        }
    }

    // Invalidate prior generation state before modifying KV.
    p_->pending   = -1;
    p_->bootstrap = false;
    p_->budget    = 0;

    // Clamp reuse to the earliest image divergence; for n_tokens == 0, re-evaluate at least the final token (FC-PF1).
    int32_t from = p_->clamp_reuse_for_images(n_reuse, imgs);
    if (n_tokens == 0 && from >= total) {
        from = std::max(0, total - 1);
    }

    const bool swa_intact = (from <= p_->pos) &&
                            (from == 0 || (from - std::min(from, p_->hp.n_swa)) >= p_->ring_lo);
    if (!swa_intact) {
        p_->reset_gpu_state();
        p_->slot_images.clear();
        from = 0;
    } else if (from < p_->pos) {
        // Truncate KV logically back to `from` (Global prefix + SWA ring [ring_lo..from) are intact).
        p_->pos = from;
        p_->slot_images.erase(
            std::remove_if(p_->slot_images.begin(), p_->slot_images.end(),
                           [from](const impl::img_id & e) { return e.offset + e.n_tok > from; }),
            p_->slot_images.end());
        if (p_->use_df2 && p_->df2 != nullptr) {
            std::string derr;
            (void) cudaSetDevice(p_->cards[static_cast<size_t>(p_->df2_card)].device);
            (void) p_->df2->truncate_slot(0, from, p_->cards[static_cast<size_t>(p_->df2_card)].stream, derr);
            (void) cudaStreamSynchronize(
                static_cast<cudaStream_t>(p_->cards[static_cast<size_t>(p_->df2_card)].stream));
        }
    }

    int32_t done = from;
    while (done < total) {
        const int32_t T       = std::min(p_->prefill_chunk, total - done);
        const bool    is_last = (done + T == total);
        // Suffix-only DFlash-2 prompt tap capture when far retrieval is disabled
        const bool df2_tap = p_->use_df2 &&
                             (p_->df2->retrieve_chunks() > 0 ||
                              done + T > total - p_->df2->cfg().sliding_window);
        std::string perr;
        if (!p_->run_prefill_chunk(full.data() + done, T, done, imgs.empty() ? nullptr : &imgs,
                                   is_last, df2_tap, perr)) {
            p_->reset_gpu_state();
            p_->tokens.clear();
            p_->slot_images.clear();
            p_->last_err = perr;
            return FNFL_ERROR;
        }
        done += T;
        p_->pos     = done;
        p_->ring_lo = std::max(p_->ring_lo, p_->pos - p_->lr.swa_cells);
        p_->tokens.assign(full.begin(), full.begin() + done);
        p_->record_slot_images_up_to(imgs, done);
        if (!is_last && progress != nullptr && !progress(user, from, done, total)) {
            if (n_processed != nullptr) *n_processed = done; // FNFL_CANCELLED: absolute retained tokens
            return FNFL_CANCELLED;
        }
    }

    if (n_processed != nullptr) *n_processed = total - from;
    std::string ferr;
    const fnfl_status fst = p_->finish_prefill(std::move(full), ferr);
    if (fst != FNFL_OK) {
        p_->last_err = ferr;
        return fst;
    }

    const double dt = std::chrono::duration<double>(clk::now() - t0).count();
    std::fprintf(stderr, "FNFL muse_glimmer prefill: %d tokens (%d reused, %d new) in %.3f s (%.1f tok/s)\n",
                 total, from, total - from, dt, (total - from) / std::max(dt, 1e-6));
    return FNFL_OK;
}

fnfl_status engine::step(int32_t slot, fnfl_step_result & result) {
    result = fnfl_step_result{};
    if (slot != 0) {
        p_->last_err = "muse_glimmer: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    if (p_->rj.active) {
        p_->last_err = "muse_glimmer: slot 0 has an active read job";
        return FNFL_BAD_REQUEST;
    }
    if (p_->budget <= 0 || (!p_->bootstrap && p_->pos >= p_->n_ctx - 1)) {
        result.end = true;
        return FNFL_OK;
    }
    if (p_->pending < 0) {
        p_->last_err = "muse_glimmer: step called without a prefill";
        return FNFL_BAD_REQUEST;
    }

    // 1. Bootstrap step: emit the token sampled at the end of prefill
    if (p_->bootstrap) {
        p_->bootstrap = false;
        int32_t tok = p_->pending;
        const int32_t forced = p_->think.active() ? p_->think.forced() : -1;
        if (forced >= 0) {
            tok = forced;
            result.think_forced = 1u;
        }
        p_->pending      = tok;
        result.tokens[0] = tok;
        result.n_tokens  = 1;
        if (p_->think.tracks()) {
            const int32_t eb      = p_->think.extra_n();
            result.think_add[0]   = p_->think.observe(tok);
            result.think_extra[0] = p_->think.extra_n() - eb;
        }
        p_->budget -= 1;
        p_->gen_count += 1;
        if ((!p_->samp.ignore_eos && p_->is_eog(tok)) || p_->budget <= 0) {
            result.end = true;
        }
        return FNFL_OK;
    }

    const auto    t_step0   = clk::now();
    const bool    penalties = fn::runtime::host_penalties_active(p_->samp);
    const bool    greedy    = (p_->samp.temperature <= 0.0f) && !penalties;
    const int32_t room      = std::min(p_->budget - 1, p_->n_ctx - 1 - p_->pos);

    int32_t drafts[k_max_spec_d] = {};
    int32_t n_draft              = 0;
    bool    used_symbolic        = false;
    bool    used_lookup          = false;
    bool    used_df2             = false;
    int32_t q_ids[fn::dflash2::max_draft_out * fn::dflash2::selector_k]   = {};
    float   q_probs[fn::dflash2::max_draft_out * fn::dflash2::selector_k] = {};
    int32_t q_n[fn::dflash2::max_draft_out]                               = {};

    // Forced thinking close sequence takes priority over drafting (no wasted draft work)
    const bool think_forcing = p_->think.active() && p_->think.forced() >= 0;

    // 2. Propose drafts: symbolic (W<=7) -> lookup (W<=15) -> DFlash-2 (W<=15)
    if (!think_forcing && room > 0) {
        if (p_->use_symbolic) {
            // Symbolic drafter sees committed history + current pending token
            std::vector<int32_t> ledger = p_->tokens;
            ledger.push_back(p_->pending);
            const int32_t want = std::min(7, room);
            n_draft = p_->symbolic.propose(ledger, want, drafts);
            if (n_draft > 0) {
                used_symbolic = true;
                for (int32_t j = 0; j < n_draft; ++j) {
                    q_ids[j * fn::dflash2::selector_k]   = drafts[j];
                    q_probs[j * fn::dflash2::selector_k] = 1.0f;
                    q_n[j]                               = 1;
                }
            }
        }
        if (n_draft == 0 && p_->lookup_n > 0) {
            const int32_t want = std::min(p_->lookup_max, room);
            n_draft = p_->lookup.propose(p_->tokens, p_->lookup_n, want, drafts, &p_->pending);
            if (n_draft > 0) {
                used_lookup = true;
                for (int32_t j = 0; j < n_draft; ++j) {
                    q_ids[j * fn::dflash2::selector_k]   = drafts[j];
                    q_probs[j * fn::dflash2::selector_k] = 1.0f;
                    q_n[j]                               = 1;
                }
            }
        }
        if (n_draft == 0 && p_->use_df2 && p_->spec_d > 0) {
            const int32_t d_want = std::min(p_->adapt_df2.depth(p_->spec_d), room);
            const auto    td0    = clk::now();
            std::string   derr;
            const int32_t got = p_->df2_draft(d_want, !greedy, drafts, q_ids, q_probs, q_n, derr);
            if (got < 0) {
                std::fprintf(stderr, "FNFL muse_glimmer: dflash2 disabled after error: %s\n", derr.c_str());
                p_->use_df2 = false;
                n_draft     = 0;
            } else {
                n_draft  = got;
                used_df2 = got > 0;
            }
            p_->pr_df2_ms += ms_since(td0);
        }
    }

    // 3. Target verify batch B = 1 + n_draft: row 0 = pending, rows 1..n_draft = drafts[0..n_draft-1]
    const int32_t B = 1 + n_draft;
    int32_t batch_toks[k_max_b] = {};
    batch_toks[0] = p_->pending;
    for (int32_t j = 0; j < n_draft; ++j) batch_toks[1 + j] = drafts[j];

    const auto tv0 = clk::now();
    std::string verr;
    if (!p_->run_target_step(batch_toks, B, p_->pos, verr)) {
        // Target step may have partially overwritten SWA ring rows before failing; invalidate GPU KV safely.
        p_->reset_gpu_state();
        p_->slot_images.clear();
        p_->last_err = verr;
        return FNFL_ERROR;
    }
    p_->pr_ver_ms += ms_since(tv0);

    // 4. Verify proposals (exact greedy argmax or exact lossless rejection sampling)
    int32_t out_toks[k_max_b] = {};
    int32_t n_acc             = 0;
    int32_t bonus             = -1;

    if (greedy) {
        const int32_t * pred = p_->cards[0].h_final_id;
        for (int32_t j = 0; j < n_draft; ++j) {
            if (pred[j] == drafts[j]) {
                out_toks[n_acc++] = drafts[j];
            } else {
                bonus = pred[j];
                break;
            }
        }
        if (bonus < 0) {
            bonus = pred[n_draft];
        }
    } else {
        // Exact lossless rejection sampling against full target distribution
        std::vector<float>      logits;
        std::vector<dist_entry> pdist;
        std::vector<int32_t>    extra;
        extra.reserve(static_cast<size_t>(k_max_b));
        extra.push_back(p_->pending);
        fn::runtime::host_penalty_window pwin;

        for (int32_t j = 0; j < n_draft; ++j) {
            if (!p_->gather_logits_row(j, logits, verr)) {
                p_->last_err = verr;
                return FNFL_ERROR;
            }
            pwin.reset();
            pwin.apply(logits.data(), p_->hp.n_vocab, p_->samp, p_->tokens,
                       extra.data(), static_cast<int32_t>(extra.size()));
            if (!build_target_distribution(logits.data(), p_->hp.n_vocab, p_->samp, pdist)) {
                p_->last_err = "muse_glimmer: no finite candidate during verify";
                return FNFL_ERROR;
            }

            const int32_t cand = drafts[j];
            double p_cand = 0.0;
            for (const auto & e : pdist) {
                if (e.id == cand) { p_cand = e.prob; break; }
            }
            const int32_t K = fn::dflash2::selector_k;
            double q_cand = 0.0;
            const int32_t qm = q_n[j];
            for (int32_t qi = 0; qi < qm; ++qi) {
                if (q_ids[j * K + qi] == cand) { q_cand = static_cast<double>(q_probs[j * K + qi]); break; }
            }
            const double accept_p = (q_cand > 0.0) ? std::min(1.0, p_cand / q_cand) : 0.0;
            const double u        = std::uniform_real_distribution<double>(0.0, 1.0)(p_->rng);
            if (u < accept_p) {
                out_toks[n_acc++] = cand;
                extra.push_back(cand);
            } else {
                // Sample replacement from residual distribution max(0, p(x) - q(x))
                std::vector<dist_entry> pdist_orig = pdist;
                double rmass = 0.0;
                for (auto & e : pdist) {
                    double qx = 0.0;
                    for (int32_t qi = 0; qi < qm; ++qi) {
                        if (q_ids[j * K + qi] == e.id) { qx = static_cast<double>(q_probs[j * K + qi]); break; }
                    }
                    e.prob = std::max(0.0, e.prob - qx);
                    rmass += e.prob;
                }
                if (rmass > 1e-12) {
                    const double inv = 1.0 / rmass;
                    for (auto & e : pdist) e.prob *= inv;
                    bonus = sample_from_dist(pdist, p_->rng);
                } else {
                    // Fallback directly to the already-penalized, filtered target distribution (no double penalty).
                    bonus = sample_from_dist(pdist_orig, p_->rng);
                }
                break;
            }
        }
        if (bonus < 0) {
            if (!p_->gather_logits_row(n_draft, logits, verr)) {
                p_->last_err = verr;
                return FNFL_ERROR;
            }
            bonus = p_->sampler.sample(logits.data(), p_->hp.n_vocab, p_->samp, p_->rng,
                                       p_->tokens, extra.data(), static_cast<int32_t>(extra.size()));
            if (bonus < 0) {
                p_->last_err = "muse_glimmer: no finite bonus candidate";
                return FNFL_ERROR;
            }
        }
    }

    // Build emitted sequence: accepted drafts + bonus token, then enforce thinking budget & EOG cut
    const int32_t raw_acc = n_acc;
    out_toks[n_acc] = bonus;
    int32_t n_emit  = n_acc + 1;

    // Apply thinking budget / loop detection token-by-token
    int32_t final_n = 0;
    bool    ended   = false;
    for (int32_t i = 0; i < n_emit; ++i) {
        int32_t tok = out_toks[i];
        const int32_t forced = p_->think.active() ? p_->think.forced() : -1;
        if (forced >= 0 && forced != tok) {
            // Budget forced a different token than what was drafted/sampled -> stop batch here
            tok = forced;
            result.think_forced |= (1u << static_cast<uint32_t>(final_n));
            result.tokens[final_n] = tok;
            if (p_->think.tracks()) {
                const int32_t eb            = p_->think.extra_n();
                result.think_add[final_n]   = p_->think.observe(tok);
                result.think_extra[final_n] = p_->think.extra_n() - eb;
            }
            ++final_n;
            if ((!p_->samp.ignore_eos && p_->is_eog(tok)) || final_n >= p_->budget) {
                ended = true;
            }
            break;
        }
        if (forced >= 0 && forced == tok) {
            result.think_forced |= (1u << static_cast<uint32_t>(final_n));
        }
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

    // 5. Commit accepted rows (the previous pending token + the first final_n - 1 emitted tokens) into
    //    token ledger, target pos, and DFlash-2 KV ring.
    //    The last emitted token becomes the new `pending` (its KV will be written on the next step).
    const int32_t n_commit = final_n; // rows [0 .. n_commit - 1] of batch_toks are now committed in KV!
    const int32_t old_pos  = p_->pos;
    for (int32_t i = 0; i < n_commit; ++i) {
        p_->tokens.push_back(batch_toks[i]);
    }
    p_->pos     = old_pos + n_commit;
    // Target verify physically wrote all B rows [old_pos .. old_pos + B - 1] into SWA ring cells.
    p_->ring_lo = std::max(p_->ring_lo, old_pos + B - p_->lr.swa_cells);
    p_->pending = result.tokens[final_n - 1];
    p_->budget -= final_n;
    p_->gen_count += final_n;

    // Commit the `n_commit` target tap rows into DFlash-2 KV ring (even if lookup/symbolic proposed this step!)
    if (p_->use_df2 && p_->df2 != nullptr) {
        const auto  tc0 = clk::now();
        std::string cerr;
        card_ctx &  dcc = p_->cards[static_cast<size_t>(p_->df2_card)];
        (void) cudaSetDevice(dcc.device);
        if (!p_->df2->commit_decode_taps(0, old_pos, n_commit, dcc.stream, cerr)) {
            std::fprintf(stderr, "FNFL muse_glimmer: dflash2 disabled after commit error: %s\n", cerr.c_str());
            p_->use_df2 = false;
        }
        p_->pr_com_ms += ms_since(tc0);
    }

    // 6. Update drafter policies & telemetry
    const double step_ms = ms_since(t_step0);
    if (used_symbolic) {
        p_->symbolic.observe_round(n_draft, raw_acc);
        p_->st_sym_prop += n_draft;
        p_->st_sym_acc  += raw_acc;
    } else if (used_lookup) {
        p_->st_look_prop += n_draft;
        p_->st_look_acc  += raw_acc;
    } else if (used_df2) {
        p_->adapt_df2.observe(n_draft, raw_acc, step_ms);
        p_->st_df2_steps += 1;
        p_->st_df2_prop  += n_draft;
        p_->st_df2_acc   += raw_acc;
    }
    p_->st_steps  += 1;
    p_->st_tokens += final_n;

    result.n_tokens = final_n;
    result.end      = ended || p_->budget <= 0 || p_->pos >= p_->n_ctx - 1;
    result.d        = n_draft;
    result.a        = raw_acc;
    result.lookup   = used_lookup;
    result.symbolic = used_symbolic;
    return FNFL_OK;
}

fnfl_status engine::truncate(int32_t slot, int32_t n_keep) {
    if (slot != 0) {
        p_->last_err = "muse_glimmer: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    if (p_->rj.active) {
        p_->last_err = "muse_glimmer: cannot truncate while read job is active";
        return FNFL_BAD_REQUEST;
    }
    if (n_keep < 0) n_keep = 0;
    if (n_keep >= p_->pos) {
        if (n_keep < static_cast<int32_t>(p_->tokens.size())) {
            p_->tokens.resize(static_cast<size_t>(n_keep));
        }
        return FNFL_OK;
    }

    bool splits_image = false;
    for (const auto & sp : p_->slot_images) {
        if (sp.offset < n_keep && sp.offset + sp.n_tok > n_keep) {
            splits_image = true;
            break;
        }
    }

    if (n_keep == 0) {
        p_->reset_gpu_state();
        p_->tokens.clear();
        p_->slot_images.clear();
    } else if (splits_image || (n_keep - std::min(n_keep, p_->hp.n_swa)) < p_->ring_lo) {
        // SWA ring has overwritten positions needed at n_keep (or n_keep bisects an image span):
        // invalidate resident GPU KV so the next prefill replays from 0, but preserve the first
        // n_keep tokens in the ledger so the caller's n_reuse suffix replay stays intact!
        p_->reset_gpu_state();
        p_->slot_images.clear();
        if (n_keep < static_cast<int32_t>(p_->tokens.size())) {
            p_->tokens.resize(static_cast<size_t>(n_keep));
        }
    } else {
        p_->pos       = n_keep;
        p_->pending   = -1;
        p_->bootstrap = false;
        p_->budget    = 0;
        p_->tokens.resize(static_cast<size_t>(n_keep));
        p_->slot_images.erase(
            std::remove_if(p_->slot_images.begin(), p_->slot_images.end(),
                           [n_keep](const impl::img_id & e) { return e.offset + e.n_tok > n_keep; }),
            p_->slot_images.end());
        if (p_->use_df2 && p_->df2 != nullptr) {
            std::string derr;
            card_ctx &  dcc = p_->cards[static_cast<size_t>(p_->df2_card)];
            (void) cudaSetDevice(dcc.device);
            (void) p_->df2->truncate_slot(0, n_keep, dcc.stream, derr);
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(dcc.stream));
        }
    }
    p_->lookup.reset();
    if (p_->use_symbolic) p_->symbolic.on_truncate(p_->tokens.size());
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
    p_->rj.cancel = false;
    return FNFL_OK;
}

int32_t     engine::held(int32_t slot) const { return (slot == 0) ? p_->pos : 0; }
std::string engine::last_error() const { return p_->last_err; }
bool        engine::resident_tp() const { return p_->n_cards == 2; }

// ---- Async Read-Job Surface ----

fnfl_status engine::read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                               int32_t * n_processed, std::string & err) {
    return read_begin_with_embeds(slot, tokens, n_tokens, n_reuse, nullptr, nullptr, nullptr, 0, n_processed, err);
}

fnfl_status engine::read_begin_with_embeds(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                           const int32_t * image_offsets, const float * const * image_embeds,
                                           const int32_t * image_n_tokens, int32_t n_images,
                                           int32_t * n_processed, std::string & err) {
    if (slot != 0 || n_tokens < 0 || (n_tokens > 0 && tokens == nullptr)) {
        err = "muse_glimmer: invalid read_begin arguments";
        p_->last_err = err;
        return FNFL_BAD_REQUEST;
    }
    if (p_->rj.active) {
        err = "muse_glimmer: slot 0 already has an active read job";
        p_->last_err = err;
        return FNFL_BAD_REQUEST;
    }
    if (n_reuse < 0 || n_reuse > static_cast<int32_t>(p_->tokens.size())) {
        err = "muse_glimmer: requested n_reuse=" + std::to_string(n_reuse) +
              " exceeds retained token ledger (" + std::to_string(p_->tokens.size()) + ")";
        p_->last_err = err;
        return FNFL_BAD_REQUEST;
    }

    std::vector<int32_t> full;
    full.reserve(static_cast<size_t>(n_reuse) + static_cast<size_t>(n_tokens));
    if (n_reuse > 0) {
        full.assign(p_->tokens.begin(), p_->tokens.begin() + n_reuse);
    }
    if (n_tokens > 0) {
        full.insert(full.end(), tokens, tokens + n_tokens);
    }
    const int32_t total = static_cast<int32_t>(full.size());
    if (total <= 0 || total >= p_->n_ctx) {
        err = "muse_glimmer: prompt length " + std::to_string(total) + " outside context";
        p_->last_err = err;
        return FNFL_NO_CONTEXT;
    }

    std::vector<impl::img_span> imgs;
    if (n_images > 0) {
        if (image_offsets == nullptr || image_embeds == nullptr || image_n_tokens == nullptr) {
            err = "muse_glimmer: null image arrays";
            p_->last_err = err;
            return FNFL_BAD_REQUEST;
        }
        imgs.reserve(static_cast<size_t>(n_images));
        for (int32_t k = 0; k < n_images; ++k) {
            const int32_t off = image_offsets[k];
            const int32_t nt  = image_n_tokens[k];
            if (off < 0 || nt <= 0 || image_embeds[k] == nullptr) {
                err = "muse_glimmer: invalid image span";
                p_->last_err = err;
                return FNFL_BAD_REQUEST;
            }
            if (off >= total) continue; // later phase of a phased read
            if (off + nt > total) {
                err = "muse_glimmer: image span exceeds prompt length";
                p_->last_err = err;
                return FNFL_BAD_REQUEST;
            }
            impl::img_span sp;
            sp.offset = off;
            sp.n_tok  = nt;
            sp.embeds.assign(image_embeds[k], image_embeds[k] + static_cast<size_t>(nt) * p_->hp.n_embd);
            sp.hash = fn::runtime::xxh64(sp.embeds.data(), sp.embeds.size() * sizeof(float), 0x4d47494d473135ull);
            imgs.push_back(std::move(sp));
        }
    }

    p_->pending   = -1;
    p_->bootstrap = false;
    p_->budget    = 0;

    int32_t from = p_->clamp_reuse_for_images(n_reuse, imgs);
    if (n_tokens == 0 && from >= total) {
        from = std::max(0, total - 1);
    }

    const bool swa_intact = (from <= p_->pos) &&
                            (from == 0 || (from - std::min(from, p_->hp.n_swa)) >= p_->ring_lo);
    if (!swa_intact) {
        p_->reset_gpu_state();
        p_->slot_images.clear();
        from = 0;
    } else if (from < p_->pos) {
        p_->pos = from;
        p_->slot_images.erase(
            std::remove_if(p_->slot_images.begin(), p_->slot_images.end(),
                           [from](const impl::img_id & e) { return e.offset + e.n_tok > from; }),
            p_->slot_images.end());
        if (p_->use_df2 && p_->df2 != nullptr) {
            std::string derr;
            card_ctx &  dcc = p_->cards[static_cast<size_t>(p_->df2_card)];
            (void) cudaSetDevice(dcc.device);
            (void) p_->df2->truncate_slot(0, from, dcc.stream, derr);
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(dcc.stream));
        }
    }

    p_->rj             = impl::read_state{};
    p_->rj.active      = true;
    p_->rj.full        = std::move(full);
    p_->rj.images      = std::move(imgs);
    p_->rj.from        = from;
    p_->rj.done        = from;
    p_->rj.total       = total;
    p_->rj.chunks      = std::max(1, (total - from + p_->prefill_chunk - 1) / p_->prefill_chunk);
    if (n_processed != nullptr) *n_processed = total - from;
    return FNFL_OK;
}

fnfl_read_status engine::read_step(int32_t slot, int32_t /*n_groups*/) {
    if (slot != 0 || !p_->rj.active) return FNFL_READ_ERROR;
    if (p_->rj.cancel) {
        p_->tokens.assign(p_->rj.full.begin(), p_->rj.full.begin() + p_->rj.done);
        p_->record_slot_images_up_to(p_->rj.images, p_->rj.done);
        p_->rj.active = false;
        return FNFL_READ_CANCELLED;
    }

    const auto    ts0     = clk::now();
    const int32_t T       = std::min(p_->prefill_chunk, p_->rj.total - p_->rj.done);
    const bool    is_last = (p_->rj.done + T == p_->rj.total);
    const bool    df2_tap = p_->use_df2 &&
                            (p_->df2->retrieve_chunks() > 0 ||
                             p_->rj.done + T > p_->rj.total - p_->df2->cfg().sliding_window);
    std::string perr;
    if (!p_->run_prefill_chunk(p_->rj.full.data() + p_->rj.done, T, p_->rj.done,
                               p_->rj.images.empty() ? nullptr : &p_->rj.images,
                               is_last, df2_tap, perr)) {
        p_->reset_gpu_state();
        p_->tokens.clear();
        p_->slot_images.clear();
        p_->last_err  = perr;
        p_->rj.active = false;
        return FNFL_READ_ERROR;
    }

    const double dt = ms_since(ts0);
    p_->rj.done += T;
    p_->rj.chunks_done += 1;
    p_->rj.steps       += 1;
    p_->rj.service_ms  += dt;
    p_->rj.longest_ms   = std::max(p_->rj.longest_ms, dt);
    p_->pos     = p_->rj.done;
    p_->ring_lo = std::max(p_->ring_lo, p_->pos - p_->lr.swa_cells);
    p_->tokens.assign(p_->rj.full.begin(), p_->rj.full.begin() + p_->rj.done);
    p_->record_slot_images_up_to(p_->rj.images, p_->rj.done);

    if (!is_last) {
        return FNFL_READ_CHUNK_DONE;
    }

    std::string ferr;
    if (p_->finish_prefill(std::move(p_->rj.full), ferr) != FNFL_OK) {
        p_->last_err  = ferr;
        p_->rj.active = false;
        return FNFL_READ_ERROR;
    }
    p_->rj.active = false;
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
    info.chunk           = p_->rj.chunks_done;
    info.chunks          = p_->rj.chunks;
    info.next_rows       = p_->rj.active ? std::min(p_->prefill_chunk, p_->rj.total - p_->rj.done) : 0;
    info.steps           = p_->rj.steps;
    info.chunks_done     = p_->rj.chunks_done;
    info.service_ms      = p_->rj.service_ms;
    info.longest_step_ms = p_->rj.longest_ms;
    return true;
}

// ---- RAM & FSB1 v2 NVMe State Blobs ----

int64_t engine::state_size(int32_t slot, std::string & err) const {
    if (slot != 0 || p_->rj.active || p_->pos <= 0 || static_cast<int32_t>(p_->tokens.size()) < p_->pos) {
        err = "muse_glimmer: state_size requires an idle prefilled slot 0";
        return -1;
    }
    if (!p_->slot_images.empty()) {
        err = "muse_glimmer: state blobs are text-only (slot contains image embeddings)";
        return -1;
    }
    std::vector<fn::runtime::ctx_blob_sec> secs;
    int64_t total = 0;
    int32_t swa_k = 0;
    if (!p_->plan_state_blob(p_->pos, secs, total, swa_k, err)) return -1;
    return total;
}

fnfl_status engine::state_dump(int32_t slot, void * dst, int64_t bytes, std::string & err) {
    if (slot != 0 || dst == nullptr || p_->pos <= 0 || static_cast<int32_t>(p_->tokens.size()) < p_->pos) {
        err = "muse_glimmer: state_dump invalid slot or empty state";
        return FNFL_BAD_REQUEST;
    }
    if (p_->rj.active) {
        err = "muse_glimmer: state_dump refused while read job is active";
        return FNFL_BAD_REQUEST;
    }
    if (!p_->slot_images.empty()) {
        err = "muse_glimmer: state_dump refused for image-bearing prompt (text-only blobs)";
        return FNFL_BAD_REQUEST;
    }
    std::vector<fn::runtime::ctx_blob_sec> secs;
    int64_t total = 0;
    int32_t swa_k = 0;
    if (!p_->plan_state_blob(p_->pos, secs, total, swa_k, err)) return FNFL_ERROR;
    if (bytes < total) {
        err = "muse_glimmer: state_dump buffer too small";
        return FNFL_BAD_REQUEST;
    }

    uint8_t * out = static_cast<uint8_t *>(dst);
    std::memset(out, 0, static_cast<size_t>(fn::runtime::ctx_blob_align(
                           fn::runtime::ctx_blob_table_bytes(static_cast<int32_t>(secs.size())))));

    fn::runtime::ctx_blob_head head;
    head.magic       = fn::runtime::ctx_blob_magic;
    head.version     = fn::runtime::ctx_blob_version;
    head.fmt         = p_->blob_fmt_id();
    head.cells       = p_->n_ctx;
    head.n           = p_->pos;
    head.key         = fn::runtime::token_key(p_->tokens.data(), p_->pos);
    head.tok_xxh64   = fn::runtime::xxh64(p_->tokens.data(), static_cast<size_t>(p_->pos) * sizeof(int32_t));
    head.draft_n     = p_->use_df2 ? p_->pos : 0;
    head.index_n     = swa_k;
    head.prompt_len  = p_->pos;
    head.state_bytes = (p_->use_df2 && p_->df2 != nullptr) ? static_cast<int64_t>(p_->df2->slot_state_bytes()) : 0;
    std::memcpy(head.engine_fp, p_->engine_fp, fn::runtime::ctx_fp_bytes);

    fn::runtime::ctx_blob_write(out, head, secs);
    if (!p_->transfer_kv_sections(out, secs, p_->pos, swa_k, true, err)) {
        return FNFL_ERROR;
    }
    return FNFL_OK;
}

fnfl_status engine::state_adopt(int32_t slot, const void * src, int64_t bytes,
                                const int32_t * pfx, int64_t n_pfx, std::string & err) {
    if (slot != 0 || src == nullptr || bytes <= 0 || pfx == nullptr || n_pfx <= 0) {
        err = "muse_glimmer: state_adopt invalid arguments";
        return FNFL_BAD_REQUEST;
    }
    if (p_->rj.active) {
        err = "muse_glimmer: state_adopt refused while read job is active";
        return FNFL_BAD_REQUEST;
    }

    fn::runtime::ctx_blob_head             head;
    std::vector<fn::runtime::ctx_blob_sec> secs;
    if (!fn::runtime::ctx_blob_read(static_cast<const uint8_t *>(src), bytes, head, secs, err)) {
        return FNFL_BAD_REQUEST;
    }
    if (std::memcmp(head.engine_fp, p_->engine_fp, fn::runtime::ctx_fp_bytes) != 0) {
        err = "muse_glimmer: state_adopt engine fingerprint mismatch";
        return FNFL_BAD_REQUEST;
    }
    if (head.fmt != p_->blob_fmt_id() || head.cells != p_->n_ctx) {
        err = "muse_glimmer: state_adopt KV format or context mismatch";
        return FNFL_BAD_REQUEST;
    }
    if (head.n <= 0 || head.n > n_pfx || head.n > p_->n_ctx) {
        err = "muse_glimmer: state_adopt token count out of range";
        return FNFL_BAD_REQUEST;
    }

    const uint64_t pfx_key = fn::runtime::token_key(pfx, head.n);
    const uint64_t pfx_xxh = fn::runtime::xxh64(pfx, static_cast<size_t>(head.n) * sizeof(int32_t));
    if (pfx_key != head.key || pfx_xxh != head.tok_xxh64) {
        err = "muse_glimmer: state_adopt prefix hash mismatch";
        return FNFL_BAD_REQUEST;
    }

    std::vector<fn::runtime::ctx_blob_sec> expected;
    int64_t exp_total = 0;
    int32_t swa_k     = 0;
    const int32_t at_pos = static_cast<int32_t>(head.n);
    if (!p_->plan_state_blob(at_pos, expected, exp_total, swa_k, err)) {
        return FNFL_BAD_REQUEST;
    }
    if (bytes < exp_total || secs.size() != expected.size() || head.index_n != swa_k) {
        err = "muse_glimmer: state_adopt section table mismatch";
        return FNFL_BAD_REQUEST;
    }
    for (size_t i = 0; i < secs.size(); ++i) {
        if (secs[i].cls != expected[i].cls || secs[i].part != expected[i].part ||
            secs[i].card != expected[i].card || secs[i].cap != expected[i].cap ||
            secs[i].bytes != expected[i].bytes) {
            err = "muse_glimmer: state_adopt section geometry mismatch";
            return FNFL_BAD_REQUEST;
        }
    }

    p_->reset_gpu_state();
    p_->slot_images.clear();
    if (!p_->transfer_kv_sections(const_cast<uint8_t *>(static_cast<const uint8_t *>(src)),
                                  secs, at_pos, swa_k, false, err)) {
        p_->reset_gpu_state();
        p_->tokens.clear();
        p_->slot_images.clear();
        return FNFL_ERROR;
    }

    p_->tokens.assign(pfx, pfx + at_pos);
    p_->slot_images.clear();
    p_->pos       = at_pos;
    p_->ring_lo   = at_pos - swa_k;
    p_->pending   = -1;
    p_->bootstrap = false;
    p_->lookup.reset();
    if (p_->use_symbolic) p_->symbolic.on_truncate(p_->tokens.size());
    return FNFL_OK;
}

bool engine::state_adoptable(int32_t slot) const {
    if (slot != 0) return false;
    fnfl_pool_report pr;
    return pool(pr) && !pr.busy[0];
}

bool engine::state_fingerprint(uint8_t out[32]) const {
    if (out == nullptr || !fn::runtime::ctx_fp_nonzero(p_->engine_fp)) return false;
    std::memcpy(out, p_->engine_fp, 32);
    return true;
}

bool engine::has_vision() const {
    return p_->vision != nullptr && p_->vision->ready();
}

int32_t engine::image_token() const {
    return fn::vision::muse::k_patch_token_id;
}

const char * engine::image_start_tag() const {
    return fn::vision::muse::k_image_start;
}

const char * engine::image_end_tag() const {
    return fn::vision::muse::k_image_end;
}

bool engine::prepare_image(const uint8_t * data, size_t n, const fnfl_image_limits & limits,
                           fnfl_image_info & info, std::shared_ptr<const void> & out_handle,
                           std::string & err) const {
    info = fnfl_image_info();
    fn::vision::limits lim;
    lim.max_bytes   = limits.max_bytes;
    lim.max_decoded = limits.max_decoded;
    lim.max_side    = limits.max_side;
    lim.max_images  = limits.max_images;
    const int32_t max_tok = (p_->vision != nullptr) ? p_->vision->max_tokens() : 1024;
    auto mp = std::make_shared<fn::vision::muse::prepared_image>();
    const fn::vision::status s = fn::vision::muse::prepare_image(data, n, lim, max_tok, *mp);
    if (s != fn::vision::status::ok) {
        err = fn::vision::status_text(s);
        return false;
    }
    info.nx        = mp->nx;
    info.ny        = mp->ny;
    info.width     = mp->src.w;
    info.height    = mp->src.h;
    info.resized_w = mp->size.w;
    info.resized_h = mp->size.h;
    out_handle     = std::move(mp);
    return true;
}

namespace {

bool encode_muse_images(fn::vision::muse::host_encoder * enc,
                        const int64_t * image_cells,
                        const std::shared_ptr<const void> * image_handles,
                        int32_t n_images,
                        std::vector<int32_t> & offs,
                        std::vector<int32_t> & ntoks,
                        std::vector<std::shared_ptr<const std::vector<float>>> & owned,
                        std::vector<const float *> & ptrs,
                        fnfl_status & fail_st,
                        std::string & err) {
    if (enc == nullptr || !enc->ready()) {
        err     = "muse_glimmer: image input requires --mmproj";
        fail_st = FNFL_BAD_REQUEST;
        return false;
    }
    offs.resize(static_cast<size_t>(n_images));
    ntoks.resize(static_cast<size_t>(n_images));
    owned.resize(static_cast<size_t>(n_images));
    ptrs.resize(static_cast<size_t>(n_images));
    for (int32_t i = 0; i < n_images; ++i) {
        const auto * mp = static_cast<const fn::vision::muse::prepared_image *>(image_handles[i].get());
        if (mp == nullptr) {
            err     = "muse_glimmer: invalid image handle";
            fail_st = FNFL_BAD_REQUEST;
            return false;
        }
        std::string verr;
        if (!enc->encode(*mp, owned[static_cast<size_t>(i)], verr)) {
            err     = verr;
            fail_st = FNFL_ERROR;
            return false;
        }
        offs[static_cast<size_t>(i)]  = static_cast<int32_t>(image_cells[i]);
        ntoks[static_cast<size_t>(i)] = mp->nx * mp->ny;
        const size_t need_el = static_cast<size_t>(ntoks[static_cast<size_t>(i)]) *
                               static_cast<size_t>(enc->proj_dim());
        if (owned[static_cast<size_t>(i)] == nullptr || owned[static_cast<size_t>(i)]->size() != need_el) {
            err     = "muse_glimmer: vision encoder returned mismatched embedding size";
            fail_st = FNFL_ERROR;
            return false;
        }
        ptrs[static_cast<size_t>(i)] = owned[static_cast<size_t>(i)]->data();
    }
    return true;
}

} // namespace

fnfl_status engine::prefill_images(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                   const int64_t * image_cells, const std::shared_ptr<const void> * image_handles,
                                   int32_t n_images, int32_t * n_processed, fnfl_progress progress, void * user,
                                   std::string & err) {
    if (n_images < 0) {
        err = "muse_glimmer: invalid negative image count";
        return FNFL_BAD_REQUEST;
    }
    if (n_images == 0) {
        return prefill(slot, tokens, n_tokens, n_reuse, n_processed, progress, user);
    }
    if (image_cells == nullptr || image_handles == nullptr) {
        err = "muse_glimmer: null image arrays";
        return FNFL_BAD_REQUEST;
    }
    std::vector<int32_t>                                   offs;
    std::vector<int32_t>                                   ntoks;
    std::vector<std::shared_ptr<const std::vector<float>>> owned;
    std::vector<const float *>                             ptrs;
    fnfl_status                                            fail_st = FNFL_ERROR;
    if (!encode_muse_images(p_->vision.get(), image_cells, image_handles, n_images,
                            offs, ntoks, owned, ptrs, fail_st, err)) {
        return fail_st;
    }
    return prefill_with_embeds(slot, tokens, n_tokens, n_reuse,
                               offs.data(), ptrs.data(), ntoks.data(), n_images,
                               n_processed, progress, user);
}

fnfl_status engine::read_begin_images(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                                      const int64_t * image_cells, const std::shared_ptr<const void> * image_handles,
                                      int32_t n_images, int32_t * n_processed, std::string & err) {
    if (n_images < 0) {
        err = "muse_glimmer: invalid negative image count";
        return FNFL_BAD_REQUEST;
    }
    if (n_images == 0) {
        return read_begin(slot, tokens, n_tokens, n_reuse, n_processed, err);
    }
    if (image_cells == nullptr || image_handles == nullptr) {
        err = "muse_glimmer: null image arrays";
        return FNFL_BAD_REQUEST;
    }
    std::vector<int32_t>                                   offs;
    std::vector<int32_t>                                   ntoks;
    std::vector<std::shared_ptr<const std::vector<float>>> owned;
    std::vector<const float *>                             ptrs;
    fnfl_status                                            fail_st = FNFL_ERROR;
    if (!encode_muse_images(p_->vision.get(), image_cells, image_handles, n_images,
                            offs, ntoks, owned, ptrs, fail_st, err)) {
        return fail_st;
    }
    return read_begin_with_embeds(slot, tokens, n_tokens, n_reuse,
                                  offs.data(), ptrs.data(), ntoks.data(), n_images,
                                  n_processed, err);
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
    fn::engine_descriptor desc;
    desc.arch_names              = {"muse-glimmer"};
    desc.err_prefix              = "muse_glimmer";
    desc.display_name            = "Muse Glimmer";
    desc.plan_name               = "muse-glimmer";
    desc.draft                   = fn::draft_kind::sibling_dflash2;
    desc.auto_draft_why          = " sibling DFlash-2 GGUF found;";
    desc.auto_mmproj_why         = " sibling mmproj, CPU ViT-G/14 vision;";
    desc.dflash2_spec_d          = k_dflash2_spec_d;
    desc.spec_draft_n_max_always = true;
    desc.single_slot_only        = true;
    desc.supports_lora           = true;
    desc.supports_vision         = true;
    desc.supports_lookup         = true;
    desc.supports_prompt_chunk   = true;
    desc.find_sibling_draft      = [](const std::string & model_path) -> std::string {
        const std::vector<std::string> found = fn::find_sibling_ggufs(model_path, "dflash-");
        for (const std::string & f : found) {
            const size_t slash = f.find_last_of("/\\");
            const std::string name = fn::ascii_lower(slash == std::string::npos ? f : f.substr(slash + 1));
            if (name.find("q4_k") != std::string::npos) {
                return f;
            }
        }
        for (const std::string & f : found) {
            const size_t slash = f.find_last_of("/\\");
            const std::string name = fn::ascii_lower(slash == std::string::npos ? f : f.substr(slash + 1));
            if (name.find("q8_0") != std::string::npos) {
                return f;
            }
        }
        return found.empty() ? std::string() : found.front();
    };
    desc.find_sibling_mmproj = [](const std::string & model_path) -> std::string {
        const std::vector<std::string> found = fn::find_sibling_ggufs(model_path, "mmproj-");
        for (const std::string & f : found) {
            const size_t slash = f.find_last_of("/\\");
            const std::string name = fn::ascii_lower(slash == std::string::npos ? f : f.substr(slash + 1));
            if (name.find("muse") != std::string::npos) {
                return f;
            }
        }
        return found.empty() ? std::string() : found.front();
    };
    desc.has_spec_draft = [](const fnfl_load_params & p) { return !p.config.dflash2_path.empty(); };
    desc.autoconfig_hook = [](fnfl_load_params & p, std::string & why) {
        if (p.config.kv_format.empty() && !p.config.cache_type_k.empty()) {
            const std::string ctk = fn::ascii_lower(p.config.cache_type_k);
            if (ctk == "q8_0") {
                p.config.kv_format = "q8";
                why += " -ctk q8_0 -> Global KV q8;";
            } else if (ctk == "q4_0" || ctk == "q4_1") {
                p.config.kv_format = "fwht_q4";
                why += " -ctk " + ctk + " -> Global KV fwht_q4;";
            }
        }
    };
    desc.create = []() { return std::make_unique<engine>(); };
    fn::register_engine(std::move(desc));
}

} // namespace fn::muse_glimmer
