// Runtime orchestration for the Qwen3.5 / Qwen3.6 MoE-hybrid engine (TP=2 & TP=1, HIP/CUDA graphs, MTP + lookup +
// DFlash2 parallel block drafts via fn/dflash2/). Every layer's FFN is a softmax top-k routed SwiGLU MoE plus a
// sigmoid-gated shared expert (enqueue_moe), one code path for decode/verify and prefill.

#include "fn/qwen35moe/qwen35moe.h"
#include "fn/dflash2/dflash2.h"
#include "fn/qwen35moe/qwen35moe_kernels.cuh"
#include "fn/qwen35moe/qwen35moe_types.h"
#include "fn/borrowed/gguf_meta.h"
#include "fn/runtime/think_budget.h"
#include "fn/runtime/penalty_host.h"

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
#include <numeric>
#include <random>
#include <thread>

#include <cuda_runtime.h>
#include "fn/kernels/common/arch_caps.h"

namespace fn::qwen35moe {
namespace {

using clk = std::chrono::steady_clock;

// One step emits at most B = 1 + n_draft tokens, all of which must fit the shell's step result.
static_assert(k_max_verify <= static_cast<int32_t>(sizeof(fnfl_step_result{}.tokens) / sizeof(int32_t)),
              "k_max_verify exceeds fnfl_step_result::tokens");
static_assert(k_max_verify <= static_cast<int32_t>(sizeof(fnfl_step_result{}.think_add) / sizeof(int32_t)) &&
              k_max_verify <= static_cast<int32_t>(sizeof(fnfl_step_result{}.think_extra) / sizeof(int32_t)) &&
              k_max_verify <= 32, "k_max_verify exceeds fnfl_step_result think arrays / think_forced bits");

static_assert(k_dflash2_spec_d >= 1 && k_dflash2_spec_d <= k_max_verify - 1,
              "the default DFlash2 draft depth must fit one verify batch");

// Default minimum n-gram copy length (draft tokens) that takes a verify wider than spec_d
constexpr int32_t k_lookup_burst_min_default = 6;

int32_t q35m_moe_blas_min(int device, int32_t n_expert) {
    const char * en = std::getenv("FNFL_Q35M_MOE_BLAS");
    if (en != nullptr && en[0] != '\0') {
        if (en[0] == '0') {
            return 0;
        }
    } else if (!fn::arch_caps::has_fp16_matrix_cores(device) || n_expert > 128) {
        return 0;
    }
    const char * mn = std::getenv("FNFL_Q35M_MOE_BLAS_MIN");
    if (mn != nullptr && mn[0] != '\0') {
        const int v = std::atoi(mn);
        return v > 0 ? v : 16;
    }
    return 16;
}

bool env_flag(const char * name) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0 &&
           std::strcmp(v, "no") != 0;
}

int32_t env_int(const char * name, int32_t def) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') return def;
    char * end = nullptr;
    const long r = std::strtol(v, &end, 10);
    return (end != v) ? static_cast<int32_t>(r) : def;
}

// Simple 2-thread parallel launcher so TP=2 GPUs launch P2P kernels concurrently
struct tp_pool {
    int32_t n = 1;
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv_go, cv_done;
    std::function<void(int32_t)> task;
    uint64_t gen = 0;
    int32_t  rem = 0;
    bool     stop = false;

    void init(int32_t n_cards, const int32_t * devices) {
        n = n_cards;
        if (n <= 1) return;
        threads.reserve(n);
        for (int32_t c = 0; c < n; ++c) {
            const int32_t dev = devices[c];
            threads.emplace_back([this, c, dev]() {
                (void)cudaSetDevice(dev);
                uint64_t my_gen = 0;
                for (;;) {
                    std::function<void(int32_t)> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_go.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        fn = task;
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
    }

    ~tp_pool() { shutdown(); }
};

// Sampling helper: builds filtered probability distribution over full vocab on host (used only when temp > 0)
struct prob_entry {
    int32_t id;
    float   p;
};

int32_t sample_from_logits(const float * logits, int32_t V, const fnfl_sampling & s, std::mt19937_64 & rng,
                           std::vector<float> * out_probs = nullptr) {
    if (s.temperature <= 0.0f) {
        int32_t best = 0;
        float   bv   = logits[0];
        for (int32_t i = 1; i < V; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        if (out_probs) {
            out_probs->assign(V, 0.0f);
            (*out_probs)[best] = 1.0f;
        }
        return best;
    }

    const int32_t k = (s.top_k > 0 && s.top_k < V) ? s.top_k : std::min(V, 256);
    std::vector<prob_entry> cand(V);
    for (int32_t i = 0; i < V; ++i) cand[i] = {i, logits[i]};
    std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                     [](const prob_entry & a, const prob_entry & b) { return a.p > b.p; });
    cand.resize(k);
    std::sort(cand.begin(), cand.end(),
              [](const prob_entry & a, const prob_entry & b) { return a.p > b.p; });

    const float max_l = cand[0].p;
    const float inv_t = 1.0f / s.temperature;
    double sum = 0.0;
    for (auto & e : cand) {
        e.p = std::exp((e.p - max_l) * inv_t);
        sum += e.p;
    }
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (auto & e : cand) e.p *= inv_sum;

    // min_p filter
    if (s.min_p > 0.0f && cand.size() > 1) {
        const float thresh = cand[0].p * s.min_p;
        size_t keep = 1;
        while (keep < cand.size() && cand[keep].p >= thresh) ++keep;
        cand.resize(keep);
    }
    // top_p filter
    if (s.top_p > 0.0f && s.top_p < 1.0f && cand.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < cand.size(); ++keep) {
            cum += cand[keep].p;
            if (cum >= s.top_p) { ++keep; break; }
        }
        cand.resize(std::max<size_t>(1, keep));
    }

    double rsum = 0.0;
    for (const auto & e : cand) rsum += e.p;
    const float rinv = static_cast<float>(1.0 / rsum);
    for (auto & e : cand) e.p *= rinv;

    if (out_probs) {
        out_probs->assign(V, 0.0f);
        for (const auto & e : cand) (*out_probs)[e.id] = e.p;
    }

    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float u = dist(rng);
    for (const auto & e : cand) {
        u -= e.p;
        if (u <= 0.0f) return e.id;
    }
    return cand.back().id;
}

// ---- Host-RAM state blob (fnfl_state_bytes / dump / adopt) ----
// Layout: blob_header, then one equal-sized section per card c = 0..n_cards-1:
//   for each FullAttn layer i (attn_idx order): K rows [0, pos), V rows [0, pos)   (FP16 [n_kv_card][head_dim] a row)
//   MTP (has_mtp only): K rows [0, mtp_pos), V rows [0, mtp_pos), then h_nextn row 0 (F32 [n_embd])
//   gdn_state (F32 [n_gdn][v_head_card][d_state][d_state]), gdn_conv (F32 [n_gdn][d_conv - 1][conv_ch])
constexpr uint32_t k_blob_magic   = static_cast<uint32_t>('Q') | (static_cast<uint32_t>('3') << 8) |
                                    (static_cast<uint32_t>('5') << 16) | (static_cast<uint32_t>('M') << 24);
constexpr uint32_t k_blob_version = 1;

struct blob_header {
    uint32_t magic       = k_blob_magic;
    uint32_t version     = k_blob_version;
    // model / launch fingerprint
    int32_t  n_layer     = 0;
    int32_t  n_embd      = 0;
    int32_t  n_cards     = 0;
    int32_t  n_full      = 0;
    int32_t  n_gdn       = 0;
    int32_t  has_mtp     = 0;
    int32_t  has_dflash2 = 0;
    int32_t  n_kv_card   = 0;
    int32_t  head_dim    = 0;
    int32_t  v_head_card = 0;
    int32_t  d_state     = 0;
    int32_t  conv_ch     = 0;
    int32_t  d_conv      = 0;
    // the slot's state
    int32_t  pos         = 0;
    int32_t  mtp_pos     = 0;
    int32_t  pending     = -1; // informational: adopt always resumes with pending = -1 (the next prefill samples)
    int32_t  n_tokens    = 0;  // == pos
    int32_t  n_expert    = 0;  // fingerprint too; keeps the header free of padding (deterministic blob bytes)
    uint64_t tok_hash    = 0;  // FNV-1a 64 of tokens [0, pos)
    int64_t  bytes       = 0;  // the whole blob, header included
};
static_assert(sizeof(blob_header) == 96, "blob_header must have no padding");

uint64_t token_hash(const int32_t * t, int64_t n) {
    uint64_t h = 1469598103934665603ull;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t v = static_cast<uint32_t>(t[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<uint64_t>(v & 0xffu);
            h *= 1099511628211ull;
            v >>= 8;
        }
    }
    return h;
}

} // namespace

struct engine::impl {
    hparams               hp;
    int32_t               n_cards   = 1;
    int32_t               n_ctx     = 32768;
    int32_t               spec_d    = 2;
    int32_t               lookup_n  = 0;
    int32_t               burst_max = 0;     // max n-gram copy drafts per verify (> spec_d: wide bursts; <= k_max_verify - 1)
    int32_t               burst_min = 0;     // a copy longer than spec_d is verified whole only from this many drafts on
    bool                  use_graph = true;
    bool                  use_mtp   = false;

    // DFlash2 drafter (--fnfl-dflash2 <dir>): 5-layer block drafter on card 0 fed by target hidden-state taps.
    // Taps: cc.x_buf on card 0 (full D after every layer's FFN all-reduce) after target layer df2_rec_layer[i]
    // (-1 = the embeddings). Prefill rows ingest per chunk; decode/verify rows are copied inside the target graph and
    // the n_out committed rows are injected after acceptance. Draft hidden rows go through this engine's own lm_head.
    std::unique_ptr<fn::dflash2::engine> df2;
    bool                  use_df2      = false;
    bool                  df2_selector = true;   // candidate selector re-rank of the lm_head top-16 (CHINOOK_DFLASH2_SELECTOR=0: top-1)
    bool                  df2_subset   = false;  // CHINOOK_DFLASH2_SUBSET=1: project drafts through the draft subset lm_head
    float                 df2_tau      = 0.0f;   // > 0: stop drafting at the first selector prob < tau
    int32_t               df2_ntaps    = 0;
    int32_t               df2_rec_layer[fn::dflash2::max_taps] = {};
    std::vector<int32_t>  df2_subset_ids[2];     // host copy of each card's draft subset ids (CHINOOK_DFLASH2_SUBSET)
    std::vector<int32_t>  eog_ids;
    std::vector<card_ctx> cards;
    tp_pool               pool;
    std::string           last_err;

    // Active slot state (single-slot v1; n_slots = 1)
    fnfl_sampling         samp;
    std::mt19937_64       rng{0};
    fn::think::tracker    think;
    std::vector<int32_t>  tokens;         // committed token history [0..pos-1]
    int32_t               pos       = 0;  // number of committed target KV/GDN positions
    int32_t               mtp_pos   = 0;  // number of committed MTP KV positions
    int32_t               pending   = -1; // next token to feed to target (bootstrap or last bonus)
    int32_t               gen_count = 0;  // tokens generated in current request
    int32_t               budget    = 0;  // remaining token budget for current request
    bool                  bootstrap = false;

    // Async read-job state (wraps prefill cleanly for server-context.cpp)
    struct read_state {
        bool                 active      = false;
        std::vector<int32_t> all_tokens;
        int32_t              from        = 0;
        int32_t              done        = 0;
        int32_t              total       = 0;
        double               t_start_s   = 0.0;
    } rj;

    // Telemetry counters
    int64_t stat_steps       = 0;
    int64_t stat_tokens      = 0;
    int64_t stat_draft_prop  = 0;
    int64_t stat_draft_acc   = 0;
    int64_t stat_lookup_prop = 0;
    int64_t stat_lookup_acc  = 0;
    int64_t stat_df2_steps   = 0;
    int64_t stat_df2_prop    = 0;
    int64_t stat_df2_acc     = 0;
    double  prof_df2_ms      = 0.0;

    // --fnfl-hybrid (DFlash2 + bundled MTP both live): the per-conversation bandit picks the drafter each step; MTP
    // drafts at its own short depth mtp_d, DFlash2 at spec_d. --fnfl-adaptive-d: each drafter's depth adapts within
    // [1, its cap] (off: the fixed depths, bit-for-bit the old schedule).
    bool                       hybrid = false;
    int32_t                    mtp_d  = 2;
    fn::dflash2::hybrid_pick   hpick;
    fn::dflash2::depth_policy  adapt_df2;
    fn::dflash2::depth_policy  adapt_mtp;
    double  prof_draft_ms    = 0.0;
    double  prof_target_ms   = 0.0;
    double  prof_commit_ms   = 0.0;
    double  prof_catchup_ms  = 0.0;
    bool    prof_enabled     = (std::getenv("FNFL_Q35MOE_PROFILE") != nullptr);

    bool is_eog(int32_t tok) const {
        for (int32_t e : eog_ids) if (e == tok) return true;
        return false;
    }

    // ---- One Target Forward Pass (Decode/Verify B = 1..k_max_verify) on card c ----
    void enqueue_target_decode(int32_t c, int32_t B, bool speculative) {
        card_ctx & cc = cards[c];
        void *     st = cc.stream;
        const int32_t D           = hp.n_embd;
        const int32_t D_card      = D / n_cards;
        const int32_t n_head_card = hp.n_head / n_cards;
        const int32_t n_kv_card   = hp.n_head_kv / n_cards;
        const int32_t v_head_card = hp.ssm_dt_rank / n_cards;
        const int32_t g_card      = hp.ssm_n_group / n_cards;
        const int32_t v_dim_card  = v_head_card * hp.ssm_d_state;
        const int32_t conv_ch     = (2 * g_card + v_head_card) * hp.ssm_d_state;

        // 1. Embedding lookup
        if (n_cards == 2) {
            kern::embed_lookup(cc.tok_embd, cc.d_tokens, B, cc.partial, st);
            kern::p2p_allgather_embed(cc.p2p, c, cc.partial, cc.x_buf, B, D_card, st);
        } else {
            kern::embed_lookup(cc.tok_embd, cc.d_tokens, B, cc.x_buf, st);
        }

        // DFlash2 decode/verify taps (card 0 only): one kernel copy per tap into the drafter's per-slot landing rows,
        // recorded into the captured graph (fixed pointers)
        const bool df2_taps = use_df2 && c == 0;
        auto df2_tap = [&](int32_t il) {
            for (int32_t i = 0; i < df2_ntaps; ++i) {
                if (df2_rec_layer[i] == il) {
                    std::string terr;
                    if (!df2->decode_tap_f32(0, i, 0, B, cc.x_buf, st, terr)) {
                        std::fprintf(stderr, "FNFL qwen35moe: dflash2 decode tap: %s\n", terr.c_str());
                    }
                }
            }
        };
        if (df2_taps) df2_tap(-1);

        // 2. 64 Transformer layers
        const size_t kv_layer_stride  = static_cast<size_t>(n_ctx) * n_kv_card * hp.head_dim;
        const size_t gdn_s_stride     = static_cast<size_t>(v_head_card) * hp.ssm_d_state * hp.ssm_d_state;
        const size_t gdn_c_stride     = static_cast<size_t>(hp.ssm_d_conv - 1) * conv_ch;
        const size_t rec_k_stride     = static_cast<size_t>(k_max_verify) * g_card * hp.ssm_d_state;
        const size_t rec_v_stride     = static_cast<size_t>(k_max_verify) * v_dim_card;
        const size_t rec_gb_stride    = static_cast<size_t>(k_max_verify) * v_head_card * 2;
        const size_t rec_conv_stride  = static_cast<size_t>(k_max_verify) * conv_ch;
        float * alpha_buf = cc.ab_buf;
        float * beta_buf  = cc.ab_buf + static_cast<size_t>(k_prefill_chunk) * v_head_card;

        for (int32_t il = 0; il < hp.n_layer; ++il) {
            const layer_weights & lw = cc.layers[il];

            // Pre-attention RMSNorm + Q8_1
            kern::rms_norm_q8(cc.x_buf, lw.attn_norm, cc.x_norm, cc.x_q8, B, D, hp.rms_eps, st);

            if (lw.is_full) {
                kern::qgemv_decode(lw.attn_q, cc.x_norm, cc.x_q8, cc.q_full, B, st);
                kern::qgemv_decode(lw.attn_k, cc.x_norm, cc.x_q8, cc.k_tmp,  B, st);
                kern::qgemv_decode(lw.attn_v, cc.x_norm, cc.x_q8, cc.v_tmp,  B, st);

                uint16_t * kc = cc.k_cache + lw.attn_idx * kv_layer_stride;
                uint16_t * vc = cc.v_cache + lw.attn_idx * kv_layer_stride;
                kern::attn_qkv_prep(cc.q_full, cc.k_tmp, cc.v_tmp, lw.attn_q_norm, lw.attn_k_norm,
                                    cc.q_buf, cc.gate_buf, kc, vc, cc.d_pos, 0, true,
                                    B, n_head_card, n_kv_card, hp.head_dim, hp.n_rot,
                                    hp.rope_freq_base, hp.rms_eps, st);

                kern::attn_decode(cc.q_buf, cc.gate_buf, kc, vc, cc.attn_part, cc.attn_out,
                                  cc.d_pos, B, n_head_card, n_kv_card, hp.head_dim, st);

                kern::quantize_q8(cc.attn_out, cc.x_q8, B, n_head_card * hp.head_dim, st);
                kern::qgemv_decode(lw.attn_out, cc.attn_out, cc.x_q8, cc.partial, B, st);
            } else {
                kern::qgemv_decode(lw.attn_qkv,  cc.x_norm, cc.x_q8, cc.qkv_buf, B, st);
                kern::qgemv_decode(lw.attn_gate, cc.x_norm, cc.x_q8, cc.z_buf,   B, st);
                kern::qgemv_decode(lw.ssm_alpha, cc.x_norm, cc.x_q8, alpha_buf,  B, st);
                kern::qgemv_decode(lw.ssm_beta,  cc.x_norm, cc.x_q8, beta_buf,   B, st);

                const int32_t gi = lw.gdn_idx;
                kern::gdn_decode(cc.qkv_buf, cc.z_buf, alpha_buf, beta_buf,
                                 lw.ssm_conv1d, lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                                 cc.gdn_state + gi * gdn_s_stride,
                                 cc.gdn_conv  + gi * gdn_c_stride,
                                 speculative ? (cc.gdn_rec_k    + gi * rec_k_stride)    : nullptr,
                                 speculative ? (cc.gdn_rec_v    + gi * rec_v_stride)    : nullptr,
                                 speculative ? (cc.gdn_rec_gb   + gi * rec_gb_stride)   : nullptr,
                                 speculative ? (cc.gdn_rec_conv + gi * rec_conv_stride) : nullptr,
                                 cc.attn_out, B, speculative,
                                 g_card, v_head_card, hp.ssm_d_state, hp.ssm_d_conv, hp.rms_eps, st);

                kern::quantize_q8(cc.attn_out, cc.x_q8, B, v_dim_card, st);
                kern::qgemv_decode(lw.ssm_out, cc.attn_out, cc.x_q8, cc.partial, B, st);
            }

            // Attention P2P All-Reduce + Residual Add
            if (n_cards == 2) {
                kern::p2p_allreduce(cc.p2p, cc.partial, cc.x_buf, B * D, true, st);
            } else {
                kern::add_residual(cc.x_buf, cc.partial, B * D, st);
            }

            // Post-attention RMSNorm + MoE (routed experts + shared expert) -> partial
            kern::rms_norm_q8(cc.x_buf, lw.post_attn_norm, cc.x_norm, cc.x_q8, B, D, hp.rms_eps, st);
            enqueue_moe(cc, lw, B, false, st);

            // FFN P2P All-Reduce + Residual Add
            if (n_cards == 2) {
                kern::p2p_allreduce(cc.p2p, cc.partial, cc.x_buf, B * D, true, st);
            } else {
                kern::add_residual(cc.x_buf, cc.partial, B * D, st);
            }
            if (df2_taps) df2_tap(il);
        }

        // 3. Final output_norm -> h_nextn [B, D] & x_q8
        kern::rms_norm_q8(cc.x_buf, cc.output_norm, cc.h_nextn, cc.x_q8, B, D, hp.rms_eps, st);

        // 4. LM head -> logits [B, vocab_n] + local argmax
        kern::qgemv_decode(cc.lm_head, cc.h_nextn, cc.x_q8, cc.logits, B, st);
        kern::logits_argmax(cc.logits, B, cc.vocab_n, cc.vocab_off, nullptr, cc.d_argmax_id, cc.d_argmax_v, st);
    }

    // ---- One MTP Step on card c: B rows at MTP positions *cc.d_mtp_pos + 0..B-1 ----
    // Inputs: cc.d_tokens[0..B-1] (next tokens), cc.mtp_x[0..B-1] (paired target h_nextn rows), *cc.d_mtp_pos
    // run_head (B == 1 draft step): runs the whole block + shared head -> cc.mtp_x[0] (post shared_head_norm, for
    //   chaining) and cc.d_argmax_id[0]/v[0].
    // !run_head (MTP KV fill / catch-up, any B <= k_max_verify): only the K/V cache writes are observable, so it stops
    //   after attn_qkv_prep. The per-row kernels are batch-invariant, so B rows == B sequential single-row fills.
    void enqueue_mtp_step(int32_t c, int32_t B, bool run_head) {
        card_ctx & cc = cards[c];
        void *     st = cc.stream;
        const int32_t D           = hp.n_embd;
        const int32_t D_card      = D / n_cards;
        const int32_t n_head_card = hp.n_head / n_cards;
        const int32_t n_kv_card   = hp.n_head_kv / n_cards;
        const size_t  kv_layer_stride = static_cast<size_t>(n_ctx) * n_kv_card * hp.head_dim;

        // 1. Embed tokens -> cc.x_norm [B, D]
        if (n_cards == 2) {
            kern::embed_lookup(cc.tok_embd, cc.d_tokens, B, cc.partial, st);
            kern::p2p_allgather_embed(cc.p2p, c, cc.partial, cc.x_norm, B, D_card, st);
        } else {
            kern::embed_lookup(cc.tok_embd, cc.d_tokens, B, cc.x_norm, st);
        }

        // 2. concat(rms_norm(embd, enorm), rms_norm(h, hnorm)) -> eh_proj -> cc.mtp_x [B, D]
        kern::mtp_norm_concat(cc.x_norm, cc.mtp_x, cc.mtp.enorm, cc.mtp.hnorm,
                              cc.mtp_eh, cc.x_q8, B, D, hp.rms_eps, st);
        kern::qgemv_decode(cc.mtp.eh_proj, cc.mtp_eh, cc.x_q8, cc.mtp_x, B, st);

        // 3. Full attention block (blk.<n_layer>)
        const layer_weights & lw = cc.mtp.block;
        kern::rms_norm_q8(cc.mtp_x, lw.attn_norm, cc.x_norm, cc.x_q8, B, D, hp.rms_eps, st);
        kern::qgemv_decode(lw.attn_q, cc.x_norm, cc.x_q8, cc.q_full, B, st);
        kern::qgemv_decode(lw.attn_k, cc.x_norm, cc.x_q8, cc.k_tmp,  B, st);
        kern::qgemv_decode(lw.attn_v, cc.x_norm, cc.x_q8, cc.v_tmp,  B, st);

        uint16_t * kc = cc.k_cache + lw.attn_idx * kv_layer_stride;
        uint16_t * vc = cc.v_cache + lw.attn_idx * kv_layer_stride;
        kern::attn_qkv_prep(cc.q_full, cc.k_tmp, cc.v_tmp, lw.attn_q_norm, lw.attn_k_norm,
                            cc.q_buf, cc.gate_buf, kc, vc, cc.d_mtp_pos, 0, true,
                            B, n_head_card, n_kv_card, hp.head_dim, hp.n_rot,
                            hp.rope_freq_base, hp.rms_eps, st);
        if (!run_head) return; // KV fill done; the rest of the block only feeds the draft head

        kern::attn_decode(cc.q_buf, cc.gate_buf, kc, vc, cc.attn_part, cc.attn_out,
                          cc.d_mtp_pos, 1, n_head_card, n_kv_card, hp.head_dim, st);
        kern::quantize_q8(cc.attn_out, cc.x_q8, 1, n_head_card * hp.head_dim, st);
        kern::qgemv_decode(lw.attn_out, cc.attn_out, cc.x_q8, cc.partial, 1, st);

        if (n_cards == 2) {
            kern::p2p_allreduce(cc.p2p, cc.partial, cc.mtp_x, D, true, st);
        } else {
            kern::add_residual(cc.mtp_x, cc.partial, D, st);
        }

        // 4. MoE FFN
        kern::rms_norm_q8(cc.mtp_x, lw.post_attn_norm, cc.x_norm, cc.x_q8, 1, D, hp.rms_eps, st);
        enqueue_moe(cc, lw, 1, false, st);

        if (n_cards == 2) {
            kern::p2p_allreduce(cc.p2p, cc.partial, cc.mtp_x, D, true, st);
        } else {
            kern::add_residual(cc.mtp_x, cc.partial, D, st);
        }

        // 5. shared_head_norm -> overwrites cc.mtp_x (so chained next draft step can read it!) + x_q8
        kern::rms_norm_q8(cc.mtp_x, cc.mtp.shared_head_norm, cc.x_norm, cc.x_q8, 1, D, hp.rms_eps, st);
        kern::copy_f32(cc.mtp_x, cc.x_norm, D, st);

        if (cc.draft_subset_n > 0) {
            kern::qgemv_decode(cc.draft_lm_head, cc.mtp_x, cc.x_q8, cc.logits, 1, st);
            kern::logits_argmax(cc.logits, 1, cc.draft_subset_n, 0, cc.draft_subset_ids,
                                cc.d_argmax_id, cc.d_argmax_v, st);
        } else {
            kern::qgemv_decode(cc.lm_head, cc.mtp_x, cc.x_q8, cc.logits, 1, st);
            kern::logits_argmax(cc.logits, 1, cc.vocab_n, cc.vocab_off, nullptr,
                                cc.d_argmax_id, cc.d_argmax_v, st);
        }
    }

    // ---- MoE FFN of T rows on card cc: x_norm (F32) + x_q8 (its Q8_1 rows) -> cc.partial [T, D] (this card's share:
    // its FFN channel slice of the shared expert and of every routed expert; the caller all-reduces / adds it) ----
    // Decode/verify (prefill = false, T <= k_max_verify) runs the shared expert through the dp4a GEMVs, prefill
    // through the dequant + BLAS GEMMs. The routed experts take one path for both: router -> top-k + expert tiles ->
    // gate/up -> Q8_1 -> down -> weighted combine (shared expert scaled by sigmoid(gate . x) in the same pass).
    // Graph-safe: every launch size depends on T only, the tile count is read from device memory.
    void enqueue_moe(card_ctx & cc, const layer_weights & lw, int32_t T, bool prefill, void * st) {
        const int32_t D        = hp.n_embd;
        const int32_t top_k    = hp.n_expert_used;
        const int32_t nb       = prefill ? moe_nb_for(T) : moe_nb_decode(T);
        const int32_t mt       = moe_max_tiles(T, top_k, hp.n_expert, nb);
        const int32_t n_ff_c   = lw.exp_gate.rows;
        const bool    has_sh   = lw.has_shexp;
        const int32_t blas_min = q35m_moe_blas_min(cc.device, hp.n_expert);
        const bool    use_blas = prefill && blas_min > 0 && T >= 64 && cc.ev_route != nullptr;
        const cudaStream_t cst = static_cast<cudaStream_t>(st);

        // router (+ shared gate row) -> top-k weights, shared gate, expert tiles / grouped offsets
        kern::router_f32(lw.router, cc.x_norm, cc.router_logits, T, st);
        if (use_blas) {
            kern::moe_route_grouped(cc.router_logits, T, hp.n_expert, top_k, hp.expert_norm, hp.expert_scale, has_sh,
                                    nb, mt, blas_min, cc.moe_sel_e, cc.moe_sel_w, cc.moe_sh_w, cc.moe_tiles,
                                    cc.moe_tiles_n, cc.moe_exp_cnt, cc.moe_exp_off, cc.moe_grp_tok, cc.moe_grp_slot,
                                    st);
            (void)cudaMemcpyAsync(cc.h_moe_cnt, cc.moe_exp_cnt,
                                  static_cast<size_t>(hp.n_expert + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, cst);
            (void)cudaMemcpyAsync(cc.h_moe_off, cc.moe_exp_off,
                                  static_cast<size_t>(hp.n_expert) * sizeof(int32_t), cudaMemcpyDeviceToHost, cst);
            (void)cudaEventRecord(static_cast<cudaEvent_t>(cc.ev_route), cst);
        } else {
            kern::moe_route(cc.router_logits, T, hp.n_expert, top_k, hp.expert_norm, hp.expert_scale, has_sh, nb, mt,
                            cc.moe_sel_e, cc.moe_sel_w, cc.moe_sh_w, cc.moe_tiles, cc.moe_tiles_n, st);
        }

        // shared expert -> partial (unscaled; moe_combine applies sh_w). Overlaps with router D2H copy above.
        if (has_sh) {
            if (!prefill) {
                kern::qgemv_swiglu_decode(lw.sh_gate, lw.sh_up, cc.x_norm, cc.x_q8, cc.ffn_g, cc.ffn_u, cc.sh_q8, T,
                                          st);
                kern::qgemv_decode(lw.sh_down, cc.ffn_g, cc.sh_q8, cc.partial, T, st);
            } else {
                kern::qgemm_prefill(cc.blas, lw.sh_gate, cc.x_norm, cc.ffn_g, cc.w_f16, cc.a_f16, T, st);
                kern::qgemm_prefill(cc.blas, lw.sh_up,   cc.x_norm, cc.ffn_u, cc.w_f16, cc.a_f16, T, st);
                kern::swiglu_f32(cc.ffn_g, cc.ffn_u, cc.ffn_g, T * lw.sh_gate.rows, st);
                kern::qgemm_prefill(cc.blas, lw.sh_down, cc.ffn_g, cc.partial, cc.w_f16, cc.a_f16, T, st);
            }
        }

        if (use_blas) {
            (void)cudaEventSynchronize(static_cast<cudaEvent_t>(cc.ev_route));
            const int32_t cold_tiles = cc.h_moe_cnt[hp.n_expert];
            if (cold_tiles > 0) {
                kern::moe_gate_up(lw.exp_gate, lw.exp_up, cc.moe_tiles, cc.moe_tiles_n, cold_tiles, nb, cc.x_q8,
                                  cc.moe_h, st);
                kern::quantize_q8(cc.moe_h, cc.moe_hq8, T * top_k, n_ff_c, st);
                kern::moe_down(lw.exp_down, cc.moe_tiles, cc.moe_tiles_n, cold_tiles, nb, cc.moe_hq8, cc.moe_y, st);
            }
            for (int32_t e = 0; e < hp.n_expert; ++e) {
                const int32_t cnt = cc.h_moe_cnt[e];
                if (cnt >= blas_min) {
                    const int32_t off = cc.h_moe_off[e];
                    kern::moe_prefill_expert_blas(cc.blas, lw.exp_gate, lw.exp_up, lw.exp_down, e, cnt, cc.x_norm,
                                                  cc.moe_grp_tok + off, cc.moe_grp_slot + off, cc.moe_y, cc.w_f16,
                                                  cc.a_f16, cc.moe_h, cc.mtp_eh, st);
                }
            }
            kern::moe_combine(cc.moe_y, cc.moe_sel_w, cc.moe_sh_w, cc.partial, T, top_k, D, has_sh, st);
            return;
        }

        // routed experts: h = silu(gate . x) * (up . x) per (token, expert) slot, Q8_1, down -> y, combine
        kern::moe_gate_up(lw.exp_gate, lw.exp_up, cc.moe_tiles, cc.moe_tiles_n, mt, nb, cc.x_q8, cc.moe_h, st);
        kern::quantize_q8(cc.moe_h, cc.moe_hq8, T * top_k, n_ff_c, st);
        kern::moe_down(lw.exp_down, cc.moe_tiles, cc.moe_tiles_n, mt, nb, cc.moe_hq8, cc.moe_y, st);
        kern::moe_combine(cc.moe_y, cc.moe_sel_w, cc.moe_sh_w, cc.partial, T, top_k, D, has_sh, st);
    }

    // Target batch sizes a step can use: 1..spec_d+1 (MTP/short lookup) and burst_min+1..burst_max+1 (copy bursts)
    bool verify_b_used(int32_t b) const {
        if (b >= 1 && b <= spec_d + 1) return true;
        return burst_max > spec_d && b >= burst_min + 1 && b <= burst_max + 1;
    }

    // ---- Capture HIP/CUDA Graphs for every used target B (<= k_max_verify) and MTP B=1 ----
    bool capture_graphs(std::string & err) {
        std::atomic<bool> ok{true};
        std::string errs[2];
        pool.run([&](int32_t c) {
            card_ctx & cc = cards[c];
            (void)cudaSetDevice(cc.device);
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            for (int32_t b = 1; b <= k_max_verify; ++b) {
                if (!verify_b_used(b)) continue;
                cudaGraph_t g = nullptr;
                cudaError_t e = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
                if (e != cudaSuccess) {
                    errs[c] = std::string("graph begin capture failed: ") + cudaGetErrorString(e);
                    ok.store(false);
                    return;
                }
                enqueue_target_decode(c, b, b > 1);
                e = cudaStreamEndCapture(st, &g);
                if (e != cudaSuccess || g == nullptr) {
                    errs[c] = std::string("graph end capture failed: ") + cudaGetErrorString(e);
                    ok.store(false);
                    return;
                }
                cudaGraphExec_t ge = nullptr;
                e = cudaGraphInstantiate(&ge, g, 0);
                (void)cudaGraphDestroy(g);
                if (e != cudaSuccess || ge == nullptr) {
                    errs[c] = std::string("graph instantiate failed: ") + cudaGetErrorString(e);
                    ok.store(false);
                    return;
                }
                cc.graph_exec[b] = ge;
            }
            if (use_mtp) {
                cudaGraph_t g = nullptr;
                cudaError_t e = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
                if (e == cudaSuccess) {
                    enqueue_mtp_step(c, 1, true);
                    e = cudaStreamEndCapture(st, &g);
                }
                if (e == cudaSuccess && g != nullptr) {
                    cudaGraphExec_t ge = nullptr;
                    e = cudaGraphInstantiate(&ge, g, 0);
                    (void)cudaGraphDestroy(g);
                    if (e == cudaSuccess && ge != nullptr) {
                        cc.mtp_exec = ge;
                    }
                }
            }
        });
        if (!ok.load()) {
            err = errs[0].empty() ? errs[1] : errs[0];
            return false;
        }
        return true;
    }

    // ---- Run Target Decode/Verify Step for tokens_in[0..B-1] at position cur_pos ----
    void run_target_step(const int32_t * tokens_in, int32_t B, int32_t cur_pos, bool speculative) {
        pool.run([&](int32_t c) {
            card_ctx & cc = cards[c];
            (void)cudaSetDevice(cc.device);
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            std::memcpy(cc.h_tokens, tokens_in, static_cast<size_t>(B) * sizeof(int32_t));
            (void)cudaMemcpyAsync(cc.d_tokens, cc.h_tokens, static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
            (void)cudaMemcpyAsync(cc.d_pos, &cur_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st);

            if (use_graph && cc.graph_exec[B] != nullptr && (speculative == (B > 1))) {
                (void)cudaGraphLaunch(static_cast<cudaGraphExec_t>(cc.graph_exec[B]), st);
            } else {
                enqueue_target_decode(c, B, speculative);
            }

            (void)cudaMemcpyAsync(cc.h_argmax_id, cc.d_argmax_id, static_cast<size_t>(B) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st);
            (void)cudaMemcpyAsync(cc.h_argmax_v, cc.d_argmax_v, static_cast<size_t>(B) * sizeof(float),
                            cudaMemcpyDeviceToHost, st);
            (void)cudaStreamSynchronize(st);
        });
    }

    // ---- Run an MTP step for toks[0..B-1] at MTP positions mpos..mpos+B-1 (run_head requires B == 1) ----
    int32_t run_mtp_rows(const int32_t * toks, int32_t B, int32_t mpos, bool run_head) {
        pool.run([&](int32_t c) {
            card_ctx & cc = cards[c];
            (void)cudaSetDevice(cc.device);
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            std::memcpy(cc.h_tokens, toks, static_cast<size_t>(B) * sizeof(int32_t));
            (void)cudaMemcpyAsync(cc.d_tokens, cc.h_tokens, static_cast<size_t>(B) * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, st);
            (void)cudaMemcpyAsync(cc.d_mtp_pos, &mpos, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            if (run_head && use_graph && cc.mtp_exec != nullptr) {
                (void)cudaGraphLaunch(static_cast<cudaGraphExec_t>(cc.mtp_exec), st);
            } else {
                enqueue_mtp_step(c, B, run_head);
            }
            if (run_head) {
                (void)cudaMemcpyAsync(cc.h_argmax_id, cc.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                (void)cudaMemcpyAsync(cc.h_argmax_v,  cc.d_argmax_v,  sizeof(float),   cudaMemcpyDeviceToHost, st);
            }
            (void)cudaStreamSynchronize(st);
        });
        if (!run_head) return -1;
        if (n_cards == 1) return cards[0].h_argmax_id[0];
        return (cards[0].h_argmax_v[0] >= cards[1].h_argmax_v[0])
                   ? cards[0].h_argmax_id[0]
                   : cards[1].h_argmax_id[0];
    }

    int32_t run_mtp_step(int32_t tok, int32_t mpos, bool run_head) {
        return run_mtp_rows(&tok, 1, mpos, run_head);
    }

    // ---- Commit n_accept speculative GDN steps across all GDN layers ----
    void commit_gdn(int32_t n_accept) {
        const int32_t n_gdn       = hp.n_gdn_layers();
        const int32_t g_card      = hp.ssm_n_group / n_cards;
        const int32_t v_head_card = hp.ssm_dt_rank / n_cards;
        pool.run([&](int32_t c) {
            card_ctx & cc = cards[c];
            (void)cudaSetDevice(cc.device);
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void)cudaMemcpyAsync(cc.d_n_accept, &n_accept, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            kern::gdn_commit_all(cc.gdn_state, cc.gdn_conv,
                                 cc.gdn_rec_k, cc.gdn_rec_v, cc.gdn_rec_gb, cc.gdn_rec_conv,
                                 cc.d_n_accept, n_gdn, g_card, v_head_card, hp.ssm_d_state, hp.ssm_d_conv, st);
            (void)cudaStreamSynchronize(st);
        });
    }

    // ---- Gather full logits for row b across cards (only used when temperature > 0) ----
    void gather_logits_row(int32_t b, std::vector<float> & out) {
        out.resize(hp.n_vocab);
        for (int32_t c = 0; c < n_cards; ++c) {
            card_ctx & cc = cards[c];
            (void)cudaSetDevice(cc.device);
            (void)cudaMemcpy(out.data() + cc.vocab_off,
                       cc.logits + static_cast<size_t>(b) * cc.vocab_n,
                       static_cast<size_t>(cc.vocab_n) * sizeof(float),
                       cudaMemcpyDeviceToHost);
        }
    }

    int32_t best_greedy_row(int32_t b) const {
        if (n_cards == 1) return cards[0].h_argmax_id[b];
        return (cards[0].h_argmax_v[b] >= cards[1].h_argmax_v[b])
                   ? cards[0].h_argmax_id[b]
                   : cards[1].h_argmax_id[b];
    }

    // ---- DFlash2: full-D F32 embedding of one token into dst_dev0 (card 0), enqueued on card 0's stream ----
    // Each card looks up its D/n_cards column slice; card 1's half goes peer-to-peer into dst_dev0 + D/2 and card 0's
    // stream waits for it (ev_c1). Caller contract: every card's stream has been synchronized since its pinned staging
    // (h_tokens) was last used.
    bool df2_embed_full(int32_t tok, float * dst_dev0, std::string & err) {
        const int32_t D = hp.n_embd;
        if (tok < 0 || tok >= hp.n_vocab) {
            err = "qwen35moe: dflash2 embed token out of range: " + std::to_string(tok);
            return false;
        }
        const int32_t D_card = D / n_cards;
        for (int32_t c = n_cards - 1; c >= 0; --c) {
            card_ctx & cc = cards[c];
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void)cudaSetDevice(cc.device);
            cc.h_tokens[0] = tok;
            (void)cudaMemcpyAsync(cc.d_tokens, cc.h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            if (n_cards == 1) {
                kern::embed_lookup(cc.tok_embd, cc.d_tokens, 1, dst_dev0, st);
            } else if (c == 1) {
                kern::embed_lookup(cc.tok_embd, cc.d_tokens, 1, cc.partial, st);
                (void)cudaMemcpyPeerAsync(dst_dev0 + D_card, cards[0].device, cc.partial, cc.device,
                                          static_cast<size_t>(D_card) * sizeof(float), st);
                (void)cudaEventRecord(static_cast<cudaEvent_t>(df2->sync_event_c1()), st);
            } else {
                kern::embed_lookup(cc.tok_embd, cc.d_tokens, 1, cc.partial, st);
                (void)cudaMemcpyAsync(dst_dev0, cc.partial, static_cast<size_t>(D_card) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, st);
                (void)cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(df2->sync_event_c1()), 0);
            }
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("qwen35moe: dflash2 embed: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    // ---- DFlash2 draft: up to max_d (<= block_size - 1) proposals for the anchor `pending` at position `pos` ----
    // 1. anchor embedding -> drafter's anchor buffer; 2. 5-layer non-causal block on card 0 -> [d][D] hidden (after the
    // drafter's own final norm) + selector projection; 3. this engine's lm_head (vocab-sharded across cards, any quant;
    // or the draft subset head) -> per-card top-16 -> merged top-16; 4. host candidate selector (or plain top-1).
    // Every proposal is verified by the exact target pass, so drafts never change outputs (greedy or sampled).
    int32_t df2_draft(int32_t max_d, int32_t * out, std::string & err) {
        const auto & dc = df2->cfg();
        const int32_t D = hp.n_embd;
        const int32_t K = dc.selector_top_k;
        const int32_t d = std::min(max_d, std::min(dc.block_size - 1, fn::dflash2::max_draft_out));
        if (d < 1) return 0;
        card_ctx & c0 = cards[0];
        const cudaStream_t s0 = static_cast<cudaStream_t>(c0.stream);

        if (!df2_embed_full(pending, df2->anchor_embd_dev(), err)) return -1;
        if (!df2->draft_block_hidden(0, pos, d, c0.stream, err)) return -1;

        // Card 1 needs the d hidden rows for its vocab half: P2P into its x_norm scratch (rewritten by the verify)
        float * hid[2] = { df2->draft_hidden_dev(), nullptr };
        if (n_cards == 2) {
            hid[1] = cards[1].x_norm;
            (void)cudaSetDevice(c0.device);
            (void)cudaMemcpyPeerAsync(hid[1], cards[1].device, hid[0], c0.device,
                                      static_cast<size_t>(d) * D * sizeof(float), s0);
            (void)cudaEventRecord(static_cast<cudaEvent_t>(df2->sync_event_c0()), s0);
        }

        float   h_v[2][fn::dflash2::max_draft_out * fn::dflash2::selector_k];
        int32_t h_i[2][fn::dflash2::max_draft_out * fn::dflash2::selector_k];
        for (int32_t c = 0; c < n_cards; ++c) {
            card_ctx & cc = cards[c];
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void)cudaSetDevice(cc.device);
            if (c == 1) {
                (void)cudaStreamWaitEvent(st, static_cast<cudaEvent_t>(df2->sync_event_c0()), 0);
            }
            const bool sub = df2_subset && cc.draft_subset_n >= K;
            const qmat & head = sub ? cc.draft_lm_head : cc.lm_head;
            const int32_t n_cols = sub ? cc.draft_subset_n : cc.vocab_n;
            kern::quantize_q8(hid[c], cc.x_q8, d, D, st);
            kern::qgemv_decode(head, hid[c], cc.x_q8, cc.logits, d, st);
            if (!fn::dflash2::engine::top16_reduce(cc.logits, d, n_cols, sub ? 0 : cc.vocab_off,
                                                   df2->lm_top16_v(c), df2->lm_top16_id(c), st, err)) {
                return -1;
            }
            (void)cudaMemcpyAsync(h_v[c], df2->lm_top16_v(c), static_cast<size_t>(d) * K * sizeof(float),
                                  cudaMemcpyDeviceToHost, st);
            (void)cudaMemcpyAsync(h_i[c], df2->lm_top16_id(c), static_cast<size_t>(d) * K * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost, st);
        }
        for (int32_t c = 0; c < n_cards; ++c) {
            (void)cudaSetDevice(cards[c].device);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(cards[c].stream));
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("qwen35moe: dflash2 draft: ") + cudaGetErrorString(e);
            return -1;
        }
        // Subset head: column index -> global vocab id
        for (int32_t c = 0; c < n_cards; ++c) {
            if (df2_subset && cards[c].draft_subset_n >= K) {
                const std::vector<int32_t> & ids = df2_subset_ids[c];
                for (int32_t j = 0; j < d * K; ++j) {
                    const int32_t col = h_i[c][j];
                    h_i[c][j] = (col >= 0 && col < static_cast<int32_t>(ids.size())) ? ids[static_cast<size_t>(col)] : 0;
                }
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

        int32_t prop[fn::dflash2::max_draft_out]  = {};
        float   probs[fn::dflash2::max_draft_out] = {};
        if (df2_selector) {
            if (!df2->select_tokens(pending, d, df2->hp_pinned_host(), mv, mi, prop, probs)) {
                // Anchor out of a smaller drafter vocab (or transient selector miss): skip drafting this step
                // without permanently disabling DFlash2 for the rest of the process.
                return 0;
            }
        } else {
            for (int32_t j = 0; j < d; ++j) {
                prop[j]  = mi[j * K];
                probs[j] = 1.0f;
            }
        }

        int32_t n = 0;
        for (int32_t j = 0; j < d; ++j) {
            if (j > 0 && df2_tau > 0.0f && probs[j] < df2_tau) break;
            const int32_t t = prop[j];
            if (t < 0 || t >= hp.n_vocab) break;
            out[n++] = t;
            if (!samp.ignore_eos && is_eog(t)) break;
        }
        return n;
    }

    // ---- Prefill one chunk of T tokens (1 <= T <= k_prefill_chunk) starting at start_pos ----
    // n_mtp: MTP KV rows to fill for this chunk (0 when MTP is off); row r pairs target row r with tok_chunk[r + 1],
    // so tok_chunk must hold n_mtp + 1 readable tokens (the caller passes a window into the full prompt).
    // df2_tap: capture the chunk's DFlash2 taps on card 0 and inject rows [start_pos, start_pos + T) into its KV ring.
    // Returns false (with err) only on a DFlash2 tap failure.
    bool run_prefill_chunk(const int32_t * tok_chunk, int32_t T, int32_t start_pos,
                           bool compute_last_logits, int32_t n_mtp, bool df2_tap, std::string & err) {
        std::string df2_err;
        const int32_t D           = hp.n_embd;
        const int32_t D_card      = D / n_cards;
        const int32_t n_head_card = hp.n_head / n_cards;
        const int32_t n_kv_card   = hp.n_head_kv / n_cards;
        const int32_t v_head_card = hp.ssm_dt_rank / n_cards;
        const int32_t g_card      = hp.ssm_n_group / n_cards;
        const int32_t conv_ch     = (2 * g_card + v_head_card) * hp.ssm_d_state;
        const size_t  kv_layer_stride = static_cast<size_t>(n_ctx) * n_kv_card * hp.head_dim;
        const size_t  gdn_s_stride    = static_cast<size_t>(v_head_card) * hp.ssm_d_state * hp.ssm_d_state;
        const size_t  gdn_c_stride    = static_cast<size_t>(hp.ssm_d_conv - 1) * conv_ch;

        // Embed the chunk on each card (tokens via the card's d_prefill_tok buffer)
        pool.run([&](int32_t c) {
            card_ctx & cc = cards[c];
            (void)cudaSetDevice(cc.device);
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);

            int32_t * d_tok = cc.d_prefill_tok; // k_prefill_chunk + 1 ints; the chunk ends in a stream sync
            (void)cudaMemcpyAsync(d_tok, tok_chunk, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                  st);
            if (n_cards == 2) {
                kern::embed_lookup(cc.tok_embd, d_tok, T, cc.partial, st);
                kern::p2p_allgather_embed(cc.p2p, c, cc.partial, cc.x_buf, T, D_card, st);
            } else {
                kern::embed_lookup(cc.tok_embd, d_tok, T, cc.x_buf, st);
            }

            // DFlash2 prompt taps (card 0 holds the full reduced D after every layer)
            const bool df2_on_card = df2_tap && c == 0;
            auto df2_ptap = [&](int32_t il) {
                for (int32_t i = 0; i < df2_ntaps; ++i) {
                    if (df2_rec_layer[i] == il && df2_err.empty()) {
                        std::string terr;
                        if (!df2->prompt_tap_f32(0, i, 0, T, cc.x_buf, st, terr)) df2_err = terr;
                    }
                }
            };
            if (df2_on_card) {
                df2->prompt_tap_begin(0, T);
                df2_ptap(-1);
            }

            float * alpha_buf = cc.ab_buf;
            float * beta_buf  = cc.ab_buf + static_cast<size_t>(k_prefill_chunk) * v_head_card;

            for (int32_t il = 0; il < hp.n_layer; ++il) {
                const layer_weights & lw = cc.layers[il];
                kern::rms_norm(cc.x_buf, lw.attn_norm, cc.x_norm, T, D, hp.rms_eps, st);

                if (lw.is_full) {
                    kern::qgemm_prefill(cc.blas, lw.attn_q, cc.x_norm, cc.q_full, cc.w_f16, cc.a_f16, T, st);
                    kern::qgemm_prefill(cc.blas, lw.attn_k, cc.x_norm, cc.k_tmp,  cc.w_f16, cc.a_f16, T, st);
                    kern::qgemm_prefill(cc.blas, lw.attn_v, cc.x_norm, cc.v_tmp,  cc.w_f16, cc.a_f16, T, st);

                    uint16_t * kc = cc.k_cache + lw.attn_idx * kv_layer_stride;
                    uint16_t * vc = cc.v_cache + lw.attn_idx * kv_layer_stride;
                    kern::attn_qkv_prep(cc.q_full, cc.k_tmp, cc.v_tmp, lw.attn_q_norm, lw.attn_k_norm,
                                        cc.q_buf, cc.gate_buf, kc, vc, nullptr, start_pos, false,
                                        T, n_head_card, n_kv_card, hp.head_dim, hp.n_rot,
                                        hp.rope_freq_base, hp.rms_eps, st);
                    kern::attn_prefill(cc.q_buf, cc.gate_buf, kc, vc, cc.attn_out, start_pos, T,
                                       n_head_card, n_kv_card, hp.head_dim, st);
                    kern::qgemm_prefill(cc.blas, lw.attn_out, cc.attn_out, cc.partial, cc.w_f16, cc.a_f16, T, st);
                } else {
                    kern::qgemm_prefill(cc.blas, lw.attn_qkv,  cc.x_norm, cc.qkv_buf, cc.w_f16, cc.a_f16, T, st);
                    kern::qgemm_prefill(cc.blas, lw.attn_gate, cc.x_norm, cc.z_buf,   cc.w_f16, cc.a_f16, T, st);
                    kern::qgemm_prefill(cc.blas, lw.ssm_alpha, cc.x_norm, alpha_buf,  cc.w_f16, cc.a_f16, T, st);
                    kern::qgemm_prefill(cc.blas, lw.ssm_beta,  cc.x_norm, beta_buf,   cc.w_f16, cc.a_f16, T, st);

                    const int32_t gi = lw.gdn_idx;
                    kern::gdn_prefill(cc.qkv_buf, cc.z_buf, alpha_buf, beta_buf,
                                      lw.ssm_conv1d, lw.ssm_a, lw.ssm_dt_bias, lw.ssm_norm,
                                      cc.gdn_state + gi * gdn_s_stride,
                                      cc.gdn_conv  + gi * gdn_c_stride,
                                      cc.gdn_prefill_ws,
                                      cc.attn_out, T, g_card, v_head_card, hp.ssm_d_state, hp.ssm_d_conv,
                                      hp.rms_eps, st);
                    kern::qgemm_prefill(cc.blas, lw.ssm_out, cc.attn_out, cc.partial, cc.w_f16, cc.a_f16, T, st);
                }

                if (n_cards == 2) {
                    kern::p2p_allreduce(cc.p2p, cc.partial, cc.x_buf, T * D, true, st);
                } else {
                    kern::add_residual(cc.x_buf, cc.partial, T * D, st);
                }

                // MoE FFN (the routed experts read the Q8_1 rows of x_norm)
                kern::rms_norm_q8(cc.x_buf, lw.post_attn_norm, cc.x_norm, cc.x_q8, T, D, hp.rms_eps, st);
                enqueue_moe(cc, lw, T, true, st);

                if (n_cards == 2) {
                    kern::p2p_allreduce(cc.p2p, cc.partial, cc.x_buf, T * D, true, st);
                } else {
                    kern::add_residual(cc.x_buf, cc.partial, T * D, st);
                }
                if (df2_on_card) df2_ptap(il);
            }

            // Ingest the chunk's taps into the DFlash2 KV ring (same stream: after the last tap, before x_buf reuse)
            if (df2_on_card && df2_err.empty()) {
                std::string terr;
                if (!df2->prompt_tap_finish(0, 0, start_pos, T, st, terr)) df2_err = terr;
            }

            // Final output_norm over all T rows -> cc.x_norm [T, D] (needed for MTP KV fill and last-row logits!)
            kern::rms_norm(cc.x_buf, cc.output_norm, cc.x_norm, T, D, hp.rms_eps, st);

            // Populate MTP KV cache for rows that have a known next prompt token
            // (n_mtp = T if not last chunk, else T - 1)
            if (use_mtp && n_mtp > 0) {
                // Save last row's h_nextn BEFORE overwriting buffers
                if (compute_last_logits) {
                    kern::copy_f32(cc.h_nextn, cc.x_norm + static_cast<size_t>(T - 1) * D, D, st);
                }
                // Copy h_norm inputs [0..n_mtp-1] from cc.x_norm into cc.x_buf so we can embed next_toks into cc.x_norm
                kern::copy_f32(cc.x_buf, cc.x_norm, n_mtp * D, st);

                // Same buffer, shifted by one token: d_tok[1..n_mtp] (the copy above only filled [0, T))
                (void)cudaMemcpyAsync(d_tok + 1, tok_chunk + 1, static_cast<size_t>(n_mtp) * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, st);
                if (n_cards == 2) {
                    kern::embed_lookup(cc.tok_embd, d_tok + 1, n_mtp, cc.partial, st);
                    kern::p2p_allgather_embed(cc.p2p, c, cc.partial, cc.x_norm, n_mtp, D_card, st);
                } else {
                    kern::embed_lookup(cc.tok_embd, d_tok + 1, n_mtp, cc.x_norm, st);
                }

                // eh_proj over n_mtp rows: concat(rms_norm(embd, enorm), rms_norm(h, hnorm)) -> eh_proj
                // (cc.mtp_eh holds k_prefill_chunk rows of 2 D)
                kern::mtp_norm_concat(cc.x_norm, cc.x_buf, cc.mtp.enorm, cc.mtp.hnorm,
                                      cc.mtp_eh, nullptr, n_mtp, D, hp.rms_eps, st);
                kern::qgemm_prefill(cc.blas, cc.mtp.eh_proj, cc.mtp_eh, cc.x_buf, cc.w_f16, cc.a_f16, n_mtp, st);

                // MTP block attention only needs K, V stored into MTP KV cache! (No FFN needed during prompt KV fill!)
                const layer_weights & mlw = cc.mtp.block;
                kern::rms_norm(cc.x_buf, mlw.attn_norm, cc.x_norm, n_mtp, D, hp.rms_eps, st);
                kern::qgemm_prefill(cc.blas, mlw.attn_q, cc.x_norm, cc.q_full, cc.w_f16, cc.a_f16, n_mtp, st);
                kern::qgemm_prefill(cc.blas, mlw.attn_k, cc.x_norm, cc.k_tmp,  cc.w_f16, cc.a_f16, n_mtp, st);
                kern::qgemm_prefill(cc.blas, mlw.attn_v, cc.x_norm, cc.v_tmp,  cc.w_f16, cc.a_f16, n_mtp, st);

                uint16_t * mkc = cc.k_cache + mlw.attn_idx * kv_layer_stride;
                uint16_t * mvc = cc.v_cache + mlw.attn_idx * kv_layer_stride;
                kern::attn_qkv_prep(cc.q_full, cc.k_tmp, cc.v_tmp, mlw.attn_q_norm, mlw.attn_k_norm,
                                    cc.q_buf, cc.gate_buf, mkc, mvc, nullptr, start_pos, false,
                                    n_mtp, n_head_card, n_kv_card, hp.head_dim, hp.n_rot,
                                    hp.rope_freq_base, hp.rms_eps, st);
            } else if (compute_last_logits) {
                kern::copy_f32(cc.h_nextn, cc.x_norm + static_cast<size_t>(T - 1) * D, D, st);
            }

            // Compute logits for last row of prompt -> cc.logits[0] + local argmax
            if (compute_last_logits) {
                kern::quantize_q8(cc.h_nextn, cc.x_q8, 1, D, st);
                kern::qgemv_decode(cc.lm_head, cc.h_nextn, cc.x_q8, cc.logits, 1, st);
                kern::logits_argmax(cc.logits, 1, cc.vocab_n, cc.vocab_off, nullptr,
                                    cc.d_argmax_id, cc.d_argmax_v, st);
                (void)cudaMemcpyAsync(cc.h_argmax_id, cc.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                (void)cudaMemcpyAsync(cc.h_argmax_v,  cc.d_argmax_v,  sizeof(float),   cudaMemcpyDeviceToHost, st);
            }

            (void)cudaStreamSynchronize(st);
        });
        if (!df2_err.empty()) {
            err = "qwen35moe: dflash2 prefill tap: " + df2_err;
            return false;
        }
        return true;
    }

    // ---- N-gram lookup drafter (--fnfl-lookup N) ----
    int32_t try_lookup(int32_t cur_tok, int32_t max_d, int32_t * out_drafts) const {
        if (lookup_n <= 0 || max_d <= 0) return 0;
        const int32_t len = static_cast<int32_t>(tokens.size());
        if (len < lookup_n) return 0;
        // Match suffix [tokens[len - (lookup_n - 1) .. len - 1], cur_tok] against earlier history
        const int32_t tail_len = lookup_n - 1;
        for (int32_t i = len - lookup_n; i >= 0; --i) {
            bool match = (tokens[i + tail_len] == cur_tok);
            for (int32_t j = 0; match && j < tail_len; ++j) {
                if (tokens[i + j] != tokens[len - tail_len + j]) match = false;
            }
            if (match) {
                int32_t got = 0;
                for (int32_t k = 0; k < max_d && (i + lookup_n + k) < len; ++k) {
                    out_drafts[got++] = tokens[i + lookup_n + k];
                }
                if (got > 0) return got;
            }
        }
        return 0;
    }

    void reset_gpu_state() {
        const int32_t n_gdn       = hp.n_gdn_layers();
        const int32_t g_card      = hp.ssm_n_group / n_cards;
        const int32_t v_head_card = hp.ssm_dt_rank / n_cards;
        const int32_t conv_ch     = (2 * g_card + v_head_card) * hp.ssm_d_state;
        const size_t  s_bytes     = static_cast<size_t>(n_gdn) * v_head_card * hp.ssm_d_state * hp.ssm_d_state * sizeof(float);
        const size_t  c_bytes     = static_cast<size_t>(n_gdn) * (hp.ssm_d_conv - 1) * conv_ch * sizeof(float);
        pool.run([&](int32_t c) {
            (void)cudaSetDevice(cards[c].device);
            (void)cudaMemsetAsync(cards[c].gdn_state, 0, s_bytes, static_cast<cudaStream_t>(cards[c].stream));
            (void)cudaMemsetAsync(cards[c].gdn_conv,  0, c_bytes, static_cast<cudaStream_t>(cards[c].stream));
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(cards[c].stream));
        });
        if (use_df2) {
            std::string derr;
            if (!df2->reset_slot(0, cards[0].stream, derr) ||
                cudaStreamSynchronize(static_cast<cudaStream_t>(cards[0].stream)) != cudaSuccess) {
                std::fprintf(stderr, "FNFL qwen35moe: dflash2 reset: %s\n", derr.c_str());
            }
        }
        // a fresh sequence: the drafter bandit and the adaptive depths start over (their statistics are kept)
        hpick.reset();
        adapt_df2.reset();
        adapt_mtp.reset();
        pos       = 0;
        mtp_pos   = 0;
        pending   = -1;
        budget    = 0;
        gen_count = 0;
        bootstrap = false;
    }

    void reset_state() {
        reset_gpu_state();
        tokens.clear();
    }

    // ---- State blob helpers ----
    blob_header blob_fingerprint() const {
        blob_header h;
        h.n_layer     = hp.n_layer;
        h.n_embd      = hp.n_embd;
        h.n_cards     = n_cards;
        h.n_full      = hp.n_full_layers();
        h.n_gdn       = hp.n_gdn_layers();
        h.has_mtp     = use_mtp ? 1 : 0;
        h.has_dflash2 = df2 != nullptr ? 1 : 0; // configured, not use_df2 (a runtime error may turn drafting off)
        h.n_kv_card   = hp.n_head_kv / n_cards;
        h.head_dim    = hp.head_dim;
        h.v_head_card = hp.ssm_dt_rank / n_cards;
        h.d_state     = hp.ssm_d_state;
        h.conv_ch     = (2 * (hp.ssm_n_group / n_cards) + h.v_head_card) * hp.ssm_d_state;
        h.d_conv      = hp.ssm_d_conv;
        h.n_expert    = hp.n_expert;
        return h;
    }

    static bool same_model(const blob_header & a, const blob_header & b) {
        return a.n_layer == b.n_layer && a.n_embd == b.n_embd && a.n_cards == b.n_cards && a.n_full == b.n_full &&
               a.n_gdn == b.n_gdn && a.has_mtp == b.has_mtp && a.has_dflash2 == b.has_dflash2 &&
               a.n_kv_card == b.n_kv_card && a.head_dim == b.head_dim && a.v_head_card == b.v_head_card &&
               a.d_state == b.d_state && a.conv_ch == b.conv_ch && a.d_conv == b.d_conv && a.n_expert == b.n_expert;
    }

    size_t blob_kv_row_bytes() const {
        return static_cast<size_t>(hp.n_head_kv / n_cards) * hp.head_dim * sizeof(uint16_t);
    }
    size_t blob_gdn_s_bytes() const {
        return static_cast<size_t>(hp.n_gdn_layers()) * (hp.ssm_dt_rank / n_cards) * hp.ssm_d_state *
               hp.ssm_d_state * sizeof(float);
    }
    size_t blob_gdn_c_bytes() const {
        const int32_t conv_ch = (2 * (hp.ssm_n_group / n_cards) + hp.ssm_dt_rank / n_cards) * hp.ssm_d_state;
        return static_cast<size_t>(hp.n_gdn_layers()) * (hp.ssm_d_conv - 1) * conv_ch * sizeof(float);
    }
    // one card's section at (at_pos, at_mtp)
    size_t blob_card_bytes(int32_t at_pos, int32_t at_mtp) const {
        const size_t kv = blob_kv_row_bytes();
        size_t n = 2 * static_cast<size_t>(hp.n_full_layers()) * static_cast<size_t>(at_pos) * kv +
                   blob_gdn_s_bytes() + blob_gdn_c_bytes();
        if (use_mtp) {
            n += 2 * static_cast<size_t>(at_mtp) * kv + static_cast<size_t>(hp.n_embd) * sizeof(float);
        }
        return n;
    }
    int64_t blob_bytes(int32_t at_pos, int32_t at_mtp) const {
        return static_cast<int64_t>(sizeof(blob_header) +
                                    static_cast<size_t>(n_cards) * blob_card_bytes(at_pos, at_mtp));
    }
    // the MTP KV rows the slot's state carries (0 without the bundled MTP)
    int32_t blob_mtp_rows() const { return use_mtp ? std::max(0, std::min(mtp_pos, pos)) : 0; }

    // Copies every card's section between the device state and blob + sizeof(blob_header), the cards in parallel
    // (each on its own stream, synchronized before and after). to_host: dump; else adopt.
    bool blob_copy(uint8_t * blob, int32_t at_pos, int32_t at_mtp, bool to_host, std::string & err) {
        const size_t kv_row    = blob_kv_row_bytes();
        const size_t kv_stride = static_cast<size_t>(n_ctx) * kv_row; // one KV layer, bytes
        const size_t card      = blob_card_bytes(at_pos, at_mtp);
        const size_t s_bytes   = blob_gdn_s_bytes();
        const size_t c_bytes   = blob_gdn_c_bytes();
        const int32_t n_full   = hp.n_full_layers();
        std::atomic<bool> ok{true};
        pool.run([&](int32_t c) {
            card_ctx &   cc = cards[c];
            cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void)cudaSetDevice(cc.device);
            bool     good = cudaStreamSynchronize(st) == cudaSuccess;
            uint8_t *     h = blob + sizeof(blob_header) + static_cast<size_t>(c) * card;
            auto xfer = [&](void * dev, size_t n) {
                if (!good || n == 0) return;
                good = (to_host ? cudaMemcpyAsync(h, dev, n, cudaMemcpyDeviceToHost, st)
                                : cudaMemcpyAsync(dev, h, n, cudaMemcpyHostToDevice, st)) == cudaSuccess;
                h += n;
            };
            auto * kb = reinterpret_cast<uint8_t *>(cc.k_cache);
            auto * vb = reinterpret_cast<uint8_t *>(cc.v_cache);
            for (int32_t i = 0; i < n_full; ++i) {
                xfer(kb + static_cast<size_t>(i) * kv_stride, static_cast<size_t>(at_pos) * kv_row);
                xfer(vb + static_cast<size_t>(i) * kv_stride, static_cast<size_t>(at_pos) * kv_row);
            }
            if (use_mtp) {
                const int32_t mi = cc.mtp.block.attn_idx;
                if (mi < n_full) {
                    good = false;
                } else {
                    xfer(kb + static_cast<size_t>(mi) * kv_stride, static_cast<size_t>(at_mtp) * kv_row);
                    xfer(vb + static_cast<size_t>(mi) * kv_stride, static_cast<size_t>(at_mtp) * kv_row);
                    xfer(cc.h_nextn, static_cast<size_t>(hp.n_embd) * sizeof(float));
                }
            }
            xfer(cc.gdn_state, s_bytes);
            xfer(cc.gdn_conv, c_bytes);
            if (cudaStreamSynchronize(st) != cudaSuccess) good = false;
            if (!good) {
                (void)cudaGetLastError();
                ok.store(false);
            }
        });
        if (!ok.load()) {
            err = to_host ? "qwen35moe: state dump: a device copy failed" : "qwen35moe: state adopt: a device copy failed";
            return false;
        }
        return true;
    }
};

// ---- Public engine methods ----

engine::engine() : p_(std::make_unique<impl>()) {}
engine::~engine() {
    if (!p_) return;
    p_->pool.shutdown();
    for (auto & c : p_->cards) free_card(c);
}

bool engine::load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) {
    const auto t0 = clk::now();

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        err = "qwen35moe: no GPU devices available";
        return false;
    }

    int32_t devices[2] = {0, 1};
    int32_t n_cards    = 2;
    if (params.config.single_card >= 0) {
        if (params.config.single_card >= dev_count) {
            err = "qwen35moe: --fnfl-single-card index out of range";
            return false;
        }
        devices[0] = params.config.single_card;
        n_cards    = 1;
    } else if (dev_count < 2) {
        devices[0] = 0;
        n_cards    = 1;
    }

    int32_t n_ctx = params.n_ctx > 0 ? params.n_ctx : 32768;
    p_->n_cards   = n_cards;
    p_->n_ctx     = n_ctx;
    const bool want_df2 = params.config.spec_d != 0 && !params.config.dflash2_path.empty();
    if (want_df2) {
        // DFlash2 drafts a whole block per step: d = 7 (B = 8 verify) by default; an explicit --fnfl-spec-d is
        // honored within 1..7 (and later within the drafter's block_size - 1)
        p_->spec_d = params.config.spec_d_explicit
                         ? std::max(1, std::min(k_max_verify - 1, params.config.spec_d))
                         : k_dflash2_spec_d;
    } else {
        p_->spec_d = std::max(0, std::min(k_max_b - 1, params.config.spec_d));
    }
    p_->lookup_n  = params.config.lookup > 0 ? params.config.lookup : 0;
    // Wide n-gram copy bursts (only with --fnfl-lookup): a copy of >= burst_min drafts is verified whole in one
    // batch-invariant decode pass of up to burst_max + 1 rows (exact GDN rollback via the speculative records).
    // CHINOOK_LOOKUP_BURST=N caps the drafts (0 = off: copies are cut to spec_d), CHINOOK_LOOKUP_BURST_MIN=N
    // sets the threshold. Recomputed after load when DFlash2 lowers spec_d.
    auto set_burst = [&]() {
        p_->burst_max = 0;
        p_->burst_min = 0;
        if (p_->lookup_n > 0) {
            const int32_t bmax = env_int("CHINOOK_LOOKUP_BURST", k_max_verify - 1);
            p_->burst_max = std::max(p_->spec_d, std::min(k_max_verify - 1, bmax));
            const int32_t bmin = env_int("CHINOOK_LOOKUP_BURST_MIN", k_lookup_burst_min_default);
            p_->burst_min = std::max(p_->spec_d + 1, std::min(p_->burst_max, bmin));
        }
    };
    set_burst();
    p_->eog_ids   = params.eog_ids;
    for (int32_t e : params.config.test_eog) p_->eog_ids.push_back(e);

    // Check eager diagnostic flag from settings
    p_->use_graph = true;
    for (const auto & kv : params.config.settings) {
        if (kv.first == "expert-executor" && kv.second == "eager") {
            p_->use_graph = false;
        }
    }

    uint64_t total_params = 0, total_bytes = 0;
    // DFlash2 replaces the bundled MTP drafter: skip its weights and KV layer instead of loading them unused, unless
    // --fnfl-hybrid keeps MTP live beside DFlash2 (then the bundled block, when the file has one, loads as usual)
    const bool load_mtp = (params.config.spec_d != 0) && (!want_df2 || params.config.hybrid);
    if (!load_weights(params.model_path, params.config.draft_subset, n_cards, devices, n_ctx, load_mtp,
                      p_->hp, p_->cards, total_params, total_bytes, err, &params.lora_adapters)) {
        return false;
    }
    p_->use_mtp = (p_->spec_d > 0) && (p_->hp.n_nextn > 0) && p_->cards[0].mtp.present;
    p_->pool.init(n_cards, devices);

    // DFlash2 drafter (before graph capture: the target decode graphs record its tap copies)
    if (want_df2) {
        auto & P = *p_;
        P.df2 = std::make_unique<fn::dflash2::engine>();
        const int32_t dev0 = P.cards[0].device;
        const int32_t dev1 = n_cards > 1 ? P.cards[1].device : dev0;
        std::string derr;
        if (!P.df2->init(params.config.dflash2_path, 1, dev0, params.config.dflash2_tap_pre, derr, dev1,
                         params.config.dflash2_retrieve, 1, params.config.dflash2_far_cap)) {
            err = "qwen35moe: dflash2 init (" + params.config.dflash2_path + "): " + derr;
            return false;
        }
        const auto & dc = P.df2->cfg();
        if (dc.hidden_size != P.hp.n_embd) {
            err = "qwen35moe: dflash2 hidden_size " + std::to_string(dc.hidden_size) + " != target n_embd " +
                  std::to_string(P.hp.n_embd) + " (wrong drafter for this model)";
            return false;
        }
        if (dc.num_target_layers > 0 && dc.num_target_layers != P.hp.n_layer) {
            std::fprintf(stderr, "FNFL qwen35moe: WARNING dflash2 was trained on %d target layers, model has %d\n",
                         dc.num_target_layers, P.hp.n_layer);
        }
        if (dc.vocab_size != P.hp.n_vocab) {
            std::fprintf(stderr, "FNFL qwen35moe: WARNING dflash2 vocab %d != target vocab %d\n",
                         dc.vocab_size, P.hp.n_vocab);
        }
        if (dc.sliding_window < k_prefill_chunk) {
            err = "qwen35moe: dflash2 sliding_window " + std::to_string(dc.sliding_window) + " < prefill chunk " +
                  std::to_string(k_prefill_chunk);
            return false;
        }
        if (dc.mask_token_id < 0 || dc.mask_token_id >= P.hp.n_vocab) {
            err = "qwen35moe: dflash2 mask_token_id " + std::to_string(dc.mask_token_id) + " outside the target vocab";
            return false;
        }
        P.df2_ntaps = P.df2->n_taps();
        for (int32_t i = 0; i < P.df2_ntaps; ++i) {
            // tap i = output of target layer tap_record_layer(i) (target_layer_ids[i]; minus 1 with tap_pre)
            const int32_t rl = P.df2->tap_record_layer(i);
            if (rl < -1 || rl >= P.hp.n_layer) {
                err = "qwen35moe: dflash2 tap layer " + std::to_string(rl) + " outside the target's " +
                      std::to_string(P.hp.n_layer) + " layers";
                return false;
            }
            P.df2_rec_layer[i] = rl;
        }
        P.df2_tau      = params.config.dflash2_tau > 0.0f ? params.config.dflash2_tau : 0.0f;
        P.df2_selector = !(std::getenv("CHINOOK_DFLASH2_SELECTOR") != nullptr &&
                           !env_flag("CHINOOK_DFLASH2_SELECTOR"));
        // Drafts project through the draft subset lm_head whenever a subset is loaded (the default bundled one
        // included): faster on both backends with exact greedy parity; CHINOOK_DFLASH2_SUBSET=0 projects through
        // the full lm_head, =1 asks for the subset explicitly
        const char * sub_env = std::getenv("CHINOOK_DFLASH2_SUBSET");
        P.df2_subset         = (sub_env != nullptr && *sub_env != '\0') ? env_flag("CHINOOK_DFLASH2_SUBSET")
                                                                        : P.cards[0].draft_subset_n > 0;
        if (P.df2_subset) {
            for (int32_t c = 0; c < n_cards; ++c) {
                card_ctx & cc = P.cards[c];
                if (cc.draft_subset_n <= 0 || cc.draft_subset_ids == nullptr) continue;
                P.df2_subset_ids[c].resize(static_cast<size_t>(cc.draft_subset_n));
                (void)cudaSetDevice(cc.device);
                if (cudaMemcpy(P.df2_subset_ids[c].data(), cc.draft_subset_ids,
                               static_cast<size_t>(cc.draft_subset_n) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    err = "qwen35moe: dflash2 subset ids D2H failed";
                    return false;
                }
            }
        }
        P.spec_d = std::max(1, std::min(P.spec_d, dc.block_size - 1));
        set_burst();
        // DFlash2 replaces the bundled MTP drafter (no MTP KV fill during prefill / decode) unless --fnfl-hybrid keeps
        // both live: MTP's KV then stays exact through every step (whichever drafter ran) and the bandit routes drafts
        const bool hybrid = params.config.hybrid && P.hp.n_nextn > 0 && P.cards[0].mtp.present;
        if (params.config.hybrid && !hybrid) {
            std::fprintf(stderr, "FNFL qwen35moe: --fnfl-hybrid needs the bundled MTP block; none loaded, DFlash2 only\n");
        }
        P.hybrid  = hybrid;
        P.use_mtp = hybrid;
        P.use_df2 = true;
        if (hybrid) {
            // MTP's own depth: the runtime's hybrid rule (min(--fnfl-spec-d, 2)), within the verify graphs' 1..spec_d
            P.mtp_d = std::max(1, std::min(P.spec_d, std::min(params.config.spec_d, 2)));
        }
        // The mask token's embedding feeds block rows 1..block_size-1 every step: compute it once
        if (!P.df2_embed_full(dc.mask_token_id, P.df2->mask_embd_dev(), derr)) {
            err = derr;
            return false;
        }
        for (int32_t c = 0; c < n_cards; ++c) {
            (void)cudaSetDevice(P.cards[c].device);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(P.cards[c].stream));
        }
        if (!P.df2->reset_slot(0, P.cards[0].stream, derr)) {
            err = derr;
            return false;
        }
        (void)cudaSetDevice(dev0);
        (void)cudaStreamSynchronize(static_cast<cudaStream_t>(P.cards[0].stream));
    }

    // --fnfl-adaptive-d: each live drafter's depth adapts within [1, cap] from its fixed depth (the verify graphs
    // cover B = 1 .. spec_d + 1 already). DFlash2 with a tau cut keeps its fixed depth (tau already trims the drafts).
    if (params.config.adaptive_d) {
        if (p_->use_df2 && p_->df2_tau <= 0.0f) {
            p_->adapt_df2.arm(1, p_->spec_d, p_->spec_d);
        }
        if (p_->use_mtp) {
            const int32_t hi = p_->hybrid ? std::min(p_->spec_d, k_max_b - 1) : p_->spec_d;
            p_->adapt_mtp.arm(1, hi, p_->hybrid ? p_->mtp_d : p_->spec_d);
        }
    }

    // Capture HIP/CUDA graphs
    if (p_->use_graph) {
        std::string gerr;
        if (!p_->capture_graphs(gerr)) {
            std::fprintf(stderr, "FNFL qwen35moe: graph capture failed (%s), falling back to eager\n", gerr.c_str());
            p_->use_graph = false;
        }
    }

    // Fill metadata for llama-server
    fnfl_gguf_meta gm;
    if (fnfl_gguf_read_meta(params.model_path, gm, err)) {
        meta.arch                   = gm.arch;
        meta.name                   = gm.name;
        meta.chat_template          = gm.chat_template;
        meta.chat_template_tool_use = gm.chat_template_tool_use;
        meta.format_name            = gm.format_name;
    } else {
        meta.arch = "qwen35moe";
    }
    meta.n_ctx_train     = p_->hp.n_ctx_train;
    meta.n_embd          = p_->hp.n_embd;
    meta.n_params        = total_params;
    meta.size            = total_bytes;
    meta.n_ctx_slot      = n_ctx;
    meta.n_slots         = 1;
    meta.pool_cells      = 0;
    meta.pool_page_cells = 0;

    // Report load summary & free VRAM per card
    const double dt_s = std::chrono::duration<double>(clk::now() - t0).count();
    size_t f0 = 0, tot0 = 0, f1 = 0, tot1 = 0;
    (void)cudaSetDevice(devices[0]); (void)cudaMemGetInfo(&f0, &tot0);
    if (n_cards == 2) { (void)cudaSetDevice(devices[1]); (void)cudaMemGetInfo(&f1, &tot1); }

    char moe_note[160];
    std::snprintf(moe_note, sizeof(moe_note), "MoE %d experts top-%d FFN=%d [%s/%s/%s] shared=%d%s",
                  p_->hp.n_expert, p_->hp.n_expert_used, p_->hp.n_ff_exp,
                  qfmt_name(p_->cards[0].layers[0].exp_gate.fmt), qfmt_name(p_->cards[0].layers[0].exp_up.fmt),
                  qfmt_name(p_->cards[0].layers[0].exp_down.fmt), p_->hp.n_ff_shexp,
                  (n_cards == 2 && p_->cards[0].p2p.host_staged) ? " | all-reduce via host" : "");
    char burst_note[48] = "";
    if (p_->burst_max > p_->spec_d) {
        std::snprintf(burst_note, sizeof(burst_note), " burst=%d..%d", p_->burst_min, p_->burst_max);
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
                      "dflash2=on (%dL D=%d FFN=%d %dQ/%dKV W=%d block=%d d=%d, taps after layers [%s]%s, %s weights "
                      "%.2f GiB + %.2f GiB ws on GPU%d, selector=%s%s%s, retrieve=%d)",
                      dc.n_layers, dc.hidden_size, dc.intermediate, dc.n_q_heads, dc.n_kv_heads, dc.sliding_window,
                      dc.block_size, p_->spec_d, taps.c_str(), dc.tap_pre ? " pre" : "",
                      dc.q8_weights ? "Q8" : "FP16",
                      static_cast<double>(p_->df2->weight_bytes()) / (1024.0 * 1024.0 * 1024.0),
                      static_cast<double>(p_->df2->workspace_bytes()) / (1024.0 * 1024.0 * 1024.0),
                      p_->cards[0].device, p_->df2_selector ? "on" : "off", p_->df2_subset ? " subset-head" : "",
                      p_->df2_tau > 0.0f ? (" tau=" + std::to_string(p_->df2_tau).substr(0, 4)).c_str() : "",
                      p_->df2->retrieve_chunks());
        df2_note = buf;
    }
    std::fprintf(stderr,
        "FNFL qwen35moe: loaded %dL (D=%d, %s, GDN=%dL [%dK/%dV], FullAttn=%dL [%dQ/%dKV], MTP=%s%s) "
        "on %d GPU(s) in %.2f s at %d cells | weights %.2f GiB/card | free %.2f%s GiB | spec_d=%d lookup=%d%s graph=%s"
        " | %s\n",
        p_->hp.n_layer, p_->hp.n_embd, moe_note,
        p_->hp.n_gdn_layers(), p_->hp.ssm_n_group, p_->hp.ssm_dt_rank,
        p_->hp.n_full_layers(), p_->hp.n_head, p_->hp.n_head_kv,
        p_->use_mtp ? (p_->hybrid ? "on (hybrid)" : "on") : (p_->use_df2 && p_->hp.n_nextn > 0 ? "off (dflash2)" : "off"),
        (p_->use_mtp && p_->cards[0].draft_subset_n > 0) ? " (subset)" : "",
        n_cards, dt_s, n_ctx,
        static_cast<double>(p_->cards[0].weight_bytes) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(f0) / (1024.0 * 1024.0 * 1024.0),
        n_cards == 2 ? (" / " + std::to_string(static_cast<double>(f1) / (1024.0 * 1024.0 * 1024.0)).substr(0, 4)).c_str() : "",
        p_->spec_d, p_->lookup_n, burst_note, p_->use_graph ? "on" : "off", df2_note.c_str());
    return true;
}

fnfl_status engine::set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) {
    if (slot != 0) { err = "qwen35moe: only slot 0 supported"; return FNFL_BAD_REQUEST; }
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
    if (slot != 0 || (n_tokens > 0 && tokens == nullptr)) {
        p_->last_err = "qwen35moe: invalid prefill args";
        return FNFL_BAD_REQUEST;
    }

    const auto t0 = clk::now();
    // Build full token sequence
    std::vector<int32_t> full;
    if (n_reuse > 0 && n_reuse <= static_cast<int32_t>(p_->tokens.size())) {
        full.assign(p_->tokens.begin(), p_->tokens.begin() + n_reuse);
    } else {
        n_reuse = 0;
    }
    if (n_tokens > 0) {
        full.insert(full.end(), tokens, tokens + n_tokens);
    }
    const int32_t total = static_cast<int32_t>(full.size());
    if (total <= 0 || total >= p_->n_ctx) {
        p_->last_err = "qwen35moe: prompt length out of context range";
        return FNFL_BAD_REQUEST;
    }

    // If we can't purely extend (e.g. n_reuse < p_->pos or GPU state was reset by truncate), reset GPU state and re-prefill from 0
    int32_t from = n_reuse;
    if (n_reuse != p_->pos || n_tokens == 0) {
        p_->reset_gpu_state();
        from = 0;
    }

    // When extending from an existing prefix (from > 0) and MTP is active, we still need MTP KV at pos = from - 1
    // (which pairs pending_h from token from-1 with full[from])!
    if (from > 0 && p_->use_mtp && p_->mtp_pos < from) {
        // p_->cards[c].h_nextn still holds target's h_nextn at from-1 -> copy to mtp_x and run 1 MTP KV fill step!
        p_->pool.run([&](int32_t c) {
            (void)cudaSetDevice(p_->cards[c].device);
            kern::copy_f32(p_->cards[c].mtp_x, p_->cards[c].h_nextn, p_->hp.n_embd, p_->cards[c].stream);
            (void)cudaStreamSynchronize(static_cast<cudaStream_t>(p_->cards[c].stream));
        });
        p_->run_mtp_step(full[from], from - 1, false);
        p_->mtp_pos = from;
    }

    int32_t done = from;
    while (done < total) {
        const int32_t T       = std::min(k_prefill_chunk, total - done);
        const bool    is_last = (done + T == total);
        // MTP KV rows pair target row r with full[done + r + 1]: all of them except on the prompt's last token
        const int32_t n_mtp   = p_->use_mtp ? (is_last ? T - 1 : T) : 0;
        // DFlash2 needs only the last sliding_window prompt rows (all rows when far-chunk retrieval is on)
        const bool df2_tap = p_->use_df2 &&
                             (p_->df2->retrieve_chunks() > 0 || done + T > total - p_->df2->cfg().sliding_window);
        std::string perr;
        if (!p_->run_prefill_chunk(full.data() + done, T, done, is_last, n_mtp, df2_tap, perr)) {
            // run_prefill_chunk only returns false on a DFlash2 tap error; target state is intact, so disable
            // DFlash2 cleanly instead of failing the user's request and wiping the slot.
            std::fprintf(stderr, "FNFL qwen35moe: dflash2 disabled after prefill tap error: %s\n", perr.c_str());
            p_->use_df2 = false;
            if (p_->df2 != nullptr) {
                std::string rerr;
                (void)p_->df2->reset_slot(0, p_->cards[0].stream, rerr);
            }
        }
        done += T;
        p_->pos = done;
        if (p_->use_mtp) {
            p_->mtp_pos = is_last ? (total - 1) : done;
        }
        if (!is_last && progress != nullptr && !progress(user, from, done, total)) {
            p_->tokens.assign(full.begin(), full.begin() + done);
            if (n_processed) *n_processed = done;
            return FNFL_CANCELLED;
        }
    }

    p_->tokens = std::move(full);
    if (n_processed) *n_processed = total - from;

    // Sample bootstrap token from last prompt row's logits
    if (p_->samp.temperature <= 0.0f && !fn::runtime::host_penalties_active(p_->samp)) {
        p_->pending = p_->best_greedy_row(0);
    } else {
        std::vector<float> logits;
        p_->gather_logits_row(0, logits);
        fn::runtime::host_apply_penalties(logits.data(), p_->hp.n_vocab, p_->samp, p_->tokens);
        p_->pending = sample_from_logits(logits.data(), p_->hp.n_vocab, p_->samp, p_->rng);
    }
    p_->bootstrap = true;
    p_->gen_count = 0;
    const int32_t room = p_->n_ctx - p_->pos;
    p_->budget = (p_->samp.max_tokens >= 0) ? std::min(p_->samp.max_tokens, room) : room;

    const double dt = std::chrono::duration<double>(clk::now() - t0).count();
    std::fprintf(stderr, "FNFL qwen35moe prefill: %d tokens (%d reused, %d new) in %.3f s (%.1f tok/s)\n",
                 total, from, total - from, dt, (total - from) / std::max(dt, 1e-6));
    return FNFL_OK;
}

fnfl_status engine::step(int32_t slot, fnfl_step_result & result) {
    result = fnfl_step_result{};
    if (slot != 0) { p_->last_err = "qwen35moe: invalid slot"; return FNFL_BAD_REQUEST; }
    if (p_->budget <= 0 || p_->pos >= p_->n_ctx - 1) {
        result.end = true;
        return FNFL_OK;
    }
    if (p_->pending < 0) {
        p_->last_err = "qwen35moe: step without a prefill";
        return FNFL_BAD_REQUEST;
    }

    // 1. Bootstrap step: emit the token already sampled from the last prompt token's logits
    if (p_->bootstrap) {
        p_->bootstrap = false;
        int32_t tok = p_->pending;
        // Thinking budget check
        const int32_t forced = p_->think.active() ? p_->think.forced() : -1;
        if (forced >= 0) {
            tok = forced;
            result.think_forced = 1u;
        }
        p_->pending = tok;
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

    // 2. Determine draft proposals (lookup n-gram first, else bundled MTP blk.64)
    const auto tp0 = clk::now();
    const int32_t room  = std::min(p_->budget - 1, p_->n_ctx - 1 - p_->pos); // drafts that still fit budget + KV
    const int32_t max_d = std::min(p_->spec_d, room);
    int32_t drafts[k_max_verify] = {};
    int32_t n_draft = 0;
    bool    used_lookup = false;
    bool    used_df2 = false;

    if (room > 0 && p_->lookup_n > 0) {
        // Wide copy burst: an exact history copy of burst_min..burst_max drafts is verified whole (B <= k_max_verify)
        // in the same batch-invariant decode pass; a copy only slightly longer than spec_d is cut to spec_d so the
        // common B <= spec_d + 1 step keeps its graph
        const int32_t want = std::min(room, std::max(p_->spec_d, p_->burst_max));
        n_draft = p_->try_lookup(p_->pending, want, drafts);
        if (n_draft > max_d && n_draft < p_->burst_min) n_draft = max_d;
        if (n_draft > 0) used_lookup = true;
    }

    // Drafter (lookup copies take precedence): DFlash2 when configured, or with --fnfl-hybrid the bandit's pick
    // (arm, -1: no hybrid choice this step); each drafter at its own depth (adaptive, or the fixed one)
    int32_t arm         = -1;
    bool    mtp_drafted = false;
    if (n_draft == 0 && max_d > 0 && p_->hybrid && p_->use_df2 && p_->use_mtp) {
        arm = p_->hpick.choose(p_->pos);
    }
    if (n_draft == 0 && max_d > 0 && p_->use_df2 && arm != fn::dflash2::hybrid_pick::k_mtp) {
        // DFlash2 block draft
        const int32_t d_df2 = std::min(p_->adapt_df2.depth(p_->spec_d), room);
        const auto td0 = clk::now();
        std::string derr;
        const int32_t got = p_->df2_draft(d_df2, drafts, derr);
        if (got < 0) {
            // Drafting failure never corrupts the target (proposals are verified); stop drafting for this process
            std::fprintf(stderr, "FNFL qwen35moe: dflash2 disabled after error: %s\n", derr.c_str());
            p_->use_df2 = false;
            n_draft = 0;
            arm     = -1;
        } else {
            n_draft  = got;
            used_df2 = got > 0;
        }
        p_->prof_df2_ms += std::chrono::duration<double, std::milli>(clk::now() - td0).count();
    } else if (n_draft == 0 && max_d > 0 && p_->use_mtp) {
        // Copy target's h_nextn[0] -> mtp_x (same stream as run_mtp_step, no intermediate host sync needed)
        p_->pool.run([&](int32_t c) {
            (void)cudaSetDevice(p_->cards[c].device);
            kern::copy_f32(p_->cards[c].mtp_x, p_->cards[c].h_nextn, p_->hp.n_embd, p_->cards[c].stream);
        });
        const int32_t d_mtp = std::min(p_->adapt_mtp.depth(p_->hybrid ? p_->mtp_d : p_->spec_d), room);
        int32_t cur_tok = p_->pending;
        for (int32_t j = 0; j < d_mtp; ++j) {
            const int32_t dt = p_->run_mtp_step(cur_tok, p_->pos - 1 + j, true);
            drafts[j] = dt;
            cur_tok   = dt;
            ++n_draft;
            if (!p_->samp.ignore_eos && p_->is_eog(dt)) break;
        }
        mtp_drafted = true;
        if (arm >= 0) arm = fn::dflash2::hybrid_pick::k_mtp;
    }
    if (p_->use_mtp && !mtp_drafted && p_->pos > 0) {
        // (a lookup, DFlash2 or no-room step under hybrid/MTP; the MTP draft's first row writes the same KV row)
        // Keep MTP KV at pos - 1 populated with exact target h_nextn[0] before target overwrites h_nextn
        p_->pool.run([&](int32_t c) {
            (void)cudaSetDevice(p_->cards[c].device);
            kern::copy_f32(p_->cards[c].mtp_x, p_->cards[c].h_nextn, p_->hp.n_embd, p_->cards[c].stream);
        });
        p_->run_mtp_step(p_->pending, p_->pos - 1, false);
    }

    // 3. Target Verify Pass for [pending, drafts[0..n_draft-1]] (B = n_draft + 1)
    const auto tp1 = clk::now();
    int32_t batch_toks[k_max_verify];
    batch_toks[0] = p_->pending;
    for (int32_t j = 0; j < n_draft; ++j) batch_toks[j + 1] = drafts[j];
    const int32_t B = n_draft + 1;
    const bool spec = (B > 1);
    const int32_t pos_before = p_->pos;

    p_->run_target_step(batch_toks, B, pos_before, spec);
    const auto tp2 = clk::now();

    // 4. Verify & Sample accepted tokens (100% lossless greedy or stochastic verification)
    int32_t accepted = 0;
    int32_t bonus    = -1;
    std::vector<float> logits_row;

    if (p_->samp.temperature <= 0.0f && !fn::runtime::host_penalties_active(p_->samp)) {
        // Exact greedy verification
        for (int32_t j = 0; j < n_draft; ++j) {
            const int32_t t_tok = p_->best_greedy_row(j);
            if (t_tok == drafts[j]) {
                ++accepted;
            } else {
                bonus = t_tok;
                break;
            }
        }
        if (bonus < 0) {
            bonus = p_->best_greedy_row(n_draft);
        }
    } else {
        // Exact verification against target distribution (sampled, or greedy with penalties)
        for (int32_t j = 0; j < n_draft; ++j) {
            p_->gather_logits_row(j, logits_row);
            fn::runtime::host_apply_penalties(logits_row.data(), p_->hp.n_vocab, p_->samp, p_->tokens, batch_toks, j + 1);
            const int32_t t_tok = sample_from_logits(logits_row.data(), p_->hp.n_vocab, p_->samp, p_->rng);
            if (t_tok == drafts[j]) {
                ++accepted;
            } else {
                bonus = t_tok;
                break;
            }
        }
        if (bonus < 0) {
            p_->gather_logits_row(n_draft, logits_row);
            fn::runtime::host_apply_penalties(logits_row.data(), p_->hp.n_vocab, p_->samp, p_->tokens, batch_toks, n_draft + 1);
            bonus = sample_from_logits(logits_row.data(), p_->hp.n_vocab, p_->samp, p_->rng);
        }
    }

    const int32_t verified = accepted; // the drafter's own acceptance, before think / EOG truncation

    // Check thinking budget forcing along emitted sequence [drafts[0..accepted-1], bonus]
    int32_t out_toks[k_max_verify];
    int32_t n_out = 0;
    for (int32_t j = 0; j < accepted; ++j) out_toks[n_out++] = drafts[j];
    out_toks[n_out++] = bonus;

    if (p_->think.tracks()) {
        for (int32_t i = 0; i < n_out; ++i) {
            const int32_t forced = p_->think.active() ? p_->think.forced() : -1;
            if (forced >= 0) {
                if (out_toks[i] != forced) {
                    out_toks[i] = forced;
                    result.think_forced |= (1u << i);
                    // Truncate any tokens past a forced override so target stays 100% consistent
                    n_out    = i + 1;
                    accepted = i;
                    bonus    = forced;
                    const int32_t eb      = p_->think.extra_n();
                    result.think_add[i]   = p_->think.observe(out_toks[i]);
                    result.think_extra[i] = p_->think.extra_n() - eb;
                    break;
                }
                result.think_forced |= (1u << i);
            }
            const int32_t eb      = p_->think.extra_n();
            result.think_add[i]   = p_->think.observe(out_toks[i]);
            result.think_extra[i] = p_->think.extra_n() - eb;
        }
    }

    // Truncate at first EOG if not ignore_eos
    bool hit_eog = false;
    if (!p_->samp.ignore_eos) {
        for (int32_t i = 0; i < n_out; ++i) {
            if (p_->is_eog(out_toks[i])) {
                n_out    = i + 1;
                accepted = i;
                bonus    = out_toks[i];
                hit_eog  = true;
                break;
            }
        }
    }

    // 5. Commit accepted GDN steps (exact rollback of rejected tokens!)
    const auto tp3 = clk::now();
    if (spec) {
        p_->commit_gdn(n_out);
    }
    const auto tp4 = clk::now();

    // DFlash2: the n_out committed verify rows (inputs pending, drafts[0..accepted-1]) join its KV ring at
    // positions pos_before .. pos_before + n_out - 1 (same card-0 stream as the next draft and verify)
    if (p_->use_df2) {
        std::string derr;
        if (!p_->df2->commit_decode_taps(0, pos_before, n_out, p_->cards[0].stream, derr)) {
            std::fprintf(stderr, "FNFL qwen35moe: dflash2 disabled after commit error: %s\n", derr.c_str());
            p_->use_df2 = false;
        }
    }

    // Commit token history & advance pos
    p_->tokens.push_back(p_->pending);
    for (int32_t j = 0; j < accepted; ++j) p_->tokens.push_back(drafts[j]);
    p_->pos += n_out;

    // 6. Keep MTP KV cache exact with target's h_nextn[0..accepted-1], and move h_nextn[accepted] -> h_nextn[0]
    //    (run even on hit_eog so multi-turn follow-up prefills and --fnfl-pc state dumps always have fresh MTP state)
    if (p_->use_mtp) {
        const int32_t D = p_->hp.n_embd;
        // Catch up MTP KV for accepted drafts (positions pos_before .. pos_before + accepted - 1) using exact target
        // h_nextn[0..accepted-1], in ONE batched KV-only MTP pass (batch-invariant == accepted single-row fills)
        if (accepted > 0) {
            p_->pool.run([&](int32_t c) {
                (void)cudaSetDevice(p_->cards[c].device);
                kern::copy_f32(p_->cards[c].mtp_x, p_->cards[c].h_nextn, accepted * D, p_->cards[c].stream);
            });
            p_->run_mtp_rows(drafts, accepted, pos_before, false);
        }
        // Move target's h_nextn[accepted] into h_nextn[0] for the next step's MTP draft (same stream, no host sync needed)
        if (accepted > 0) {
            p_->pool.run([&](int32_t c) {
                (void)cudaSetDevice(p_->cards[c].device);
                kern::copy_f32(p_->cards[c].h_nextn,
                               p_->cards[c].h_nextn + static_cast<size_t>(accepted) * D,
                               D, p_->cards[c].stream);
            });
        }
        p_->mtp_pos = p_->pos - 1;
    }

    const auto tp5 = clk::now();
    p_->prof_draft_ms   += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    p_->prof_target_ms  += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
    p_->prof_commit_ms  += std::chrono::duration<double, std::milli>(tp4 - tp3).count();
    p_->prof_catchup_ms += std::chrono::duration<double, std::milli>(tp5 - tp4).count();

    p_->pending    = bonus;
    p_->budget    -= n_out;
    p_->gen_count += n_out;

    // Drafter policies observe the closed step (draft + verify + commit wall); lookup copies are not theirs
    if (!used_lookup) {
        const double step_ms = std::chrono::duration<double, std::milli>(tp5 - tp0).count();
        if (n_draft > 0) {
            (used_df2 ? p_->adapt_df2 : p_->adapt_mtp).observe(n_draft, verified, step_ms);
        }
        if (arm >= 0) {
            p_->hpick.observe(arm, n_out, step_ms);
        }
    }

    // Fill step result & telemetry
    for (int32_t i = 0; i < n_out; ++i) result.tokens[i] = out_toks[i];
    result.n_tokens = n_out;
    result.d        = n_draft;
    result.a        = accepted;
    result.lookup   = used_lookup;
    result.end      = hit_eog || (p_->budget <= 0) || (p_->pos >= p_->n_ctx - 1);

    p_->stat_steps  += 1;
    p_->stat_tokens += n_out;
    if (n_draft > 0) {
        if (used_lookup) {
            p_->stat_lookup_prop += n_draft;
            p_->stat_lookup_acc  += accepted;
        } else if (used_df2) {
            p_->stat_df2_steps += 1;
            p_->stat_df2_prop  += n_draft;
            p_->stat_df2_acc   += accepted;
        } else {
            p_->stat_draft_prop += n_draft;
            p_->stat_draft_acc  += accepted;
        }
    }
    if (result.end && p_->prof_enabled && p_->stat_steps > 0) {
        const double st = static_cast<double>(p_->stat_steps);
        const double tot = p_->prof_draft_ms + p_->prof_target_ms + p_->prof_commit_ms + p_->prof_catchup_ms;
        char df2_prof[160] = "";
        if (p_->df2 != nullptr) {
            const double ds = static_cast<double>(std::max<int64_t>(1, p_->stat_df2_steps));
            std::snprintf(df2_prof, sizeof(df2_prof),
                          "DFlash2 %lld/%lld (%.1f%%, avg_len %.2f +1, %.2f ms/draft) | ",
                          static_cast<long long>(p_->stat_df2_acc),
                          static_cast<long long>(p_->stat_df2_prop),
                          p_->stat_df2_prop > 0 ? 100.0 * p_->stat_df2_acc / p_->stat_df2_prop : 0.0,
                          static_cast<double>(p_->stat_df2_acc) / ds, p_->prof_df2_ms / ds);
        }
        std::fprintf(stderr,
            "FNFL qwen35moe PROFILE: steps=%lld tok=%lld (%.2f tok/step) | "
            "MTP %lld/%lld (%.1f%%) | %s"
            "lookup %lld/%lld | "
            "avg ms/step: total=%.2f (draft=%.2f target=%.2f commit=%.2f catchup=%.2f)\n",
            static_cast<long long>(p_->stat_steps),
            static_cast<long long>(p_->stat_tokens),
            static_cast<double>(p_->stat_tokens) / st,
            static_cast<long long>(p_->stat_draft_acc),
            static_cast<long long>(p_->stat_draft_prop),
            p_->stat_draft_prop > 0 ? 100.0 * p_->stat_draft_acc / p_->stat_draft_prop : 0.0,
            df2_prof,
            static_cast<long long>(p_->stat_lookup_acc),
            static_cast<long long>(p_->stat_lookup_prop),
            tot / st, p_->prof_draft_ms / st, p_->prof_target_ms / st,
            p_->prof_commit_ms / st, p_->prof_catchup_ms / st);
        if (p_->hybrid) {
            std::fprintf(stderr, "FNFL qwen35moe hybrid: steps mtp=%lld (%.1f t/s) dflash2=%lld (%.1f t/s) | d mtp=%d dflash2=%d\n",
                         static_cast<long long>(p_->hpick.used[0]), 1000.0 * p_->hpick.rate[0],
                         static_cast<long long>(p_->hpick.used[1]), 1000.0 * p_->hpick.rate[1],
                         p_->adapt_mtp.depth(p_->mtp_d), p_->adapt_df2.depth(p_->spec_d));
        }
        const fn::dflash2::depth_policy * pols[2]  = { &p_->adapt_mtp, &p_->adapt_df2 };
        const char *                      names[2] = { "mtp", "dflash2" };
        for (int32_t k = 0; k < 2; ++k) {
            const fn::dflash2::depth_policy & ad = *pols[k];
            if (!ad.on) continue;
            int64_t n = 0, sum = 0;
            char    hist[160];
            int     off = 0;
            for (int32_t j = 1; j < fn::dflash2::depth_policy::k_n; ++j) {
                n   += ad.hist[j];
                sum += ad.hist[j] * j;
                if (ad.hist[j] > 0 && off < static_cast<int>(sizeof(hist)) - 24) {
                    off += std::snprintf(hist + off, sizeof(hist) - static_cast<size_t>(off), " d%d=%lld", j,
                                         static_cast<long long>(ad.hist[j]));
                }
            }
            hist[off] = '\0';
            std::fprintf(stderr,
                         "FNFL qwen35moe PROFILE: adaptive %s d [%d..%d]: avg d=%.2f over %lld steps (%s ) | now d=%d | "
                         "ups=%lld downs=%lld\n",
                         names[k], ad.lo, ad.hi, n > 0 ? static_cast<double>(sum) / static_cast<double>(n) : 0.0,
                         static_cast<long long>(n), off > 0 ? hist : " -", ad.d, static_cast<long long>(ad.ups),
                         static_cast<long long>(ad.downs));
        }
    }
    return FNFL_OK;
}

fnfl_status engine::truncate(int32_t slot, int32_t n_keep) {
    if (slot != 0) return FNFL_BAD_REQUEST;
    if (n_keep <= 0) {
        p_->reset_state();
    } else if (n_keep < p_->pos) {
        // Keep token history up to n_keep so llama-server's next prefill(new_toks, n_reuse=n_keep) can rebuild cleanly,
        // while resetting recurrent GDN state so prefill replays from 0.
        if (static_cast<size_t>(n_keep) < p_->tokens.size()) {
            p_->tokens.resize(static_cast<size_t>(n_keep));
        }
        p_->reset_gpu_state();
    }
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
    p_->reset_state();
    return FNFL_OK;
}

int32_t engine::held(int32_t slot) const { return slot == 0 ? p_->pos : 0; }

std::string engine::last_error() const { return p_->last_err; }
bool engine::resident_tp() const { return p_->n_cards == 2; }

int64_t engine::state_size(int32_t slot, std::string & err) const {
    const impl & p = *p_;
    if (slot != 0) {
        err = "qwen35moe: only slot 0";
        return -1;
    }
    if (p.pos <= 0 || p.rj.active || static_cast<int64_t>(p.tokens.size()) < p.pos) {
        err = "qwen35moe: the slot holds no state";
        return -1;
    }
    return p.blob_bytes(p.pos, p.blob_mtp_rows());
}

fnfl_status engine::state_dump(int32_t slot, void * dst, int64_t bytes, std::string & err) {
    impl & p = *p_;
    if (slot != 0 || dst == nullptr || p.pos <= 0 || p.rj.active ||
        static_cast<int64_t>(p.tokens.size()) < p.pos) {
        err = "qwen35moe: state dump: no such slot, buffer or state";
        return FNFL_BAD_REQUEST;
    }
    const int32_t at_mtp = p.blob_mtp_rows();
    const int64_t need   = p.blob_bytes(p.pos, at_mtp);
    if (bytes < need) {
        err = "qwen35moe: state dump: the buffer is smaller than the state";
        return FNFL_BAD_REQUEST;
    }
    blob_header h = p.blob_fingerprint();
    h.pos         = p.pos;
    h.mtp_pos     = at_mtp;
    h.pending     = p.pending;
    h.n_tokens    = p.pos;
    h.tok_hash    = token_hash(p.tokens.data(), p.pos);
    h.bytes       = need;
    auto * out    = static_cast<uint8_t *>(dst);
    std::memcpy(out, &h, sizeof(h));
    return p.blob_copy(out, p.pos, at_mtp, /*to_host=*/true, err) ? FNFL_OK : FNFL_ERROR;
}

fnfl_status engine::state_adopt(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                                std::string & err) {
    impl & p = *p_;
    if (slot != 0 || src == nullptr || pfx == nullptr || bytes < static_cast<int64_t>(sizeof(blob_header))) {
        err = "qwen35moe: state adopt: no such slot, blob or prefix";
        return FNFL_BAD_REQUEST;
    }
    if (p.rj.active) {
        err = "qwen35moe: state adopt: a read is in progress";
        return FNFL_BAD_REQUEST;
    }
    blob_header h;
    std::memcpy(&h, src, sizeof(h));
    if (h.magic != k_blob_magic || h.version != k_blob_version || !impl::same_model(h, p.blob_fingerprint())) {
        err = "qwen35moe: state adopt: the blob is not this engine's state (model, cards or drafter differ)";
        return FNFL_BAD_REQUEST;
    }
    if (h.pos <= 0 || h.pos >= p.n_ctx || h.n_tokens != h.pos || static_cast<int64_t>(h.pos) != n_pfx ||
        h.mtp_pos < 0 || h.mtp_pos > h.pos || (h.has_mtp == 0 && h.mtp_pos != 0) ||
        token_hash(pfx, n_pfx) != h.tok_hash) {
        err = "qwen35moe: state adopt: the blob is not the state of these tokens";
        return FNFL_BAD_REQUEST;
    }
    if (h.bytes != bytes || p.blob_bytes(h.pos, h.mtp_pos) != bytes) {
        err = "qwen35moe: state adopt: the blob's size does not match its header";
        return FNFL_BAD_REQUEST;
    }
    // Every row a later step reads is overwritten here (KV rows >= pos are written before they are attended, the
    // GDN states and conv windows are whole); a failed copy leaves a mixed state, so the slot is reset
    if (!p.blob_copy(const_cast<uint8_t *>(static_cast<const uint8_t *>(src)), h.pos, h.mtp_pos,
                     /*to_host=*/false, err)) {
        p.reset_state();
        return FNFL_ERROR;
    }
    if (p.df2 != nullptr) {
        // DFlash2's sliding-window ring is not in the blob: it restarts empty (its ring is position-tagged, so the
        // next prefill's suffix rows land at their own positions); drafts are proposals the target verifies
        std::string derr;
        if (!p.df2->reset_slot(0, p.cards[0].stream, derr) ||
            cudaStreamSynchronize(static_cast<cudaStream_t>(p.cards[0].stream)) != cudaSuccess) {
            p.reset_state();
            err = "qwen35moe: state adopt: dflash2 reset: " + derr;
            return FNFL_ERROR;
        }
    }
    p.tokens.assign(pfx, pfx + n_pfx);
    p.pos       = h.pos;
    p.mtp_pos   = h.mtp_pos;
    p.pending   = -1;
    p.bootstrap = false;
    p.budget    = 0;
    p.gen_count = 0;
    p.hpick.reset();
    p.adapt_df2.reset();
    p.adapt_mtp.reset();
    return FNFL_OK;
}

fnfl_status engine::read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                               int32_t * n_processed, std::string & err) {
    if (slot != 0) { err = "qwen35moe: only slot 0 supported"; return FNFL_BAD_REQUEST; }
    const fnfl_status st = prefill(slot, tokens, n_tokens, n_reuse, n_processed, nullptr, nullptr);
    if (st != FNFL_OK) { err = p_->last_err; return st; }
    p_->rj.active = false;
    p_->rj.done   = p_->pos;
    p_->rj.total  = p_->pos;
    return FNFL_OK;
}

fnfl_read_status engine::read_step(int32_t slot, int32_t) {
    return slot == 0 ? FNFL_READ_DONE : FNFL_READ_ERROR;
}

void engine::read_cancel(int32_t) {
    p_->rj.active = false;
}

bool engine::read_info(int32_t slot, fnfl_read_report & info) const {
    if (slot != 0) return false;
    info = fnfl_read_report{};
    info.from      = 0;
    info.total     = p_->pos;
    info.committed = p_->pos;
    return true;
}

bool engine::pool(fnfl_pool_report & out) const {
    out = fnfl_pool_report{};
    out.on             = false;
    out.capacity_cells = p_->n_ctx;
    out.mapped[0]      = p_->pos;
    return true;
}

} // namespace fn::qwen35moe
