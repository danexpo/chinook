// Runtime of the Gemma 4 engine: prefill (FP16 dequant + BLAS, batched MoE tiles), decode / verify graphs (B = 1..5),
// the optional gemma4-assistant MTP drafter (-md) chained inside one graph with the verify, n-gram lookup drafts
// (--fnfl-lookup), the thinking budget, the prompt-cache state blob, and the server's read jobs. One slot.

#include "fn/gemma4/gemma4.h"
#include "fn/gemma4/gemma4_kernels.cuh"
#include "fn/gemma4/gemma4_types.h"
#include "fn/borrowed/gguf_meta.h"
#include "fn/runtime/think_budget.h"
#include "fn/runtime/penalty_host.h"

#include <algorithm>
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
#include "fn/kernels/common/arch_caps.h"

namespace fn::gemma4 {
namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

int32_t g4_moe_blas_min(int device) {
    const char * en = std::getenv("FNFL_G4_MOE_BLAS");
    if (en != nullptr && en[0] != '\0') {
        if (en[0] == '0') {
            return 0;
        }
    } else if (!fn::arch_caps::has_fp16_matrix_cores(device)) {
        return 0;
    }
    const char * mn = std::getenv("FNFL_G4_MOE_BLAS_MIN");
    if (mn != nullptr && mn[0] != '\0') {
        const int v = std::atoi(mn);
        return v > 0 ? v : 16;
    }
    return 16;
}

// one host thread a card, so the two cards' P2P kernels are launched together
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
        n = n_cards;
        if (n <= 1) {
            return;
        }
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
                        if (stop) {
                            return;
                        }
                        my_gen = gen;
                        fn     = task;
                    }
                    fn(c);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--rem == 0) {
                            cv_done.notify_one();
                        }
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
        if (threads.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_go.notify_all();
        for (auto & t : threads) {
            if (t.joinable()) {
                t.join();
            }
        }
        threads.clear();
    }

    ~tp_pool() { shutdown(); }
};

struct prob_entry {
    int32_t id;
    float   p;
};

// the request's sampler over full (soft-capped) logits: greedy at temperature 0, else top-k, softmax, min-p, top-p
int32_t sample_from_logits(const float * logits, int32_t V, const fnfl_sampling & s, std::mt19937_64 & rng) {
    if (s.temperature <= 0.0f) {
        int32_t best = 0;
        float   bv   = logits[0];
        for (int32_t i = 1; i < V; ++i) {
            if (logits[i] > bv) {
                bv   = logits[i];
                best = i;
            }
        }
        return best;
    }
    const int32_t           k = (s.top_k > 0 && s.top_k < V) ? s.top_k : std::min(V, 256);
    std::vector<prob_entry> cand(static_cast<size_t>(V));
    for (int32_t i = 0; i < V; ++i) {
        cand[static_cast<size_t>(i)] = {i, logits[i]};
    }
    auto gt = [](const prob_entry & a, const prob_entry & b) { return a.p > b.p || (a.p == b.p && a.id < b.id); };
    std::nth_element(cand.begin(), cand.begin() + (k - 1), cand.end(), gt);
    cand.resize(static_cast<size_t>(k));
    std::sort(cand.begin(), cand.end(), gt);
    const float max_l = cand[0].p;
    const float inv_t = 1.0f / s.temperature;
    double      sum   = 0.0;
    for (auto & e : cand) {
        e.p = std::exp((e.p - max_l) * inv_t);
        sum += e.p;
    }
    for (auto & e : cand) {
        e.p = static_cast<float>(e.p / sum);
    }
    if (s.min_p > 0.0f && cand.size() > 1) {
        const float thresh = cand[0].p * s.min_p;
        size_t      keep   = 1;
        while (keep < cand.size() && cand[keep].p >= thresh) {
            ++keep;
        }
        cand.resize(keep);
    }
    if (s.top_p > 0.0f && s.top_p < 1.0f && cand.size() > 1) {
        float  cum  = 0.0f;
        size_t keep = 0;
        while (keep < cand.size()) {
            cum += cand[keep].p;
            ++keep;
            if (cum >= s.top_p) {
                break;
            }
        }
        cand.resize(std::max<size_t>(1, keep));
    }
    double rsum = 0.0;
    for (const auto & e : cand) {
        rsum += e.p;
    }
    std::uniform_real_distribution<double> dist(0.0, rsum);
    double                                 u = dist(rng);
    for (const auto & e : cand) {
        u -= e.p;
        if (u <= 0.0) {
            return e.id;
        }
    }
    return cand.back().id;
}

// 1 when the environment switch is set on, 0 when set off, -1 when unset
int32_t env_switch(const char * name) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') {
        return -1;
    }
    const std::string s = v;
    return s == "0" || s == "off" || s == "false" || s == "no" ? 0 : 1;
}

// The adaptive MTP chain depth (--fnfl-adaptive-d 1 or FNFL_G4_ADAPTIVE_D=1; FNFL_G4_ADAPTIVE_D=0 forces it off): the
// inkling2 throughput-aware hysteresis over closed MTP steps. Per depth n it keeps the EMA wall (ms) of a step drafting
// n rows (the chained drafts + the verify of n + 1 rows) and per draft position j the EMA of P(accepted >= j) (sampled
// up to the rows drafted); tokens(n) = 1 + sum_{j <= n} reach[j], throughput(n) = tokens(n) / wall(n). Down one at
// once when two steps in a row accept nothing (high-temperature prose) or the shallower depth's throughput beats the
// current one by the margin; up one after two full-chain steps in a row unless a fresh reading of the deeper depth says
// it loses (a reading older than k_stale steps is probed again). A change waits k_cool decided steps. An unmeasured
// wall extrapolates the measured row cost (k_row_guess of the wall before two depths are measured), an unmeasured reach
// the last measured ratio. Off: depth() is the fixed spec_d and observe() does nothing, so the step is unchanged.
struct adapt_depth {
    static constexpr double  k_w         = 0.125; // EMA weight: a ~8-step memory (fast to react)
    static constexpr double  k_margin    = 0.03;  // the throughput hysteresis band
    static constexpr double  k_row_guess = 0.08;  // a draft row's wall share before two depths are measured
    static constexpr int32_t k_cool      = 3;     // decided steps between changes
    static constexpr int32_t k_stale     = 64;    // steps after which a depth's reading is re-probed
    static constexpr int32_t k_n         = k_max_spec_d + 1; // depths 1 .. k_max_spec_d

    bool    on = false;
    int32_t lo = 1, hi = 1, start = 1, d = 1;
    int32_t full_run = 0, zero_run = 0, cool = 0;
    int64_t obs           = 0;
    double  reach[k_n]    = {};
    double  wall[k_n]     = {};
    int64_t wall_obs[k_n] = {};
    // statistics (kept across resets)
    int64_t hist[k_n] = {};
    int64_t ups = 0, downs = 0;

    void arm(int32_t lo_, int32_t hi_, int32_t start_) {
        on    = true;
        lo    = std::max(1, lo_);
        hi    = std::max(lo, std::min(k_n - 1, hi_));
        start = std::max(lo, std::min(hi, start_));
        reset();
    }

    // a new conversation / prefill: the start depth, no readings
    void reset() {
        d        = start;
        full_run = 0;
        zero_run = 0;
        cool     = 0;
        obs      = 0;
        for (int32_t j = 0; j < k_n; ++j) {
            reach[j]    = -1.0;
            wall[j]     = -1.0;
            wall_obs[j] = 0;
        }
    }

    int32_t depth(int32_t fixed) const { return on ? d : fixed; }

    double tokens(int32_t n) const {
        double t = 1.0, r1 = 1.0, r2 = 1.0; // r1: reach[j - 1], r2: reach[j - 2] (reach[0] = 1)
        for (int32_t j = 1; j <= n; ++j) {
            const double r = reach[j] >= 0.0 ? reach[j] : (r2 > 1e-9 ? std::min(1.0, r1 * r1 / r2) : 0.0);
            t += r;
            r2 = r1;
            r1 = r;
        }
        return t;
    }

    // the wall of one more draft row: the slope between the measured depths furthest apart
    double row_ms() const {
        int32_t a = -1, b = -1;
        for (int32_t n = 1; n < k_n; ++n) {
            if (wall[n] >= 0.0) {
                a = a < 0 ? n : a;
                b = n;
            }
        }
        if (a >= 0 && b > a) {
            return std::max(0.0, (wall[b] - wall[a]) / static_cast<double>(b - a));
        }
        return a >= 0 ? k_row_guess * wall[a] : 0.0;
    }

    double tput(int32_t n) const {
        const double w = wall[n] >= 0.0 ? wall[n] : wall[d] + static_cast<double>(n - d) * row_ms();
        return w > 1e-6 ? tokens(n) / w : 0.0;
    }

    // one closed MTP step: n rows drafted (the depth asked, fewer near the context or budget end), acc accepted by the
    // verify (before the think / end-of-generation cuts), the step's wall ms
    void observe(int32_t n, int32_t acc, double ms) {
        if (!on || n <= 0 || n >= k_n) {
            return;
        }
        ++obs;
        ++hist[n];
        for (int32_t j = 1; j <= n; ++j) {
            const double r = acc >= j ? 1.0 : 0.0;
            reach[j]        = reach[j] < 0.0 ? r : reach[j] + k_w * (r - reach[j]);
        }
        wall[n]     = wall[n] < 0.0 ? ms : wall[n] + k_w * (ms - wall[n]);
        wall_obs[n] = obs;
        if (n != d) {
            return; // a capped step: sampled, no decision
        }
        full_run = acc >= n ? full_run + 1 : 0;
        zero_run = acc <= 0 ? zero_run + 1 : 0;
        if (cool > 0) {
            --cool;
            return;
        }
        const double t_cur = tput(d);
        int32_t      nd    = d;
        if (d > lo && (zero_run >= 2 || tput(d - 1) > t_cur * (1.0 + k_margin))) {
            nd = d - 1;
        } else if (d < hi && full_run >= 2) {
            const bool fresh = wall[d + 1] >= 0.0 && obs - wall_obs[d + 1] <= k_stale;
            if (!fresh || tput(d + 1) >= t_cur * (1.0 - k_margin)) {
                nd = d + 1;
            }
        }
        if (nd == d) {
            return;
        }
        (nd > d ? ups : downs) += 1;
        d        = nd;
        cool     = k_cool;
        full_run = 0;
        zero_run = 0;
    }
};

constexpr uint32_t k_blob_magic   = 0x47344b56u; // "G4KV"
constexpr uint32_t k_blob_version = 1u;

struct blob_header {
    uint32_t magic    = k_blob_magic;
    uint32_t version  = k_blob_version;
    int32_t  n_cards  = 0;
    int32_t  n_layer  = 0;
    int32_t  pos      = 0; // the tokens the blob holds
    int32_t  ring_lo  = 0; // the first position the SWA rings hold
    int32_t  swa_cells = 0;
    int32_t  n_embd   = 0;
};

} // namespace

// a step returns every verified token at once: the verify rows (1 + drafts) fit fnfl_step_result
static_assert(k_max_b <= static_cast<int32_t>(sizeof(fnfl_step_result::tokens) / sizeof(int32_t)),
              "k_max_b: verify rows past fnfl_step_result::tokens");
static_assert(k_max_spec_d < k_max_b, "k_max_spec_d");

struct engine::impl {
    hparams               hp;
    ahparams              ahp;
    load_result           lr;
    int32_t               n_cards   = 1;
    int32_t               n_ctx     = 0;
    int32_t               spec_d    = 2;
    int32_t               lookup_n  = 0;
    int32_t               look_max  = k_max_b - 1; // the longest lookup burst (FNFL_G4_LOOKUP_MAX, 1..k_max_b - 1)
    bool                  look_full = false;       // the last lookup step accepted every draft
    bool                  use_graph = true;
    bool                  use_asst  = false;
    bool                  has_ring  = false;
    adapt_depth           adapt;             // the adaptive MTP depth in [1, spec_d] (off: spec_d)
    float                 emb_scale = 1.0f;
    std::vector<int32_t>  eog_ids;
    std::vector<card_ctx> cards;
    tp_pool               pool;
    std::string           last_err;

    // the slot
    fnfl_sampling        samp;
    std::mt19937_64      rng{0};
    fn::think::tracker   think;
    std::vector<int32_t> tokens;           // known history; its first pos tokens are in the KV
    int32_t              pos       = 0;    // the KV's tokens
    int32_t              pending   = -1;   // the next token to feed (sampled, not in the KV)
    bool                 bootstrap = false; // pending was sampled by the prefill and not yet returned
    int32_t              hrow      = 0;    // the h_out row whose hidden state predicted pending (the drafter's h)
    int32_t              ring_lo   = 0;    // the first position whose SWA ring cells are intact
    int32_t              last_rows = 1;    // the rows of the last prefill chunk (h_out holds them)
    int32_t              budget    = 0;

    // the server's read job: one chunk a step
    struct read_state {
        bool                 active  = false;
        bool                 cancel  = false;
        std::vector<int32_t> full;
        int32_t              from    = 0;
        int32_t              done    = 0;
        int32_t              total   = 0;
        int32_t              chunks  = 0;
        int32_t              chunks_done = 0;
        int32_t              steps   = 0;
        double               service_ms = 0.0, longest_ms = 0.0;
        clk::time_point      t0;
    } rj;

    // FNFL_G4_PROFILE=1
    bool    prof         = std::getenv("FNFL_G4_PROFILE") != nullptr && std::atoi(std::getenv("FNFL_G4_PROFILE")) != 0;
    int64_t st_steps     = 0, st_tokens = 0, st_draft_prop = 0, st_draft_acc = 0, st_look_prop = 0, st_look_acc = 0;
    int64_t st_look_long = 0, st_look_long_acc = 0; // lookup bursts past spec_d: steps, accepted drafts
    double  pr_gpu_ms    = 0.0, pr_host_ms = 0.0;

    bool is_eog(int32_t tok) const {
        return std::find(eog_ids.begin(), eog_ids.end(), tok) != eog_ids.end();
    }

    const p2p_card * p2p_of(const card_ctx & cc) const {
        return n_cards == 2 ? &cc.p2p : nullptr;
    }

    // ---- the target's decode / verify of B rows (d_tokens[0..B), positions *d_pos + b) on card c ----
    void enqueue_target(int32_t c, int32_t B) {
        card_ctx &       cc   = cards[static_cast<size_t>(c)];
        void *           st   = cc.stream;
        const p2p_card * p2p  = p2p_of(cc);
        const int32_t    D    = hp.n_embd;
        const int32_t    Dq   = D / 32;
        const uint32_t * grid = cc.grid_iq3s;
        const int32_t    top_k = hp.n_expert_used;
        const int32_t    nb   = B <= 2 ? B : (B <= 4 ? 4 : 8);

        kern::embed_rows(cc.tok_embd, cc.vocab_off, cc.d_tokens, B, emb_scale, cc.part_a, D, grid, st);
        {
            kern::reduce_args r;
            r.D          = D;
            r.in0        = cc.part_a;
            r.x          = cc.x;
            r.residual   = false;
            r.eps        = hp.rms_eps;
            r.n_out      = 1;
            r.out_w[0]   = cc.layers[0].attn_norm;
            r.out_f32[0] = cc.xn_a;
            r.out_q8[0]  = cc.q8_a;
            kern::fused_reduce(p2p, r, B, st);
        }
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            const layer_weights & lw = cc.layers[static_cast<size_t>(il)];
            const int32_t         hd = lw.hd;
            const int32_t         qr = lw.n_q * hd, kr = lw.n_kv * hd;
            const int32_t         ld = qr + kr * (lw.has_v ? 2 : 1);
            if (lw.qkv_merged) {
                kern::gemv(lw.wqkv, cc.xn_a, D, cc.q8_a, Dq, cc.qkv, ld, B, grid, st);
            } else {
                kern::gemv(lw.wq, cc.xn_a, D, cc.q8_a, Dq, cc.qkv, ld, B, grid, st);
                kern::gemv(lw.wk, cc.xn_a, D, cc.q8_a, Dq, cc.qkv + qr, ld, B, grid, st);
                if (lw.has_v) {
                    kern::gemv(lw.wv, cc.xn_a, D, cc.q8_a, Dq, cc.qkv + qr + kr, ld, B, grid, st);
                }
            }
            kern::prep_args pa;
            pa.qkv        = cc.qkv;
            pa.ld         = ld;
            pa.k_off      = qr;
            pa.v_off      = lw.has_v ? qr + kr : -1;
            pa.n_q        = lw.n_q;
            pa.n_kv       = lw.n_kv;
            pa.hd         = hd;
            pa.n_rot      = hp.n_rot(il);
            pa.freq_base  = hp.fbase(il);
            pa.rope_freqs = lw.rope_freqs;
            pa.q_norm     = lw.q_norm;
            pa.k_norm     = lw.k_norm;
            pa.eps        = hp.rms_eps;
            pa.q_out      = cc.q_rope;
            pa.kc         = cc.k_cache[static_cast<size_t>(il)];
            pa.vc         = cc.v_cache[static_cast<size_t>(il)];
            pa.cells      = cc.kv_cells[static_cast<size_t>(il)];
            pa.ring       = cc.kv_ring[static_cast<size_t>(il)];
            pa.d_pos      = cc.d_pos;
            kern::qkv_prep(pa, B, st);

            kern::attn_args aa;
            aa.q     = cc.q_rope;
            aa.ldq   = qr;
            aa.kc    = pa.kc;
            aa.vc    = pa.vc;
            aa.cells = pa.cells;
            aa.ring  = pa.ring;
            aa.n_q   = lw.n_q;
            aa.n_kv  = lw.n_kv;
            aa.hd    = hd;
            aa.d_pos = cc.d_pos;
            aa.n_swa = lw.is_swa ? hp.n_swa : 0;
            aa.scale = 1.0f;
            kern::attention_decode(aa, B, lw.is_swa ? k_attn_splits_swa : k_attn_splits_glob, cc.attn_part, cc.attn_o,
                                   cc.q8_o, st);
            kern::gemv(lw.wo, cc.attn_o, qr, cc.q8_o, qr / 32, cc.part_a, D, B, grid, st);
            {
                kern::reduce_args r;
                r.D          = D;
                r.in0        = cc.part_a;
                r.seg_w[0]   = lw.post_attn_norm;
                r.x          = cc.x;
                r.eps        = hp.rms_eps;
                r.n_out      = 1;
                r.out_w[0]   = lw.ffn_norm;
                r.out_f32[0] = cc.xn_m;
                r.out_q8[0]  = cc.q8_m;
                if (lw.is_moe) {
                    r.n_out      = 3;
                    r.out_w[1]   = lw.pre_ffw_norm_2;
                    r.out_q8[1]  = cc.q8_e;
                    r.out_w[2]   = lw.gate_inp_s;
                    r.out_mul[2] = 1.0f / std::sqrt(static_cast<float>(D));
                    r.out_f32[2] = cc.r_in;
                }
                kern::fused_reduce(p2p, r, B, st);
            }
            // shared GEGLU MLP (rows split): its partial into part_f
            kern::gemv_geglu(lw.ffn_gate, lw.ffn_up, cc.xn_m, D, cc.q8_m, Dq, cc.mlp_h, lw.n_ff, cc.gu, B, grid, st);
            kern::quantize_q8(cc.mlp_h, lw.n_ff, cc.q8_f, B, lw.n_ff, st);
            kern::gemv(lw.ffn_down, cc.mlp_h, lw.n_ff, cc.q8_f, lw.n_ff / 32, cc.part_f, D, B, grid, st);
            // routed experts: the replicated router, then this card's experts' pairs into moe_y
            if (lw.is_moe) {
                kern::gemv(lw.gate_inp, cc.r_in, D, nullptr, 0, cc.rlogits, hp.n_expert, B, grid, st);
                const int32_t mt = std::min(B * top_k, cc.exp_n);
                kern::moe_route(cc.rlogits, B, hp.n_expert, top_k, lw.down_exps_s, cc.exp_off, cc.exp_n, nb, mt,
                                cc.sel_e, cc.sel_w, cc.tiles, cc.tiles_n, st);
                kern::moe_gate_up(lw.exp_gu, cc.tiles, cc.tiles_n, mt, nb, cc.q8_e, Dq, cc.moe_hq, grid, st);
                kern::moe_down_run(lw.exp_down, cc.tiles, cc.tiles_n, mt, nb, cc.moe_hq, cc.sel_w, cc.moe_y, grid, st);
            }
            {
                kern::reduce_args r;
                r.D         = D;
                r.nseg      = lw.is_moe ? 2 : 1;
                r.in0       = cc.part_f;
                r.moe_y     = lw.is_moe ? cc.moe_y : nullptr;
                r.sel_e     = cc.sel_e;
                r.top_k     = top_k;
                r.e0        = cc.exp_off;
                r.e_n       = cc.exp_n;
                r.seg_w[0]  = lw.is_moe ? lw.post_ffw_norm_1 : nullptr;
                r.seg_w[1]  = lw.post_ffw_norm_2;
                r.sum_w     = lw.post_ffw_norm;
                r.x         = cc.x;
                r.out_scale = lw.out_scale;
                r.eps       = hp.rms_eps;
                r.n_out     = 1;
                const bool last = il + 1 == hp.n_layer;
                r.out_w[0]   = last ? cc.output_norm : cc.layers[static_cast<size_t>(il + 1)].attn_norm;
                r.out_f32[0] = last ? cc.h_out : cc.xn_a;
                r.out_q8[0]  = last ? cc.q8_h : cc.q8_a;
                kern::fused_reduce(p2p, r, B, st);
            }
        }
        kern::gemv(cc.lm_head, cc.h_out, D, cc.q8_h, Dq, cc.logits, cc.vocab_n, B, grid, st);
        kern::argmax_softcap(cc.logits, B, cc.vocab_n, cc.vocab_off, hp.softcap, cc.d_argmax_id, cc.d_argmax_v, st);
        kern::argmax_exchange(p2p, cc.d_argmax_id, cc.d_argmax_v, B, cc.d_final_id, st);
    }

    // ---- the assistant's chain of nd greedy drafts into d_tokens[1..nd] (d_tokens[0] = pending at *d_pos) ----
    void enqueue_drafts(int32_t c, int32_t nd) {
        card_ctx &              cc   = cards[static_cast<size_t>(c)];
        const assistant_weights & aw = cc.asst;
        void *                  st   = cc.stream;
        const p2p_card *        p2p  = p2p_of(cc);
        const int32_t           D    = hp.n_embd;
        const int32_t           Da   = ahp.n_embd;
        const uint32_t *        grid = cc.grid_iq3s;

        // h: the target's post-output_norm row that predicted pending
        kern::copy_row(cc.a_eh + D, cc.h_out, cc.d_hrow, D, D, st);
        for (int32_t j = 0; j < nd; ++j) {
            // x = target_embd(token) * sqrt(D), completed over the cards' vocab rows
            kern::embed_rows(cc.tok_embd, cc.vocab_off, cc.d_tokens + j, 1, emb_scale, cc.a_eh, D, grid, st);
            {
                kern::reduce_args r;
                r.D        = D;
                r.in0      = cc.a_eh;
                r.x        = cc.a_eh;
                r.residual = false;
                r.eps      = ahp.rms_eps;
                kern::fused_reduce(p2p, r, 1, st);
            }
            kern::quantize_q8(cc.a_eh, 2 * D, cc.a_q8, 1, 2 * D, st);
            kern::gemv(aw.pre_proj, cc.a_eh, 2 * D, cc.a_q8, 2 * D / 32, cc.a_x, Da, 1, grid, st);
            {
                // the first layer's attn_norm, locally (a_x is replicated)
                kern::reduce_args r;
                r.D          = Da;
                r.in0        = cc.a_x;
                r.x          = cc.a_x;
                r.residual   = false;
                r.eps        = ahp.rms_eps;
                r.n_out      = 1;
                r.out_w[0]   = aw.layers[0].attn_norm;
                r.out_f32[0] = cc.a_xn;
                r.out_q8[0]  = cc.a_q8;
                kern::fused_reduce(nullptr, r, 1, st);
            }
            for (int32_t il = 0; il < ahp.n_layer; ++il) {
                const alayer_weights & lw = aw.layers[static_cast<size_t>(il)];
                const int32_t          hd = lw.hd;
                const int32_t          qr = lw.n_q * hd;
                const size_t           ks = static_cast<size_t>(lw.kv_src);
                kern::gemv(lw.wq, cc.a_xn, Da, cc.a_q8, Da / 32, cc.a_q, qr, 1, grid, st);
                kern::prep_args pa;
                pa.qkv        = cc.a_q;
                pa.ld         = qr;
                pa.n_q        = lw.n_q;
                pa.n_kv       = lw.n_kv;
                pa.hd         = hd;
                pa.n_rot      = ahp.n_rot(il);
                pa.freq_base  = ahp.fbase(il);
                pa.rope_freqs = lw.rope_freqs;
                pa.q_norm     = lw.q_norm;
                pa.eps        = ahp.rms_eps;
                pa.q_out      = cc.a_qr;
                pa.d_pos      = cc.d_pos;
                pa.same_pos   = true;
                kern::qkv_prep(pa, 1, st);
                kern::attn_args aa;
                aa.q        = cc.a_qr;
                aa.ldq      = qr;
                aa.kc       = cc.k_cache[ks];
                aa.vc       = cc.v_cache[ks];
                aa.cells    = cc.kv_cells[ks];
                aa.ring     = cc.kv_ring[ks];
                aa.n_q      = lw.n_q;
                aa.n_kv     = lw.n_kv;
                aa.hd       = hd;
                aa.d_pos    = cc.d_pos;
                aa.same_pos = true;
                aa.excl     = 1; // the target's committed cells only: keys < pending's position
                aa.n_swa    = lw.is_swa ? hp.n_swa : 0;
                aa.scale    = 1.0f;
                kern::attention_decode(aa, 1, lw.is_swa ? k_attn_splits_swa : k_attn_splits_glob, cc.attn_part, cc.a_o,
                                       cc.a_q8, st);
                kern::gemv(lw.wo, cc.a_o, qr, cc.a_q8, qr / 32, cc.a_part, Da, 1, grid, st);
                {
                    kern::reduce_args r;
                    r.D          = Da;
                    r.in0        = cc.a_part;
                    r.seg_w[0]   = lw.post_attn_norm;
                    r.x          = cc.a_x;
                    r.eps        = ahp.rms_eps;
                    r.n_out      = 1;
                    r.out_w[0]   = lw.ffn_norm;
                    r.out_f32[0] = cc.a_xn;
                    r.out_q8[0]  = cc.a_q8;
                    kern::fused_reduce(p2p, r, 1, st);
                }
                kern::gemv_geglu(lw.ffn_gate, lw.ffn_up, cc.a_xn, Da, cc.a_q8, Da / 32, cc.a_ff, lw.n_ff, cc.gu, 1, grid,
                                 st);
                kern::quantize_q8(cc.a_ff, lw.n_ff, cc.a_q8, 1, lw.n_ff, st);
                kern::gemv(lw.ffn_down, cc.a_ff, lw.n_ff, cc.a_q8, lw.n_ff / 32, cc.a_part, Da, 1, grid, st);
                {
                    kern::reduce_args r;
                    r.D         = Da;
                    r.in0       = cc.a_part;
                    r.sum_w     = lw.post_ffw_norm;
                    r.x         = cc.a_x;
                    r.out_scale = lw.out_scale;
                    r.eps       = ahp.rms_eps;
                    r.n_out     = 1;
                    const bool last = il + 1 == ahp.n_layer;
                    r.out_w[0]   = last ? aw.output_norm : aw.layers[static_cast<size_t>(il + 1)].attn_norm;
                    r.out_f32[0] = cc.a_xn;
                    r.out_q8[0]  = cc.a_q8;
                    kern::fused_reduce(p2p, r, 1, st);
                }
            }
            // the draft token (its own tied head, vocab rows split), then h for the next draft = post_proj(normed)
            kern::gemv(aw.lm_head, cc.a_xn, Da, cc.a_q8, Da / 32, cc.a_logits, cc.vocab_n, 1, grid, st);
            kern::argmax_softcap(cc.a_logits, 1, cc.vocab_n, cc.vocab_off, 0.0f, cc.d_argmax_id, cc.d_argmax_v, st);
            kern::argmax_exchange(p2p, cc.d_argmax_id, cc.d_argmax_v, 1, cc.d_tokens + j + 1, st);
            if (j + 1 < nd) {
                kern::gemv(aw.post_proj, cc.a_xn, Da, cc.a_q8, Da / 32, cc.a_eh + D, D, 1, grid, st);
            }
        }
    }

    void enqueue_spec(int32_t c, int32_t nd) {
        enqueue_drafts(c, nd);
        enqueue_target(c, nd + 1);
    }

    bool capture(int32_t c, const std::function<void()> & body, void *& exec, std::string & err) {
        card_ctx &         cc = cards[static_cast<size_t>(c)];
        const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
        cudaError_t        e  = cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed);
        if (e != cudaSuccess) {
            err = std::string("begin capture: ") + cudaGetErrorString(e);
            return false;
        }
        body();
        cudaGraph_t g = nullptr;
        e             = cudaStreamEndCapture(st, &g);
        if (e != cudaSuccess || g == nullptr) {
            err = std::string("end capture: ") + cudaGetErrorString(e);
            return false;
        }
        cudaGraphExec_t ge = nullptr;
        e                  = cudaGraphInstantiate(&ge, g, 0);
        (void) cudaGraphDestroy(g);
        if (e != cudaSuccess) {
            err = std::string("instantiate: ") + cudaGetErrorString(e);
            return false;
        }
        exec = ge;
        return true;
    }

    bool capture_graphs(std::string & err) {
        std::vector<std::string> errs(cards.size());
        std::vector<char>        ok(cards.size(), 1);
        pool.run([&](int32_t c) {
            card_ctx & cc = cards[static_cast<size_t>(c)];
            (void) cudaSetDevice(cc.device);
            // rows past 1 + spec_d only verify lookup bursts (eager launches stand in for a missing graph)
            const int32_t b_cap = lookup_n > 0 ? k_max_b : std::min(k_max_b, spec_d + 1);
            for (int32_t B = 1; B <= b_cap && ok[static_cast<size_t>(c)]; ++B) {
                if (!capture(c, [&]() { enqueue_target(c, B); }, cc.graph_target[B], errs[static_cast<size_t>(c)])) {
                    ok[static_cast<size_t>(c)] = 0;
                }
            }
            // the chained drafts + verify: one graph a depth the step can ask for (spec_d only, or the adaptive range
            // [adapt.lo, adapt.hi]; at most k_max_spec_d graphs a card, the verify graphs above are shared)
            const int32_t d_lo = adapt.on ? adapt.lo : spec_d;
            const int32_t d_hi = adapt.on ? adapt.hi : spec_d;
            for (int32_t d = d_lo; d <= d_hi && d >= 1 && ok[static_cast<size_t>(c)] && use_asst; ++d) {
                if (!capture(c, [&]() { enqueue_spec(c, d); }, cc.graph_spec[d], errs[static_cast<size_t>(c)])) {
                    ok[static_cast<size_t>(c)] = 0;
                }
            }
            (void) cudaGetLastError();
        });
        for (size_t c = 0; c < cards.size(); ++c) {
            if (!ok[c]) {
                err = errs[c];
                return false;
            }
        }
        return true;
    }

    // ---- one decode step on both cards: rows tok[0..B) at pos; nd > 0: the assistant drafts rows 1..nd ----
    // after it: final[b] = the target's argmax of row b (both cards agree), drafts[j] = d_tokens[j + 1]
    void run_step(const int32_t * tok, int32_t B, int32_t nd, int32_t * final_ids, int32_t * drafts) {
        pool.run([&](int32_t c) {
            card_ctx &         cc = cards[static_cast<size_t>(c)];
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void) cudaSetDevice(cc.device);
            std::memcpy(cc.h_tokens, tok, static_cast<size_t>(nd > 0 ? 1 : B) * sizeof(int32_t));
            cc.h_meta[0] = pos;
            cc.h_meta[1] = hrow;
            (void) cudaMemcpyAsync(cc.d_tokens, cc.h_tokens, static_cast<size_t>(nd > 0 ? 1 : B) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st);
            (void) cudaMemcpyAsync(cc.d_pos, cc.h_meta, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            (void) cudaMemcpyAsync(cc.d_hrow, cc.h_meta + 1, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            if (nd > 0) {
                if (use_graph && nd <= k_max_spec_d && cc.graph_spec[nd] != nullptr) {
                    (void) cudaGraphLaunch(static_cast<cudaGraphExec_t>(cc.graph_spec[nd]), st);
                } else {
                    enqueue_spec(c, nd);
                }
                (void) cudaMemcpyAsync(cc.h_drafts, cc.d_tokens + 1, static_cast<size_t>(nd) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, st);
            } else if (use_graph && cc.graph_target[B] != nullptr) {
                (void) cudaGraphLaunch(static_cast<cudaGraphExec_t>(cc.graph_target[B]), st);
            } else {
                enqueue_target(c, B);
            }
            (void) cudaMemcpyAsync(cc.h_argmax_id, cc.d_final_id, static_cast<size_t>(B) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, st);
            const cudaError_t se = cudaStreamSynchronize(st);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "FNFL gemma4: card %d run_step sync error: %s\n", c, cudaGetErrorString(se));
            }
        });
        std::memcpy(final_ids, cards[0].h_argmax_id, static_cast<size_t>(B) * sizeof(int32_t));
        if (nd > 0) {
            std::memcpy(drafts, cards[0].h_drafts, static_cast<size_t>(nd) * sizeof(int32_t));
        }
    }

    // the soft-capped logits of decode row b (temperature > 0)
    void gather_logits_row(int32_t b, std::vector<float> & out) {
        out.resize(static_cast<size_t>(hp.n_vocab));
        for (const card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpy(out.data() + cc.vocab_off, cc.logits + static_cast<size_t>(b) * cc.vocab_n,
                              static_cast<size_t>(cc.vocab_n) * sizeof(float), cudaMemcpyDeviceToHost);
        }
    }

    void note_written(int32_t hi) {
        if (has_ring) {
            ring_lo = std::max(ring_lo, hi - lr.swa_cells);
        }
    }

    // the SWA rings still hold every key a query at position n needs
    bool ring_keeps(int32_t n) const {
        return !has_ring || n <= 0 || std::max(0, n - hp.n_swa + 1) >= ring_lo;
    }

    // ---- one prefill chunk: tokens tok[0..T) at positions start.. ; last: the head on row T - 1 ----
    void run_prefill_chunk(const int32_t * tok, int32_t T, int32_t start, bool last) {
        pool.run([&](int32_t c) {
            card_ctx &         cc   = cards[static_cast<size_t>(c)];
            void *             st   = cc.stream;
            const cudaStream_t cst  = static_cast<cudaStream_t>(st);
            const p2p_card *   p2p  = p2p_of(cc);
            const int32_t      D    = hp.n_embd;
            const uint32_t *   grid = cc.grid_iq3s;
            const int32_t      top_k = hp.n_expert_used;
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpyAsync(cc.d_tok_pf, tok, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   cst);
            kern::embed_rows(cc.tok_embd, cc.vocab_off, cc.d_tok_pf, T, emb_scale, cc.part_a, D, grid, st);
            {
                kern::reduce_args r;
                r.D          = D;
                r.in0        = cc.part_a;
                r.x          = cc.x;
                r.residual   = false;
                r.eps        = hp.rms_eps;
                r.n_out      = 1;
                r.out_w[0]   = cc.layers[0].attn_norm;
                r.out_f32[0] = cc.xn_a;
                kern::fused_reduce(p2p, r, T, st);
            }
            for (int32_t il = 0; il < hp.n_layer; ++il) {
                const layer_weights & lw = cc.layers[static_cast<size_t>(il)];
                const int32_t         hd = lw.hd;
                const int32_t         qr = lw.n_q * hd, kr = lw.n_kv * hd;
                const int32_t         ld = qr + kr * (lw.has_v ? 2 : 1);
                if (lw.qkv_merged) {
                    kern::gemm_prefill(cc.blas, lw.wqkv, cc.xn_a, D, cc.qkv, ld, T, cc.w_f16, cc.a_f16, cc.a_scale, grid,
                                       st);
                } else {
                    kern::gemm_prefill(cc.blas, lw.wq, cc.xn_a, D, cc.qkv, ld, T, cc.w_f16, cc.a_f16, cc.a_scale, grid, st);
                    kern::gemm_prefill(cc.blas, lw.wk, cc.xn_a, D, cc.qkv + qr, ld, T, cc.w_f16, cc.a_f16, cc.a_scale,
                                       grid, st);
                    if (lw.has_v) {
                        kern::gemm_prefill(cc.blas, lw.wv, cc.xn_a, D, cc.qkv + qr + kr, ld, T, cc.w_f16, cc.a_f16,
                                           cc.a_scale, grid, st);
                    }
                }
                kern::prep_args pa;
                pa.qkv        = cc.qkv;
                pa.ld         = ld;
                pa.k_off      = qr;
                pa.v_off      = lw.has_v ? qr + kr : -1;
                pa.n_q        = lw.n_q;
                pa.n_kv       = lw.n_kv;
                pa.hd         = hd;
                pa.n_rot      = hp.n_rot(il);
                pa.freq_base  = hp.fbase(il);
                pa.rope_freqs = lw.rope_freqs;
                pa.q_norm     = lw.q_norm;
                pa.k_norm     = lw.k_norm;
                pa.eps        = hp.rms_eps;
                pa.q_out      = cc.q_rope;
                pa.kc         = cc.k_cache[static_cast<size_t>(il)];
                pa.vc         = cc.v_cache[static_cast<size_t>(il)];
                pa.cells      = cc.kv_cells[static_cast<size_t>(il)];
                pa.ring       = cc.kv_ring[static_cast<size_t>(il)];
                pa.host_pos   = start;
                kern::qkv_prep(pa, T, st);
                kern::attn_args aa;
                aa.q        = cc.q_rope;
                aa.ldq      = qr;
                aa.kc       = pa.kc;
                aa.vc       = pa.vc;
                aa.cells    = pa.cells;
                aa.ring     = pa.ring;
                aa.n_q      = lw.n_q;
                aa.n_kv     = lw.n_kv;
                aa.hd       = hd;
                aa.host_pos = start;
                aa.n_swa    = lw.is_swa ? hp.n_swa : 0;
                aa.scale    = 1.0f;
                kern::attention_prefill(aa, T, cc.attn_o, qr, st);
                kern::gemm_prefill(cc.blas, lw.wo, cc.attn_o, qr, cc.part_a, D, T, cc.w_f16, cc.a_f16, cc.a_scale, grid,
                                   st);
                const int32_t moe_blas_min = g4_moe_blas_min(cc.device);
                const bool    use_moe_blas = lw.is_moe && moe_blas_min > 0 && T >= 64 && cc.ev_route != nullptr;
                {
                    kern::reduce_args r;
                    r.D          = D;
                    r.in0        = cc.part_a;
                    r.seg_w[0]   = lw.post_attn_norm;
                    r.x          = cc.x;
                    r.eps        = hp.rms_eps;
                    r.n_out      = 1;
                    r.out_w[0]   = lw.ffn_norm;
                    r.out_f32[0] = cc.xn_m;
                    if (lw.is_moe) {
                        r.n_out      = 3;
                        r.out_w[1]   = lw.pre_ffw_norm_2;
                        r.out_f32[1] = use_moe_blas ? cc.xn_a : nullptr;
                        r.out_q8[1]  = cc.q8_e;
                        r.out_w[2]   = lw.gate_inp_s;
                        r.out_mul[2] = 1.0f / std::sqrt(static_cast<float>(D));
                        r.out_f32[2] = cc.r_in;
                    }
                    kern::fused_reduce(p2p, r, T, st);
                }
                const int32_t mt = lw.is_moe
                                       ? std::min(cc.max_tiles, std::min(T * top_k, T * top_k / k_moe_tb + cc.exp_n + 1))
                                       : 0;
                if (use_moe_blas) {
                    // Launch router + grouped routing + D2H counts before the shared MLP so the D2H transfer
                    // completes while the GPU executes the shared MLP (zero stream stall on event sync below).
                    kern::gemm_f32(cc.blas, lw.gate_inp, cc.r_in, cc.rlogits, T, st);
                    kern::moe_route_grouped(cc.rlogits, T, hp.n_expert, top_k, lw.down_exps_s, cc.exp_off, cc.exp_n,
                                            k_moe_tb, mt, moe_blas_min, cc.sel_e, cc.sel_w, cc.tiles, cc.tiles_n,
                                            cc.moe_exp_cnt, cc.moe_exp_off, cc.moe_grp_tok, cc.moe_grp_slot, st);
                    (void) cudaMemcpyAsync(cc.h_moe_cnt, cc.moe_exp_cnt,
                                           static_cast<size_t>(cc.exp_n + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                           cst);
                    (void) cudaMemcpyAsync(cc.h_moe_off, cc.moe_exp_off, static_cast<size_t>(cc.exp_n) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, cst);
                    (void) cudaEventRecord(static_cast<cudaEvent_t>(cc.ev_route), cst);
                }
                const int32_t n = lw.n_ff;
                kern::gemm_prefill(cc.blas, lw.ffn_gate, cc.xn_m, D, cc.gu, 2 * n, T, cc.w_f16, cc.a_f16, cc.a_scale,
                                   grid, st);
                kern::gemm_prefill(cc.blas, lw.ffn_up, cc.xn_m, D, cc.gu + n, 2 * n, T, cc.w_f16, cc.a_f16, cc.a_scale,
                                   grid, st);
                kern::geglu_rows(cc.gu, n, cc.mlp_h, T, st);
                kern::gemm_prefill(cc.blas, lw.ffn_down, cc.mlp_h, n, cc.part_f, D, T, cc.w_f16, cc.a_f16, cc.a_scale,
                                   grid, st);
                if (lw.is_moe) {
                    if (use_moe_blas) {
                        (void) cudaEventSynchronize(static_cast<cudaEvent_t>(cc.ev_route));
                        const int32_t cold_tiles = cc.h_moe_cnt[cc.exp_n];
                        if (cold_tiles > 0) {
                            kern::moe_gate_up(lw.exp_gu, cc.tiles, cc.tiles_n, cold_tiles, k_moe_tb, cc.q8_e, D / 32,
                                              cc.moe_hq, grid, st);
                            kern::moe_down_run(lw.exp_down, cc.tiles, cc.tiles_n, cold_tiles, k_moe_tb, cc.moe_hq,
                                               cc.sel_w, cc.moe_y, grid, st);
                        }
                        for (int32_t el = 0; el < cc.exp_n; ++el) {
                            const int32_t cnt = cc.h_moe_cnt[el];
                            if (cnt >= moe_blas_min) {
                                const int32_t off = cc.h_moe_off[el];
                                kern::moe_prefill_expert_blas(cc.blas, lw.exp_gu, lw.exp_down, el, cnt, cc.xn_a,
                                                              cc.moe_grp_tok + off, cc.moe_grp_slot + off, cc.sel_w,
                                                              cc.moe_y, cc.w_f16, cc.a_f16, cc.a_scale, cc.gu, cc.qkv,
                                                              grid, st);
                            }
                        }
                    } else {
                        kern::gemm_f32(cc.blas, lw.gate_inp, cc.r_in, cc.rlogits, T, st);
                        kern::moe_route(cc.rlogits, T, hp.n_expert, top_k, lw.down_exps_s, cc.exp_off, cc.exp_n,
                                        k_moe_tb, mt, cc.sel_e, cc.sel_w, cc.tiles, cc.tiles_n, st);
                        kern::moe_gate_up(lw.exp_gu, cc.tiles, cc.tiles_n, mt, k_moe_tb, cc.q8_e, D / 32, cc.moe_hq,
                                          grid, st);
                        kern::moe_down_run(lw.exp_down, cc.tiles, cc.tiles_n, mt, k_moe_tb, cc.moe_hq, cc.sel_w,
                                           cc.moe_y, grid, st);
                    }
                }
                {
                    kern::reduce_args r;
                    r.D         = D;
                    r.nseg      = lw.is_moe ? 2 : 1;
                    r.in0       = cc.part_f;
                    r.moe_y     = lw.is_moe ? cc.moe_y : nullptr;
                    r.sel_e     = cc.sel_e;
                    r.top_k     = top_k;
                    r.e0        = cc.exp_off;
                    r.e_n       = cc.exp_n;
                    r.seg_w[0]  = lw.is_moe ? lw.post_ffw_norm_1 : nullptr;
                    r.seg_w[1]  = lw.post_ffw_norm_2;
                    r.sum_w     = lw.post_ffw_norm;
                    r.x         = cc.x;
                    r.out_scale = lw.out_scale;
                    r.eps       = hp.rms_eps;
                    r.n_out     = 1;
                    const bool lastl = il + 1 == hp.n_layer;
                    r.out_w[0]   = lastl ? cc.output_norm : cc.layers[static_cast<size_t>(il + 1)].attn_norm;
                    r.out_f32[0] = lastl ? cc.h_out : cc.xn_a;
                    r.out_q8[0]  = lastl ? cc.q8_h : nullptr;
                    kern::fused_reduce(p2p, r, T, st);
                }
            }
            if (last) {
                const size_t row = static_cast<size_t>(T - 1);
                kern::gemv(cc.lm_head, cc.h_out + row * static_cast<size_t>(D), D, cc.q8_h + row * q8a_row_bytes(D),
                           D / 32, cc.logits, cc.vocab_n, 1, grid, st);
                kern::argmax_softcap(cc.logits, 1, cc.vocab_n, cc.vocab_off, hp.softcap, cc.d_argmax_id, cc.d_argmax_v,
                                     st);
                kern::argmax_exchange(p2p, cc.d_argmax_id, cc.d_argmax_v, 1, cc.d_final_id, st);
                (void) cudaMemcpyAsync(cc.h_argmax_id, cc.d_final_id, sizeof(int32_t), cudaMemcpyDeviceToHost, cst);
            }
            const cudaError_t se = cudaStreamSynchronize(cst);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "FNFL gemma4: card %d prefill sync error: %s\n", c, cudaGetErrorString(se));
            }
        });
    }

    // the history the slot answers for: the KV's tokens, and pending once it was returned
    // (tokens is longer than pos only after a truncate that dropped the KV: the kept tokens, read again next)
    std::vector<int32_t> history() const {
        std::vector<int32_t> h = tokens;
        if (static_cast<int32_t>(tokens.size()) == pos && !bootstrap && pending >= 0) {
            h.push_back(pending);
        }
        return h;
    }

    // a prefill's plan: the whole prompt and where the KV work starts (the slot's state adjusted to it)
    fnfl_status plan_prefill(const int32_t * tok, int32_t n_tokens, int32_t n_reuse, std::vector<int32_t> & full,
                             int32_t & from, bool & no_ctx) {
        no_ctx                         = false;
        const std::vector<int32_t> his = history();
        if (n_reuse < 0 || n_reuse > static_cast<int32_t>(his.size())) {
            n_reuse = 0;
        }
        full.assign(his.begin(), his.begin() + n_reuse);
        if (n_tokens > 0) {
            full.insert(full.end(), tok, tok + n_tokens);
        }
        const int32_t total = static_cast<int32_t>(full.size());
        if (total <= 0) {
            last_err = "gemma4: empty prompt";
            return FNFL_BAD_REQUEST;
        }
        if (total >= n_ctx) {
            last_err = "gemma4: the prompt (" + std::to_string(total) + " tokens) does not fit the context (" +
                       std::to_string(n_ctx) + ")";
            no_ctx   = true;
            return FNFL_BAD_REQUEST;
        }
        from = std::min({n_reuse, pos, total - 1}); // at least the last token runs (its logits and h)
        if (!ring_keeps(from)) {
            from = 0;
        }
        if (from == 0) {
            ring_lo = 0;
        }
        pos       = from;
        pending   = -1;
        bootstrap = false;
        tokens.assign(full.begin(), full.begin() + from);
        look_full = false;
        adapt.reset();
        return FNFL_OK;
    }

    void run_chunk_at(const std::vector<int32_t> & full, int32_t done, int32_t T, bool last) {
        run_prefill_chunk(full.data() + done, T, done, last);
        last_rows = T;
        note_written(done + T);
        pos = done + T;
        tokens.assign(full.begin(), full.begin() + pos);
    }

    void finish_prefill() {
        hrow = last_rows - 1; // the last chunk's last row predicted pending
        if (samp.temperature <= 0.0f && !fn::runtime::host_penalties_active(samp)) {
            pending = cards[0].h_argmax_id[0];
        } else {
            std::vector<float> lg;
            gather_logits_row(0, lg);
            fn::runtime::host_apply_penalties(lg.data(), hp.n_vocab, samp, tokens);
            pending = sample_from_logits(lg.data(), hp.n_vocab, samp, rng);
        }
        bootstrap        = true;
        const int32_t room = n_ctx - pos;
        budget           = samp.max_tokens >= 0 ? std::min(samp.max_tokens, room) : room;
    }

    void reset_state() {
        tokens.clear();
        pos       = 0;
        pending   = -1;
        bootstrap = false;
        hrow      = 0;
        ring_lo   = 0;
        budget    = 0;
        look_full = false;
        rj        = read_state{};
        adapt.reset();
    }

    // the state blob's layout: the header, then card by card, layer by layer, K then V, head by head, the rows of
    // positions [0, pos) (global layers) or [lo, pos) (SWA rings: lo = max(0, pos - n_swa + 1), the oldest key a
    // query at pos or later reads), FP16
    int32_t swa_lo() const {
        return std::max(0, pos - hp.n_swa + 1);
    }

    int32_t blob_lo(int32_t il) const {
        return cards[0].kv_ring[static_cast<size_t>(il)] ? swa_lo() : 0;
    }

    int64_t blob_bytes() const {
        int64_t n = static_cast<int64_t>(sizeof(blob_header));
        for (const card_ctx & cc : cards) {
            for (int32_t il = 0; il < hp.n_layer; ++il) {
                const int64_t rows = pos - blob_lo(il);
                n += 2 * rows * cc.kv_nkv[static_cast<size_t>(il)] * cc.kv_hd[static_cast<size_t>(il)] * 2;
            }
        }
        return n;
    }

    // copies the rows [lo, hi) of every head of one layer's K or V cache between the device and dst/src
    static bool copy_rows(const card_ctx & cc, int32_t il, bool v, int32_t lo, int32_t hi, uint8_t * host,
                          bool to_host) {
        const size_t il_s  = static_cast<size_t>(il);
        uint16_t *   base  = v ? cc.v_cache[il_s] : cc.k_cache[il_s];
        const int32_t cells = cc.kv_cells[il_s];
        const size_t  rb    = static_cast<size_t>(cc.kv_hd[il_s]) * 2;
        const bool    ring  = cc.kv_ring[il_s];
        size_t        off   = 0;
        for (int32_t h = 0; h < cc.kv_nkv[il_s]; ++h) {
            int32_t p = lo;
            while (p < hi) {
                const int32_t cell = ring ? p % cells : p;
                const int32_t run  = std::min(hi - p, cells - cell);
                uint8_t *     dev  = reinterpret_cast<uint8_t *>(base) + (static_cast<size_t>(h) * cells + cell) * rb;
                const size_t  len  = static_cast<size_t>(run) * rb;
                const cudaError_t e = to_host ? cudaMemcpy(host + off, dev, len, cudaMemcpyDeviceToHost)
                                              : cudaMemcpy(dev, host + off, len, cudaMemcpyHostToDevice);
                if (e != cudaSuccess) {
                    return false;
                }
                off += len;
                p += run;
            }
        }
        return true;
    }

    void print_profile() const {
        if (!prof || st_steps == 0) {
            return;
        }
        const double s = static_cast<double>(st_steps);
        std::fprintf(stderr,
                     "FNFL gemma4 PROFILE: steps=%lld tokens=%lld (%.2f tok/step) | MTP %lld/%lld (%.1f%%) | lookup "
                     "%lld/%lld (long bursts %lld, %lld accepted) | avg ms/step: gpu=%.2f host=%.2f\n",
                     static_cast<long long>(st_steps), static_cast<long long>(st_tokens),
                     static_cast<double>(st_tokens) / s, static_cast<long long>(st_draft_acc),
                     static_cast<long long>(st_draft_prop),
                     st_draft_prop > 0 ? 100.0 * static_cast<double>(st_draft_acc) / static_cast<double>(st_draft_prop)
                                       : 0.0,
                     static_cast<long long>(st_look_acc), static_cast<long long>(st_look_prop),
                     static_cast<long long>(st_look_long), static_cast<long long>(st_look_long_acc), pr_gpu_ms / s,
                     pr_host_ms / s);
        if (adapt.on) {
            int64_t n = 0, sum = 0;
            char    hist[160];
            int     off = 0;
            for (int32_t j = 1; j < adapt_depth::k_n; ++j) {
                n += adapt.hist[j];
                sum += adapt.hist[j] * j;
                if (adapt.hist[j] > 0 && off < static_cast<int>(sizeof(hist)) - 24) {
                    off += std::snprintf(hist + off, sizeof(hist) - static_cast<size_t>(off), " d%d=%lld", j,
                                         static_cast<long long>(adapt.hist[j]));
                }
            }
            hist[off] = '\0';
            std::fprintf(stderr,
                         "FNFL gemma4 PROFILE: adaptive d [%d..%d]: avg d=%.2f over %lld MTP steps (%s ) | now d=%d | "
                         "ups=%lld downs=%lld\n",
                         adapt.lo, adapt.hi, n > 0 ? static_cast<double>(sum) / static_cast<double>(n) : 0.0,
                         static_cast<long long>(n), off > 0 ? hist : " -", adapt.d, static_cast<long long>(adapt.ups),
                         static_cast<long long>(adapt.downs));
        }
    }

    // the n-gram lookup drafter (--fnfl-lookup N): the latest earlier match of the last N tokens; ctx (optional): how
    // many tokens before the match also agree (up to k_lookup_ctx_max), the evidence for a long burst
    static constexpr int32_t k_lookup_ctx_max = 32;
    int32_t try_lookup(int32_t cur, int32_t max_d, int32_t * out, int32_t * ctx = nullptr) const {
        if (ctx != nullptr) {
            *ctx = 0;
        }
        if (lookup_n <= 0 || max_d <= 0) {
            return 0;
        }
        const int32_t len  = static_cast<int32_t>(tokens.size());
        const int32_t tail = lookup_n - 1;
        if (len < lookup_n) {
            return 0;
        }
        for (int32_t i = len - lookup_n; i >= 0; --i) {
            bool m = tokens[static_cast<size_t>(i + tail)] == cur;
            for (int32_t j = 0; m && j < tail; ++j) {
                m = tokens[static_cast<size_t>(i + j)] == tokens[static_cast<size_t>(len - tail + j)];
            }
            if (m) {
                int32_t got = 0;
                for (int32_t k = 0; k < max_d && i + lookup_n + k < len; ++k) {
                    out[got++] = tokens[static_cast<size_t>(i + lookup_n + k)];
                }
                if (got > 0) {
                    if (ctx != nullptr) {
                        int32_t c = 0;
                        while (c < k_lookup_ctx_max && i - 1 - c >= 0 &&
                               tokens[static_cast<size_t>(i - 1 - c)] == tokens[static_cast<size_t>(len - tail - 1 - c)]) {
                            ++c;
                        }
                        *ctx = c;
                    }
                    return got;
                }
            }
        }
        return 0;
    }
};

engine::engine() : p_(std::make_unique<impl>()) {}

engine::~engine() {
    if (!p_) {
        return;
    }
    p_->pool.shutdown();
    for (auto & c : p_->cards) {
        free_card(c);
    }
}

bool engine::load(const fnfl_load_params & params, fnfl_model_meta & meta, std::string & err) {
    const auto t0        = clk::now();
    int        dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        err = "gemma4: no GPU";
        return false;
    }
    if (params.n_parallel != 1) {
        err = "gemma4: one slot only (-np 1)";
        return false;
    }
    int32_t devices[2] = {0, 1};
    int32_t n_cards    = 2;
    if (params.config.single_card >= 0) {
        if (params.config.single_card >= dev_count) {
            err = "gemma4: --fnfl-single-card " + std::to_string(params.config.single_card) + " is not a device";
            return false;
        }
        devices[0] = params.config.single_card;
        n_cards    = 1;
    } else if (dev_count < 2) {
        n_cards = 1;
    }
    impl & p    = *p_;
    p.n_cards   = n_cards;
    p.spec_d    = std::max(0, std::min(k_max_spec_d, params.config.spec_d));
    p.lookup_n  = params.config.lookup > 0 ? params.config.lookup : 0;
    if (const char * lm = std::getenv("FNFL_G4_LOOKUP_MAX")) {
        p.look_max = std::max(1, std::min(k_max_b - 1, std::atoi(lm)));
    }
    p.eog_ids   = params.eog_ids;
    for (int32_t e : params.config.test_eog) {
        p.eog_ids.push_back(e);
    }
    p.use_graph = true;
    for (const auto & kv : params.config.settings) {
        if (kv.first == "expert-executor" && kv.second == "eager") {
            p.use_graph = false;
        }
    }
    if (const char * g = std::getenv("FNFL_G4_GRAPHS")) {
        p.use_graph = std::atoi(g) != 0;
    }
    int32_t slack = 2048;
    if (const char * s = std::getenv("FNFL_G4_SWA_SLACK")) {
        slack = std::max(0, std::atoi(s));
    }
    p.samp.temperature = params.temperature;
    p.samp.top_k       = params.top_k;
    p.samp.top_p           = params.top_p;
    p.samp.min_p           = params.min_p;
    p.samp.penalty_last_n  = params.penalty_last_n;
    p.samp.penalty_repeat  = params.penalty_repeat;
    p.samp.penalty_freq    = params.penalty_freq;
    p.samp.penalty_present = params.penalty_present;

    const std::string asst_path = p.spec_d > 0 ? params.draft_path : std::string();
    if (!load_weights(params.model_path, asst_path, n_cards, devices, params.n_ctx, slack, p.hp, p.ahp, p.cards,
                      p.lr, err, &params.lora_adapters)) {
        for (auto & c : p.cards) {
            free_card(c);
        }
        p.cards.clear();
        return false;
    }
    p.n_ctx     = p.lr.n_ctx;
    p.has_ring  = p.lr.swa_cells < p.n_ctx;
    p.use_asst  = p.ahp.present;
    p.emb_scale = std::sqrt(static_cast<float>(p.hp.n_embd));
    p.pool.init(n_cards, devices);
    // the adaptive MTP depth: --fnfl-adaptive-d 1 or FNFL_G4_ADAPTIVE_D=1 adapts within [1, spec_d] from spec_d (the
    // assistant needed); FNFL_G4_ADAPTIVE_D=0 forces it off
    {
        const int32_t env_ad = env_switch("FNFL_G4_ADAPTIVE_D");
        if (p.use_asst && p.spec_d > 1 && (env_ad == 1 || (env_ad < 0 && params.config.adaptive_d))) {
            p.adapt.arm(1, p.spec_d, p.spec_d);
        }
    }

    if (p.use_graph) {
        std::string gerr;
        if (!p.capture_graphs(gerr)) {
            std::fprintf(stderr, "FNFL gemma4: graph capture failed (%s); eager launches\n", gerr.c_str());
            p.use_graph = false;
        }
    }

    fnfl_gguf_meta gm;
    std::string    merr;
    meta = fnfl_model_meta();
    if (fnfl_gguf_read_meta(params.model_path, gm, merr)) {
        meta.arch                   = gm.arch;
        meta.name                   = gm.name;
        meta.chat_template          = gm.chat_template;
        meta.chat_template_tool_use = gm.chat_template_tool_use;
        meta.format_name            = gm.format_name;
    } else {
        meta.arch = "gemma4";
    }
    meta.n_ctx_train = p.hp.n_ctx_train;
    meta.n_embd      = p.hp.n_embd;
    meta.n_params    = p.lr.total_params;
    meta.size        = p.lr.file_bytes;
    meta.n_ctx_slot  = p.n_ctx;
    meta.n_slots     = 1;

    size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
    (void) cudaSetDevice(devices[0]);
    (void) cudaMemGetInfo(&free0, &tot0);
    if (n_cards == 2) {
        (void) cudaSetDevice(devices[1]);
        (void) cudaMemGetInfo(&free1, &tot1);
    }
    int32_t n_moe = 0, n_glob = 0;
    for (int32_t il = 0; il < p.hp.n_layer; ++il) {
        n_moe += p.cards[0].layers[static_cast<size_t>(il)].is_moe ? 1 : 0;
        n_glob += p.hp.is_swa[il] ? 0 : 1;
    }
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    std::fprintf(stderr,
                 "FNFL gemma4: loaded %dL (D=%d, %d global + %d SWA [window %d, ring %d cells], %d MoE layers %d x top-%d,"
                 " softcap %.1f) on %d GPU(s) in %.2f s | ctx %d | weights %.2f GiB/card | free %.2f%s GiB | "
                 "assistant %s (%dL, D=%d) spec_d=%d%s lookup=%d (bursts <= %d) graphs=%s\n",
                 p.hp.n_layer, p.hp.n_embd, n_glob, p.hp.n_layer - n_glob, p.hp.n_swa, p.lr.swa_cells, n_moe,
                 p.hp.n_expert, p.hp.n_expert_used, static_cast<double>(p.hp.softcap), n_cards, ms_since(t0) / 1000.0,
                 p.n_ctx, static_cast<double>(p.cards[0].weight_bytes) / gib, static_cast<double>(free0) / gib,
                 n_cards == 2 ? (" / " + std::to_string(static_cast<double>(free1) / gib).substr(0, 4)).c_str() : "",
                 p.use_asst ? "on" : "off", p.ahp.n_layer, p.ahp.n_embd, p.spec_d,
                 p.adapt.on ? (" (adaptive [" + std::to_string(p.adapt.lo) + ".." + std::to_string(p.adapt.hi) + "])")
                                  .c_str()
                            : "",
                 p.lookup_n, p.look_max,
                 p.use_graph ? "on" : "off");
    return true;
}

fnfl_status engine::set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) {
    if (slot != 0) {
        err = "gemma4: only slot 0";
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
    p_->rng.seed(params.seed);
    p_->think.reset(tc);
    return FNFL_OK;
}

fnfl_status engine::prefill(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                            int32_t * n_processed, fnfl_progress progress, void * user) {
    impl & p = *p_;
    if (slot != 0 || (n_tokens > 0 && tokens == nullptr) || n_tokens < 0) {
        p.last_err = "gemma4: invalid prefill arguments";
        return FNFL_BAD_REQUEST;
    }
    if (p.rj.active) {
        p.last_err = "gemma4: a read job is in progress";
        return FNFL_BAD_REQUEST;
    }
    const auto           t0 = clk::now();
    std::vector<int32_t> full;
    int32_t              from   = 0;
    bool                 no_ctx = false;
    const fnfl_status    st     = p.plan_prefill(tokens, n_tokens, n_reuse, full, from, no_ctx);
    if (st != FNFL_OK) {
        return st;
    }
    const int32_t total = static_cast<int32_t>(full.size());
    int32_t       done  = from;
    while (done < total) {
        const int32_t T    = std::min(k_prefill_chunk, total - done);
        const bool    last = done + T == total;
        p.run_chunk_at(full, done, T, last);
        done += T;
        if (!last && progress != nullptr && !progress(user, from, done, total)) {
            if (n_processed != nullptr) {
                *n_processed = done;
            }
            return FNFL_CANCELLED;
        }
    }
    p.finish_prefill();
    if (n_processed != nullptr) {
        *n_processed = total - from;
    }
    const double dt = ms_since(t0) / 1000.0;
    std::fprintf(stderr, "FNFL gemma4 prefill: %d tokens (%d kept, %d read) in %.3f s (%.1f tok/s)\n", total, from,
                 total - from, dt, (total - from) / std::max(dt, 1e-6));
    return FNFL_OK;
}

fnfl_status engine::step(int32_t slot, fnfl_step_result & result) {
    impl & p = *p_;
    result   = fnfl_step_result{};
    if (slot != 0) {
        p.last_err = "gemma4: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    if (p.pending < 0) {
        p.last_err = "gemma4: step without a prefill";
        return FNFL_BAD_REQUEST;
    }
    if (p.budget <= 0 || p.pos >= p.n_ctx - 1) {
        result.end = true;
        p.print_profile();
        return FNFL_OK;
    }
    if (p.bootstrap) {
        p.bootstrap = false;
        int32_t       tok    = p.pending;
        const int32_t forced = p.think.active() ? p.think.forced() : -1;
        if (forced >= 0) {
            tok                 = forced;
            result.think_forced = 1u;
        }
        p.pending        = tok;
        result.tokens[0] = tok;
        result.n_tokens  = 1;
        if (p.think.tracks()) {
            const int32_t eb      = p.think.extra_n();
            result.think_add[0]   = p.think.observe(tok);
            result.think_extra[0] = p.think.extra_n() - eb;
        }
        p.budget -= 1;
        result.end = (!p.samp.ignore_eos && p.is_eog(tok)) || p.budget <= 0;
        return FNFL_OK;
    }

    const auto    t0    = clk::now();
    const int32_t room  = std::min(p.budget - 1, p.n_ctx - 1 - p.pos);
    const int32_t max_d = std::min(p.spec_d, room);
    const int32_t mtp_d = std::min(p.adapt.depth(p.spec_d), room); // the MTP chain: the adaptive depth (off: spec_d)
    int32_t       drafts[k_max_b] = {};
    int32_t       n_draft         = 0;
    bool          used_lookup     = false;
    if (max_d > 0 && p.lookup_n > 0) {
        // a lookup burst past spec_d (up to look_max drafts, one verify of <= k_max_b rows) when the match is strong:
        // k_lookup_long_ctx more tokens before it agree, or the last lookup step took all its drafts (a copy running).
        // It is verified like the short bursts (the decode kernels' rows, the target's argmax a row, the KV of the
        // rejected rows rewritten by the next step), not by the prefill GEMMs, whose FP16 sums differ from decode's.
        constexpr int32_t k_lookup_long_ctx = 8;
        int32_t           ctx               = 0;
        n_draft = p.try_lookup(p.pending, std::max(max_d, std::min(p.look_max, room)), drafts, &ctx);
        if (n_draft > max_d && !(p.look_full || ctx >= k_lookup_long_ctx)) {
            n_draft = max_d;
        }
        used_lookup = n_draft > 0;
    }
    int32_t batch[k_max_b] = {};
    batch[0]               = p.pending;
    int32_t final_ids[k_max_b] = {};
    const bool used_mtp = !used_lookup && mtp_d > 0 && p.use_asst;
    if (used_mtp) {
        n_draft = mtp_d;
        p.run_step(batch, n_draft + 1, n_draft, final_ids, drafts);
        for (int32_t j = 0; j < n_draft; ++j) {
            batch[j + 1] = drafts[j];
        }
    } else {
        for (int32_t j = 0; j < n_draft; ++j) {
            batch[j + 1] = drafts[j];
        }
        p.run_step(batch, n_draft + 1, 0, final_ids, drafts);
    }
    const int32_t B         = n_draft + 1;
    const int32_t pos_before = p.pos;
    p.note_written(pos_before + B);
    const auto t1 = clk::now();

    // verification: greedy (the target's exchanged argmax) or sampled / penalized from the target's soft-capped rows
    const bool         host_pen = fn::runtime::host_penalties_active(p.samp);
    int32_t            accepted = 0;
    int32_t            bonus    = -1;
    std::vector<float> row;
    for (int32_t j = 0; j < n_draft; ++j) {
        int32_t t;
        if (p.samp.temperature <= 0.0f && !host_pen) {
            t = final_ids[j];
        } else {
            p.gather_logits_row(j, row);
            fn::runtime::host_apply_penalties(row.data(), p.hp.n_vocab, p.samp, p.tokens, batch, j + 1);
            t = sample_from_logits(row.data(), p.hp.n_vocab, p.samp, p.rng);
        }
        if (t != drafts[j]) {
            bonus = t;
            break;
        }
        ++accepted;
    }
    const int32_t verified = accepted; // before the think / end-of-generation cuts (the adaptive depth's reading)
    if (bonus < 0) {
        if (p.samp.temperature <= 0.0f && !host_pen) {
            bonus = final_ids[n_draft];
        } else {
            p.gather_logits_row(n_draft, row);
            fn::runtime::host_apply_penalties(row.data(), p.hp.n_vocab, p.samp, p.tokens, batch, n_draft + 1);
            bonus = sample_from_logits(row.data(), p.hp.n_vocab, p.samp, p.rng);
        }
    }

    int32_t out[k_max_b];
    int32_t n_out = 0;
    for (int32_t j = 0; j < accepted; ++j) {
        out[n_out++] = drafts[j];
    }
    out[n_out++] = bonus;
    if (p.think.tracks()) {
        for (int32_t i = 0; i < n_out; ++i) {
            const int32_t forced = p.think.active() ? p.think.forced() : -1;
            if (forced >= 0) {
                result.think_forced |= 1u << i;
                if (out[i] != forced) {
                    out[i]   = forced;
                    n_out    = i + 1;
                    accepted = i;
                    bonus    = forced;
                }
            }
            const int32_t eb      = p.think.extra_n();
            result.think_add[i]   = p.think.observe(out[i]);
            result.think_extra[i] = p.think.extra_n() - eb;
        }
    }
    bool hit_eog = false;
    if (!p.samp.ignore_eos) {
        for (int32_t i = 0; i < n_out; ++i) {
            if (p.is_eog(out[i])) {
                n_out    = i + 1;
                accepted = i;
                bonus    = out[i];
                hit_eog  = true;
                break;
            }
        }
    }
    if (n_out > p.budget) {
        n_out    = p.budget;
        accepted = n_out - 1;
        bonus    = out[n_out - 1];
    }

    p.tokens.resize(static_cast<size_t>(p.pos));
    p.tokens.push_back(p.pending);
    for (int32_t j = 0; j < accepted; ++j) {
        p.tokens.push_back(drafts[j]);
    }
    p.pos += accepted + 1;
    p.pending = bonus;
    p.hrow    = accepted;
    p.budget -= n_out;

    for (int32_t i = 0; i < n_out; ++i) {
        result.tokens[i] = out[i];
    }
    result.n_tokens = n_out;
    result.d        = n_draft;
    result.a        = accepted;
    result.lookup   = used_lookup;
    result.end      = hit_eog || p.budget <= 0 || p.pos >= p.n_ctx - 1;

    p.st_steps += 1;
    p.st_tokens += n_out;
    if (n_draft > 0) {
        (used_lookup ? p.st_look_prop : p.st_draft_prop) += n_draft;
        (used_lookup ? p.st_look_acc : p.st_draft_acc) += accepted;
    }
    p.look_full = used_lookup && accepted == n_draft;
    if (used_mtp) {
        p.adapt.observe(n_draft, verified, std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    if (used_lookup) {
        if (n_draft > p.spec_d) {
            p.st_look_long += 1;
            p.st_look_long_acc += accepted;
        }
    }
    p.pr_gpu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    p.pr_host_ms += ms_since(t1);
    if (result.end) {
        p.print_profile();
    }
    return FNFL_OK;
}

fnfl_status engine::truncate(int32_t slot, int32_t n_keep) {
    impl & p = *p_;
    if (slot != 0) {
        return FNFL_BAD_REQUEST;
    }
    if (n_keep <= 0) {
        p.reset_state();
        return FNFL_OK;
    }
    const std::vector<int32_t> his = p.history();
    if (n_keep >= static_cast<int32_t>(his.size())) {
        return FNFL_OK;
    }
    p.tokens.assign(his.begin(), his.begin() + n_keep);
    p.pending   = -1;
    p.bootstrap = false;
    if (n_keep <= p.pos && p.ring_keeps(n_keep)) {
        p.pos = n_keep; // the KV of [0, n_keep) stays; the next prefill extends it
    } else {
        p.pos     = 0; // the rings no longer hold the window: the next prefill reads the kept tokens again
        p.ring_lo = 0;
    }
    return FNFL_OK;
}

fnfl_status engine::slot_tokens(int32_t slot, std::vector<int32_t> & tokens, int32_t & pending) const {
    if (slot != 0) {
        return FNFL_BAD_REQUEST;
    }
    tokens.assign(p_->tokens.begin(),
                  p_->tokens.begin() + std::min<size_t>(p_->tokens.size(), static_cast<size_t>(p_->pos)));
    pending = p_->pending;
    return FNFL_OK;
}

fnfl_status engine::release_slot(int32_t slot) {
    if (slot != 0) {
        return FNFL_BAD_REQUEST;
    }
    // the KV stays for the next request's prefix reuse; only a pending read is dropped
    p_->rj = impl::read_state{};
    return FNFL_OK;
}

int32_t engine::held(int32_t slot) const {
    return slot == 0 ? p_->pos : 0;
}

std::string engine::last_error() const {
    return p_->last_err;
}

bool engine::resident_tp() const {
    return p_->n_cards == 2;
}

fnfl_status engine::read_begin(int32_t slot, const int32_t * tokens, int32_t n_tokens, int32_t n_reuse,
                               int32_t * n_processed, std::string & err) {
    impl & p = *p_;
    if (slot != 0 || (n_tokens > 0 && tokens == nullptr) || n_tokens < 0) {
        err = "gemma4: invalid read arguments";
        return FNFL_BAD_REQUEST;
    }
    std::vector<int32_t> full;
    int32_t              from   = 0;
    bool                 no_ctx = false;
    const fnfl_status    st     = p.plan_prefill(tokens, n_tokens, n_reuse, full, from, no_ctx);
    if (st != FNFL_OK) {
        err = p.last_err;
        return no_ctx ? FNFL_NO_CONTEXT : st;
    }
    p.rj        = impl::read_state{};
    p.rj.active = true;
    p.rj.full   = std::move(full);
    p.rj.from   = from;
    p.rj.done   = from;
    p.rj.total  = static_cast<int32_t>(p.rj.full.size());
    p.rj.chunks = (p.rj.total - from + k_prefill_chunk - 1) / k_prefill_chunk;
    p.rj.t0     = clk::now();
    if (n_processed != nullptr) {
        *n_processed = p.rj.total - from;
    }
    return FNFL_OK;
}

fnfl_read_status engine::read_step(int32_t slot, int32_t n_groups) {
    (void) n_groups; // one chunk a step: the chunk is the unit of this engine's reads
    impl & p = *p_;
    if (slot != 0 || !p.rj.active) {
        return FNFL_READ_ERROR;
    }
    if (p.rj.cancel) {
        p.rj.active = false;
        return FNFL_READ_CANCELLED;
    }
    const auto    t0   = clk::now();
    const int32_t T    = std::min(k_prefill_chunk, p.rj.total - p.rj.done);
    const bool    last = p.rj.done + T == p.rj.total;
    p.run_chunk_at(p.rj.full, p.rj.done, T, last);
    p.rj.done += T;
    p.rj.chunks_done += 1;
    p.rj.steps += 1;
    const double dt = ms_since(t0);
    p.rj.service_ms += dt;
    p.rj.longest_ms = std::max(p.rj.longest_ms, dt);
    if (!last) {
        return FNFL_READ_CHUNK_DONE;
    }
    p.finish_prefill();
    p.rj.active = false;
    const double s = ms_since(p.rj.t0) / 1000.0;
    std::fprintf(stderr, "FNFL gemma4 read: %d tokens (%d kept, %d read) in %.3f s (%.1f tok/s)\n", p.rj.total,
                 p.rj.from, p.rj.total - p.rj.from, s, (p.rj.total - p.rj.from) / std::max(s, 1e-6));
    return FNFL_READ_DONE;
}

void engine::read_cancel(int32_t slot) {
    if (slot == 0 && p_->rj.active) {
        p_->rj.cancel = true;
    }
}

bool engine::read_info(int32_t slot, fnfl_read_report & info) const {
    if (slot != 0) {
        return false;
    }
    const impl & p = *p_;
    info           = fnfl_read_report{};
    info.live      = p.rj.active;
    info.cancel    = p.rj.cancel;
    info.total     = p.rj.active ? p.rj.total : p.pos;
    info.from      = p.rj.active ? p.rj.from : 0;
    info.committed = p.pos;
    info.chunk     = p.rj.chunks_done;
    info.chunks    = p.rj.chunks;
    info.next_rows = p.rj.active ? std::min(k_prefill_chunk, p.rj.total - p.rj.done) : 0;
    info.lane      = p.rj.active ? 0 : -1;
    info.layers    = p.hp.n_layer;
    info.groups    = 1;
    info.steps     = p.rj.steps;
    info.chunks_done     = p.rj.chunks_done;
    info.service_ms      = p.rj.service_ms;
    info.longest_step_ms = p.rj.longest_ms;
    return true;
}

int64_t engine::state_size(int32_t slot, std::string & err) const {
    if (slot != 0) {
        err = "gemma4: only slot 0";
        return -1;
    }
    if (p_->pos <= 0 || p_->rj.active) {
        err = "gemma4: the slot holds no state";
        return -1;
    }
    return p_->blob_bytes();
}

fnfl_status engine::state_save(int32_t slot, void * dst, int64_t bytes, std::string & err) {
    impl & p = *p_;
    if (slot != 0 || dst == nullptr || p.pos <= 0 || p.rj.active) {
        err = "gemma4: state dump: no such slot, buffer or state";
        return FNFL_BAD_REQUEST;
    }
    if (bytes < p.blob_bytes()) {
        err = "gemma4: state dump: the buffer is smaller than the state";
        return FNFL_BAD_REQUEST;
    }
    blob_header h;
    h.n_cards   = p.n_cards;
    h.n_layer   = p.hp.n_layer;
    h.pos       = p.pos;
    h.ring_lo   = p.swa_lo();
    h.swa_cells = p.lr.swa_cells;
    h.n_embd    = p.hp.n_embd;
    auto * out  = static_cast<uint8_t *>(dst);
    std::memcpy(out, &h, sizeof(h));
    size_t off = sizeof(h);
    for (const card_ctx & cc : p.cards) {
        (void) cudaSetDevice(cc.device);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        for (int32_t il = 0; il < p.hp.n_layer; ++il) {
            const int32_t lo  = p.blob_lo(il);
            const size_t  len = static_cast<size_t>(p.pos - lo) * cc.kv_nkv[static_cast<size_t>(il)] *
                               cc.kv_hd[static_cast<size_t>(il)] * 2;
            for (int v = 0; v < 2; ++v) {
                if (!impl::copy_rows(cc, il, v != 0, lo, p.pos, out + off, true)) {
                    err = "gemma4: state dump: a device copy failed";
                    return FNFL_ERROR;
                }
                off += len;
            }
        }
    }
    return FNFL_OK;
}

fnfl_status engine::state_load(int32_t slot, const void * src, int64_t bytes, const int32_t * pfx, int64_t n_pfx,
                               std::string & err) {
    impl & p = *p_;
    if (slot != 0 || src == nullptr || pfx == nullptr || bytes < static_cast<int64_t>(sizeof(blob_header))) {
        err = "gemma4: state adopt: no such slot, blob or prefix";
        return FNFL_BAD_REQUEST;
    }
    if (p.rj.active) {
        err = "gemma4: state adopt: a read is in progress";
        return FNFL_BAD_REQUEST;
    }
    blob_header h;
    std::memcpy(&h, src, sizeof(h));
    if (h.magic != k_blob_magic || h.version != k_blob_version || h.n_cards != p.n_cards || h.n_layer != p.hp.n_layer ||
        h.swa_cells != p.lr.swa_cells || h.n_embd != p.hp.n_embd || h.pos <= 0 || h.pos >= p.n_ctx ||
        static_cast<int64_t>(h.pos) != n_pfx) {
        err = "gemma4: state adopt: the blob is not this engine's state of these tokens";
        return FNFL_BAD_REQUEST;
    }
    const int32_t keep_pos = p.pos;
    p.pos                  = h.pos;
    if (p.blob_bytes() != bytes) {
        p.pos = keep_pos;
        err   = "gemma4: state adopt: the blob's size does not match its header";
        return FNFL_BAD_REQUEST;
    }
    const auto * in  = static_cast<const uint8_t *>(src);
    size_t       off = sizeof(h);
    for (const card_ctx & cc : p.cards) {
        (void) cudaSetDevice(cc.device);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        for (int32_t il = 0; il < p.hp.n_layer; ++il) {
            const int32_t lo  = p.blob_lo(il);
            const size_t  len = static_cast<size_t>(p.pos - lo) * cc.kv_nkv[static_cast<size_t>(il)] *
                               cc.kv_hd[static_cast<size_t>(il)] * 2;
            for (int v = 0; v < 2; ++v) {
                if (!impl::copy_rows(cc, il, v != 0, lo, p.pos, const_cast<uint8_t *>(in + off), false)) {
                    p.reset_state();
                    err = "gemma4: state adopt: a device copy failed";
                    return FNFL_ERROR;
                }
                off += len;
            }
        }
    }
    p.tokens.assign(pfx, pfx + n_pfx);
    p.pending   = -1;
    p.bootstrap = false;
    p.hrow      = 0;
    p.ring_lo   = p.has_ring ? h.ring_lo : 0;
    return FNFL_OK;
}

bool engine::pool(fnfl_pool_report & out) const {
    out                = fnfl_pool_report{};
    out.on             = false;
    out.capacity_cells = p_->n_ctx;
    out.mapped[0]      = p_->pos;
    return true;
}

} // namespace fn::gemma4
