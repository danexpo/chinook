// Runtime of the GLM-4.5 MoE engine: prefill (FP16 dequant + BLAS, batched MoE tiles of k_moe_tb tokens), decode /
// verify graphs (B = 1..k_max_b, the verify rows of n-gram lookup drafts), the thinking budget, the prompt-cache state
// blob, and the server's read jobs. One slot. The bundled NextN/MTP blocks are not used (no MTP drafting).

#include "fn/glm4moe/glm4moe.h"
#include "fn/glm4moe/glm4moe_kernels.cuh"
#include "fn/glm4moe/glm4moe_types.h"
#include "fn/borrowed/gguf_meta.h"
#include "fn/dflash2/dflash2.h"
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

namespace fn::glm4moe {
namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

int32_t glm4_moe_blas_min(int device) {
    const char * en = std::getenv("FNFL_GLM4_MOE_BLAS");
    if (en != nullptr && en[0] != '\0') {
        if (en[0] == '0') {
            return 0;
        }
    } else if (!fn::arch_caps::has_fp16_matrix_cores(device)) {
        return 0;
    }
    const char * mn = std::getenv("FNFL_GLM4_MOE_BLAS_MIN");
    if (mn != nullptr && mn[0] != '\0') {
        const int v = std::atoi(mn);
        return v > 0 ? v : 16;
    }
    return 16;
}

bool env_flag(const char * name, bool def) {
    const char * v = std::getenv(name);
    return v != nullptr ? std::atoi(v) != 0 : def;
}

int32_t env_switch(const char * name) {
    const char * v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return -1;
    }
    return std::atoi(v) != 0 ? 1 : 0;
}

// one host thread a card, so the two cards' all-reduce kernels are launched together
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

// the request's sampler over full logits: greedy at temperature 0, else top-k, softmax, min-p, top-p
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

constexpr uint32_t k_blob_magic   = 0x564b4d47u; // "GMKV"
constexpr uint32_t k_blob_version = 1u;

struct blob_header {
    uint32_t magic   = k_blob_magic;
    uint32_t version = k_blob_version;
    int32_t  n_cards = 0;
    int32_t  n_layer = 0;
    int32_t  pos     = 0; // the tokens the blob holds
    int32_t  n_embd  = 0;
    int32_t  hd      = 0;
    int32_t  n_kv0   = 0; // card 0's KV heads of layer 0
};

} // namespace

// a step returns every verified token at once: the verify rows (1 + drafts) fit fnfl_step_result
static_assert(k_max_b <= static_cast<int32_t>(sizeof(fnfl_step_result::tokens) / sizeof(int32_t)),
              "k_max_b: verify rows past fnfl_step_result::tokens");

struct engine::impl {
    hparams               hp;
    load_result           lr;
    int32_t               n_cards   = 1;
    int32_t               n_ctx     = 0;
    int32_t               spec_d    = 2;           // the short lookup burst
    int32_t               lookup_n  = 0;
    int32_t               look_max  = k_max_b - 1; // the longest lookup burst (FNFL_GLM_LOOKUP_MAX, 1..k_max_b - 1)
    bool                  look_full = false;       // the last lookup step accepted every draft
    fn::dflash2::depth_policy adapt;               // adaptive base lookup depth in [1, spec_d] (off: spec_d)
    bool                  use_graph = true;
    float                 attn_scale = 1.0f;
    std::vector<int32_t>  eog_ids;
    std::vector<card_ctx> cards;
    tp_pool               pool;
    std::string           last_err;

    // the slot
    fnfl_sampling        samp;
    std::mt19937_64      rng{0};
    fn::think::tracker   think;
    std::vector<int32_t> tokens;            // known history; its first pos tokens are in the KV
    int32_t              pos       = 0;     // the KV's tokens
    int32_t              pending   = -1;    // the next token to feed (sampled, not in the KV)
    bool                 bootstrap = false; // pending was sampled by the prefill and not yet returned
    int32_t              budget    = 0;

    // the server's read job: one chunk a step
    struct read_state {
        bool                 active      = false;
        bool                 cancel      = false;
        std::vector<int32_t> full;
        int32_t              from        = 0;
        int32_t              done        = 0;
        int32_t              total       = 0;
        int32_t              chunks      = 0;
        int32_t              chunks_done = 0;
        int32_t              steps       = 0;
        double               service_ms = 0.0, longest_ms = 0.0;
        clk::time_point      t0;
    } rj;

    // FNFL_GLM_PROFILE=1
    bool    prof     = env_flag("FNFL_GLM_PROFILE", false);
    int64_t st_steps = 0, st_tokens = 0, st_look_prop = 0, st_look_acc = 0, st_look_long = 0, st_look_long_acc = 0;
    double  pr_gpu_ms = 0.0, pr_host_ms = 0.0;

    bool is_eog(int32_t tok) const {
        return std::find(eog_ids.begin(), eog_ids.end(), tok) != eog_ids.end();
    }

    const p2p_card * p2p_of(const card_ctx & cc) const {
        return n_cards == 2 ? &cc.p2p : nullptr;
    }

    kern::prep_args prep_of(const card_ctx & cc, int32_t il) const {
        const layer_weights & lw = cc.layers[static_cast<size_t>(il)];
        const int32_t         qr = lw.n_q * hp.hd, kr = lw.n_kv * hp.hd;
        kern::prep_args       pa;
        pa.qkv        = cc.qkv;
        pa.ld         = qr + 2 * kr;
        pa.k_off      = qr;
        pa.v_off      = qr + kr;
        pa.n_q        = lw.n_q;
        pa.n_kv       = lw.n_kv;
        pa.hd         = hp.hd;
        pa.n_rot      = hp.n_rot;
        pa.freq_base  = hp.freq_base;
        pa.freq_scale = hp.freq_scale;
        pa.bq         = lw.bq;
        pa.bk         = lw.bk;
        pa.bv         = lw.bv;
        pa.q_norm     = lw.q_norm;
        pa.k_norm     = lw.k_norm;
        pa.eps        = hp.rms_eps;
        pa.q_out      = cc.q_rope;
        pa.kc         = cc.k_cache[static_cast<size_t>(il)];
        pa.vc         = cc.v_cache[static_cast<size_t>(il)];
        pa.cells      = cc.kv_cells;
        return pa;
    }

    kern::attn_args attn_of(const card_ctx & cc, const kern::prep_args & pa) const {
        kern::attn_args aa;
        aa.q     = cc.q_rope;
        aa.ldq   = pa.n_q * hp.hd;
        aa.kc    = pa.kc;
        aa.vc    = pa.vc;
        aa.cells = pa.cells;
        aa.n_q   = pa.n_q;
        aa.n_kv  = pa.n_kv;
        aa.hd    = hp.hd;
        aa.scale = attn_scale;
        return aa;
    }

    kern::route_args route_of(const card_ctx & cc, const layer_weights & lw) const {
        kern::route_args ra;
        ra.n_exp   = hp.n_expert;
        ra.top_k   = hp.n_expert_used;
        ra.gating  = hp.gating;
        ra.bias    = lw.exp_probs_b;
        ra.norm    = hp.w_norm;
        ra.w_scale = hp.w_scale;
        ra.e0      = cc.exp_off;
        ra.e_n     = cc.exp_n;
        return ra;
    }

    // the FFN all-reduce of layer il: the dense / shared-expert partial plus the card's routed pairs, then the next
    // layer's attn_norm (or output_norm after the last layer)
    kern::reduce_args ffn_reduce(const card_ctx & cc, int32_t il, bool q8_next) const {
        const layer_weights & lw = cc.layers[static_cast<size_t>(il)];
        kern::reduce_args     r;
        r.D            = hp.n_embd;
        r.in0          = cc.part_f;
        r.has_in0      = lw.n_ff > 0;
        r.moe_y        = lw.is_moe ? cc.moe_y : nullptr;
        r.sel_e        = cc.sel_e;
        r.top_k        = hp.n_expert_used;
        r.e0           = cc.exp_off;
        r.e_n          = cc.exp_n;
        r.x            = cc.x;
        r.eps          = hp.rms_eps;
        const bool last = il + 1 == hp.n_layer;
        r.out_w        = last ? cc.output_norm : cc.layers[static_cast<size_t>(il + 1)].attn_norm;
        r.out_f32      = last ? cc.h_out : cc.xn_a;
        r.out_q8       = last ? cc.q8_h : (q8_next ? cc.q8_a : nullptr);
        return r;
    }

    // ---- decode / verify of B rows (d_tokens[0..B), positions *d_pos + b) on card c ----
    void enqueue_target(int32_t c, int32_t B) {
        card_ctx &       cc    = cards[static_cast<size_t>(c)];
        void *           st    = cc.stream;
        const p2p_card * p2p   = p2p_of(cc);
        const int32_t    D     = hp.n_embd;
        const int32_t    Dq    = D / 32;
        const uint32_t * grid  = cc.grid;
        const int32_t    top_k = hp.n_expert_used;
        const int32_t    nb    = B <= 2 ? B : k_moe_tb_decode; // MoE tile width (B > nb: an expert may take 2 tiles)

        kern::embed_rows(cc.tok_embd, cc.vocab_off, cc.d_tokens, B, cc.part_a, D, grid, st);
        {
            kern::reduce_args r;
            r.D        = D;
            r.in0      = cc.part_a;
            r.x        = cc.x;
            r.residual = false;
            r.eps      = hp.rms_eps;
            r.out_w    = cc.layers[0].attn_norm;
            r.out_f32  = cc.xn_a;
            r.out_q8   = cc.q8_a;
            kern::fused_reduce(p2p, r, B, st);
        }
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            const layer_weights & lw = cc.layers[static_cast<size_t>(il)];
            kern::prep_args       pa = prep_of(cc, il);
            const int32_t         qr = pa.k_off, kr = lw.n_kv * hp.hd;
            if (lw.qkv_merged) {
                kern::gemv(lw.wqkv, cc.xn_a, D, cc.q8_a, Dq, cc.qkv, pa.ld, B, grid, st);
            } else {
                kern::gemv(lw.wq, cc.xn_a, D, cc.q8_a, Dq, cc.qkv, pa.ld, B, grid, st);
                kern::gemv(lw.wk, cc.xn_a, D, cc.q8_a, Dq, cc.qkv + qr, pa.ld, B, grid, st);
                kern::gemv(lw.wv, cc.xn_a, D, cc.q8_a, Dq, cc.qkv + qr + kr, pa.ld, B, grid, st);
            }
            pa.d_pos = cc.d_pos;
            kern::qkv_prep(pa, B, st);
            kern::attn_args aa = attn_of(cc, pa);
            aa.d_pos           = cc.d_pos;
            kern::attention_decode(aa, B, k_attn_splits, cc.attn_part, cc.attn_o, cc.q8_o, st);
            kern::gemv(lw.wo, cc.attn_o, qr, cc.q8_o, qr / 32, cc.part_a, D, B, grid, st);
            {
                kern::reduce_args r;
                r.D       = D;
                r.in0     = cc.part_a;
                r.x       = cc.x;
                r.eps     = hp.rms_eps;
                r.out_w   = lw.post_attn_norm;
                r.out_f32 = cc.xn_m;
                r.out_q8  = cc.q8_m;
                kern::fused_reduce(p2p, r, B, st);
            }
            // the dense FFN or the shared expert (rows split): its partial into part_f
            if (lw.n_ff > 0) {
                kern::gemv_swiglu(lw.ffn_gate, lw.ffn_up, cc.xn_m, D, cc.q8_m, Dq, cc.mlp_h, lw.n_ff, cc.gu, B, grid, st);
                kern::quantize_q8(cc.mlp_h, lw.n_ff, cc.q8_f, B, lw.n_ff, st);
                kern::gemv(lw.ffn_down, cc.mlp_h, lw.n_ff, cc.q8_f, lw.n_ff / 32, cc.part_f, D, B, grid, st);
            }
            // routed experts: the replicated router, then this card's experts' pairs into moe_y
            if (lw.is_moe) {
                kern::gemv(lw.gate_inp, cc.xn_m, D, cc.q8_m, Dq, cc.rlogits, hp.n_expert, B, grid, st);
                // tiles: at most one a pair, and ceil(B / nb) an expert
                const int32_t mt = std::min(cc.max_tiles, std::min(B * top_k, cc.exp_n * ((B + nb - 1) / nb)));
                kern::moe_route(cc.rlogits, B, route_of(cc, lw), nb, mt, cc.sel_e, cc.sel_w, cc.tiles, cc.tiles_n, st);
                kern::moe_gate_up(lw.exp_gu, cc.tiles, cc.tiles_n, mt, nb, cc.q8_m, Dq, cc.moe_hq, grid, st);
                kern::moe_down_run(lw.exp_down, cc.tiles, cc.tiles_n, mt, nb, cc.moe_hq, cc.sel_w, cc.moe_y, grid, st);
            }
            kern::fused_reduce(p2p, ffn_reduce(cc, il, true), B, st);
        }
        kern::gemv(cc.lm_head, cc.h_out, D, cc.q8_h, Dq, cc.logits, cc.vocab_n, B, grid, st);
        kern::argmax_rows(cc.logits, B, cc.vocab_n, cc.vocab_off, cc.d_argmax_id, cc.d_argmax_v, st);
        kern::argmax_exchange(p2p, cc.d_argmax_id, cc.d_argmax_v, B, cc.d_final_id, st);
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
            // B > 1 only verifies lookup bursts
            const int32_t b_cap = lookup_n > 0 ? k_max_b : 1;
            for (int32_t B = 1; B <= b_cap && ok[static_cast<size_t>(c)]; ++B) {
                if (!capture(c, [&]() { enqueue_target(c, B); }, cc.graph_target[B], errs[static_cast<size_t>(c)])) {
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

    // ---- one decode / verify step on both cards: rows tok[0..B) at pos; final[b] = the argmax of row b ----
    void run_step(const int32_t * tok, int32_t B, int32_t * final_ids) {
        pool.run([&](int32_t c) {
            card_ctx &         cc = cards[static_cast<size_t>(c)];
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void) cudaSetDevice(cc.device);
            std::memcpy(cc.h_tokens, tok, static_cast<size_t>(B) * sizeof(int32_t));
            cc.h_meta[0] = pos;
            (void) cudaMemcpyAsync(cc.d_tokens, cc.h_tokens, static_cast<size_t>(B) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st);
            (void) cudaMemcpyAsync(cc.d_pos, cc.h_meta, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            if (use_graph && cc.graph_target[B] != nullptr) {
                (void) cudaGraphLaunch(static_cast<cudaGraphExec_t>(cc.graph_target[B]), st);
            } else {
                enqueue_target(c, B);
            }
            (void) cudaMemcpyAsync(cc.h_argmax_id, cc.d_final_id, static_cast<size_t>(B) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, st);
            const cudaError_t se = cudaStreamSynchronize(st);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "FNFL glm4moe: card %d run_step sync error: %s\n", c, cudaGetErrorString(se));
            }
        });
        std::memcpy(final_ids, cards[0].h_argmax_id, static_cast<size_t>(B) * sizeof(int32_t));
    }

    // the full logits of decode row b (temperature > 0)
    void gather_logits_row(int32_t b, std::vector<float> & out) {
        out.resize(static_cast<size_t>(hp.n_vocab));
        for (const card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpy(out.data() + cc.vocab_off, cc.logits + static_cast<size_t>(b) * cc.vocab_n,
                              static_cast<size_t>(cc.vocab_n) * sizeof(float), cudaMemcpyDeviceToHost);
        }
    }

    // ---- one prefill chunk: tokens tok[0..T) at positions start.. ; last: the head on row T - 1 ----
    void run_prefill_chunk(const int32_t * tok, int32_t T, int32_t start, bool last) {
        pool.run([&](int32_t c) {
            card_ctx &         cc    = cards[static_cast<size_t>(c)];
            void *             st    = cc.stream;
            const cudaStream_t cst   = static_cast<cudaStream_t>(st);
            const p2p_card *   p2p   = p2p_of(cc);
            const int32_t      D     = hp.n_embd;
            const uint32_t *   grid  = cc.grid;
            const int32_t      top_k = hp.n_expert_used;
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpyAsync(cc.d_tok_pf, tok, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   cst);
            kern::embed_rows(cc.tok_embd, cc.vocab_off, cc.d_tok_pf, T, cc.part_a, D, grid, st);
            {
                kern::reduce_args r;
                r.D        = D;
                r.in0      = cc.part_a;
                r.x        = cc.x;
                r.residual = false;
                r.eps      = hp.rms_eps;
                r.out_w    = cc.layers[0].attn_norm;
                r.out_f32  = cc.xn_a;
                kern::fused_reduce(p2p, r, T, st);
            }
            for (int32_t il = 0; il < hp.n_layer; ++il) {
                const layer_weights & lw = cc.layers[static_cast<size_t>(il)];
                kern::prep_args       pa = prep_of(cc, il);
                const int32_t         qr = pa.k_off, kr = lw.n_kv * hp.hd;
                if (lw.qkv_merged) {
                    kern::gemm_prefill(cc.blas, lw.wqkv, cc.xn_a, D, cc.qkv, pa.ld, T, cc.w_f16, cc.a_f16, cc.a_scale,
                                       grid, st);
                } else {
                    kern::gemm_prefill(cc.blas, lw.wq, cc.xn_a, D, cc.qkv, pa.ld, T, cc.w_f16, cc.a_f16, cc.a_scale, grid,
                                       st);
                    kern::gemm_prefill(cc.blas, lw.wk, cc.xn_a, D, cc.qkv + qr, pa.ld, T, cc.w_f16, cc.a_f16, cc.a_scale,
                                       grid, st);
                    kern::gemm_prefill(cc.blas, lw.wv, cc.xn_a, D, cc.qkv + qr + kr, pa.ld, T, cc.w_f16, cc.a_f16,
                                       cc.a_scale, grid, st);
                }
                pa.host_pos = start;
                kern::qkv_prep(pa, T, st);
                kern::attn_args aa = attn_of(cc, pa);
                aa.host_pos        = start;
                kern::attention_prefill(aa, T, cc.attn_o, qr, st);
                kern::gemm_prefill(cc.blas, lw.wo, cc.attn_o, qr, cc.part_a, D, T, cc.w_f16, cc.a_f16, cc.a_scale, grid,
                                   st);
                {
                    kern::reduce_args r;
                    r.D       = D;
                    r.in0     = cc.part_a;
                    r.x       = cc.x;
                    r.eps     = hp.rms_eps;
                    r.out_w   = lw.post_attn_norm;
                    r.out_f32 = cc.xn_m;
                    r.out_q8  = lw.is_moe ? cc.q8_m : nullptr; // the expert tiles read q8 rows
                    kern::fused_reduce(p2p, r, T, st);
                }
                const int32_t blas_min     = glm4_moe_blas_min(cc.device);
                const bool    use_moe_blas = lw.is_moe && blas_min > 0 && T >= 64 && cc.ev_route != nullptr;
                const int32_t mt =
                    lw.is_moe ? std::min(cc.max_tiles, std::min(T * top_k, T * top_k / k_moe_tb + cc.exp_n + 1)) : 0;
                if (use_moe_blas) {
                    if (lw.gate_inp.fmt == qfmt::f32) {
                        kern::gemm_f32(cc.blas, lw.gate_inp, cc.xn_m, D, cc.rlogits, T, st);
                    } else {
                        kern::gemm_prefill(cc.blas, lw.gate_inp, cc.xn_m, D, cc.rlogits, hp.n_expert, T, cc.w_f16,
                                           cc.a_f16, cc.a_scale, grid, st);
                    }
                    kern::moe_route_grouped(cc.rlogits, T, route_of(cc, lw), k_moe_tb, mt, blas_min, cc.sel_e,
                                            cc.sel_w, cc.tiles, cc.tiles_n, cc.moe_exp_cnt, cc.moe_exp_off,
                                            cc.moe_grp_tok, cc.moe_grp_slot, st);
                    (void) cudaMemcpyAsync(cc.h_moe_cnt, cc.moe_exp_cnt,
                                           static_cast<size_t>(cc.exp_n + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                           cst);
                    (void) cudaMemcpyAsync(cc.h_moe_off, cc.moe_exp_off, static_cast<size_t>(cc.exp_n) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, cst);
                    (void) cudaEventRecord(static_cast<cudaEvent_t>(cc.ev_route), cst);
                }
                const int32_t n = lw.n_ff;
                if (n > 0) {
                    kern::gemm_prefill(cc.blas, lw.ffn_gate, cc.xn_m, D, cc.gu, 2 * n, T, cc.w_f16, cc.a_f16, cc.a_scale,
                                       grid, st);
                    kern::gemm_prefill(cc.blas, lw.ffn_up, cc.xn_m, D, cc.gu + n, 2 * n, T, cc.w_f16, cc.a_f16,
                                       cc.a_scale, grid, st);
                    kern::swiglu_rows(cc.gu, n, cc.mlp_h, T, st);
                    kern::gemm_prefill(cc.blas, lw.ffn_down, cc.mlp_h, n, cc.part_f, D, T, cc.w_f16, cc.a_f16, cc.a_scale,
                                       grid, st);
                }
                if (lw.is_moe) {
                    if (use_moe_blas) {
                        (void) cudaEventSynchronize(static_cast<cudaEvent_t>(cc.ev_route));
                        const int32_t cold_tiles = cc.h_moe_cnt[cc.exp_n];
                        if (cold_tiles > 0) {
                            kern::moe_gate_up(lw.exp_gu, cc.tiles, cc.tiles_n, cold_tiles, k_moe_tb, cc.q8_m, D / 32,
                                              cc.moe_hq, grid, st);
                            kern::moe_down_run(lw.exp_down, cc.tiles, cc.tiles_n, cold_tiles, k_moe_tb, cc.moe_hq,
                                               cc.sel_w, cc.moe_y, grid, st);
                        }
                        for (int32_t el = 0; el < cc.exp_n; ++el) {
                            const int32_t cnt = cc.h_moe_cnt[el];
                            if (cnt >= blas_min) {
                                const int32_t off = cc.h_moe_off[el];
                                kern::moe_prefill_expert_blas(cc.blas, lw.exp_gu, lw.exp_down, el, cnt, cc.xn_m,
                                                              cc.moe_grp_tok + off, cc.moe_grp_slot + off, cc.sel_w,
                                                              cc.moe_y, cc.w_f16, cc.a_f16, cc.a_scale, cc.gu, cc.qkv,
                                                              grid, st);
                            }
                        }
                    } else {
                        if (lw.gate_inp.fmt == qfmt::f32) {
                            kern::gemm_f32(cc.blas, lw.gate_inp, cc.xn_m, D, cc.rlogits, T, st);
                        } else {
                            kern::gemm_prefill(cc.blas, lw.gate_inp, cc.xn_m, D, cc.rlogits, hp.n_expert, T, cc.w_f16,
                                               cc.a_f16, cc.a_scale, grid, st);
                        }
                        kern::moe_route(cc.rlogits, T, route_of(cc, lw), k_moe_tb, mt, cc.sel_e, cc.sel_w, cc.tiles,
                                        cc.tiles_n, st);
                        kern::moe_gate_up(lw.exp_gu, cc.tiles, cc.tiles_n, mt, k_moe_tb, cc.q8_m, D / 32, cc.moe_hq,
                                          grid, st);
                        kern::moe_down_run(lw.exp_down, cc.tiles, cc.tiles_n, mt, k_moe_tb, cc.moe_hq, cc.sel_w,
                                           cc.moe_y, grid, st);
                    }
                }
                kern::fused_reduce(p2p, ffn_reduce(cc, il, false), T, st);
            }
            if (last) {
                const size_t row = static_cast<size_t>(T - 1);
                kern::gemv(cc.lm_head, cc.h_out + row * static_cast<size_t>(D), D, cc.q8_h + row * q8a_row_bytes(D),
                           D / 32, cc.logits, cc.vocab_n, 1, grid, st);
                kern::argmax_rows(cc.logits, 1, cc.vocab_n, cc.vocab_off, cc.d_argmax_id, cc.d_argmax_v, st);
                kern::argmax_exchange(p2p, cc.d_argmax_id, cc.d_argmax_v, 1, cc.d_final_id, st);
                (void) cudaMemcpyAsync(cc.h_argmax_id, cc.d_final_id, sizeof(int32_t), cudaMemcpyDeviceToHost, cst);
            }
            const cudaError_t se = cudaStreamSynchronize(cst);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "FNFL glm4moe: card %d prefill sync error: %s\n", c, cudaGetErrorString(se));
            }
        });
    }

    // the history the slot answers for: the KV's tokens, and pending once it was returned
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
            last_err = "glm4moe: empty prompt";
            return FNFL_BAD_REQUEST;
        }
        if (total >= n_ctx) {
            last_err = "glm4moe: the prompt (" + std::to_string(total) + " tokens) does not fit the context (" +
                       std::to_string(n_ctx) + ")";
            no_ctx   = true;
            return FNFL_BAD_REQUEST;
        }
        from      = std::min({n_reuse, pos, total - 1}); // at least the last token runs (its logits)
        pos       = from;
        pending   = -1;
        bootstrap = false;
        tokens.assign(full.begin(), full.begin() + from);
        look_full = false;
        if (from == 0) {
            adapt.reset();
        }
        return FNFL_OK;
    }

    void run_chunk_at(const std::vector<int32_t> & full, int32_t done, int32_t T, bool last) {
        run_prefill_chunk(full.data() + done, T, done, last);
        pos = done + T;
        tokens.assign(full.begin(), full.begin() + pos);
    }

    void finish_prefill() {
        if (samp.temperature <= 0.0f && !fn::runtime::host_penalties_active(samp)) {
            pending = cards[0].h_argmax_id[0];
        } else {
            std::vector<float> lg;
            gather_logits_row(0, lg);
            fn::runtime::host_apply_penalties(lg.data(), hp.n_vocab, samp, tokens);
            pending = sample_from_logits(lg.data(), hp.n_vocab, samp, rng);
        }
        bootstrap          = true;
        const int32_t room = n_ctx - pos;
        budget             = samp.max_tokens >= 0 ? std::min(samp.max_tokens, room) : room;
    }

    void reset_state() {
        tokens.clear();
        pos       = 0;
        pending   = -1;
        bootstrap = false;
        budget    = 0;
        look_full = false;
        adapt.reset();
        rj        = read_state{};
    }

    // the state blob: the header, then card by card, layer by layer, K then V, head by head, the FP16 rows of
    // positions [0, pos)
    int64_t blob_bytes() const {
        int64_t n = static_cast<int64_t>(sizeof(blob_header));
        for (const card_ctx & cc : cards) {
            for (const layer_weights & lw : cc.layers) {
                n += 2 * static_cast<int64_t>(pos) * lw.n_kv * hp.hd * 2;
            }
        }
        return n;
    }

    // rows [0, n) of every head of one layer's K or V cache, between the device and host (one 2-D copy)
    bool copy_rows(const card_ctx & cc, int32_t il, bool v, int32_t n, uint8_t * host, bool to_host) const {
        const size_t il_s = static_cast<size_t>(il);
        uint16_t *   base = v ? cc.v_cache[il_s] : cc.k_cache[il_s];
        const size_t rb   = static_cast<size_t>(hp.hd) * 2;
        const size_t w    = static_cast<size_t>(n) * rb;
        const size_t dp   = static_cast<size_t>(cc.kv_cells) * rb;
        const size_t h    = static_cast<size_t>(cc.layers[il_s].n_kv);
        const cudaError_t e = to_host ? cudaMemcpy2D(host, w, base, dp, w, h, cudaMemcpyDeviceToHost)
                                      : cudaMemcpy2D(base, dp, host, w, w, h, cudaMemcpyHostToDevice);
        return e == cudaSuccess;
    }

    void print_profile() const {
        if (!prof || st_steps == 0) {
            return;
        }
        const double s = static_cast<double>(st_steps);
        std::fprintf(stderr,
                     "FNFL glm4moe PROFILE: steps=%lld tokens=%lld (%.2f tok/step) | lookup %lld/%lld (long bursts "
                     "%lld, %lld accepted) | avg ms/step: gpu=%.2f host=%.2f\n",
                     static_cast<long long>(st_steps), static_cast<long long>(st_tokens),
                     static_cast<double>(st_tokens) / s, static_cast<long long>(st_look_acc),
                     static_cast<long long>(st_look_prop), static_cast<long long>(st_look_long),
                     static_cast<long long>(st_look_long_acc), pr_gpu_ms / s, pr_host_ms / s);
        if (adapt.on) {
            int64_t n = 0, sum = 0;
            char    hist[192] = {};
            int     off       = 0;
            for (int32_t j = 1; j < fn::dflash2::depth_policy::k_n; ++j) {
                n += adapt.hist[j];
                sum += adapt.hist[j] * j;
                if (adapt.hist[j] > 0 && off < static_cast<int>(sizeof(hist)) - 24) {
                    off += std::snprintf(hist + off, sizeof(hist) - static_cast<size_t>(off), " d%d=%lld", j,
                                         static_cast<long long>(adapt.hist[j]));
                }
            }
            std::fprintf(stderr,
                         "FNFL glm4moe PROFILE: adaptive d [%d..%d]: avg d=%.2f over %lld lookup steps (%s ) | now "
                         "d=%d | up=%lld down=%lld\n",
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
                        int32_t cn = 0;
                        while (cn < k_lookup_ctx_max && i - 1 - cn >= 0 &&
                               tokens[static_cast<size_t>(i - 1 - cn)] == tokens[static_cast<size_t>(len - tail - 1 - cn)]) {
                            ++cn;
                        }
                        *ctx = cn;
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
        err = "glm4moe: no GPU";
        return false;
    }
    if (params.n_parallel != 1) {
        err = "glm4moe: one slot only (-np 1)";
        return false;
    }
    int32_t devices[2] = {0, 1};
    int32_t n_cards    = 2;
    if (params.config.single_card >= 0) {
        if (params.config.single_card >= dev_count) {
            err = "glm4moe: --fnfl-single-card " + std::to_string(params.config.single_card) + " is not a device";
            return false;
        }
        devices[0] = params.config.single_card;
        n_cards    = 1;
    } else if (dev_count < 2) {
        n_cards = 1;
    }
    impl & p   = *p_;
    p.n_cards  = n_cards;
    p.spec_d   = std::max(0, std::min(k_max_b - 1, params.config.spec_d));
    p.lookup_n = params.config.lookup;
    if (p.lookup_n < 0) {
        const char * fl = std::getenv("FNFL_LOOKUP");
        p.lookup_n      = fl != nullptr ? std::max(0, std::atoi(fl)) : 0;
    }
    if (const char * lm = std::getenv("FNFL_GLM_LOOKUP_MAX")) {
        p.look_max = std::max(1, std::min(k_max_b - 1, std::atoi(lm)));
    }
    {
        const int32_t env_ad = env_switch("FNFL_GLM4_ADAPTIVE_D");
        if (p.lookup_n > 0 && p.spec_d > 1 && (env_ad == 1 || (env_ad < 0 && params.config.adaptive_d))) {
            p.adapt.arm(1, p.spec_d, p.spec_d);
        }
    }
    p.eog_ids = params.eog_ids;
    for (int32_t e : params.config.test_eog) {
        p.eog_ids.push_back(e);
    }
    p.use_graph = true;
    for (const auto & kv : params.config.settings) {
        if (kv.first == "expert-executor" && kv.second == "eager") {
            p.use_graph = false;
        }
    }
    p.use_graph        = env_flag("FNFL_GLM_GRAPHS", p.use_graph);
    p.samp.temperature = params.temperature;
    p.samp.top_k       = params.top_k;
    p.samp.top_p           = params.top_p;
    p.samp.min_p           = params.min_p;
    p.samp.penalty_last_n  = params.penalty_last_n;
    p.samp.penalty_repeat  = params.penalty_repeat;
    p.samp.penalty_freq    = params.penalty_freq;
    p.samp.penalty_present = params.penalty_present;

    if (!load_weights(params.model_path, n_cards, devices, params.n_ctx, p.hp, p.cards, p.lr, err)) {
        for (auto & c : p.cards) {
            free_card(c);
        }
        p.cards.clear();
        return false;
    }
    p.n_ctx      = p.lr.n_ctx;
    p.attn_scale = 1.0f / std::sqrt(static_cast<float>(p.hp.hd));
    p.pool.init(n_cards, devices);

    if (p.use_graph) {
        std::string gerr;
        if (!p.capture_graphs(gerr)) {
            std::fprintf(stderr, "FNFL glm4moe: graph capture failed (%s); eager launches\n", gerr.c_str());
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
        meta.arch = "glm4moe";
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
    const card_ctx &  c0  = p.cards[0];
    const int32_t     il0 = std::min(p.hp.n_dense_lead, p.hp.n_layer - 1);
    constexpr double  gib = 1024.0 * 1024.0 * 1024.0;
    std::fprintf(stderr,
                 "FNFL glm4moe: loaded %dL (+%d NextN skipped; D=%d, %d heads / %d KV x %d, rope %d of %d, %d dense + %d "
                 "MoE layers: %d experts top-%d + %d shared, ff %d, %s, norm %d, scale %.2f, qk-norm %s, qkv-bias %s, "
                 "experts %s / %s) on %d GPU(s) [%s] in %.2f s | ctx %d | weights %.2f GiB/card | free %.2f / %.2f GiB | "
                 "lookup=%d (bursts <= %d%s) graphs=%s\n",
                 p.hp.n_layer, p.hp.n_nextn, p.hp.n_embd, p.hp.n_head, p.hp.n_head_kv[0], p.hp.hd, p.hp.n_rot, p.hp.hd,
                 p.hp.n_dense_lead, p.hp.n_layer - p.hp.n_dense_lead, p.hp.n_expert, p.hp.n_expert_used,
                 p.hp.n_expert_shared, p.hp.n_ff_exp, p.hp.gating == 2 ? "sigmoid" : "softmax", p.hp.w_norm ? 1 : 0,
                 static_cast<double>(p.hp.w_scale), c0.layers[0].q_norm != nullptr ? "yes" : "no",
                 c0.layers[0].bq != nullptr ? "yes" : "no", qfmt_name(c0.layers[static_cast<size_t>(il0)].exp_gu.fmt),
                 qfmt_name(c0.layers[static_cast<size_t>(il0)].exp_down.fmt), n_cards,
                 n_cards == 1 ? "TP1" : (p.lr.p2p_host ? "TP2 host all-reduce" : "TP2 P2P"), ms_since(t0) / 1000.0,
                 p.n_ctx, static_cast<double>(c0.weight_bytes) / gib, static_cast<double>(free0) / gib,
                 static_cast<double>(free1) / gib, p.lookup_n, p.look_max,
                 p.adapt.on ? (", adaptive [" + std::to_string(p.adapt.lo) + ".." + std::to_string(p.adapt.hi) + "]").c_str()
                            : "",
                 p.use_graph ? "on" : "off");
    return true;
}

fnfl_status engine::set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) {
    if (slot != 0) {
        err = "glm4moe: only slot 0";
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
        p.last_err = "glm4moe: invalid prefill arguments";
        return FNFL_BAD_REQUEST;
    }
    if (p.rj.active) {
        p.last_err = "glm4moe: a read job is in progress";
        return FNFL_BAD_REQUEST;
    }
    const auto           t0 = clk::now();
    std::vector<int32_t> full;
    int32_t              from   = 0;
    bool                 no_ctx = false;
    const fnfl_status    st     = p.plan_prefill(tokens, n_tokens, n_reuse, full, from, no_ctx);
    if (st != FNFL_OK) {
        return no_ctx ? FNFL_NO_CONTEXT : st;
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
                *n_processed = done - from;
            }
            return FNFL_CANCELLED;
        }
    }
    p.finish_prefill();
    if (n_processed != nullptr) {
        *n_processed = total - from;
    }
    const double dt = ms_since(t0) / 1000.0;
    std::fprintf(stderr, "FNFL glm4moe prefill: %d tokens (%d kept, %d read) in %.3f s (%.1f tok/s)\n", total, from,
                 total - from, dt, (total - from) / std::max(dt, 1e-6));
    return FNFL_OK;
}

fnfl_status engine::step(int32_t slot, fnfl_step_result & result) {
    impl & p = *p_;
    result   = fnfl_step_result{};
    if (slot != 0) {
        p.last_err = "glm4moe: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    if (p.pending < 0) {
        p.last_err = "glm4moe: step without a prefill";
        return FNFL_BAD_REQUEST;
    }
    if (p.budget <= 0 || p.pos >= p.n_ctx - 1) {
        result.end = true;
        p.print_profile();
        return FNFL_OK;
    }
    if (p.bootstrap) {
        p.bootstrap        = false;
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

    const auto    t0              = clk::now();
    const int32_t room            = std::min(p.budget - 1, p.n_ctx - 1 - p.pos);
    const int32_t max_d           = std::min(p.adapt.depth(p.spec_d), room);
    int32_t       drafts[k_max_b] = {};
    int32_t       n_draft         = 0;
    if (max_d > 0 && p.lookup_n > 0) {
        // a burst past spec_d (up to look_max drafts) when the match is strong: k_lookup_long_ctx more tokens before it
        // agree, or the last lookup step took all its drafts (a copy running)
        constexpr int32_t k_lookup_long_ctx = 8;
        int32_t           ctx               = 0;
        n_draft = p.try_lookup(p.pending, std::max(max_d, std::min(p.look_max, room)), drafts, &ctx);
        if (n_draft > max_d && !(p.look_full || ctx >= k_lookup_long_ctx)) {
            n_draft = max_d;
        }
    }
    const bool used_lookup     = n_draft > 0;
    int32_t    batch[k_max_b]  = {};
    batch[0]                   = p.pending;
    for (int32_t j = 0; j < n_draft; ++j) {
        batch[j + 1] = drafts[j];
    }
    int32_t final_ids[k_max_b] = {};
    p.run_step(batch, n_draft + 1, final_ids);
    const auto t1 = clk::now();

    // verification: greedy (the exchanged argmax) or sampled / penalized from the full rows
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
    if (bonus < 0) {
        if (p.samp.temperature <= 0.0f && !host_pen) {
            bonus = final_ids[n_draft];
        } else {
            p.gather_logits_row(n_draft, row);
            fn::runtime::host_apply_penalties(row.data(), p.hp.n_vocab, p.samp, p.tokens, batch, n_draft + 1);
            bonus = sample_from_logits(row.data(), p.hp.n_vocab, p.samp, p.rng);
        }
    }

    const int32_t verified = accepted;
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

    // the KV of the rejected rows (past pos + accepted + 1) is overwritten by the next step
    p.tokens.resize(static_cast<size_t>(p.pos));
    p.tokens.push_back(p.pending);
    for (int32_t j = 0; j < accepted; ++j) {
        p.tokens.push_back(drafts[j]);
    }
    p.pos += accepted + 1;
    p.pending = bonus;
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
    const double step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (used_lookup) {
        p.st_look_prop += n_draft;
        p.st_look_acc += accepted;
        if (n_draft > p.spec_d) {
            p.st_look_long += 1;
            p.st_look_long_acc += accepted;
        }
        p.adapt.observe(n_draft, verified, step_ms);
    }
    p.look_full = used_lookup && accepted == n_draft;
    p.pr_gpu_ms += step_ms;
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
    p.pos       = std::min(p.pos, n_keep); // the KV of [0, pos) stays; the next prefill reads the rest of the kept tokens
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
        err = "glm4moe: invalid read arguments";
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
    p.rj.active    = false;
    const double s = ms_since(p.rj.t0) / 1000.0;
    std::fprintf(stderr, "FNFL glm4moe read: %d tokens (%d kept, %d read) in %.3f s (%.1f tok/s)\n", p.rj.total,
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
    const impl & p       = *p_;
    info                 = fnfl_read_report{};
    info.live            = p.rj.active;
    info.cancel          = p.rj.cancel;
    info.total           = p.rj.active ? p.rj.total : p.pos;
    info.from            = p.rj.active ? p.rj.from : 0;
    info.committed       = p.pos;
    info.chunk           = p.rj.chunks_done;
    info.chunks          = p.rj.chunks;
    info.next_rows       = p.rj.active ? std::min(k_prefill_chunk, p.rj.total - p.rj.done) : 0;
    info.lane            = p.rj.active ? 0 : -1;
    info.layers          = p.hp.n_layer;
    info.groups          = 1;
    info.steps           = p.rj.steps;
    info.chunks_done     = p.rj.chunks_done;
    info.service_ms      = p.rj.service_ms;
    info.longest_step_ms = p.rj.longest_ms;
    return true;
}

int64_t engine::state_size(int32_t slot, std::string & err) const {
    if (slot != 0) {
        err = "glm4moe: only slot 0";
        return -1;
    }
    if (p_->pos <= 0 || p_->rj.active) {
        err = "glm4moe: the slot holds no state";
        return -1;
    }
    return p_->blob_bytes();
}

fnfl_status engine::state_save(int32_t slot, void * dst, int64_t bytes, std::string & err) {
    impl & p = *p_;
    if (slot != 0 || dst == nullptr || p.pos <= 0 || p.rj.active) {
        err = "glm4moe: state dump: no such slot, buffer or state";
        return FNFL_BAD_REQUEST;
    }
    if (bytes < p.blob_bytes()) {
        err = "glm4moe: state dump: the buffer is smaller than the state";
        return FNFL_BAD_REQUEST;
    }
    blob_header h;
    h.n_cards  = p.n_cards;
    h.n_layer  = p.hp.n_layer;
    h.pos      = p.pos;
    h.n_embd   = p.hp.n_embd;
    h.hd       = p.hp.hd;
    h.n_kv0    = p.cards[0].layers[0].n_kv;
    auto * out = static_cast<uint8_t *>(dst);
    std::memcpy(out, &h, sizeof(h));
    size_t off = sizeof(h);
    for (const card_ctx & cc : p.cards) {
        (void) cudaSetDevice(cc.device);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        for (int32_t il = 0; il < p.hp.n_layer; ++il) {
            const size_t len = static_cast<size_t>(p.pos) * cc.layers[static_cast<size_t>(il)].n_kv * p.hp.hd * 2;
            for (int v = 0; v < 2; ++v) {
                if (!p.copy_rows(cc, il, v != 0, p.pos, out + off, true)) {
                    err = "glm4moe: state dump: a device copy failed";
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
        err = "glm4moe: state adopt: no such slot, blob or prefix";
        return FNFL_BAD_REQUEST;
    }
    if (p.rj.active) {
        err = "glm4moe: state adopt: a read is in progress";
        return FNFL_BAD_REQUEST;
    }
    blob_header h;
    std::memcpy(&h, src, sizeof(h));
    if (h.magic != k_blob_magic || h.version != k_blob_version || h.n_cards != p.n_cards || h.n_layer != p.hp.n_layer ||
        h.n_embd != p.hp.n_embd || h.hd != p.hp.hd || h.n_kv0 != p.cards[0].layers[0].n_kv || h.pos <= 0 ||
        h.pos > p.n_ctx || static_cast<int64_t>(h.pos) != n_pfx) {
        err = "glm4moe: state adopt: the blob is not this engine's state of these tokens";
        return FNFL_BAD_REQUEST;
    }
    const int32_t keep_pos = p.pos;
    p.pos                  = h.pos;
    if (p.blob_bytes() != bytes) {
        p.pos = keep_pos;
        err   = "glm4moe: state adopt: the blob's size does not match its header";
        return FNFL_BAD_REQUEST;
    }
    const auto * in  = static_cast<const uint8_t *>(src);
    size_t       off = sizeof(h);
    for (const card_ctx & cc : p.cards) {
        (void) cudaSetDevice(cc.device);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        for (int32_t il = 0; il < p.hp.n_layer; ++il) {
            const size_t len = static_cast<size_t>(p.pos) * cc.layers[static_cast<size_t>(il)].n_kv * p.hp.hd * 2;
            for (int v = 0; v < 2; ++v) {
                if (!p.copy_rows(cc, il, v != 0, p.pos, const_cast<uint8_t *>(in + off), false)) {
                    p.reset_state();
                    err = "glm4moe: state adopt: a device copy failed";
                    return FNFL_ERROR;
                }
                off += len;
            }
        }
    }
    // cudaMemcpy2D from pageable memory may return before its DMA lands, and the card streams are non-blocking (not
    // ordered after the legacy stream): finish the copies before the next prefill / step launches read the KV rows
    for (const card_ctx & cc : p.cards) {
        (void) cudaSetDevice(cc.device);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            p.reset_state();
            err = "glm4moe: state adopt: a device copy failed";
            return FNFL_ERROR;
        }
    }
    p.tokens.assign(pfx, pfx + n_pfx);
    p.pending   = -1;
    p.bootstrap = false;
    p.adapt.reset();
    return FNFL_OK;
}

bool engine::pool(fnfl_pool_report & out) const {
    out                = fnfl_pool_report{};
    out.on             = false;
    out.capacity_cells = p_->n_ctx;
    out.mapped[0]      = p_->pos;
    return true;
}

} // namespace fn::glm4moe
