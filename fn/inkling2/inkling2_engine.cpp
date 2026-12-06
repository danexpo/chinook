// Runtime of the Inkling 2 engine: the layer-visit schedule (inkling2_loop's prelude / looped core / coda, one cache
// slot a visit), prefill chunks (FP16 dequant + BLAS, tiled MoE), decode / verify graphs (B = 1..k_max_b), n-gram
// lookup drafts (--fnfl-lookup), the thinking budget, short-convolution state (committed after verification, with
// checkpoints so a shorter prefix can be resumed), the prompt-cache state blob and the server's read jobs. One slot.

#include "fn/inkling2/inkling2.h"
#include "fn/inkling2/inkling2_kernels.cuh"
#include "fn/inkling2/inkling2_types.h"
#include "fn/borrowed/gguf_meta.h"
#include "fn/runtime/think_budget.h"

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

namespace fn::inkling2 {
namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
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

// the request's sampler over the (soft-capped) logits: greedy at temperature 0, else top-k, softmax, min-p, top-p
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

constexpr uint32_t k_blob_magic   = 0x49324b56u; // "I2KV"
constexpr uint32_t k_blob_version = 1u;

struct blob_header {
    uint32_t magic     = k_blob_magic;
    uint32_t version   = k_blob_version;
    int32_t  n_cards   = 0;
    int32_t  n_slot    = 0;
    int32_t  pos       = 0; // the tokens the blob holds
    int32_t  ring_lo   = 0;
    int32_t  swa_cells = 0;
    int32_t  n_embd    = 0;
    int32_t  conv_ch   = 0;
    int32_t  n_conv    = 0;
};

// one layer visit of the forward pass
struct visit {
    int32_t              slot  = 0;  // the cache slot (KV, conv state)
    int32_t              phys  = 0;  // the weights
    int32_t              ip    = 0;  // the layer index of the block rule
    int32_t              pass  = 0;
    std::vector<int32_t> blocks;     // the block buffers before the layer
    int32_t              push  = -1; // ip % block_size == 0: the buffer the layer input is pushed to
    bool                 save_prelude = false; // copy cur to the prelude buffer first (the first core visit)
    bool                 restart      = false; // a pass > 0 starts: bank_out = cur, cur = prelude
    std::vector<int32_t> bank;                 // pass > 0: the previous pass's blocks after its first
    bool                 msgs = false;
};

int32_t nb_for(int32_t B) {
    return B <= 1 ? 1 : (B <= 2 ? 2 : (B <= 4 ? 4 : 8));
}

} // namespace

static_assert(k_max_b <= static_cast<int32_t>(sizeof(fnfl_step_result::tokens) / sizeof(int32_t)),
              "k_max_b: verify rows past fnfl_step_result::tokens");

struct engine::impl {
    hparams               hp;
    load_result           lr;
    int32_t               n_cards   = 1;
    int32_t               n_ctx     = 0;
    int32_t               lookup_n  = 0;
    int32_t               look_max  = k_max_b - 1;
    int32_t               spec_d    = 2;
    bool                  look_full = false;
    bool                  use_graph = true;
    bool                  has_ring  = false;
    std::vector<int32_t>  eog_ids;
    std::vector<card_ctx> cards;
    std::vector<visit>    sched;
    std::vector<int32_t>  final_blocks;
    tp_pool               pool;
    std::string           last_err;

    // the slot
    fnfl_sampling        samp;
    std::mt19937_64      rng{0};
    fn::think::tracker   think;
    std::vector<int32_t> tokens;
    int32_t              pos         = 0;  // the KV's tokens
    int32_t              cpos        = 0;  // the position the conv state is at (== pos unless truncated)
    int32_t              uncommitted = 0;  // rows of the last step's conv inputs not yet committed
    int32_t              pending     = -1;
    bool                 bootstrap   = false;
    int32_t              ring_lo     = 0;
    int32_t              budget      = 0;

    // conv-state checkpoints (device ring of n_ckpt)
    struct ckpt {
        int32_t pos = 0;
        int32_t idx = 0;
    };
    std::vector<ckpt> ckpts;
    int32_t           ck_next = 0;
    int32_t           ck_last = 0;

    struct read_state {
        bool                 active = false;
        bool                 cancel = false;
        std::vector<int32_t> full;
        int32_t              from = 0, done = 0, total = 0, chunks = 0, chunks_done = 0, steps = 0;
        double               service_ms = 0.0, longest_ms = 0.0;
        clk::time_point      t0;
    } rj;

    bool    prof     = std::getenv("FNFL_INK_PROFILE") != nullptr && std::atoi(std::getenv("FNFL_INK_PROFILE")) != 0;
    int64_t st_steps = 0, st_tokens = 0, st_look_prop = 0, st_look_acc = 0;
    double  pr_gpu_ms = 0.0, pr_host_ms = 0.0;

    bool is_eog(int32_t tok) const { return std::find(eog_ids.begin(), eog_ids.end(), tok) != eog_ids.end(); }

    const p2p_card * p2p_of(const card_ctx & cc) const { return n_cards == 2 ? &cc.p2p : nullptr; }

    // ---- the schedule ----
    void build_schedule() {
        sched.clear();
        std::vector<int32_t> blocks;
        int32_t              nbuf = 0;
        auto add = [&](int32_t slot, int32_t phys, int32_t ip, int32_t pass) -> visit & {
            visit v;
            v.slot   = slot;
            v.phys   = phys;
            v.ip     = ip;
            v.pass   = pass;
            v.blocks = blocks;
            if (ip % hp.block_size == 0) {
                v.push = nbuf++;
                blocks.push_back(v.push);
            }
            sched.push_back(v);
            return sched.back();
        };
        if (!hp.loop) {
            for (int32_t il = 0; il < hp.n_layer; ++il) {
                add(il, il, il, 0);
            }
        } else {
            const int32_t s = hp.loop_start, e = hp.loop_end;
            for (int32_t il = 0; il < s; ++il) {
                add(il, il, il, 0);
            }
            const std::vector<int32_t> prelude_blocks = blocks;
            for (int32_t pass = 0; pass < hp.loop_count; ++pass) {
                std::vector<int32_t> bank;
                if (pass > 0) {
                    bank.assign(blocks.begin() + static_cast<std::ptrdiff_t>(prelude_blocks.size()) + 1, blocks.end());
                    blocks = prelude_blocks;
                }
                for (int32_t ip = s; ip < e; ++ip) {
                    const int32_t slot = pass == 0 ? ip : hp.n_layer + (pass - 1) * (e - s) + (ip - s);
                    const bool    first = ip == s;
                    // the copies happen before the layer's block bookkeeping (add() reads blocks after the reset)
                    visit & v = add(slot, ip, ip, pass);
                    v.save_prelude = pass == 0 && first;
                    v.restart      = pass > 0 && first;
                    if (pass > 0) {
                        v.msgs = true;
                        v.bank = bank;
                    }
                }
            }
            for (int32_t il = e; il < hp.n_layer; ++il) {
                add(il, il, il, 0);
            }
        }
        final_blocks = blocks;
    }

    float * blk_buf(const card_ctx & cc, int32_t i) const {
        return cc.blk + static_cast<size_t>(i) * k_prefill_chunk * hp.n_embd;
    }

    kern::gemm_scratch scratch(const card_ctx & cc) const {
        kern::gemm_scratch s;
        s.blas        = cc.blas;
        s.w_f16       = cc.w_f16;
        s.w_f16_elems = cc.w_f16_elems;
        s.a_f16       = cc.a_f16;
        s.a_scale     = cc.a_scale;
        return s;
    }

    // out = control(cur, msg) with controller j of layer lw (T rows)
    void control(card_ctx & cc, const layer_weights & lw, int32_t j, const float * cur, const float * msg, float * out,
                 int32_t T) {
        void *                   st = cc.stream;
        const int32_t            D  = hp.n_embd;
        const kern::gemm_scratch gs = scratch(cc);
        kern::ctrl_prep(cur, msg, cc.g2, T, D, st);
        kern::matmul(gs, lw.ctrl[j].down, cc.g2, 2 * D, cc.cdown, hp.gate_rank, T, cc.grids, st);
        kern::matmul(gs, lw.ctrl[j].gain, cc.cdown, hp.gate_rank, cc.cgain, D, T, cc.grids, st);
        kern::matmul(gs, lw.ctrl[j].forget, cc.cdown, hp.gate_rank, cc.cforget, D, T, cc.grids, st);
        kern::ctrl_apply(cur, msg, cc.cgain, cc.cforget, out, T, D, st);
    }

    void mix_into(card_ctx & cc, const std::vector<int32_t> & blocks, const float * last, const float * query,
                  int32_t nq, float * const * outs, int32_t T, size_t row_off) {
        kern::mix_args m;
        m.n_states = 0;
        for (int32_t b : blocks) {
            m.states[m.n_states++] = blk_buf(cc, b) + row_off;
        }
        m.states[m.n_states++] = last + row_off;
        m.query                = query;
        m.nq                   = nq;
        for (int32_t q = 0; q < nq; ++q) {
            m.out[q] = outs[q] + row_off;
        }
        m.D           = hp.n_embd;
        m.norm_values = hp.norm_values;
        kern::mix(m, T, cc.stream);
    }

    // ---- one layer visit on card c, T rows (decode: positions from d_meta; prefill: from start) ----
    void layer(int32_t c, const visit & v, int32_t T, bool decode, int32_t start) {
        card_ctx &               cc   = cards[static_cast<size_t>(c)];
        const layer_weights &    lw   = cc.layers[static_cast<size_t>(v.phys)];
        void *                   st   = cc.stream;
        const p2p_card *         p2p  = p2p_of(cc);
        const kern::gemm_scratch gs   = scratch(cc);
        const int32_t            D    = hp.n_embd;
        const int32_t            hd   = hp.hd;
        const int32_t            L    = hp.n_conv;
        const int32_t            nq   = lw.n_q, nkv = lw.n_kv;
        const size_t             mD   = static_cast<size_t>(k_prefill_chunk) * D;
        const bool               full = !lw.is_swa;
        float *                  x    = cc.x;

        if (v.save_prelude) {
            kern::copy_rows(cc.prelude, x, T, D, st);
        }
        if (v.restart) {
            kern::copy_rows(cc.bank_out, x, T, D, st);
            kern::copy_rows(x, cc.prelude, T, D, st);
        }

        // attention inputs
        const float * in[3] = {x, x, x};
        if (lw.attn_res_q != nullptr) {
            float * outs[3] = {cc.mixo, cc.mixo + mD, cc.mixo + 2 * mD};
            mix_into(cc, v.blocks, x, lw.attn_res_q, lw.attn_res_nq, outs, T, 0);
            for (int32_t j = 0; j < 3; ++j) {
                in[j] = outs[full ? j : 0];
            }
        }
        float * ninp[3] = {cc.ninp, cc.ninp + mD, cc.ninp + 2 * mD};
        if (v.msgs) {
            float * mo[4] = {cc.msg, cc.msg + mD, cc.msg + 2 * mD, cc.msg + 3 * mD};
            mix_into(cc, v.bank, cc.bank_out, lw.msg_query, k_ctrl, mo, T, 0);
            for (int32_t j = 0; j < 3; ++j) {
                control(cc, lw, j, in[j], mo[j], ninp[j], T);
                in[j] = ninp[j];
            }
        }
        const float * n0;
        const float * n1;
        const float * n2;
        if (!full && v.msgs) {
            for (int32_t j = 0; j < 3; ++j) {
                kern::rms_rows(in[j], D, lw.attn_norm, hp.rms_eps, ninp[j], D, T, D, st);
            }
            n0 = ninp[0];
            n1 = ninp[1];
            n2 = ninp[2];
        } else if (!full) {
            kern::rms_rows(in[0], D, lw.attn_norm, hp.rms_eps, ninp[0], D, T, D, st);
            n0 = n1 = n2 = ninp[0];
        } else {
            kern::rms_rows(in[0], D, lw.q_in_norm, hp.rms_eps, ninp[0], D, T, D, st);
            kern::rms_rows(in[1], D, lw.k_in_norm, hp.rms_eps, ninp[1], D, T, D, st);
            kern::rms_rows(in[2], D, lw.v_in_norm, hp.rms_eps, ninp[2], D, T, D, st);
            n0 = ninp[0];
            n1 = ninp[1];
            n2 = ninp[2];
        }

        // projections
        const int32_t qw = nq * hd, kw = nkv * hd;
        kern::matmul(gs, lw.wq, n0, D, cc.q, qw, T, cc.grids, st);
        kern::matmul(gs, lw.wgate, n0, D, cc.gte, qw, T, cc.grids, st);
        kern::matmul(gs, lw.wrel, n0, D, cc.r, nq * hp.n_rel, T, cc.grids, st);
        kern::matmul(gs, lw.wsink, n0, D, cc.snk, nq, T, cc.grids, st);
        kern::matmul(gs, lw.wk, n1, D, cc.k_pre, kw, T, cc.grids, st);
        kern::matmul(gs, lw.wv, n2, D, cc.v_pre, kw, T, cc.grids, st);
        if (full) {
            kern::matmul(gs, lw.k_dyn, n1, D, cc.kd, nkv * L, T, cc.grids, st);
            kern::matmul(gs, lw.v_dyn, n2, D, cc.vd, nkv * L, T, cc.grids, st);
        }

        // short convolutions of K and V (the slot's state: K channels, V channels, attn out, FFN out)
        float * state = cc.conv_all + static_cast<size_t>(v.slot) * cc.conv_ch * (L - 1);
        float * ext   = decode ? cc.conv_ext + static_cast<size_t>(v.slot) * k_max_b * cc.conv_ch : nullptr;
        kern::conv_args ca;
        ca.L       = L;
        ca.state   = state;
        ca.ext     = ext;
        ca.conv_ch = cc.conv_ch;
        ca.commit  = !decode;
        ca.hd      = hd;
        {
            kern::conv_args k = ca;
            k.in      = cc.k_pre;
            k.ld_in   = kw;
            k.w       = lw.k_conv;
            k.taps    = full ? cc.kd : nullptr;
            k.ld_taps = nkv * L;
            k.ch_off  = 0;
            k.n_ch    = kw;
            k.out     = cc.k_post;
            k.ld_out  = kw;
            k.scale   = 1.0f / std::sqrt(static_cast<float>((full ? 2 : 1) * L + 1));
            kern::conv(k, T, st);
            kern::conv_args vv = k;
            vv.in              = cc.v_pre;
            vv.w               = lw.v_conv;
            vv.taps            = full ? cc.vd : nullptr;
            vv.ch_off          = kw;
            vv.out             = cc.v_post;
            kern::conv(vv, T, st);
        }

        // clips, tau, the cache writes and the relative bias
        kern::qkv_post_args qa;
        qa.q          = cc.q;
        qa.ldq        = qw;
        qa.r          = cc.r;
        qa.ldr        = nq * hp.n_rel;
        qa.k          = cc.k_post;
        qa.v          = cc.v_post;
        qa.ldkv       = kw;
        qa.n_q        = nq;
        qa.n_kv       = nkv;
        qa.hd         = hd;
        qa.n_rel      = hp.n_rel;
        qa.q_clip     = lw.q_clip;
        qa.rel_clip   = lw.rel_clip;
        qa.qk_clip    = hp.qk_clip;
        qa.rel_clip_t = hp.rel_clip;
        qa.eps        = hp.rms_eps;
        qa.full       = full;
        qa.value_norm = hp.value_norm;
        qa.log_floor  = hp.log_floor;
        qa.log_alpha  = hp.log_alpha;
        qa.kc         = cc.k_cache[static_cast<size_t>(v.slot)];
        qa.vc         = cc.v_cache[static_cast<size_t>(v.slot)];
        qa.cells      = cc.kv_cells[static_cast<size_t>(v.slot)];
        qa.ring       = cc.kv_ring[static_cast<size_t>(v.slot)];
        qa.d_pos      = decode ? cc.d_meta : nullptr;
        qa.host_pos   = start;
        qa.rel_table  = lw.rel_table;
        qa.extent     = lw.extent;
        qa.bias       = cc.bias;
        qa.bias_ld    = cc.bias_ld;
        kern::qkv_post(qa, T, st);

        kern::attn_args aa;
        aa.q        = cc.q;
        aa.ldq      = qw;
        aa.kc       = qa.kc;
        aa.vc       = qa.vc;
        aa.cells    = qa.cells;
        aa.ring     = qa.ring;
        aa.n_q      = nq;
        aa.n_kv     = nkv;
        aa.hd       = hd;
        aa.bias     = cc.bias;
        aa.bias_ld  = cc.bias_ld;
        aa.extent   = lw.extent;
        aa.sinks    = cc.snk;
        aa.ld_sink  = nq;
        aa.gate     = cc.gte;
        aa.ldg      = qw;
        aa.d_pos    = qa.d_pos;
        aa.host_pos = start;
        aa.n_swa    = full ? 0 : hp.n_swa;
        aa.scale    = 1.0f / std::sqrt(static_cast<float>(hd));
        const int32_t n_split = decode ? (full ? k_attn_splits_glob : k_attn_splits_swa) : k_attn_splits_pf;
        kern::attention(aa, T, n_split, cc.attn_part, cc.attn_o, qw, st);

        // the output projection (row-parallel), the all-reduce, the post-attention conv and the block rule
        kern::matmul(gs, lw.wo, cc.attn_o, qw, cc.part, D, T, cc.grids, st);
        kern::all_reduce(p2p, cc.part, T, D, st);
        {
            kern::conv_args p = ca;
            p.in              = cc.part;
            p.ld_in           = D;
            p.w               = lw.post_conv;
            p.ch_off          = 2 * kw;
            p.n_ch            = D;
            p.out             = x;
            p.ld_out          = D;
            p.scale           = 1.0f / std::sqrt(static_cast<float>(L + 1));
            if (v.push >= 0) {
                kern::copy_rows(blk_buf(cc, v.push), x, T, D, st);
            } else {
                p.resid    = x;
                p.ld_resid = D;
            }
            kern::conv(p, T, st);
        }

        // MoE
        std::vector<int32_t> blocks = v.blocks;
        if (v.push >= 0) {
            blocks.push_back(v.push);
        }
        float * fo[1] = {cc.mixo};
        mix_into(cc, blocks, x, lw.ffn_res_q, 1, fo, T, 0);
        const float * f = cc.mixo;
        if (v.msgs) {
            control(cc, lw, 3, f, cc.msg + 3 * mD, ninp[0], T);
            f = ninp[0];
        }
        kern::rms_rows(f, D, lw.ffn_norm, hp.rms_eps, cc.fnorm, D, T, D, st);
        const int32_t E = hp.n_expert, top_k = hp.n_expert_used;
        kern::matmul(gs, lw.gate_inp, cc.fnorm, D, cc.rlogits, E, T, cc.grids, st);
        kern::route(cc.rlogits, T, E, top_k, lw.exp_probs_b, hp.w_scale, cc.sel_e, cc.sel_w, st);
        const int32_t max_tiles = decode ? std::min(T * top_k, cc.exp_n) : (T * top_k) / k_moe_tb + cc.exp_n;
        kern::build_tiles(cc.sel_e, T * top_k, cc.exp_off, cc.exp_n, k_moe_tb, max_tiles, cc.tiles, cc.tiles_n, st);
        kern::moe_args ma;
        ma.gate      = lw.gate;
        ma.up        = lw.up;
        ma.down      = lw.down;
        ma.fused     = lw.gu_fused;
        ma.n_ff      = hp.n_ff_exp;
        ma.D         = D;
        ma.top_k     = top_k;
        ma.beta      = hp.situ_beta;
        ma.lb        = hp.situ_lb;
        ma.tiles     = cc.tiles;
        ma.tiles_n   = cc.tiles_n;
        ma.max_tiles = max_tiles;
        ma.x         = cc.fnorm;
        ma.ldx       = D;
        ma.h         = cc.moe_h;
        ma.h2        = cc.moe_h + static_cast<size_t>(k_prefill_chunk) * top_k * hp.n_ff_exp;
        ma.y         = cc.moe_y;
        ma.sel_w     = cc.sel_w;
        ma.n_pairs   = T * top_k;
        kern::moe_experts(ma, decode ? nb_for(T) : k_moe_tb, cc.grids, st);
        kern::moe_sum(cc.moe_y, cc.sel_e, top_k, cc.exp_off, cc.exp_n, cc.part, T, D, st);
        kern::all_reduce(p2p, cc.part, T, D, st);
        {
            kern::conv_args p = ca;
            p.in              = cc.part;
            p.ld_in           = D;
            p.w               = lw.ffn_conv;
            p.ch_off          = 2 * kw + D;
            p.n_ch            = D;
            p.resid           = x;
            p.ld_resid        = D;
            p.out             = x;
            p.ld_out          = D;
            p.scale           = 1.0f / std::sqrt(static_cast<float>(L + 1));
            kern::conv(p, T, st);
        }
    }

    // the embedding of T tokens (d_tok) into x
    void embed(int32_t c, const int32_t * d_tok, int32_t T) {
        card_ctx & cc = cards[static_cast<size_t>(c)];
        void *     st = cc.stream;
        kern::embed_rows(cc.tok_embd, cc.vocab_off, d_tok, T, cc.part, hp.n_embd, cc.grids, st);
        kern::all_reduce(p2p_of(cc), cc.part, T, hp.n_embd, st);
        kern::rms_rows(cc.part, hp.n_embd, cc.tok_norm, hp.rms_eps, cc.x, hp.n_embd, T, hp.n_embd, st);
    }

    // the head of B rows starting at row r0: soft-capped logits, the exchanged argmax in d_final_id
    void head(int32_t c, int32_t r0, int32_t B) {
        card_ctx &    cc  = cards[static_cast<size_t>(c)];
        void *        st  = cc.stream;
        const int32_t D   = hp.n_embd;
        const size_t  off = static_cast<size_t>(r0) * D;
        float *       outs[1] = {cc.h_out};
        mix_into(cc, final_blocks, cc.x, cc.output_res_q, 1, outs, B, off);
        kern::rms_rows(cc.h_out + off, D, cc.output_norm, hp.rms_eps, cc.h_out, D, B, D, st);
        kern::gemv(cc.lm_head, cc.h_out, D, cc.logits, cc.vocab_n, B, cc.grids, st);
        kern::argmax_softcap(cc.logits, B, cc.vocab_n, cc.vocab_off, hp.n_vocab_out, hp.softcap, cc.d_argmax_id,
                             cc.d_argmax_v, st);
        kern::argmax_exchange(p2p_of(cc), cc.d_argmax_id, cc.d_argmax_v, B, cc.d_final_id, st);
    }

    // ---- the decode / verify of B rows (d_tokens, positions d_meta[0] + b), the last step's conv rows committed ----
    void enqueue_decode(int32_t c, int32_t B) {
        card_ctx & cc = cards[static_cast<size_t>(c)];
        kern::conv_commit_all(cc.conv_all, cc.conv_ext, hp.n_slot(), cc.conv_ch, hp.n_conv, cc.d_meta + 1, 0,
                              cc.stream);
        embed(c, cc.d_tokens, B);
        for (const visit & v : sched) {
            layer(c, v, B, true, 0);
        }
        head(c, 0, B);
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
        const int32_t            b_cap = lookup_n > 0 ? std::min(k_max_b, look_max + 1) : 1;
        pool.run([&](int32_t c) {
            card_ctx & cc = cards[static_cast<size_t>(c)];
            (void) cudaSetDevice(cc.device);
            for (int32_t B = 1; B <= b_cap && ok[static_cast<size_t>(c)]; ++B) {
                if (!capture(c, [&]() { enqueue_decode(c, B); }, cc.graph_target[B], errs[static_cast<size_t>(c)])) {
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

    // ---- one decode step on every card: rows tok[0..B) at pos; final_ids[b] = the argmax of row b ----
    void run_step(const int32_t * tok, int32_t B, int32_t * final_ids) {
        pool.run([&](int32_t c) {
            card_ctx &         cc = cards[static_cast<size_t>(c)];
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void) cudaSetDevice(cc.device);
            std::memcpy(cc.h_tokens, tok, static_cast<size_t>(B) * sizeof(int32_t));
            cc.h_meta[0] = pos;
            cc.h_meta[1] = uncommitted;
            (void) cudaMemcpyAsync(cc.d_tokens, cc.h_tokens, static_cast<size_t>(B) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st);
            (void) cudaMemcpyAsync(cc.d_meta, cc.h_meta, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            if (use_graph && cc.graph_target[B] != nullptr) {
                (void) cudaGraphLaunch(static_cast<cudaGraphExec_t>(cc.graph_target[B]), st);
            } else {
                enqueue_decode(c, B);
            }
            (void) cudaMemcpyAsync(cc.h_argmax_id, cc.d_final_id, static_cast<size_t>(B) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, st);
            const cudaError_t se = cudaStreamSynchronize(st);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "FNFL inkling2: card %d run_step sync error: %s\n", c, cudaGetErrorString(se));
            }
        });
        uncommitted = 0; // the graph committed them
        std::memcpy(final_ids, cards[0].h_argmax_id, static_cast<size_t>(B) * sizeof(int32_t));
    }

    // the conv inputs of the last step's accepted rows into the state (before a prefill, checkpoint or save)
    void flush_commit() {
        if (uncommitted <= 0) {
            return;
        }
        const int32_t n = uncommitted;
        for (card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            kern::conv_commit_all(cc.conv_all, cc.conv_ext, hp.n_slot(), cc.conv_ch, hp.n_conv, nullptr, n, cc.stream);
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        }
        uncommitted = 0;
    }

    size_t conv_floats() const {
        return static_cast<size_t>(hp.n_slot()) * cards[0].conv_ch * (hp.n_conv - 1);
    }

    void take_ckpt(int32_t at) {
        if (cards[0].n_ckpt <= 0) {
            return;
        }
        flush_commit();
        const int32_t idx = ck_next;
        ck_next           = (ck_next + 1) % cards[0].n_ckpt;
        ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const ckpt & k) { return k.idx == idx || k.pos == at; }),
                    ckpts.end());
        const size_t n = conv_floats();
        for (card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpyAsync(cc.conv_ckpt + static_cast<size_t>(idx) * n, cc.conv_all, n * sizeof(float),
                                   cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(cc.stream));
        }
        ckpts.push_back({at, idx});
        ck_last = at;
    }

    void restore_ckpt(const ckpt & k) {
        const size_t n = conv_floats();
        for (card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpyAsync(cc.conv_all, cc.conv_ckpt + static_cast<size_t>(k.idx) * n, n * sizeof(float),
                                   cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(cc.stream));
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        }
    }

    void zero_conv() {
        for (card_ctx & cc : cards) {
            (void) cudaSetDevice(cc.device);
            (void) cudaMemsetAsync(cc.conv_all, 0, conv_floats() * sizeof(float), static_cast<cudaStream_t>(cc.stream));
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        }
    }

    void drop_ckpts_after(int32_t p) {
        ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const ckpt & k) { return k.pos > p; }), ckpts.end());
        ck_last = std::min(ck_last, p);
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

    bool ring_keeps(int32_t n) const { return !has_ring || n <= 0 || std::max(0, n - hp.n_swa + 1) >= ring_lo; }

    // ---- one prefill chunk: tokens tok[0..T) at positions start..; last: the head on row T - 1 ----
    void run_prefill_chunk(const int32_t * tok, int32_t T, int32_t start, bool last) {
        pool.run([&](int32_t c) {
            card_ctx &         cc = cards[static_cast<size_t>(c)];
            const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
            (void) cudaSetDevice(cc.device);
            (void) cudaMemcpyAsync(cc.d_tok_pf, tok, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                   st);
            embed(c, cc.d_tok_pf, T);
            for (const visit & v : sched) {
                layer(c, v, T, false, start);
            }
            if (last) {
                head(c, T - 1, 1);
                (void) cudaMemcpyAsync(cc.h_argmax_id, cc.d_final_id, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            }
            const cudaError_t se = cudaStreamSynchronize(st);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "FNFL inkling2: card %d prefill sync error: %s\n", c, cudaGetErrorString(se));
            }
        });
    }

    std::vector<int32_t> history() const {
        std::vector<int32_t> h(tokens.begin(), tokens.begin() + std::min<size_t>(tokens.size(), static_cast<size_t>(pos)));
        if (static_cast<int32_t>(tokens.size()) == pos && !bootstrap && pending >= 0) {
            h.push_back(pending);
        } else if (static_cast<int32_t>(tokens.size()) > pos) {
            h.assign(tokens.begin(), tokens.end()); // truncated: the kept tokens past the state
        }
        return h;
    }

    // a prefill's plan: the whole prompt and where the work starts (the KV and conv state adjusted to it)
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
            last_err = "inkling2: empty prompt";
            return FNFL_BAD_REQUEST;
        }
        if (total >= n_ctx) {
            last_err = "inkling2: the prompt (" + std::to_string(total) + " tokens) does not fit the context (" +
                       std::to_string(n_ctx) + ")";
            no_ctx = true;
            return FNFL_BAD_REQUEST;
        }
        flush_commit();
        from = std::min({n_reuse, pos, total - 1});
        if (!ring_keeps(from)) {
            from = 0;
        }
        if (from > 0 && from != cpos) {
            // the conv state is recurrent: resume from the latest checkpoint at or before from
            const ckpt * best = nullptr;
            for (const ckpt & k : ckpts) {
                if (k.pos <= from && k.pos > 0 && ring_keeps(k.pos) && (best == nullptr || k.pos > best->pos)) {
                    best = &k;
                }
            }
            if (best != nullptr) {
                from = best->pos;
                restore_ckpt(*best);
            } else {
                from = 0;
            }
        }
        if (from == 0) {
            zero_conv();
            ring_lo = 0;
        }
        drop_ckpts_after(from);
        pos       = from;
        cpos      = from;
        pending   = -1;
        bootstrap = false;
        tokens.assign(full.begin(), full.begin() + from);
        look_full = false;
        return FNFL_OK;
    }

    void run_chunk_at(const std::vector<int32_t> & full, int32_t done, int32_t T, bool last) {
        if (done > 0 && done != ck_last) {
            take_ckpt(done);
        }
        run_prefill_chunk(full.data() + done, T, done, last);
        note_written(done + T);
        pos  = done + T;
        cpos = pos;
        tokens.assign(full.begin(), full.begin() + pos);
    }

    void finish_prefill() {
        take_ckpt(pos);
        if (samp.temperature <= 0.0f) {
            pending = cards[0].h_argmax_id[0];
        } else {
            std::vector<float> lg;
            gather_logits_row(0, lg);
            pending = sample_from_logits(lg.data(), hp.n_vocab_out, samp, rng);
        }
        bootstrap          = true;
        const int32_t room = n_ctx - pos;
        budget             = samp.max_tokens >= 0 ? std::min(samp.max_tokens, room) : room;
    }

    void reset_state() {
        flush_commit();
        tokens.clear();
        pos       = 0;
        cpos      = 0;
        pending   = -1;
        bootstrap = false;
        ring_lo   = 0;
        budget    = 0;
        look_full = false;
        ckpts.clear();
        ck_last = 0;
        rj      = read_state{};
    }

    // the state blob: the header, then card by card the conv state of every slot and, slot by slot, K then V head by
    // head, the rows of positions [0, pos) (full slots) or [lo, pos) (SWA rings), FP16
    int32_t swa_lo() const { return std::max(0, pos - hp.n_swa + 1); }

    int32_t blob_lo(int32_t s) const { return cards[0].kv_ring[static_cast<size_t>(s)] ? swa_lo() : 0; }

    int64_t blob_bytes() const {
        int64_t n = static_cast<int64_t>(sizeof(blob_header));
        for (const card_ctx & cc : cards) {
            n += static_cast<int64_t>(conv_floats()) * 4;
            for (int32_t s = 0; s < hp.n_slot(); ++s) {
                n += 2LL * (pos - blob_lo(s)) * cc.layers[0].n_kv * hp.hd * 2;
            }
        }
        return n;
    }

    bool copy_kv(const card_ctx & cc, int32_t s, bool v, int32_t lo, int32_t hi, uint8_t * host, bool to_host) const {
        const size_t  si    = static_cast<size_t>(s);
        uint16_t *    base  = v ? cc.v_cache[si] : cc.k_cache[si];
        const int32_t cells = cc.kv_cells[si];
        const size_t  rb    = static_cast<size_t>(hp.hd) * 2;
        const bool    ring  = cc.kv_ring[si];
        size_t        off   = 0;
        for (int32_t h = 0; h < cc.layers[0].n_kv; ++h) {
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
                     "FNFL inkling2 PROFILE: steps=%lld tokens=%lld (%.2f tok/step) | lookup %lld/%lld | avg ms/step: "
                     "gpu=%.2f host=%.2f\n",
                     static_cast<long long>(st_steps), static_cast<long long>(st_tokens),
                     static_cast<double>(st_tokens) / s, static_cast<long long>(st_look_acc),
                     static_cast<long long>(st_look_prop), pr_gpu_ms / s, pr_host_ms / s);
    }

    // the n-gram lookup drafter (--fnfl-lookup N): the latest earlier match of the last N tokens
    static constexpr int32_t k_lookup_ctx_max = 32;
    int32_t try_lookup(int32_t cur, int32_t max_d, int32_t * out, int32_t * ctx) const {
        *ctx = 0;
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
                    int32_t c = 0;
                    while (c < k_lookup_ctx_max && i - 1 - c >= 0 &&
                           tokens[static_cast<size_t>(i - 1 - c)] == tokens[static_cast<size_t>(len - tail - 1 - c)]) {
                        ++c;
                    }
                    *ctx = c;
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
        err = "inkling2: no GPU";
        return false;
    }
    if (params.n_parallel != 1) {
        err = "inkling2: one slot only (-np 1)";
        return false;
    }
    int32_t devices[2] = {0, 1};
    int32_t n_cards    = 2;
    if (params.config.single_card >= 0) {
        if (params.config.single_card >= dev_count) {
            err = "inkling2: --fnfl-single-card " + std::to_string(params.config.single_card) + " is not a device";
            return false;
        }
        devices[0] = params.config.single_card;
        n_cards    = 1;
    } else if (dev_count < 2) {
        n_cards = 1;
    }
    impl & p   = *p_;
    p.n_cards  = n_cards;
    p.spec_d   = std::max(1, std::min(k_max_b - 1, params.config.spec_d));
    p.lookup_n = params.config.lookup > 0 ? params.config.lookup : 0;
    if (const char * lm = std::getenv("FNFL_INK_LOOKUP_MAX")) {
        p.look_max = std::max(1, std::min(k_max_b - 1, std::atoi(lm)));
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
    if (const char * g = std::getenv("FNFL_INK_GRAPHS")) {
        p.use_graph = std::atoi(g) != 0;
    }
    p.samp.temperature = params.temperature;
    p.samp.top_k       = params.top_k;
    p.samp.top_p       = params.top_p;
    p.samp.min_p       = params.min_p;

    load_options opt;
    opt.n_ctx          = params.n_ctx;
    opt.reserve_mib    = std::max(0, params.config.expert_reserve_mib);
    opt.device_cap_mib = params.config.device_cap_mib;
    if (const char * ck = std::getenv("FNFL_INK_CKPT")) {
        opt.n_ckpt = std::max(0, std::min(k_max_ckpt, std::atoi(ck)));
    }
    if (const char * eh = std::getenv("FNFL_INK_EXPERTS_HOST")) {
        opt.experts_host = std::atoi(eh) != 0;
    }
    if (!load_weights(params.model_path, n_cards, devices, opt, p.hp, p.cards, p.lr, err)) {
        for (auto & c : p.cards) {
            free_card(c);
        }
        p.cards.clear();
        return false;
    }
    p.n_ctx    = p.lr.n_ctx;
    p.has_ring = p.lr.swa_cells < p.n_ctx;
    p.build_schedule();
    p.pool.init(n_cards, devices);

    if (p.use_graph) {
        std::string gerr;
        if (!p.capture_graphs(gerr)) {
            std::fprintf(stderr, "FNFL inkling2: graph capture failed (%s); eager launches\n", gerr.c_str());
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
        meta.arch = p.hp.arch;
    }
    meta.n_ctx_train = p.hp.n_ctx_train;
    meta.n_embd      = p.hp.n_embd;
    meta.n_params    = p.lr.total_params;
    meta.size        = p.lr.file_bytes;
    meta.n_ctx_slot  = p.n_ctx;
    meta.n_slots     = 1;

    int32_t n_full = 0;
    for (int32_t il = 0; il < p.hp.n_layer; ++il) {
        n_full += p.hp.is_swa[il] ? 0 : 1;
    }
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    double           host_gib = 0.0;
    for (const auto & cc : p.cards) {
        host_gib += static_cast<double>(cc.host_expert_bytes) / gib;
    }
    std::fprintf(stderr,
                 "FNFL inkling2: %s %dL (%d visits, %d full + %d SWA [window %d], D=%d, %d x top-%d experts, softcap "
                 "%.1f) on %d GPU(s) in %.2f s | ctx %d | weights %.2f GiB/card, host experts %.2f GiB | lookup=%d "
                 "graphs=%s\n",
                 p.hp.arch.c_str(), p.hp.n_layer, static_cast<int32_t>(p.sched.size()), n_full, p.hp.n_layer - n_full,
                 p.hp.n_swa, p.hp.n_embd, p.hp.n_expert, p.hp.n_expert_used, static_cast<double>(p.hp.softcap),
                 n_cards, ms_since(t0) / 1000.0, p.n_ctx, static_cast<double>(p.cards[0].weight_bytes) / gib, host_gib,
                 p.lookup_n, p.use_graph ? "on" : "off");
    return true;
}

fnfl_status engine::set_sampling(int32_t slot, const fnfl_sampling & params, std::string & err) {
    if (slot != 0) {
        err = "inkling2: only slot 0";
        return FNFL_BAD_REQUEST;
    }
    fn::think::config tc;
    tc.budget        = params.reasoning_budget;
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
        p.last_err = "inkling2: invalid prefill arguments";
        return FNFL_BAD_REQUEST;
    }
    if (p.rj.active) {
        p.last_err = "inkling2: a read job is in progress";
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
    std::fprintf(stderr, "FNFL inkling2 prefill: %d tokens (%d kept, %d read) in %.3f s (%.1f tok/s)\n", total, from,
                 total - from, dt, (total - from) / std::max(dt, 1e-6));
    return FNFL_OK;
}

fnfl_status engine::step(int32_t slot, fnfl_step_result & result) {
    impl & p = *p_;
    result   = fnfl_step_result{};
    if (slot != 0) {
        p.last_err = "inkling2: invalid slot";
        return FNFL_BAD_REQUEST;
    }
    if (p.pending < 0) {
        p.last_err = "inkling2: step without a prefill";
        return FNFL_BAD_REQUEST;
    }
    if (p.budget <= 0 || p.pos >= p.n_ctx - 1) {
        result.end = true;
        p.print_profile();
        return FNFL_OK;
    }
    if (p.bootstrap) {
        p.bootstrap         = false;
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
    int32_t       drafts[k_max_b] = {};
    int32_t       n_draft         = 0;
    if (max_d > 0 && p.lookup_n > 0) {
        // a burst past spec_d (up to look_max drafts) when the match is strong: 8 more tokens before it agree, or the
        // last lookup step took all its drafts
        constexpr int32_t k_lookup_long_ctx = 8;
        int32_t           ctx               = 0;
        n_draft = p.try_lookup(p.pending, std::max(max_d, std::min(p.look_max, room)), drafts, &ctx);
        if (n_draft > max_d && !(p.look_full || ctx >= k_lookup_long_ctx)) {
            n_draft = max_d;
        }
    }
    int32_t batch[k_max_b] = {};
    batch[0]               = p.pending;
    for (int32_t j = 0; j < n_draft; ++j) {
        batch[j + 1] = drafts[j];
    }
    int32_t final_ids[k_max_b] = {};
    p.run_step(batch, n_draft + 1, final_ids);
    p.note_written(p.pos + n_draft + 1);
    const auto t1 = clk::now();

    int32_t            accepted = 0;
    int32_t            bonus    = -1;
    std::vector<float> row;
    for (int32_t j = 0; j < n_draft; ++j) {
        int32_t t;
        if (p.samp.temperature <= 0.0f) {
            t = final_ids[j];
        } else {
            p.gather_logits_row(j, row);
            t = sample_from_logits(row.data(), p.hp.n_vocab_out, p.samp, p.rng);
        }
        if (t != drafts[j]) {
            bonus = t;
            break;
        }
        ++accepted;
    }
    if (bonus < 0) {
        if (p.samp.temperature <= 0.0f) {
            bonus = final_ids[n_draft];
        } else {
            p.gather_logits_row(n_draft, row);
            bonus = sample_from_logits(row.data(), p.hp.n_vocab_out, p.samp, p.rng);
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

    // the KV of rows 0..accepted is kept; their conv inputs are committed at the start of the next step
    p.tokens.resize(static_cast<size_t>(p.pos));
    p.tokens.push_back(p.pending);
    for (int32_t j = 0; j < accepted; ++j) {
        p.tokens.push_back(drafts[j]);
    }
    p.pos += accepted + 1;
    p.cpos        = p.pos;
    p.uncommitted = accepted + 1;
    p.pending     = bonus;
    p.budget -= n_out;
    if (p.pos - p.ck_last >= k_prefill_chunk) {
        p.take_ckpt(p.pos);
    }

    for (int32_t i = 0; i < n_out; ++i) {
        result.tokens[i] = out[i];
    }
    result.n_tokens = n_out;
    result.d        = n_draft;
    result.a        = accepted;
    result.lookup   = n_draft > 0;
    result.end      = hit_eog || p.budget <= 0 || p.pos >= p.n_ctx - 1;

    p.st_steps += 1;
    p.st_tokens += n_out;
    p.st_look_prop += n_draft;
    p.st_look_acc += accepted;
    p.look_full = n_draft > 0 && accepted == n_draft;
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
        p.zero_conv();
        return FNFL_OK;
    }
    const std::vector<int32_t> his = p.history();
    if (n_keep >= static_cast<int32_t>(his.size())) {
        return FNFL_OK;
    }
    p.flush_commit();
    p.tokens.assign(his.begin(), his.begin() + n_keep);
    p.pending   = -1;
    p.bootstrap = false;
    p.drop_ckpts_after(n_keep);
    if (n_keep <= p.pos && p.ring_keeps(n_keep)) {
        p.pos = n_keep; // the KV of [0, n_keep) stays; the next prefill resumes the conv state from a checkpoint
    } else {
        p.pos     = 0;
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
        err = "inkling2: invalid read arguments";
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
    (void) n_groups;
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
    std::fprintf(stderr, "FNFL inkling2 read: %d tokens (%d kept, %d read) in %.3f s (%.1f tok/s)\n", p.rj.total,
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
    const impl & p   = *p_;
    info             = fnfl_read_report{};
    info.live        = p.rj.active;
    info.cancel      = p.rj.cancel;
    info.total       = p.rj.active ? p.rj.total : p.pos;
    info.from        = p.rj.active ? p.rj.from : 0;
    info.committed   = p.pos;
    info.chunk       = p.rj.chunks_done;
    info.chunks      = p.rj.chunks;
    info.next_rows   = p.rj.active ? std::min(k_prefill_chunk, p.rj.total - p.rj.done) : 0;
    info.lane        = p.rj.active ? 0 : -1;
    info.layers      = static_cast<int32_t>(p.sched.size());
    info.groups      = 1;
    info.steps       = p.rj.steps;
    info.chunks_done = p.rj.chunks_done;
    info.service_ms  = p.rj.service_ms;
    info.longest_step_ms = p.rj.longest_ms;
    return true;
}

int64_t engine::state_size(int32_t slot, std::string & err) const {
    if (slot != 0) {
        err = "inkling2: only slot 0";
        return -1;
    }
    if (p_->pos <= 0 || p_->rj.active || p_->cpos != p_->pos) {
        err = "inkling2: the slot holds no state";
        return -1;
    }
    return p_->blob_bytes();
}

fnfl_status engine::state_save(int32_t slot, void * dst, int64_t bytes, std::string & err) {
    impl & p = *p_;
    if (slot != 0 || dst == nullptr || p.pos <= 0 || p.rj.active || p.cpos != p.pos) {
        err = "inkling2: state dump: no such slot, buffer or state";
        return FNFL_BAD_REQUEST;
    }
    if (bytes < p.blob_bytes()) {
        err = "inkling2: state dump: the buffer is smaller than the state";
        return FNFL_BAD_REQUEST;
    }
    p.flush_commit();
    blob_header h;
    h.n_cards   = p.n_cards;
    h.n_slot    = p.hp.n_slot();
    h.pos       = p.pos;
    h.ring_lo   = p.swa_lo();
    h.swa_cells = p.lr.swa_cells;
    h.n_embd    = p.hp.n_embd;
    h.conv_ch   = p.cards[0].conv_ch;
    h.n_conv    = p.hp.n_conv;
    auto * out  = static_cast<uint8_t *>(dst);
    std::memcpy(out, &h, sizeof(h));
    size_t       off = sizeof(h);
    const size_t cb  = p.conv_floats() * sizeof(float);
    for (const card_ctx & cc : p.cards) {
        (void) cudaSetDevice(cc.device);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        if (cudaMemcpy(out + off, cc.conv_all, cb, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "inkling2: state dump: a device copy failed";
            return FNFL_ERROR;
        }
        off += cb;
        for (int32_t s = 0; s < p.hp.n_slot(); ++s) {
            const int32_t lo  = p.blob_lo(s);
            const size_t  len = static_cast<size_t>(p.pos - lo) * cc.layers[0].n_kv * p.hp.hd * 2;
            for (int v = 0; v < 2; ++v) {
                if (!p.copy_kv(cc, s, v != 0, lo, p.pos, out + off, true)) {
                    err = "inkling2: state dump: a device copy failed";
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
        err = "inkling2: state adopt: no such slot, blob or prefix";
        return FNFL_BAD_REQUEST;
    }
    if (p.rj.active) {
        err = "inkling2: state adopt: a read is in progress";
        return FNFL_BAD_REQUEST;
    }
    blob_header h;
    std::memcpy(&h, src, sizeof(h));
    if (h.magic != k_blob_magic || h.version != k_blob_version || h.n_cards != p.n_cards ||
        h.n_slot != p.hp.n_slot() || h.swa_cells != p.lr.swa_cells || h.n_embd != p.hp.n_embd ||
        h.conv_ch != p.cards[0].conv_ch || h.n_conv != p.hp.n_conv || h.pos <= 0 || h.pos >= p.n_ctx ||
        static_cast<int64_t>(h.pos) != n_pfx) {
        err = "inkling2: state adopt: the blob is not this engine's state of these tokens";
        return FNFL_BAD_REQUEST;
    }
    p.flush_commit();
    const int32_t keep_pos = p.pos;
    p.pos                  = h.pos;
    if (p.blob_bytes() != bytes) {
        p.pos = keep_pos;
        err   = "inkling2: state adopt: the blob's size does not match its header";
        return FNFL_BAD_REQUEST;
    }
    const auto * in  = static_cast<const uint8_t *>(src);
    size_t       off = sizeof(h);
    const size_t cb  = p.conv_floats() * sizeof(float);
    for (const card_ctx & cc : p.cards) {
        (void) cudaSetDevice(cc.device);
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(cc.stream));
        if (cudaMemcpy(cc.conv_all, in + off, cb, cudaMemcpyHostToDevice) != cudaSuccess) {
            p.reset_state();
            err = "inkling2: state adopt: a device copy failed";
            return FNFL_ERROR;
        }
        off += cb;
        for (int32_t s = 0; s < p.hp.n_slot(); ++s) {
            const int32_t lo  = p.blob_lo(s);
            const size_t  len = static_cast<size_t>(p.pos - lo) * cc.layers[0].n_kv * p.hp.hd * 2;
            for (int v = 0; v < 2; ++v) {
                if (!p.copy_kv(cc, s, v != 0, lo, p.pos, const_cast<uint8_t *>(in + off), false)) {
                    p.reset_state();
                    err = "inkling2: state adopt: a device copy failed";
                    return FNFL_ERROR;
                }
                off += len;
            }
        }
    }
    p.tokens.assign(pfx, pfx + n_pfx);
    p.cpos      = p.pos;
    p.pending   = -1;
    p.bootstrap = false;
    p.ring_lo   = p.has_ring ? h.ring_lo : 0;
    p.ckpts.clear();
    p.ck_last = 0;
    p.take_ckpt(p.pos);
    return FNFL_OK;
}

bool engine::pool(fnfl_pool_report & out) const {
    out                = fnfl_pool_report{};
    out.on             = false;
    out.capacity_cells = p_->n_ctx;
    out.mapped[0]      = p_->pos;
    return true;
}

} // namespace fn::inkling2
