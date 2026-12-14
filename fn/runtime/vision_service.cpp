#include "fn/runtime/vision_service.h"
#include "fn/vision/host_affinity.h"  // VISH: --fnfl-vision-host-cpus applies here, per slice

#include "fn/kernels/embed/embed.h"
#include "fn/model/pass.h"
#include "fn/model/state.h"
#include "fn/runtime/prompt_plan.h"
#include "fn/vision/profile.h"
#include "fn/vision/sizes.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace fn::runtime {

namespace {

constexpr int32_t half_cols = vision::out_width / 2;  // 1,280: a card's columns of a supplied row

bool fail(std::string & err, const std::string & what) {
    err = "vision: " + what;
    return false;
}

bool ok(cudaError_t e, const char * what, std::string & err) {
    if (e == cudaSuccess) {
        return true;
    }
    return fail(err, std::string(what) + ": " + cudaGetErrorString(e));
}

cudaEvent_t ev(void * e) {
    return static_cast<cudaEvent_t>(e);
}

cudaStream_t st(void * s) {
    return static_cast<cudaStream_t>(s);
}

vision_cache_key make_cache_key(const vision::prepared & img) {
    vision_cache_key k;
    k.digest     = img.digest;
    k.patch_hash = hash_vision_patch_rows(img.rows.data(), img.rows.size());
    k.nx         = img.nx;
    k.ny         = img.ny;
    return k;
}

}  // namespace

vision_service::~vision_service() {
    release();
}

void vision_service::release() {
    // VISH: clean up host resources even if init() failed before m_ was bound
    host_v_.reset();
    hw_enc_ = vision::host::enc_weights();
    host_rows_.clear();
    host_cache_.clear();
    host_cache_.set_capacity(0);
    host_   = false;
    if (m_ == nullptr) {
        return;
    }
    for (int32_t c = 0; c < 2; ++c) {
        enc_[c].release();  // synchronizes its stream
        w_[c].release();
    }
    for (int32_t c = 0; c < 2; ++c) {
        if (tok_dev_[c] != nullptr) {
            cudaSetDevice(m_->device[c]);
            cudaFree(tok_dev_[c]);
            tok_dev_[c] = nullptr;
        }
    }
    if (own_s1_ != nullptr) {
        cudaSetDevice(m_->device[1]);
        cudaStreamSynchronize(st(own_s1_));
        cudaStreamDestroy(st(own_s1_));
    }
    own_s1_ = s1_ = nullptr;
    lanes_        = 0;
    queue_.clear();
    next_        = 0;
    tok_full_[0] = tok_full_[1] = nullptr;
    const auto destroy          = [&](void *& e, int32_t c) {
        if (e != nullptr) {
            cudaSetDevice(m_->device[c]);
            cudaEventDestroy(ev(e));
            e = nullptr;
        }
    };
    destroy(ev_blocks_, 0);
    destroy(ev_copied_, 1);
    destroy(ev_supplied_, 1);
    for (int32_t c = 0; c < 2; ++c) {
        destroy(ev_tail_[c], c);
        for (int32_t l = 0; l < 2; ++l) {
            for (int32_t s = 0; s < 2; ++s) {
                destroy(ev_up_[l][c][s], c);
            }
        }
    }
    m_ = nullptr;
}

bool vision_service::init(model::model & m, const std::string & path, std::string & err) {
    release();
    const model::reserved_class * wc = m.state_class("vision weights (VIS1)");
    const model::reserved_class * dc = m.state_class("vision work (VIS1)");
    const model::reserved_class * hc = m.state_class("vision staging (VIS1)");
    if (wc == nullptr || dc == nullptr || hc == nullptr) {
        return fail(err, "the vision classes are not reserved (the load had no projector: load_params::mmproj)");
    }
    using namespace fn::vision;
    const int64_t want_w[2] = { int64_t(weight_bytes(0, vision_split, true, false)),
                                int64_t(weight_bytes(vision_split, blocks, false, true)) };
    const int64_t want_s    = int64_t(plan_scratch(max_patches).total);
    for (int32_t c = 0; c < 2; ++c) {
        if (wc->plan.parts[0].bytes[c] != want_w[c] || dc->plan.parts[model::vp_scratch].bytes[c] != want_s ||
            int64_t(weight_stage_bytes(c == 0 ? 0 : vision_split, c == 0 ? vision_split : blocks, c == 1)) > want_s) {
            return fail(err, "the vision class differs from fn/vision/sizes.h's plan");
        }
    }
    if (hc->plan.parts[model::vs_patch].bytes[0] != int64_t(patch_stage_bytes(max_patches))) {
        return fail(err, "the vision staging class differs from fn/vision/sizes.h's plan");
    }
    host_weights hw;
    range_report rr;
    if (!load_host(path, hw, err)) {
        return fail(err, path + ": " + err);
    }
    if (!range_check(hw, rr) || !rr.ok) {
        return fail(err, path + ": the FP16 range proof failed (an operand bound reaches 65,504)");
    }
    // VISH (--fnfl-vision-host): the encoder is the host's CPU, so the two classes that normally live on the
    // cards are pinned host memory (model::host_class), nothing here uploads a weight, and the lane's device
    // rows are filled by the merger's copy in advance_host. The classes are still reserved and still accounted
    // for by state.h's plan; only their placement differs, which is why the checks above are unchanged.
    if (m.vision_host) {
        const double eps = vision_profiles[hw.profile].eps;
        if (!host::convert_weights(hw, hw_enc_, err, m.vision_host_f16)) {
            release();
            return fail(err, path + ": " + err);
        }
        hw = host_weights();  // the F32 copy is the encoder's now
        host_ = true;
        if (!host_v_.init(hw_enc_, eps, m.vision_host_threads, m.vision_host_cpus, err)) {
            release();
            return fail(err, path + ": " + err);
        }
        mode_ = mode::encoder;
        m_    = &m;
        if (!own_stream(err) || !attach(m, err)) {
            release();
            return false;
        }
        const int32_t cache_mb = std::max(0, m.vision_host_cache_mb);
        host_cache_.set_capacity(size_t(cache_mb) * 1024ull * 1024ull);
        std::fprintf(stderr,
                     "FNFL vision: %s: host encoder (%s, %d worker threads): weights %.1f + %.1f MiB and scratch "
                     "%.1f MiB in pinned host memory rather than on the cards, %d read lane%s (%d and %d rows)\n",
                     path.c_str(), fng_version(), m.vision_host_threads, double(want_w[0]) / 1048576.0,
                     double(want_w[1]) / 1048576.0, double(want_s) / 1048576.0, lanes_, lanes_ > 1 ? "s" : "",
                     lane_rows_[0], lane_rows_[1]);
        std::fprintf(stderr, "FNFL vision: host embedding cache: %s\n",
                     cache_mb > 0 ? (std::to_string(cache_mb) + " MiB LRU (0 B VRAM)").c_str() : "disabled");
        // The three tuning knobs, on their own line so a reader can tell what this box was asked to do -- and, on
        // the f16 path, what the narrower operands actually cost. Those numbers are measured over every weight of
        // the six converted operands at load, not sampled, so the banner is evidence rather than a claim.
        char cost[256];
        if (hw_enc_.f16) {
            std::snprintf(cost, sizeof(cost),
                          "f16 (moves %.1e of the converted weights' own energy, worst single weight %.1e, %zu of "
                          "%zu over 1e-3, %zu below F16 smallest normal)",
                          hw_enc_.conv_rel_l2, hw_enc_.conv_worst, hw_enc_.conv_over, hw_enc_.conv_n,
                          hw_enc_.conv_tiny);
        } else {
            std::snprintf(cost, sizeof(cost), "f32 (BF16 widened, exact)");
        }
        std::fprintf(stderr, "FNFL vision: host encoder multiplies %s, %d block%s per read step, cores: %s\n",
                     cost, m.vision_host_slice, m.vision_host_slice == 1 ? "" : "s",
                     host_v_.affinity_note().empty() ? "wherever the OS puts them (--fnfl-vision-host-cpus N)"
                                                     : host_v_.affinity_note().c_str());
        return true;
    }
    m_ = &m;
    for (int32_t c = 0; c < 2; ++c) {
        const int32_t b0 = c == 0 ? 0 : vision_split, b1 = c == 0 ? vision_split : blocks;
        void *        scratch = dc->part_ptr(model::vp_scratch, c);
        if (!w_[c].upload(hw, m.device[c], b0, b1, c == 0, c == 1, err, wc->part_ptr(0, c), scratch) ||
            !enc_[c].init(m.device[c], max_patches, err, enc_chunk, scratch,
                          c == 0 ? reinterpret_cast<float *>(hc->part_ptr(model::vs_patch, 0)) : nullptr)) {
            const std::string e = err;
            release();
            return fail(err, "card " + std::to_string(c) + ": " + e);
        }
    }
    hw    = host_weights();  // the host copy is no longer needed
    mode_ = mode::encoder;
    s1_   = enc_[1].stream();
    if (!attach(m, err)) {
        return false;
    }
    std::fprintf(stderr,
                 "FNFL vision: %s: weights %.1f + %.1f MiB, scratch %.1f MiB a card, %d read lane%s (%d and %d rows)\n",
                 path.c_str(), double(want_w[0]) / 1048576.0, double(want_w[1]) / 1048576.0, double(want_s) / 1048576.0,
                 lanes_, lanes_ > 1 ? "s" : "", lane_rows_[0], lane_rows_[1]);
    return true;
}

bool vision_service::init_planes(model::model & m, std::string & err) {
    release();
    if (m.state_class("vision work (VIS1)") == nullptr || m.state_class("vision staging (VIS1)") == nullptr) {
        return fail(err, "the vision classes are not reserved (the split's back takes planes only)");
    }
    m_    = &m;
    mode_ = mode::planes;
    return own_stream(err) && attach(m, err);
}

bool vision_service::init_synthetic(model::model & m, const synthetic_rows & rows, std::string & err) {
    release();
    if (m.state_class("vision work (VIS1)") == nullptr || m.state_class("vision staging (VIS1)") == nullptr || !rows) {
        return fail(err, "the vision classes are not reserved, or no row source (the tests' synthetic images)");
    }
    m_     = &m;
    mode_  = mode::synthetic;
    synth_ = rows;
    return own_stream(err) && attach(m, err);
}

bool vision_service::token_row(target & t, bool drafts, std::string & err) {
    const model::reserved_class * wc = m_ == nullptr ? nullptr : m_->state_class("vision weights (VIS1)");
    if (wc == nullptr || wc->plan.parts.size() < 2 || wc->plan.parts[1].bytes[0] == 0) {
        return !drafts || fail(err, "the box drafts over its image rows and the load reserved no image-token row");
    }
    if (wc->plan.parts[1].bytes[0] != model::vision_token_row_bytes ||
        wc->plan.parts[1].bytes[1] != model::vision_token_row_bytes) {
        return fail(err, "the image-token row differs from state.h's layout");
    }
    uint8_t * const p[2] = { host_ ? tok_dev_[0] : wc->part_ptr(1, 0), host_ ? tok_dev_[1] : wc->part_ptr(1, 1) };
    if (host_ && (p[0] == nullptr || p[1] == nullptr)) {
        return fail(err, "host vision: token_row has no device scratch (attach did not run)");
    }
    const int32_t        d[2] = { m_->device[0], m_->device[1] };
    const int32_t        tok  = image_token;
    fn::embed::rows_args a[2];
    const auto           sync = [&](const char * what) {
        for (int32_t k = 0; k < 2; ++k) {
            if (!ok(cudaSetDevice(d[k]), "device", err) || !ok(cudaStreamSynchronize(st(t.stream(k))), what, err)) {
                return false;
            }
        }
        return true;
    };
    for (int32_t k = 0; k < 2; ++k) {
        model::pass_card & pc = t.card(k);
        a[k].table            = pc.token_embd;
        a[k].grids            = pc.c.dense_grids;
        a[k].tok              = reinterpret_cast<const int32_t *>(p[k] + model::vtr_tok);
        a[k].rows             = 1;
        a[k].card             = k;
        a[k].own              = reinterpret_cast<float *>(p[k] + model::vtr_own);
        a[k].full             = reinterpret_cast<float *>(p[k] + model::vtr_full);
        a[k].streams          = reinterpret_cast<float *>(p[k] + model::vtr_streams);
        a[k].err              = reinterpret_cast<uint32_t *>(p[k] + model::vtr_err);
        a[k].q8               = pc.embd_q8;
        a[k].iq4_nl           = pc.embd_iq4_nl;
        a[k].iq4_xs           = pc.embd_iq4_xs;
        if (!ok(cudaSetDevice(d[k]), "device", err) ||
            !ok(cudaMemcpy(p[k] + model::vtr_tok, &tok, 4, cudaMemcpyHostToDevice), "token row", err) ||
            !ok(cudaMemset(p[k] + model::vtr_err, 0, 4), "token row", err)) {
            return false;
        }
        if (!fn::embed::embed_rows(a[k], st(t.stream(k)))) {
            return fail(err, "the image token's embedding (card " + std::to_string(k) + ")");
        }
    }
    if (!sync("token row")) {
        return false;
    }
    for (int32_t k = 0; k < 2; ++k) {
        if (!ok(cudaMemcpyPeer(p[k] + model::vtr_recv, d[k], p[1 - k] + model::vtr_own, d[1 - k],
                               size_t(half_cols) * 4),
                "token row peer", err)) {
            return false;
        }
    }
    for (int32_t k = 0; k < 2; ++k) {
        if (!ok(cudaSetDevice(d[k]), "device", err) ||
            !fn::embed::embed_join(a[k], reinterpret_cast<const float *>(p[k] + model::vtr_recv), st(t.stream(k)))) {
            return err.empty() ? fail(err, "the image token's embedding join") : false;
        }
    }
    if (!sync("token row join")) {
        return false;
    }
    for (int32_t k = 0; k < 2; ++k) {
        uint32_t e = 0;
        if (!ok(cudaSetDevice(d[k]), "device", err) ||
            !ok(cudaMemcpy(&e, p[k] + model::vtr_err, 4, cudaMemcpyDeviceToHost), "token row", err)) {
            return false;
        }
        if (e != 0) {
            return fail(err, "the image token's embedding: error word " + std::to_string(e));
        }
        tok_full_[k] = reinterpret_cast<const float *>(p[k] + model::vtr_full);
    }
    return true;
}

bool vision_service::own_stream(std::string & err) {
    cudaStream_t s = nullptr;
    if (!ok(cudaSetDevice(m_->device[1]), "device", err) ||
        !ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream", err)) {
        release();
        return false;
    }
    own_s1_ = s1_ = s;
    return true;
}

bool vision_service::attach(model::model & m, std::string & err) {
    // VISH: with the flag the class token_row() writes into is pinned host memory, while the writes it makes
    // are cudaMemset, cudaMemcpy and device kernels. The row is rebuilt from the target's own embedding on
    // every call, so it gets a device scratch of the same layout instead: the same bytes, in the address space
    // the code expects. 14 KiB a card.
    if (host_) {
        for (int32_t c = 0; c < 2; ++c) {
            if (!ok(cudaSetDevice(m.device[c]), "device", err) ||
                !ok(cudaMalloc(reinterpret_cast<void **>(&tok_dev_[c]), size_t(model::vision_token_row_bytes)),
                    "token row scratch", err)) {
                return false;
            }
        }
    }
    const model::reserved_class * dc = m.state_class("vision work (VIS1)");
    const model::reserved_class * hc = m.state_class("vision staging (VIS1)");
    lanes_                           = 0;
    const int32_t lane0_rows = m.prompt_chunk_rows > 0 ? m.prompt_chunk_rows : fn::runtime::pf_chunk_rows;
    for (int32_t l = 0; l < 2; ++l) {
        const int32_t rows = l == 0 ? lane0_rows : model::resolve_lane1_rows(lane0_rows);
        const int64_t pl   = dc->plan.parts[model::vision_lane_part(model::vp_planes, l)].bytes[0];
        if (pl == 0) {
            break;
        }
        const int64_t sup = dc->plan.parts[model::vision_lane_part(model::vp_supply, l)].bytes[0];
        if (pl != model::vision_plane_bytes(rows) ||
            (mode_ != mode::planes && (sup != int64_t(rows) * half_cols * 4 ||
                                       dc->plan.parts[model::vision_lane_part(model::vp_rows, l)].bytes[1] !=
                                           int64_t(vision::max_tokens) * vision::out_width * 4))) {
            release();
            return fail(err, "the vision work class's lane " + std::to_string(l) + " differs from the plan");
        }
        lane_rows_[l] = rows;
        rows_[l]      = reinterpret_cast<float *>(dc->part_ptr(model::vision_lane_part(model::vp_rows, l), 1));
        for (int32_t c = 0; c < 2; ++c) {
            supply_[l][c] = reinterpret_cast<float *>(dc->part_ptr(model::vision_lane_part(model::vp_supply, l), c));
            planes_[l][c] = dc->part_ptr(model::vision_lane_part(model::vp_planes, l), c);
            slots_[l][c]  = hc->part_ptr(model::vs_planes + l, c);
        }
        ++lanes_;
    }
    if (lanes_ < 1) {
        release();
        return fail(err, "the vision class has no read lane");
    }
    const auto make = [&](void *& e, int32_t c) {
        cudaEvent_t x = nullptr;
        const bool  r = ok(cudaSetDevice(m.device[c]), "device", err) &&
                        ok(cudaEventCreateWithFlags(&x, cudaEventDisableTiming), "event", err);
        e             = x;
        return r;
    };
    bool good = make(ev_blocks_, 0) && make(ev_copied_, 1) && make(ev_supplied_, 1);
    for (int32_t c = 0; c < 2 && good; ++c) {
        good = make(ev_tail_[c], c);
        for (int32_t l = 0; l < lanes_ && good; ++l) {
            good = make(ev_up_[l][c][0], c) && make(ev_up_[l][c][1], c);
        }
    }
    if (!good) {
        const std::string e = err;
        release();
        err = e;
        return false;
    }
    return true;
}

bool vision_service::synthetic(const image_span & s, int32_t lane, std::string & err) {
    // the tests' rows: generated on the host, uploaded on the copy stream and waited for (the host buffer's life)
    std::vector<float> h(size_t(s.tokens()) * vision::out_width);
    synth_(s, h.data());
    if (!ok(cudaSetDevice(m_->device[1]), "device", err) ||
        !ok(cudaMemcpyAsync(rows_[lane], h.data(), h.size() * 4, cudaMemcpyHostToDevice, st(s1_)), "rows", err) ||
        !ok(cudaStreamSynchronize(st(s1_)), "rows", err)) {
        return false;
    }
    return true;
}

bool vision_service::advance(int32_t budget, std::string & err) {
    if (host_) {
        return advance_host(budget, err);  // VISH: the same slice machine with no card in it
    }
    const queued &           q  = queue_.front();
    const vision::prepared & im = *q.img;
    const int32_t            d0 = m_->device[0], d1 = m_->device[1];
    cudaStream_t             s0 = st(enc_[0].stream()), s1 = st(enc_[1].stream());
    const auto               bad = [&](int32_t c, const char * what) {
        return fail(err, "card " + std::to_string(c) + ": " + (enc_[c].error() != nullptr ? enc_[c].error() : what));
    };
    for (int32_t ran = 0; ran < budget && next_ < vision::blocks;) {
        const int32_t b = next_;
        if (b < vision::vision_split) {
            const int32_t e = std::min(vision::vision_split, b + (budget - ran));
            if (!ok(cudaSetDevice(d0), "device", err)) {
                return false;
            }
            // card 0 overwrites its residual only after card 1 copied the previous one
            if (b == 0 &&
                (!ok(cudaStreamWaitEvent(s0, ev(ev_copied_), 0), "wait copy", err) || !enc_[0].embed(w_[0], im))) {
                return err.empty() ? bad(0, "embed") : false;
            }
            if (!enc_[0].run_blocks(w_[0], b, e)) {
                return bad(0, "encoder");
            }
            if (e == vision::vision_split) {
                if (!ok(cudaEventRecord(ev(ev_blocks_), s0), "record blocks", err) ||
                    !ok(cudaSetDevice(d1), "device", err) ||
                    !ok(cudaStreamWaitEvent(s1, ev(ev_blocks_), 0), "wait blocks", err)) {
                    return false;
                }
                if (!enc_[1].begin_from_residual(enc_[0].residual(), im.gw, im.gh)) {
                    return bad(1, "residual");
                }
                if (!ok(cudaEventRecord(ev(ev_copied_), s1), "record copy", err)) {
                    return false;
                }
            }
            ran += e - b;
            next_ = e;
        } else {
            const int32_t e = std::min(vision::blocks, b + (budget - ran));
            if (!ok(cudaSetDevice(d1), "device", err) || !enc_[1].run_blocks(w_[1], b, e)) {
                return err.empty() ? bad(1, "encoder") : false;
            }
            ran += e - b;
            next_ = e;
        }
    }
    if (next_ == vision::blocks && !enc_[1].merge(w_[1], rows_[q.lane])) {
        return bad(1, "merger");
    }
    return true;
}

// VISH: advance() without a card. The patch embedding is the patch-embed graph; a range is a graph whose input
// is the residual the previous range ended on, which is the state the device path carries in
// encoder::residual() and hands across the cards with begin_from_residual. The merger writes the image's rows
// to a host vector and this copies them into the lane's device rows, on card 1's stream - the stream copy_run
// and supplied are already ordered on - so the ordering the rest of the service relies on is unchanged. A
// graph run blocks, so a slice is complete when this returns, as it must be: a read step is synchronous.
bool vision_service::upload_host_rows(int32_t lane, const float * data, size_t n_floats, std::string & err) {
    return ok(cudaSetDevice(m_->device[1]), "device", err) &&
           ok(cudaMemcpyAsync(rows_[lane], data, n_floats * sizeof(float), cudaMemcpyHostToDevice, st(s1_)),
              "host vision: lane rows", err) &&
           ok(cudaStreamSynchronize(st(s1_)), "host vision: lane rows", err);
}

bool vision_service::advance_host(int32_t budget, std::string & err) {
    const queued & q = queue_.front();
    // VISH (--fnfl-vision-host-cpus N): confine the thread running this slice and hand it back on the way out.
    // Per slice, not per process: in the engine this is the queue worker that steps every other slot, and a mask
    // left behind here would tax decode between images. OpenMP worker threads inherit this thread's mask.
    const vision::host::core_scope aff(m_ != nullptr ? m_->vision_host_cpus : 0, host_v_.cpu_places());
    if (aff.applied()) {
        host_v_.observe_affinity(aff.observed());
    }
    int32_t        ran = 0;
    while (ran < budget && next_ < vision::blocks) {
        const int32_t b = next_;
        const int32_t e = std::min(vision::blocks, b + (budget - ran));
        if (b == 0 && !host_v_.embed(*q.img, err)) {
            return fail(err, "host vision: patch embedding: " + err);
        }
        if (!host_v_.run_blocks(b, e, err)) {
            return fail(err, "host vision: blocks " + std::to_string(b) + ".." + std::to_string(e) + ": " + err);
        }
        ran += e - b;
        next_ = e;
    }
    if (next_ != vision::blocks) {
        return true;  // the budget ran out inside the image; the next step continues from the residual
    }
    const int64_t rows = host_v_.image_token_rows();
    host_rows_.resize(size_t(rows) * vision::out_width);
    if (!host_v_.merge(host_rows_.data(), err)) {
        return fail(err, "host vision: merger: " + err);
    }
    if (q.cache_key_valid && host_cache_.capacity() > 0) {
        host_cache_.put(q.cache_key, std::make_shared<std::vector<float>>(host_rows_));
    }
    return upload_host_rows(q.lane, host_rows_.data(), host_rows_.size(), err);
}

bool vision_service::copy_run(int32_t lane, const image_run & u, int64_t done, std::string & err) {
    const int32_t d[2] = { m_->device[0], m_->device[1] };
    cudaStream_t  s1   = st(s1_);
    const float * src  = rows_[lane] + u.k0 * vision::out_width;
    if (!ok(cudaSetDevice(d[1]), "device", err)) {
        return false;
    }
    // card 1's half on its own device; card 0's half across (a pitched peer copy)
    if (!ok(cudaMemcpy2DAsync(supply_[lane][1] + done * half_cols, size_t(half_cols) * 4, src + half_cols,
                              size_t(vision::out_width) * 4, size_t(half_cols) * 4, size_t(u.n),
                              cudaMemcpyDeviceToDevice, s1),
            "supplied rows (card 1)", err)) {
        return false;
    }
    cudaMemcpy3DPeerParms p = {};
    p.srcDevice             = d[1];
    p.srcPtr    = make_cudaPitchedPtr(const_cast<float *>(src), size_t(vision::out_width) * 4, size_t(half_cols) * 4,
                                      size_t(u.n));
    p.dstDevice = d[0];
    p.dstPtr    = make_cudaPitchedPtr(supply_[lane][0] + done * half_cols, size_t(half_cols) * 4, size_t(half_cols) * 4,
                                      size_t(u.n));
    p.extent    = make_cudaExtent(size_t(half_cols) * 4, size_t(u.n), 1);
    return ok(cudaMemcpy3DPeerAsync(&p, s1), "supplied rows (card 0)", err);
}

bool vision_service::supplied(void * const streams[2], std::string & err) {
    if (!ok(cudaSetDevice(m_->device[1]), "device", err) ||
        !ok(cudaEventRecord(ev(ev_supplied_), st(s1_)), "record supplied", err)) {
        return false;
    }
    for (int32_t k = 0; k < 2; ++k) {
        if (!ok(cudaSetDevice(m_->device[k]), "device", err) ||
            !ok(cudaStreamWaitEvent(st(streams[k]), ev(ev_supplied_), 0), "wait supplied", err)) {
            return false;
        }
    }
    return true;
}

bool vision_service::pending(int32_t lane) const {
    for (const queued & q : queue_) {
        if (q.lane == lane) {
            return true;
        }
    }
    return false;
}

bool vision_service::encode_step(int32_t lane, int32_t blocks, std::string & err) {
    int32_t budget = std::max(1, blocks);
    // VISH: prefill.cpp hands a slice INT32_MAX (or groups x layers), which is the right ask for the device
    // encoder -- tens of milliseconds a block, on two cards, while the host idles -- and it is why a host
    // encode logged "encoded in 1 step" with all 27 blocks in it. A read step is synchronous, and the engine
    // paces it at ~100 ms (its own log: "budget known 99.9 ms"), so one 1080p host encode measured 27 s
    // inside a single step and every other slot waited behind it. One block is the atomic floor here: it
    // costs ~76 ms at 640x480 and ~1 s at 1080p, so this buys interleaving -- other slots step between
    // blocks -- rather than making the image itself faster. Slicing one block at a time is what the service's
    // own test certifies ("N one-block steps, the same rows bitwise"), and the range chain is bitwise equal to
    // the whole-encoder graph in fnfl-host-vision-test. Device path unchanged, so a flag-off run is byte-identical.
    if (host_) {
        // VISH (--fnfl-vision-host-slice N): how many encoder blocks a host step may finish. 1 is the atomic
        // floor and the default, i.e. what production runs today; N > 1 trades interleaving for fewer steps,
        // which is the right trade on a single-slot box and the wrong one on a busy one. The device path is
        // untouched either way, so a flag-off run is byte-identical.
        budget = std::min(budget, m_ != nullptr ? m_->vision_host_slice : 1);
    }
    while (budget > 0 && pending(lane)) {
        // the queue's front, whichever lane's (one encoder: images one after another)
        const auto t0 = std::chrono::steady_clock::now();
        // Check for a host embedding cache hit (either queued behind an uncached image or populated by an
        // earlier duplicate image in the same chunk). Uploading cached rows spends 0 encoder blocks.
        if (next_ == 0 && host_ && queue_.front().cached == nullptr && queue_.front().cache_key_valid &&
            host_cache_.capacity() > 0) {
            auto hit = host_cache_.find(queue_.front().cache_key, /*count_miss=*/false);
            if (hit != nullptr && hit->size() == size_t(queue_.front().span.tokens()) * vision::out_width) {
                queue_.front().cached = std::move(hit);
            }
        }
        if (next_ == 0 && queue_.front().cached != nullptr) {
            const queued done = queue_.front();
            if (!upload_host_rows(done.lane, done.cached->data(), done.cached->size(), err)) {
                forget(done.lane);
                return false;
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            held_[done.lane] = { done.slot, done.span.cell, done.span.digest, done.span.nx, done.span.ny };
            std::fprintf(stderr,
                         "FNFL vision: slot %d: cache hit for image at cell %lld (%d x %d tokens), uploaded in %.1f ms "
                         "(%zu cached, %.1f MiB)\n",
                         done.slot, static_cast<long long>(done.span.cell), done.span.nx, done.span.ny, ms,
                         host_cache_.entries(), double(host_cache_.bytes()) / 1048576.0);
            queue_.pop_front();
            next_ = 0;
            if (!copy_run(done.lane, done.run, done.done, err) ||
                (!pending(done.lane) && !supplied(done.streams, err)) ||
                !ok(cudaSetDevice(m_->device[1]), "device", err) ||
                !ok(cudaStreamSynchronize(st(s1_)), "supplied rows", err)) {
                forget(done.lane);
                return false;
            }
            continue;
        }
        const int32_t was = next_;
        // the tests' synthetic rows: the whole image in one slice
        bool          good =
            mode_ == mode::synthetic ? synthetic(queue_.front().span, queue_.front().lane, err) : advance(budget, err);
        next_ = mode_ == mode::synthetic && good ? vision::blocks : next_;
        budget -= next_ - was;
        // the slice complete before the step returns (a read step is synchronous; writers' rounds follow it)
        for (int32_t k = 0; k < 2 && good && mode_ == mode::encoder && !host_; ++k) {
            good = ok(cudaSetDevice(m_->device[k]), "device", err) &&
                   ok(cudaStreamSynchronize(st(enc_[k].stream())), "encoder slice", err);
        }
        if (!good) {
            forget(queue_.front().lane);
            return false;
        }
        queued & q = queue_.front();
        q.wall_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ++q.steps;
        if (next_ < vision::blocks) {
            break;  // the budget spent inside the image
        }
        // merged: the lane holds the image; its run copied to the lane's supply
        held_[q.lane] = { q.slot, q.span.cell, q.span.digest, q.span.nx, q.span.ny };
        ++encodes_;
        std::fprintf(stderr,
                     "FNFL vision: slot %d: the image at cell %lld (%d x %d tokens) encoded in %d step%s, %.1f ms "
                     "(measured: its slices' host wall time)\n",
                     q.slot, static_cast<long long>(q.span.cell), q.span.nx, q.span.ny, q.steps, q.steps > 1 ? "s" : "",
                     q.wall_s * 1e3);
        // Once an encode has actually run confined, say so: this is the mask the thread read back from /proc
        // under it, which is the only evidence a --fnfl-vision-host-cpus number took effect.
        if (host_ && !host_v_.affinity_observed().empty()) {
            std::fprintf(stderr, "FNFL vision:   host encoder affinity: %s\n", host_v_.affinity_observed().c_str());
        }
        const queued done = queue_.front();
        queue_.pop_front();
        next_ = 0;
        if (!copy_run(done.lane, done.run, done.done, err) || (!pending(done.lane) && !supplied(done.streams, err)) ||
            !ok(cudaSetDevice(m_->device[1]), "device", err) ||
            !ok(cudaStreamSynchronize(st(s1_)), "supplied rows", err)) {
            forget(done.lane);
            return false;
        }
    }
    return true;
}

void vision_service::forget(int32_t lane) {
    if (!queue_.empty() && queue_.front().lane == lane && next_ > 0) {
        // the front's encode stopped at its last slice (each slice ends synchronized; drained again here)
        for (int32_t k = 0; k < 2; ++k) {
            cudaSetDevice(m_->device[k]);
            cudaStreamSynchronize(st(enc_[k].stream()));
        }
        if (host_ && s1_ != nullptr) {  // VISH: the only stream in play is card 1's, and a lane-row copy may be on it
            cudaStreamSynchronize(st(s1_));
        }
        next_ = 0;
    }
    for (auto it = queue_.begin(); it != queue_.end();) {
        it = it->lane == lane ? queue_.erase(it) : it + 1;
    }
    if (lane >= 0 && lane < 2) {
        held_[lane] = held();
    }
}

bool vision_service::fill(target &              t,
                          int32_t               lane,
                          const image_chunk &   h,
                          model::prompt_chunk & c,
                          bool                  sliced,
                          std::string &         err) {
    void * const s[2] = { t.stream(0), t.stream(1) };
    return fill_rows(
        t.slot_index(), t.images(), [&](size_t i) { return t.image_pixels(i); }, s, lane, h, c, sliced, err);
}

bool vision_service::fill_rows(int32_t               slot,
                               const image_rows &    rows,
                               const pixels &        pix,
                               void * const          streams[2],
                               int32_t               lane,
                               const image_chunk &   h,
                               model::prompt_chunk & c,
                               bool                  sliced,
                               std::string &         err) {
    if (m_ == nullptr || lane < 0 || lane >= lanes_ || c.rows < 1 || c.rows > lane_rows_[lane] ||
        int64_t(h.planes.size()) != int64_t(c.rows) * 4) {
        return fail(err, "a chunk of " + std::to_string(c.rows) + " rows in read lane " + std::to_string(lane));
    }
    if (pending(lane)) {
        return fail(err, "read lane " + std::to_string(lane) + " still waits for an image of its previous chunk");
    }
    if (!queue_rows(slot, rows, pix, streams, lane, h, c, err)) {
        forget(lane);
        return false;
    }
    while (!sliced && pending(lane)) {
        if (!encode_step(lane, vision::blocks, err)) {
            return false;
        }
    }
    return true;
}

bool vision_service::queue_rows(int32_t               slot,
                                const image_rows &    rows,
                                const pixels &        pix,
                                void * const          streams[2],
                                int32_t               lane,
                                const image_chunk &   h,
                                model::prompt_chunk & c,
                                std::string &         err) {
    const int32_t                   d[2] = { m_->device[0], m_->device[1] };
    const std::vector<image_span> & sp   = rows.spans();
    cudaStream_t                    s1   = st(s1_);
    runs_[lane].clear();
    int64_t done       = 0;
    bool    tails      = false;
    bool    queued_any = false;
    // the split's back embeds nothing: its chunks take the planes only
    for (const image_run & u : mode_ == mode::planes ? std::vector<image_run>() : h.runs) {
        if (u.image < 0 || size_t(u.image) >= sp.size()) {
            return fail(err, "a run of image " + std::to_string(u.image));
        }
        const image_span & s  = sp[size_t(u.image)];
        held &             hd = held_[lane];
        if (!tails) {
            // the lane's previous chunk read its supplied rows from the target streams: copy after them
            for (int32_t k = 0; k < 2; ++k) {
                if (!ok(cudaSetDevice(d[k]), "device", err) ||
                    !ok(cudaEventRecord(ev(ev_tail_[k]), st(streams[k])), "record tail", err)) {
                    return false;
                }
            }
            if (!ok(cudaSetDevice(d[1]), "device", err) ||
                !ok(cudaStreamWaitEvent(s1, ev(ev_tail_[0]), 0), "wait tail", err) ||
                !ok(cudaStreamWaitEvent(s1, ev(ev_tail_[1]), 0), "wait tail", err)) {
                return false;
            }
            tails = true;
        }
        bool now = hd.slot == slot && hd.cell == s.cell && hd.digest == s.digest && hd.nx == s.nx && hd.ny == s.ny;
        if (!now) {
            hd                                          = held();
            // the tests' synthetic rows need no pixels (encode_step generates them)
            std::shared_ptr<const vision::prepared> img = mode_ == mode::synthetic ? nullptr : pix(size_t(u.image));
            if (mode_ != mode::synthetic && img == nullptr) {
                return fail(
                    err, "the image at cell " + std::to_string(s.cell) + " has no prepared image (its rows are read)");
            }
            if (img != nullptr && (img->nx != s.nx || img->ny != s.ny || img->digest != s.digest)) {
                return fail(err, "the image at cell " + std::to_string(s.cell) + " differs from its span");
            }
            vision_cache_key                  ck;
            bool                              ck_valid = false;
            vision_embedding_cache::value_ptr cached;
            if (host_ && host_cache_.capacity() > 0 && img != nullptr) {
                ck       = make_cache_key(*img);
                ck_valid = true;
                auto hit = host_cache_.find(ck);
                if (hit != nullptr && hit->size() == size_t(s.tokens()) * vision::out_width) {
                    cached = std::move(hit);
                }
            }
            if (cached != nullptr && !queued_any) {
                const auto t0 = std::chrono::steady_clock::now();
                if (!upload_host_rows(lane, cached->data(), cached->size(), err)) {
                    return false;
                }
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                hd = { slot, s.cell, s.digest, s.nx, s.ny };
                std::fprintf(stderr,
                             "FNFL vision: slot %d: cache hit for image at cell %lld (%d x %d tokens), uploaded in %.1f ms "
                             "(%zu cached, %.1f MiB)\n",
                             slot, static_cast<long long>(s.cell), s.nx, s.ny, ms, host_cache_.entries(),
                             double(host_cache_.bytes()) / 1048576.0);
                now = true;
            } else {
                queued q;
                q.lane            = lane;
                q.slot            = slot;
                q.span            = s;
                q.img             = std::move(img);
                q.run             = u;
                q.done            = done;
                q.streams[0]      = streams[0];
                q.streams[1]      = streams[1];
                q.cache_key       = ck;
                q.cache_key_valid = ck_valid;
                q.cached          = std::move(cached);
                queue_.push_back(std::move(q));
                queued_any = true;
            }
        }
        // a held image's rows now (stream order before a later image's merger into the lane's rows)
        if (now && !copy_run(lane, u, done, err)) {
            return false;
        }
        runs_[lane].push_back({ u.row0, u.n });
        done += u.n;
    }
    if (!runs_[lane].empty() && !queued_any && !supplied(streams, err)) {
        return false;
    }
    // the planes: a pinned slot (its previous upload complete), then each card's copy on its target stream
    const int32_t sl     = turn_[lane];
    turn_[lane]          = 1 - sl;
    const int64_t pbytes = model::vision_plane_bytes(lane_rows_[lane]);
    const int64_t boff   = model::vision_bplane_offset(lane_rows_[lane]);
    const size_t  nb     = h.bplanes.size() * 4;
    if (int64_t(c.rows) * 16 > boff || boff + int64_t(nb) > pbytes) {
        return fail(err, "the planes of a chunk of " + std::to_string(c.rows) + " rows");
    }
    for (int32_t k = 0; k < 2; ++k) {
        uint8_t *    host = slots_[lane][k] + sl * pbytes;
        cudaStream_t ts   = st(streams[k]);
        if (!ok(cudaSetDevice(d[k]), "device", err) ||
            !ok(cudaEventSynchronize(ev(ev_up_[lane][k][sl])), "plane slot", err)) {
            return false;
        }
        std::memcpy(host, h.planes.data(), h.planes.size() * 4);
        std::memcpy(host + boff, h.bplanes.data(), nb);
        const bool up =
            ok(cudaMemcpyAsync(planes_[lane][k], host, h.planes.size() * 4, cudaMemcpyHostToDevice, ts), "planes",
               err) &&
            (nb == 0 ||
             ok(cudaMemcpyAsync(planes_[lane][k] + boff, host + boff, nb, cudaMemcpyHostToDevice, ts), "planes", err));
        if (!up || !ok(cudaEventRecord(ev(ev_up_[lane][k][sl]), ts), "record planes", err)) {
            return false;
        }
        c.planes[k]  = reinterpret_cast<const int32_t *>(planes_[lane][k]);
        c.bplanes[k] = reinterpret_cast<const int32_t *>(planes_[lane][k] + boff);
        c.embd[k]    = runs_[lane].empty() ? nullptr : supply_[lane][k];
        c.draft_e[k] = runs_[lane].empty() ? nullptr : tok_full_[k];
    }
    c.runs   = runs_[lane].empty() ? nullptr : runs_[lane].data();
    c.n_runs = static_cast<int32_t>(runs_[lane].size());
    return true;
}

}  // namespace fn::runtime
