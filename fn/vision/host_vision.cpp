// M2 spike encoder: FNFL's Qwen3-VL projector as one upstream-ggml CPU graph. Semantics are the oracle's
// (see host_vision.h); weights are the F32 copies convert_weights produced, wrapped not copied.
//
// Layouts, stated once because everything else follows from them. A ggml tensor's ne[0] is the fastest
// axis, so:
//   patch rows       (768, P)    prepared.rows is [p][c] with c fastest           -> wraps directly
//   position table   (1152, P)   built here as [p][c] with c fastest
//   rope tables      (36, 1, P)  built here as [p][i] with i fastest; ne[1]=1 broadcasts over heads
//   a weight [n][k]  (k, n)      convert_weights' arrays are row-major out-major, so ne0 = input dim,
//                                which is exactly what ggml_mul_mat(a, x) wants (C = a^T * x)
//   a head tensor    (72, 16, P) strided views out of qkv (3456, P), the way qwen3vl.cpp does it
#include "fn/vision/host_vision.h"

#include "fn/vision/host_affinity.h"  // VISH: --fnfl-vision-host-cpus
#include "fn/vision/profile.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace fn::vision::host {
namespace {

constexpr int32_t WD  = width;        // 1152
constexpr int32_t HD  = head_dim;     // 72
constexpr int32_t NH  = heads;        // 16
constexpr int32_t QKV = qkv_width;    // 3456
constexpr int32_t FF  = ffn;          // 4304 (the device kernel pads to 4320; the oracle does not)
constexpr int32_t MG  = merged;       // 4608
constexpr int32_t OU  = out_width;    // 2560
constexpr int32_t NB  = blocks;       // 27
constexpr size_t  F4  = sizeof(float);

// merge-group patch order, identical to M1's and to the oracle's loop nest: four patches per token, in
// (dy, dx) order, tokens in raster order across gw/2 columns.
inline void grid_of(int32_t p, int32_t gw, int32_t & gx, int32_t & gy) {
    const int32_t g = p / 4, s = p % 4;
    gx = 2 * (g % (gw / 2)) + s % 2;
    gy = 2 * (g / (gw / 2)) + s / 2;
}

}  // namespace

bool build_tables(const enc_weights & w, const prepared & img, vit_tables & t, std::string & err) {
    const int32_t gw = img.gw, gh = img.gh;
    if (gw <= 1 || gh <= 1 || (gw % 2) || (gh % 2) || w.pos.size() < size_t(pos_side) * pos_side * WD) {
        err = "build_tables: degenerate grid or short position table";
        return false;
    }
    const size_t P = size_t(gw) * size_t(gh);
    t.pos.assign(P * size_t(WD), 0.f);
    t.cosb.assign(P * size_t(HD / 2), 0.f);
    t.sinb.assign(P * size_t(HD / 2), 0.f);

    // aligned-corner bilinear resize of the learned 48x48 table, per patch: vision_ref.cpp's pos_resize,
    // expressed at the patch (its merge-group ordering comes from grid_of).
    for (int32_t p = 0; p < int32_t(P); ++p) {
        int32_t gx, gy;
        grid_of(p, gw, gx, gy);
        const double sx = double(gx) * double(pos_side - 1) / double(gw - 1);
        const double sy = double(gy) * double(pos_side - 1) / double(gh - 1);
        int32_t      x0 = int32_t(std::floor(sx)), y0 = int32_t(std::floor(sy));
        const int32_t x1 = std::min(x0 + 1, pos_side - 1), y1 = std::min(y0 + 1, pos_side - 1);
        x0 = std::min(x0, pos_side - 1);
        y0 = std::min(y0, pos_side - 1);
        const double dx = std::min(std::max(sx - double(x0), 0.0), 1.0);
        const double dy = std::min(std::max(sy - double(y0), 0.0), 1.0);
        const float *r00 = w.pos.data() + (size_t(y0) * pos_side + size_t(x0)) * WD;
        const float *r01 = w.pos.data() + (size_t(y0) * pos_side + size_t(x1)) * WD;
        const float *r10 = w.pos.data() + (size_t(y1) * pos_side + size_t(x0)) * WD;
        const float *r11 = w.pos.data() + (size_t(y1) * pos_side + size_t(x1)) * WD;
        float       *o   = t.pos.data() + p * size_t(WD);
        for (int32_t c = 0; c < WD; ++c) {
            const double a = (1.0 - dy) * ((1.0 - dx) * double(r00[c]) + dx * double(r01[c]));
            const double b = dy * ((1.0 - dx) * double(r10[c]) + dx * double(r11[c]));
            o[c] = float(a + b);
        }
    }

    // rope: pair i uses theta = pos * 10000^(-i/18), pairs 0-17 keyed on the grid row, 18-35 on the
    // column. One cos/sin per pair per patch, which is what the graph multiplies by.
    for (int32_t p = 0; p < int32_t(P); ++p) {
        int32_t gx, gy;
        grid_of(p, gw, gx, gy);
        for (int32_t i = 0; i < HD / 2; ++i) {
            const int32_t on_y = i < rope_pairs;
            const double  pos  = double(on_y ? gy : gx);
            const double  th   = pos * std::pow(10000.0, -double(i % rope_pairs) / double(rope_pairs));
            t.cosb[size_t(p) * size_t(HD / 2) + size_t(i)] = float(std::cos(th));
            t.sinb[size_t(p) * size_t(HD / 2) + size_t(i)] = float(std::sin(th));
        }
    }
    (void)err;
    return true;
}

namespace {

// Rotary exactly as vision_ref.cpp applies it: pairs (i, i+36) with the same cos/sin in both directions,
//   lo' = lo*c - hi*s   hi' = lo*s + hi*c
// The halves are strided views of a (72, 16, P) head tensor, and the result is JOINED BY CONCAT, not
// written into a preallocated buffer. That distinction was this spike's costliest bug: fng_a4d makes a
// leaf, ggml_build_forward_expand stops its walk at leaves, so 54 rope subgraphs written into such a
// leaf by ggml_cpy were unreachable from the output - never added to the graph, never executed, and
// flash read 54 uninitialized buffers (which is also why the allocator could not reuse them).
// concat(nlo, nhi, 0) produces (72, 16, P) with d fastest, then h, then p: exactly the head layout
// flash_attn_ext wants, with a real producer edge and a real lifetime.
fng_t rope_head(fng_g_t g, fng_t h, fng_t ct, fng_t st, int64_t P, int & nodes) {
    const size_t hs = size_t(HD) * F4;    // one head's stride in the source layout
    const size_t ps = size_t(QKV) * F4;   // qkv's patch stride: the halves inherit it
    // flash_attn_ext's axes are positional (ggml.h:2264-2268): q/k/v are [d, tokens, head, 1]. So a head is
    // a view whose ne1 is the patch axis (stride = qkv's row) and whose ne2 is the head axis (stride = one
    // head). Getting this backwards is not a type error: the kernel happily reads n_batch=16, n_head=1200
    // and attends across the wrong axis, which is how this spike lost parity for as long as it did.
    fng_t lo  = fng_view_3d(g, h, HD / 2, P, NH, ps, hs, 0);
    fng_t hi  = fng_view_3d(g, h, HD / 2, P, NH, ps, hs, (HD / 2) * F4);
    if (!lo || !hi) {
        return nullptr;
    }
    fng_t nlo = fng_sub(g, fng_mul(g, lo, ct), fng_mul(g, hi, st));
    fng_t nhi = fng_add(g, fng_mul(g, lo, st), fng_mul(g, hi, ct));
    if (!nlo || !nhi) {
        return nullptr;
    }
    fng_t rot = fng_concat(g, nlo, nhi, 0);
    if (!rot) {
        return nullptr;
    }
    nodes += 8;
    return rot;
}

fng_t layer_norm(fng_g_t g, fng_t x, fng_t gamma_b1, fng_t beta_b1, float eps) {
    fng_t n = fng_norm(g, x, eps);                        // mean/var/scale only, no affine
    if (!n) {
        return nullptr;
    }
    fng_t s = fng_mul(g, n, gamma_b1);                    // gamma broadcasts over patches
    if (!s) {
        return nullptr;
    }
    return fng_add(g, s, beta_b1);
}

// The width of the six big matmul operands, as ggml needs to be told. Bias, LayerNorm gain, the patch
// kernel and the position table are F32 whatever this returns; only the operands below follow the flag.
static int wtype(const enc_weights & w) {
    return w.f16 ? FNG_T_F16 : FNG_T_F32;
}

}  // namespace

vit_graph vit_build(fng_enc_t e, const enc_weights & w, double eps, int32_t gw, int32_t gh, int stage,
                    int rope_mode, std::string & err) {
    vit_graph vg;
    vg.gw = gw;
    vg.gh = gh;
    vg.stage = stage;
    vg.rope_mode = rope_mode;

    const int64_t P   = int64_t(gw) * int64_t(gh);
    const float   kqs = float(1.0 / std::sqrt(double(HD)));

    if (!(vg.g = fng_g_begin(e, 8192))) {
        err = fng_enc_error(e);
        return vg;
    }

    // ---- weights (wrapped, caller-owned) ----
    fng_t w_patch = fng_w2d(e, FNG_T_F32, 768, WD, w.patch.data(), "v.patch");
    fng_t b_patch = fng_w1d(e, FNG_T_F32, WD, w.patch_b.data(), "v.patch_b");
    fng_t w_post  = fng_w1d(e, FNG_T_F32, WD, w.post_w.data(), "v.post_w");
    fng_t b_post  = fng_w1d(e, FNG_T_F32, WD, w.post_b.data(), "v.post_b");
    fng_t w_mm0   = fng_w2d(e, wtype(w), MG, MG, w.mm0.data(), "v.mm0");
    fng_t b_mm0   = fng_w1d(e, FNG_T_F32, MG, w.mm0_b.data(), "v.mm0_b");
    fng_t w_mm2   = fng_w2d(e, wtype(w), MG, OU, w.mm2.data(), "v.mm2");
    fng_t b_mm2   = fng_w1d(e, FNG_T_F32, OU, w.mm2_b.data(), "v.mm2_b");

    // ---- inputs (wrapped per run with fng_set_data) ----
    if (!(vg.in_rows = fng_g_inp2d(vg.g, FNG_T_F32, 768, P, w.patch.data())) ||
        !(vg.in_pos = fng_g_inp2d(vg.g, FNG_T_F32, WD, P, w.pos.data())) ||
        (rope_mode == 0 &&
         (!(vg.in_cos = fng_g_inp3d(vg.g, FNG_T_F32, HD / 2, P, 1, w.pos.data())) ||
          !(vg.in_sin = fng_g_inp3d(vg.g, FNG_T_F32, HD / 2, P, 1, w.pos.data()))))) {
        err = fng_enc_error(e);
        vit_free(vg);
        return vg;
    }

    // ---- patch embed: conv3d(k=2) collapsed to one matmul from 768, plus bias and positions ----
    fng_t x = fng_mul_mat(vg.g, w_patch, vg.in_rows);
    x       = x ? fng_add(vg.g, x, b_patch) : nullptr;
    x       = x ? fng_add(vg.g, x, vg.in_pos) : nullptr;
    if (!x) {
        err = fng_enc_error(e);
        vit_free(vg);
        return vg;
    }
    if (stage == VIT_EMBED) {
        if (fng_g_finish(vg.g, x) != 0) {
            err = fng_enc_error(e);
            vit_free(vg);
            return vg;
        }
        vg.nodes = fng_g_nodes(vg.g);
        vg.bytes = fng_g_bytes(vg.g);
        return vg;
    }

    int nodes = 0;
    for (int32_t b = 0; b < NB; ++b) {
        const enc_block & B = w.blk[size_t(b)];
        fng_t gw1 = fng_w1d(e, FNG_T_F32, WD, B.ln1_w.data(), "ln1w");
        fng_t gb1 = fng_w1d(e, FNG_T_F32, WD, B.ln1_b.data(), "ln1b");
        fng_t gw2 = fng_w1d(e, FNG_T_F32, WD, B.ln2_w.data(), "ln2w");
        fng_t gb2 = fng_w1d(e, FNG_T_F32, WD, B.ln2_b.data(), "ln2b");
        fng_t wq  = fng_w2d(e, wtype(w), WD, QKV, B.qkv.data(), "qkvw");
        fng_t bq  = fng_w1d(e, FNG_T_F32, QKV, B.qkv_b.data(), "qkvb");
        fng_t wo  = fng_w2d(e, wtype(w), WD, WD, B.o.data(), "ow");
        fng_t bo  = fng_w1d(e, FNG_T_F32, WD, B.o_b.data(), "ob");
        fng_t wu  = fng_w2d(e, wtype(w), WD, FF, B.up.data(), "upw");
        fng_t bu  = fng_w1d(e, FNG_T_F32, FF, B.up_b.data(), "upb");
        fng_t wd  = fng_w2d(e, wtype(w), FF, WD, B.down.data(), "dnw");
        fng_t bd  = fng_w1d(e, FNG_T_F32, WD, B.down_b.data(), "dnb");

        // pre-attn norm, qkv, bias
        fng_t n1  = layer_norm(vg.g, x, gw1, gb1, float(eps));
        fng_t qkv = n1 ? fng_mul_mat(vg.g, wq, n1) : nullptr;
        qkv       = qkv ? fng_add(vg.g, qkv, bq) : nullptr;
        if (!qkv) {
            err = fng_enc_error(e);
            vit_free(vg);
            return vg;
        }
        if (stage == VIT_QKV) {
            if (fng_g_finish(vg.g, qkv) != 0) {
                err = fng_enc_error(e);
                vit_free(vg);
                return vg;
            }
            vg.nodes = fng_g_nodes(vg.g);
            vg.bytes = fng_g_bytes(vg.g);
            return vg;
        }
        // 16 heads x 72 as strided views: (d, h, p) out of (c = h*72 + d, p). Same recipe as
        // tools/mtmd/models/qwen3vl.cpp:85-97, which is what makes the split free - but in the axis order
        // flash_attn_ext documents, [d, tokens, head]: ne1 is the patch axis, ne2 the head axis.
        const size_t hs = size_t(HD) * F4, ps = size_t(QKV) * F4;
        fng_t Q = fng_view_3d(vg.g, qkv, HD, P, NH, ps, hs, 0);
        fng_t K = fng_view_3d(vg.g, qkv, HD, P, NH, ps, hs, size_t(WD) * F4);
        fng_t V = fng_view_3d(vg.g, qkv, HD, P, NH, ps, hs, 2 * size_t(WD) * F4);
        if (!Q || !K || !V) {
            err = fng_enc_error(e);
            vit_free(vg);
            return vg;
        }
        if (rope_mode == 0) {
            Q = rope_head(vg.g, Q, vg.in_cos, vg.in_sin, P, nodes);
            K = rope_head(vg.g, K, vg.in_cos, vg.in_sin, P, nodes);
            if (!Q || !K) {
                err = fng_enc_error(e);
                vit_free(vg);
                return vg;
            }
        }
        // attention, then the head-major (d, h, p) result flattened back to channels: contiguous order
        // is d fastest then h then p, which is exactly (c = h*72 + d, p), so a reshape finishes it.
        fng_t ac = fng_cont(vg.g, fng_flash_attn(vg.g, Q, K, V, kqs));
        fng_t at = ac ? fng_reshape_2d(vg.g, ac, WD, P) : nullptr;
        fng_t o  = at ? fng_add(vg.g, fng_mul_mat(vg.g, wo, at), bo) : nullptr;
        x        = o ? fng_add(vg.g, x, o) : nullptr;   // residual
        if (!x) {
            err = fng_enc_error(e);
            vit_free(vg);
            return vg;
        }
        if (stage == VIT_ATTN && b == 0) {
            // stop exactly where the attention half ends: rope -> flash -> A1 reshape -> o-proj -> residual.
            if (fng_g_finish(vg.g, x) != 0) {
                err = fng_enc_error(e);
                vit_free(vg);
                return vg;
            }
            vg.nodes = fng_g_nodes(vg.g);
            vg.bytes = fng_g_bytes(vg.g);
            return vg;
        }
        // post-attn norm + FFN (gelu is the tanh form the oracle uses)
        fng_t n2 = layer_norm(vg.g, x, gw2, gb2, float(eps));
        fng_t up = n2 ? fng_add(vg.g, fng_mul_mat(vg.g, wu, n2), bu) : nullptr;
        fng_t gl = up ? fng_gelu(vg.g, up) : nullptr;
        fng_t dn = gl ? fng_add(vg.g, fng_mul_mat(vg.g, wd, gl), bd) : nullptr;
        x        = dn ? fng_add(vg.g, x, dn) : nullptr;
        if (!x) {
            err = fng_enc_error(e);
            vit_free(vg);
            return vg;
        }
        nodes += 45;
        if (stage == VIT_BLOCK1 && b == 0) {
            if (fng_g_finish(vg.g, x) != 0) {
                err = fng_enc_error(e);
                vit_free(vg);
                return vg;
            }
            vg.nodes = fng_g_nodes(vg.g);
            vg.bytes = fng_g_bytes(vg.g);
            return vg;
        }
    }

    if (stage == VIT_BLOCKS) {
        if (fng_g_finish(vg.g, x) != 0) {
            err = fng_enc_error(e);
            vit_free(vg);
            return vg;
        }
        vg.nodes = fng_g_nodes(vg.g);
        vg.bytes = fng_g_bytes(vg.g);
        return vg;
    }

    // ---- merger: post_ln, 2x2 patch concat, mm0 / gelu / mm2 ----
    fng_t post = layer_norm(vg.g, x, w_post, b_post, float(eps));
    // (c, s, token): s (0..3 within the 2x2 group) steps one patch, a token steps four. contiguous
    // order then puts c fastest then s then token, which is the oracle's lda=4608 concat.
    fng_t mgv = post ? fng_view_3d(vg.g, post, WD, 4, P / 4, size_t(WD) * F4, size_t(WD) * 4 * F4, 0)
                     : nullptr;
    fng_t mgc = mgv ? fng_cont(vg.g, mgv) : nullptr;
    fng_t mg  = mgc ? fng_reshape_2d(vg.g, mgc, MG, P / 4) : nullptr;
    // NO LayerNorm on the merged row: ref::merger is post_ln -> mm0 -> gelu -> mm2, and the projector
    // carries no merger-norm gain or bias. Normalizing a second time rescales every merged token, which is
    // what made the encoder output diverge while every stage before it matched to 1e-7.
    fng_t a   = mg ? fng_add(vg.g, fng_mul_mat(vg.g, w_mm0, mg), b_mm0) : nullptr;
    fng_t ga  = a ? fng_gelu(vg.g, a) : nullptr;
    fng_t out = ga ? fng_add(vg.g, fng_mul_mat(vg.g, w_mm2, ga), b_mm2) : nullptr;
    if (!out) {
        err = fng_enc_error(e);
        vit_free(vg);
        return vg;
    }
    if (fng_g_finish(vg.g, out) != 0) {
        err = fng_enc_error(e);
        vit_free(vg);
        return vg;
    }
    vg.nodes = fng_g_nodes(vg.g);
    vg.bytes = fng_g_bytes(vg.g);
    return vg;
}

void vit_free(vit_graph & vg) {
    if (vg.g) {
        fng_g_destroy(vg.g);
        vg.g = nullptr;
    }
}

bool vit_run(vit_graph & vg, prepared & img, const vit_tables & t, const float ** out, std::string & err) {
    bool ok = vg.g != nullptr;
    if (ok) {
        ok = 0 == fng_set_data(vg.in_rows, img.rows.data()) && 0 == fng_set_data(vg.in_pos, t.pos.data());
        if (vg.rope_mode == 0) {
            ok = ok && 0 == fng_set_data(vg.in_cos, t.cosb.data()) && 0 == fng_set_data(vg.in_sin, t.sinb.data());
        }
    }
    if (!ok || 0 != fng_g_run(vg.g)) {
        err = err.empty() ? "vit_run failed" : err;
        return false;
    }
    *out = static_cast<const float *>(fng_g_out(vg.g));
    return *out != nullptr;
}

// ---- the engine's shape: a block range in, a block range out ----
//
// The block body below is a copy of vit_build's loop rather than a call into it, deliberately: the bench
// proves this range API against the whole-encoder graph it already proved against the FP64 oracle - embed,
// then three chunks chained through the residual, then the merger, must reproduce VIT_FULL - so a drift in
// the copy fails a gate instead of shipping. first == -2 selects the merger alone.
vit_graph vit_build_range(fng_enc_t e, const enc_weights & w, double eps, int32_t gw, int32_t gh,
                         int32_t first, int32_t last, std::string & err) {
    const bool    merge_only = first == -2;
    vit_graph     vg;
    vg.gw = gw;
    vg.gh = gh;
    vg.rope_mode = 0;
    vg.stage       = merge_only ? VIT_MERGE : VIT_RANGE;
    const int64_t P  = int64_t(gw) * int64_t(gh);
    const float   kqs = float(1.0 / std::sqrt(double(HD)));
    if (!(vg.g = fng_g_begin(e, 8192))) {
        err = fng_enc_error(e);
        return vg;
    }

    // the residual arrives as an input tensor; the placeholder pointer is rewired per run by vit_run_range
    if (!(vg.in_res = fng_g_inp2d(vg.g, FNG_T_F32, WD, P, w.pos.data()))) {
        err = fng_enc_error(e);
        vit_free(vg);
        return vg;
    }
    fng_t x = vg.in_res;

    if (!merge_only) {
        if (!(vg.in_cos = fng_g_inp3d(vg.g, FNG_T_F32, HD / 2, P, 1, w.pos.data())) ||
            !(vg.in_sin = fng_g_inp3d(vg.g, FNG_T_F32, HD / 2, P, 1, w.pos.data()))) {
            err = fng_enc_error(e);
            vit_free(vg);
            return vg;
        }
        int nodes = 0;
        for (int32_t b = first; b < last; ++b) {
            const enc_block & B = w.blk[size_t(b)];
            fng_t gw1 = fng_w1d(e, FNG_T_F32, WD, B.ln1_w.data(), "ln1w");
            fng_t gb1 = fng_w1d(e, FNG_T_F32, WD, B.ln1_b.data(), "ln1b");
            fng_t gw2 = fng_w1d(e, FNG_T_F32, WD, B.ln2_w.data(), "ln2w");
            fng_t gb2 = fng_w1d(e, FNG_T_F32, WD, B.ln2_b.data(), "ln2b");
            fng_t wq  = fng_w2d(e, wtype(w), WD, QKV, B.qkv.data(), "qkvw");
            fng_t bq  = fng_w1d(e, FNG_T_F32, QKV, B.qkv_b.data(), "qkvb");
            fng_t wo  = fng_w2d(e, wtype(w), WD, WD, B.o.data(), "ow");
            fng_t bo  = fng_w1d(e, FNG_T_F32, WD, B.o_b.data(), "ob");
            fng_t wu  = fng_w2d(e, wtype(w), WD, FF, B.up.data(), "upw");
            fng_t bu  = fng_w1d(e, FNG_T_F32, FF, B.up_b.data(), "upb");
            fng_t wd  = fng_w2d(e, wtype(w), FF, WD, B.down.data(), "dnw");
            fng_t bd  = fng_w1d(e, FNG_T_F32, WD, B.down_b.data(), "dnb");

            fng_t n1  = layer_norm(vg.g, x, gw1, gb1, float(eps));
            fng_t qkv = n1 ? fng_mul_mat(vg.g, wq, n1) : nullptr;
            qkv       = qkv ? fng_add(vg.g, qkv, bq) : nullptr;
            if (!qkv) {
                err = fng_enc_error(e);
                vit_free(vg);
                return vg;
            }
            const size_t hs = size_t(HD) * F4, ps = size_t(QKV) * F4;
            fng_t      Q = fng_view_3d(vg.g, qkv, HD, P, NH, ps, hs, 0);
            fng_t      K = fng_view_3d(vg.g, qkv, HD, P, NH, ps, hs, size_t(WD) * F4);
            fng_t      V = fng_view_3d(vg.g, qkv, HD, P, NH, ps, hs, 2 * size_t(WD) * F4);
            if (!Q || !K || !V) {
                err = fng_enc_error(e);
                vit_free(vg);
                return vg;
            }
            Q = rope_head(vg.g, Q, vg.in_cos, vg.in_sin, P, nodes);
            K = rope_head(vg.g, K, vg.in_cos, vg.in_sin, P, nodes);
            if (!Q || !K) {
                err = fng_enc_error(e);
                vit_free(vg);
                return vg;
            }
            fng_t ac = fng_cont(vg.g, fng_flash_attn(vg.g, Q, K, V, kqs));
            fng_t at = ac ? fng_reshape_2d(vg.g, ac, WD, P) : nullptr;
            fng_t o  = at ? fng_add(vg.g, fng_mul_mat(vg.g, wo, at), bo) : nullptr;
            x        = o ? fng_add(vg.g, x, o) : nullptr;
            if (!x) {
                err = fng_enc_error(e);
                vit_free(vg);
                return vg;
            }
            fng_t n2 = layer_norm(vg.g, x, gw2, gb2, float(eps));
            fng_t up = n2 ? fng_add(vg.g, fng_mul_mat(vg.g, wu, n2), bu) : nullptr;
            fng_t gl = up ? fng_gelu(vg.g, up) : nullptr;
            fng_t dn = gl ? fng_add(vg.g, fng_mul_mat(vg.g, wd, gl), bd) : nullptr;
            x        = dn ? fng_add(vg.g, x, dn) : nullptr;
            if (!x) {
                err = fng_enc_error(e);
                vit_free(vg);
                return vg;
            }
            nodes += 45;
        }
        if (fng_g_finish(vg.g, x) != 0) {
            err = fng_enc_error(e);
            vit_free(vg);
            return vg;
        }
        vg.nodes = fng_g_nodes(vg.g);
        vg.bytes = fng_g_bytes(vg.g);
        return vg;
    }

    // ---- merger alone: post_ln, the 2x2 concat, mm0 / gelu / mm2 ----
    fng_t w_post = fng_w1d(e, FNG_T_F32, WD, w.post_w.data(), "v.post_w");
    fng_t b_post = fng_w1d(e, FNG_T_F32, WD, w.post_b.data(), "v.post_b");
    fng_t w_mm0  = fng_w2d(e, wtype(w), MG, MG, w.mm0.data(), "v.mm0");
    fng_t b_mm0  = fng_w1d(e, FNG_T_F32, MG, w.mm0_b.data(), "v.mm0_b");
    fng_t w_mm2  = fng_w2d(e, wtype(w), MG, OU, w.mm2.data(), "v.mm2");
    fng_t b_mm2  = fng_w1d(e, FNG_T_F32, OU, w.mm2_b.data(), "v.mm2_b");
    fng_t post   = layer_norm(vg.g, x, w_post, b_post, float(eps));
    fng_t mgv    = post ? fng_view_3d(vg.g, post, WD, 4, P / 4, size_t(WD) * F4, size_t(WD) * 4 * F4, 0) : nullptr;
    fng_t mgc    = mgv ? fng_cont(vg.g, mgv) : nullptr;
    fng_t mg     = mgc ? fng_reshape_2d(vg.g, mgc, MG, P / 4) : nullptr;
    fng_t a      = mg ? fng_add(vg.g, fng_mul_mat(vg.g, w_mm0, mg), b_mm0) : nullptr;
    fng_t ga     = a ? fng_gelu(vg.g, a) : nullptr;
    fng_t out    = ga ? fng_add(vg.g, fng_mul_mat(vg.g, w_mm2, ga), b_mm2) : nullptr;
    if (!out) {
        err = fng_enc_error(e);
        vit_free(vg);
        return vg;
    }
    if (fng_g_finish(vg.g, out) != 0) {
        err = fng_enc_error(e);
        vit_free(vg);
        return vg;
    }
    vg.nodes = fng_g_nodes(vg.g);
    vg.bytes = fng_g_bytes(vg.g);
    return vg;
}

bool vit_run_range(vit_graph & vg, const float * res, const vit_tables & t, const float ** out, std::string & err) {
    bool ok = vg.g != nullptr && 0 == fng_set_data(vg.in_res, res);
    if (ok && vg.stage != VIT_MERGE) {
        ok = 0 == fng_set_data(vg.in_cos, t.cosb.data()) && 0 == fng_set_data(vg.in_sin, t.sinb.data());
    }
    if (!ok || 0 != fng_g_run(vg.g)) {
        err = err.empty() ? "vit_run_range failed" : err;
        return false;
    }
    *out = static_cast<const float *>(fng_g_out(vg.g));
    return *out != nullptr;
}

// ---- encoder_host: the same embed / run_blocks / merge sequence vision_service drives enc_[2] with ----

bool encoder_host::init(const enc_weights & w, double eps, int32_t threads, int32_t cpus, std::string & err) {
    reset();
    // Ask for cores before the backend exists: placement is read by the OpenMP runtime at the first parallel
    // region, and the backend is what will run it.
    request_cores(cpus, aff_note_, cpu_places_);
    if (!(enc_ = fng_enc_create(threads))) {
        err = "host vision: could not create the imported ggml CPU backend";
        return false;
    }
    fw_      = &w;
    eps_     = eps;
    threads_ = threads;
    cpus_    = cpus;   // applied per encode by vision_service's core_scope, not here
    return true;
}

void encoder_host::reset() {
    for (auto & kv : cache_) {
        vit_free(kv.second);
    }
    cache_.clear();
    graph_bytes_ = 0;
    if (enc_ != nullptr) {
        fng_enc_destroy(enc_);
        enc_ = nullptr;
    }
    fw_ = nullptr;
    aff_note_.clear();
    cpu_places_.clear();
    gw_ = gh_ = 0;
    res_.clear();
    tab_ = vit_tables();
}

vit_graph * encoder_host::cached(const encoder_host::key & k, std::string & err) {
    for (auto & kv : cache_) {
        if (kv.first == k) {
            return &kv.second;
        }
    }
    // one graph per (geometry, range); an agent's screenshots cluster at a handful of sizes, and the
    // ranges repeat with them. Past the cap the oldest goes: it costs a rebuild (1 ms measured) rather
    // than letting a stray image size pin a quarter gigabyte per graph on a box with 60 GiB free. The cap is
    // 32 because VISH slices one block per read step, so a 27-block encoder wants 27 range graphs plus the
    // patch-embed and merger graphs -- holding all of them beats rebuilding them every step.
    if (cache_.size() >= 32) {
        graph_bytes_ -= cache_.front().second.bytes;
        vit_free(cache_.front().second);
        cache_.erase(cache_.begin());
    }
    vit_graph vg = k.first == -1 ? vit_build(enc_, *fw_, eps_, k.gw, k.gh, VIT_EMBED, 0, err)
                                 : vit_build_range(enc_, *fw_, eps_, k.gw, k.gh, k.first, k.last, err);
    if (!vg.g) {
        return nullptr;
    }
    graph_bytes_ += vg.bytes;
    cache_.emplace_back(k, vg);
    return &cache_.back().second;
}

bool encoder_host::embed(const prepared & img, std::string & err) {
    if (enc_ == nullptr || fw_ == nullptr) {
        err = "host vision: init did not run";
        return false;
    }
    gw_ = img.gw;
    gh_ = img.gh;
    const int64_t P = int64_t(gw_) * int64_t(gh_);
    if (!build_tables(*fw_, img, tab_, err)) {
        return false;
    }
    key   k{ gw_, gh_, -1, -1 };
    if (auto * vg = cached(k, err)) {
        const float * out = nullptr;
        if (!vit_run(*vg, const_cast<prepared &>(img), tab_, &out, err)) {
            return false;
        }
        res_.assign(out, out + size_t(WD) * size_t(P));
        return true;
    }
    return false;
}

bool encoder_host::run_blocks(int32_t first, int32_t last, std::string & err) {
    const int64_t P = int64_t(gw_) * int64_t(gh_);
    for (int32_t c0 = first; c0 < last; c0 += chunk_) {
        const int32_t c1 = std::min(last, c0 + chunk_);
        key           k{ gw_, gh_, c0, c1 };
        auto *        vg = cached(k, err);
        if (vg == nullptr) {
            return false;
        }
        const float * out = nullptr;
        if (!vit_run_range(*vg, res_.data(), tab_, &out, err)) {
            return false;
        }
        std::memcpy(res_.data(), out, size_t(WD) * size_t(P) * F4);
    }
    return true;
}

bool encoder_host::merge(float * out, std::string & err) {
    const int64_t P = int64_t(gw_) * int64_t(gh_);
    key           k{ gw_, gh_, -2, -2 };
    auto *        vg = cached(k, err);
    if (vg == nullptr) {
        return false;
    }
    const float * rows = nullptr;
    if (!vit_run_range(*vg, res_.data(), tab_, &rows, err)) {
        return false;
    }
    std::memcpy(out, rows, size_t(P / 4) * size_t(OU) * F4);
    return true;
}

}  // namespace fn::vision::host
