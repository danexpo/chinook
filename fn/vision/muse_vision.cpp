// Host-CPU Muse Glimmer 1.5 ViT-G/14 vision encoder using fn/borrowed/ggml/bridge.h (fng_*).
// Keeps quantized Q4_1 / Q8_0 / BF16 / F32 mmproj weights directly in host RAM (0 MiB VRAM).

#include "fn/vision/muse_vision.h"
#include "fn/borrowed/ggml/bridge.h"
#include "fn/borrowed/gguf_meta.h"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/runtime/vision_cache.h"
#include "fn/vision/host_affinity.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace fn::vision::muse {
namespace {

constexpr int32_t k_patch_size = 14;
constexpr int32_t k_merge_size = 2;
constexpr int32_t k_patch_hw   = k_patch_size * k_merge_size; // 28
constexpr int32_t k_patch_vals = 3 * k_patch_size * k_patch_size; // 588
constexpr int32_t k_sparse_fac = 4;
constexpr float   k_rope_theta = 10000.0f;

// Replicates upstream mtmd_image_preprocessor_muse_glimmer::muse_glimmer_grid_size
size2 muse_grid_size(int32_t img_w, int32_t img_h, int32_t max_tokens) {
    if (img_w <= 0 || img_h <= 0 || max_tokens <= 0) return {0, 0};
    double i_nph = static_cast<double>(img_h) / k_patch_hw;
    double i_npw = static_cast<double>(img_w) / k_patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > static_cast<double>(max_tokens)) {
        i_nph = std::sqrt(static_cast<double>(max_tokens) / ratio);
        i_npw = i_nph * ratio;
    }
    const int32_t hs[2] = {static_cast<int32_t>(std::floor(i_nph)), static_cast<int32_t>(std::ceil(i_nph))};
    const int32_t ws[2] = {static_cast<int32_t>(std::floor(i_npw)), static_cast<int32_t>(std::ceil(i_npw))};
    const double target_ar = static_cast<double>(img_h) / static_cast<double>(img_w);
    int32_t best_nph = -1, best_npw = -1;
    double  best_d = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int32_t nph = hs[a], npw = ws[b];
            if (nph < 1 || npw < 1 || nph * npw > max_tokens) continue;
            const double  d = std::fabs(static_cast<double>(nph) / static_cast<double>(npw) - target_ar);
            const int32_t nt = nph * npw, bnt = best_nph * best_npw;
            if (best_nph < 0 || d < best_d || (d == best_d && nt > bnt)) {
                best_nph = nph;
                best_npw = npw;
                best_d   = d;
            }
        }
    }
    if (best_nph < 0) {
        best_nph = std::max<int32_t>(1, static_cast<int32_t>(std::lround(i_nph)));
        best_npw = std::max<int32_t>(1, static_cast<int32_t>(std::lround(i_npw)));
        if (static_cast<int64_t>(best_nph) * best_npw > max_tokens) {
            if (best_npw >= best_nph) {
                best_npw = std::max<int32_t>(1, max_tokens / best_nph);
                if (static_cast<int64_t>(best_nph) * best_npw > max_tokens) {
                    best_nph = std::max<int32_t>(1, max_tokens / best_npw);
                }
            } else {
                best_nph = std::max<int32_t>(1, max_tokens / best_npw);
                if (static_cast<int64_t>(best_nph) * best_npw > max_tokens) {
                    best_npw = std::max<int32_t>(1, max_tokens / best_nph);
                }
            }
        }
    }
    return {best_npw * k_patch_hw, best_nph * k_patch_hw};
}

// Pillow-style bilinear stretch resize (PAD_NONE) to (tw, th) RGB8
void resize_stretch_bilinear(const rgb8 & src, size2 t, rgb8 & dst) {
    dst.w = t.w;
    dst.h = t.h;
    dst.px.resize(static_cast<size_t>(t.w) * static_cast<size_t>(t.h) * 3);
    if (src.w == t.w && src.h == t.h) {
        dst.px = src.px;
        return;
    }
    const double sx_scale = static_cast<double>(src.w) / static_cast<double>(t.w);
    const double sy_scale = static_cast<double>(src.h) / static_cast<double>(t.h);
    for (int32_t y = 0; y < t.h; ++y) {
        const double  sy = (static_cast<double>(y) + 0.5) * sy_scale - 0.5;
        const int32_t y0 = std::max(0, std::min(src.h - 1, static_cast<int32_t>(std::floor(sy))));
        const int32_t y1 = std::min(src.h - 1, y0 + 1);
        const double  fy = std::max(0.0, std::min(1.0, sy - static_cast<double>(y0)));
        for (int32_t x = 0; x < t.w; ++x) {
            const double  sx = (static_cast<double>(x) + 0.5) * sx_scale - 0.5;
            const int32_t x0 = std::max(0, std::min(src.w - 1, static_cast<int32_t>(std::floor(sx))));
            const int32_t x1 = std::min(src.w - 1, x0 + 1);
            const double  fx = std::max(0.0, std::min(1.0, sx - static_cast<double>(x0)));
            const uint8_t * p00 = src.px.data() + (static_cast<size_t>(y0) * src.w + x0) * 3;
            const uint8_t * p01 = src.px.data() + (static_cast<size_t>(y0) * src.w + x1) * 3;
            const uint8_t * p10 = src.px.data() + (static_cast<size_t>(y1) * src.w + x0) * 3;
            const uint8_t * p11 = src.px.data() + (static_cast<size_t>(y1) * src.w + x1) * 3;
            uint8_t *       dp  = dst.px.data() + (static_cast<size_t>(y) * t.w + x) * 3;
            for (int c = 0; c < 3; ++c) {
                const double top = p00[c] * (1.0 - fx) + p01[c] * fx;
                const double bot = p10[c] * (1.0 - fx) + p11[c] * fx;
                const double v   = top * (1.0 - fy) + bot * fy;
                dp[c] = static_cast<uint8_t>(std::max(0.0, std::min(255.0, std::round(v))));
            }
        }
    }
}

int fng_type_from_name(const std::string & s) {
    if (s == "f32"  || s == "F32")  return FNG_T_F32;
    if (s == "f16"  || s == "F16")  return FNG_T_F16;
    if (s == "bf16" || s == "BF16") return FNG_T_BF16;
    if (s == "q4_1" || s == "Q4_1") return FNG_T_Q4_1;
    if (s == "q8_0" || s == "Q8_0") return FNG_T_Q8_0;
    return -1;
}

struct raw_weight {
    int                  type = FNG_T_F32;
    int64_t              ne0  = 0;
    int64_t              ne1  = 1;
    std::vector<uint8_t> data;
};

struct vit_block_w {
    raw_weight ln1_w, ln1_b;
    raw_weight q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
    raw_weight ln2_w, ln2_b;
    raw_weight up_w, up_b, dn_w, dn_b;
};

fng_t layer_norm(fng_g_t g, fng_t x, fng_t w, fng_t b, float eps) {
    fng_t n = fng_norm(g, x, eps);
    n = n ? fng_mul(g, n, w) : nullptr;
    return n ? fng_add(g, n, b) : nullptr;
}

// Interleaved 2D NORM RoPE on [HD, P, NH] using precomputed [HD/2, P, 1] cos/sin tables
fng_t apply_rope_2d_norm(fng_g_t g, fng_t x, fng_t in_cos, fng_t in_sin, int64_t HD, int64_t P, int64_t NH) {
    const int64_t half = HD / 2;
    const size_t  F4   = sizeof(float);
    fng_t xc    = fng_cont(g, x);
    fng_t x4    = xc ? fng_reshape_4d(g, xc, 2, half, P, NH) : nullptr;
    fng_t xp    = x4 ? fng_cont(g, fng_permute(g, x4, 3, 0, 1, 2)) : nullptr; // (half, P, NH, 2)
    fng_t xe    = xp ? fng_view_3d(g, xp, half, P, NH, static_cast<size_t>(half) * F4,
                                   static_cast<size_t>(half * P) * F4, 0) : nullptr;
    fng_t xo    = xp ? fng_view_3d(g, xp, half, P, NH, static_cast<size_t>(half) * F4,
                                   static_cast<size_t>(half * P) * F4,
                                   static_cast<size_t>(half * P * NH) * F4) : nullptr;
    fng_t re    = (xe && xo) ? fng_sub(g, fng_mul(g, xe, in_cos), fng_mul(g, xo, in_sin)) : nullptr;
    fng_t ro    = (xe && xo) ? fng_add(g, fng_mul(g, xe, in_sin), fng_mul(g, xo, in_cos)) : nullptr;
    fng_t re4   = re ? fng_reshape_4d(g, re, half, P, NH, 1) : nullptr;
    fng_t ro4   = ro ? fng_reshape_4d(g, ro, half, P, NH, 1) : nullptr;
    fng_t cat   = (re4 && ro4) ? fng_concat(g, re4, ro4, 3) : nullptr;         // (half, P, NH, 2)
    fng_t back  = cat ? fng_cont(g, fng_permute(g, cat, 1, 2, 3, 0)) : nullptr; // (2, half, P, NH)
    return back ? fng_reshape_3d(g, back, HD, P, NH) : nullptr;
}

} // namespace

status prepare_image(const uint8_t * data, size_t n, const limits & lim, int32_t max_tokens,
                     prepared_image & out) {
    out = prepared_image{};
    rgb8 rgb;
    const status st = decode(data, n, lim, rgb);
    if (st != status::ok) return st;

    const size2 ts = muse_grid_size(rgb.w, rgb.h, max_tokens > 0 ? max_tokens : 1024);
    if (ts.w <= 0 || ts.h <= 0) return status::empty;

    rgb8 resized;
    resize_stretch_bilinear(rgb, ts, resized);

    out.src  = {rgb.w, rgb.h};
    out.size = ts;
    out.gw   = ts.w / k_patch_size;
    out.gh   = ts.h / k_patch_size;
    out.nx   = out.gw / k_merge_size;
    out.ny   = out.gh / k_merge_size;

    const int32_t n_tok = out.gw * out.gh;
    out.patches.resize(static_cast<size_t>(n_tok) * k_patch_vals);
    constexpr float inv_scale = 1.0f / (255.0f * 0.5f);

    // Cut raster-order [n_tok][3, 14, 14] normalized patches (mean=0.5, std=0.5)
    for (int32_t py = 0; py < out.gh; ++py) {
        for (int32_t px = 0; px < out.gw; ++px) {
            float * dst = out.patches.data() + static_cast<size_t>(py * out.gw + px) * k_patch_vals;
            for (int32_t c = 0; c < 3; ++c) {
                for (int32_t ky = 0; ky < k_patch_size; ++ky) {
                    const int32_t iy = py * k_patch_size + ky;
                    for (int32_t kx = 0; kx < k_patch_size; ++kx) {
                        const int32_t ix = px * k_patch_size + kx;
                        const uint8_t u  = resized.px[(static_cast<size_t>(iy) * ts.w + ix) * 3 + c];
                        dst[(c * k_patch_size + ky) * k_patch_size + kx] = static_cast<float>(u) * inv_scale - 1.0f;
                    }
                }
            }
        }
    }

    out.digest     = content_digest(data, n, ts);
    out.patch_hash = fn::runtime::hash_vision_patch_rows(out.patches.data(), out.patches.size());
    return status::ok;
}

struct host_encoder::impl {
    bool        loaded      = false;
    bool        swap_pos_wh = false;
    int32_t     n_layer     = 50;
    int32_t     n_embd      = 1536;
    int32_t     n_ff        = 8960;
    int32_t     n_head      = 16;
    int32_t     head_dim    = 96;
    int32_t     proj_dim    = 6656;
    int32_t     image_size  = 896;
    int32_t     max_tok     = 1024;
    int32_t     pgrid       = 32;
    float       eps         = 1e-5f;

    std::vector<float>       patch_w; // [588, n_embd] F32 (temporal sum w0 + w1)
    std::vector<float>       pos_emb; // [n_embd, pgrid * pgrid] F32
    raw_weight               pre_ln_w, pre_ln_b;
    raw_weight               post_ln_w, post_ln_b;
    raw_weight               mm0_w, mm1_w, mm2_w;
    std::vector<vit_block_w> blk;

    fng_enc_t                           enc     = nullptr;
    int32_t                             threads = 8;
    int32_t                             cpus    = 0;
    std::vector<int>                    cpu_places;
    std::mutex                          mu;
    fn::runtime::vision_embedding_cache cache;

    ~impl() {
        if (enc != nullptr) {
            fng_enc_destroy(enc);
            enc = nullptr;
        }
    }

    // Bilinear resize of learned [n_embd, pgrid x pgrid] pos_emb -> [n_embd, gw * gh]
    void resize_pos_emb(int32_t gw, int32_t gh, std::vector<float> & out) const {
        const int32_t pw = swap_pos_wh ? gh : gw;
        const int32_t ph = swap_pos_wh ? gw : gh;
        out.resize(static_cast<size_t>(gw) * gh * n_embd);
        const double sx_scale = static_cast<double>(pgrid) / static_cast<double>(pw);
        const double sy_scale = static_cast<double>(pgrid) / static_cast<double>(ph);
        for (int32_t y = 0; y < ph; ++y) {
            const double  sy = (static_cast<double>(y) + 0.5) * sy_scale - 0.5;
            const int32_t y0 = std::max(0, std::min(pgrid - 1, static_cast<int32_t>(std::floor(sy))));
            const int32_t y1 = std::min(pgrid - 1, y0 + 1);
            const float   fy = static_cast<float>(std::max(0.0, std::min(1.0, sy - static_cast<double>(y0))));
            for (int32_t x = 0; x < pw; ++x) {
                const double  sx = (static_cast<double>(x) + 0.5) * sx_scale - 0.5;
                const int32_t x0 = std::max(0, std::min(pgrid - 1, static_cast<int32_t>(std::floor(sx))));
                const int32_t x1 = std::min(pgrid - 1, x0 + 1);
                const float   fx = static_cast<float>(std::max(0.0, std::min(1.0, sx - static_cast<double>(x0))));
                const float   w00 = (1.0f - fx) * (1.0f - fy);
                const float   w01 = fx * (1.0f - fy);
                const float   w10 = (1.0f - fx) * fy;
                const float   w11 = fx * fy;
                const float * p00 = pos_emb.data() + static_cast<size_t>(y0 * pgrid + x0) * n_embd;
                const float * p01 = pos_emb.data() + static_cast<size_t>(y0 * pgrid + x1) * n_embd;
                const float * p10 = pos_emb.data() + static_cast<size_t>(y1 * pgrid + x0) * n_embd;
                const float * p11 = pos_emb.data() + static_cast<size_t>(y1 * pgrid + x1) * n_embd;
                float *       dst = out.data() +
                    static_cast<size_t>(swap_pos_wh ? (x * ph + y) : (y * pw + x)) * n_embd;
                for (int32_t d = 0; d < n_embd; ++d) {
                    dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
                }
            }
        }
    }

    bool run_encode(const prepared_image & img, std::vector<float> & out, std::string & err) {
        const int64_t gw    = img.gw;
        const int64_t gh    = img.gh;
        const int64_t P     = gw * gh;
        const int64_t n_out = static_cast<int64_t>(img.nx) * img.ny;
        const int64_t WD    = n_embd;
        const int64_t NH    = n_head;
        const int64_t HD    = head_dim;
        const int64_t half  = HD / 2;
        const float   scale = 1.0f / std::sqrt(static_cast<float>(HD));

        // 1. Precompute resized pos_emb, sparse window permutations, 2D RoPE cos/sin, sparse mask, and ds_perm
        std::vector<float> pos_resized;
        resize_pos_emb(img.gw, img.gh, pos_resized);

        const int32_t win    = pgrid;
        const int32_t nwin_h = (img.gh + win - 1) / win;
        const int32_t nwin_w = (img.gw + win - 1) / win;
        std::vector<int32_t> sp_perm;
        sp_perm.reserve(static_cast<size_t>(P));
        std::vector<int32_t> sp_slens;
        for (int32_t wy = 0; wy < nwin_h; ++wy) {
            for (int32_t wx = 0; wx < nwin_w; ++wx) {
                int32_t cnt = 0;
                for (int32_t hh = 0; hh < win; ++hh) {
                    for (int32_t ww = 0; ww < win; ++ww) {
                        const int32_t gy = wy * win + hh;
                        const int32_t gx = wx * win + ww;
                        if (gy < img.gh && gx < img.gw) {
                            sp_perm.push_back(gy * img.gw + gx);
                            ++cnt;
                        }
                    }
                }
                if (cnt > 0) sp_slens.push_back(cnt);
            }
        }
        std::vector<int32_t> inv_perm(static_cast<size_t>(P));
        std::vector<float>   cos_tab(static_cast<size_t>(P * half));
        std::vector<float>   sin_tab(static_cast<size_t>(P * half));
        const int64_t        qtr = half / 2; // 24 pairs for pos_w, 24 pairs for pos_h
        for (int64_t i = 0; i < P; ++i) {
            const int32_t orig = sp_perm[static_cast<size_t>(i)];
            inv_perm[static_cast<size_t>(orig)] = static_cast<int32_t>(i);
            const float pw_pos = static_cast<float>((orig % img.gw) + 1);
            const float ph_pos = static_cast<float>((orig / img.gw) + 1);
            for (int64_t k = 0; k < qtr; ++k) {
                const float inv_f = std::pow(k_rope_theta, -2.0f * static_cast<float>(k) / static_cast<float>(half));
                const float tw    = pw_pos * inv_f;
                const float th    = ph_pos * inv_f;
                cos_tab[static_cast<size_t>(i * half + k)]       = std::cos(tw);
                sin_tab[static_cast<size_t>(i * half + k)]       = std::sin(tw);
                cos_tab[static_cast<size_t>(i * half + qtr + k)] = std::cos(th);
                sin_tab[static_cast<size_t>(i * half + qtr + k)] = std::sin(th);
            }
        }

        const bool need_sp_mask = sp_slens.size() > 1;
        std::vector<uint16_t> sp_mask_f16;
        if (need_sp_mask) {
            sp_mask_f16.assign(static_cast<size_t>(P * P), static_cast<uint16_t>(0xfc00u)); // -inf in FP16
            int32_t off = 0;
            for (int32_t s : sp_slens) {
                for (int32_t a = 0; a < s; ++a) {
                    for (int32_t b = 0; b < s; ++b) {
                        sp_mask_f16[static_cast<size_t>(off + a) * P + (off + b)] = 0x0000u; // 0.0 in FP16
                    }
                }
                off += s;
            }
        }

        std::vector<int32_t> ds_perm;
        ds_perm.reserve(static_cast<size_t>(P));
        for (int32_t oy = 0; oy < img.ny; ++oy) {
            for (int32_t ox = 0; ox < img.nx; ++ox) {
                for (int32_t ry = 0; ry < k_merge_size; ++ry) {
                    for (int32_t rx = 0; rx < k_merge_size; ++rx) {
                        ds_perm.push_back((oy * k_merge_size + ry) * img.gw + (ox * k_merge_size + rx));
                    }
                }
            }
        }

        // 2. Stage A: patch embed + pos_emb + sp_perm + pre_ln -> residual [WD, P]
        std::vector<float> res(static_cast<size_t>(P * WD));
        {
            fng_g_t g = fng_g_begin(enc, 256);
            if (!g) { err = fng_enc_error(enc); return false; }
            fng_t wp    = fng_w2d(enc, FNG_T_F32, k_patch_vals, WD, patch_w.data(), "v.patch");
            fng_t wpln  = fng_w1d(enc, FNG_T_F32, WD, pre_ln_w.data.data(), "v.pre_ln.w");
            fng_t bpln  = fng_w1d(enc, FNG_T_F32, WD, pre_ln_b.data.data(), "v.pre_ln.b");
            fng_t in_p  = fng_g_inp2d(g, FNG_T_F32, k_patch_vals, P, img.patches.data());
            fng_t in_po = fng_g_inp2d(g, FNG_T_F32, WD, P, pos_resized.data());
            fng_t in_sp = fng_g_inp1di(g, sp_perm.data(), P);

            fng_t x = fng_mul_mat(g, wp, in_p);
            x = x ? fng_add(g, x, in_po) : nullptr;
            x = x ? fng_get_rows(g, x, in_sp) : nullptr;
            x = x ? layer_norm(g, x, wpln, bpln, eps) : nullptr;
            if (!x || fng_g_finish(g, x) != 0 || fng_g_run(g) != 0) {
                err = fng_enc_error(enc);
                fng_g_destroy(g);
                return false;
            }
            std::memcpy(res.data(), fng_g_out(g), res.size() * sizeof(float));
            fng_g_destroy(g);
        }

        // 3. Stage B: 50 ViT layers in chunks of 10 blocks (bounds peak cgraph node count & activation RAM)
        constexpr int32_t k_blk_chunk = 10;
        for (int32_t b0 = 0; b0 < n_layer; b0 += k_blk_chunk) {
            const int32_t b1 = std::min(n_layer, b0 + k_blk_chunk);
            fng_g_t g = fng_g_begin(enc, 4096);
            if (!g) { err = fng_enc_error(enc); return false; }

            fng_t x      = fng_g_inp2d(g, FNG_T_F32, WD, P, res.data());
            fng_t in_cos = fng_g_inp3d(g, FNG_T_F32, half, P, 1, cos_tab.data());
            fng_t in_sin = fng_g_inp3d(g, FNG_T_F32, half, P, 1, sin_tab.data());
            fng_t in_msk = need_sp_mask ? fng_g_inp2d(g, FNG_T_F16, P, P, sp_mask_f16.data()) : nullptr;

            for (int32_t il = b0; il < b1 && x != nullptr; ++il) {
                const vit_block_w & B = blk[static_cast<size_t>(il)];
                fng_t w1  = fng_w1d(enc, FNG_T_F32, WD, B.ln1_w.data.data(), "ln1w");
                fng_t b1v = fng_w1d(enc, FNG_T_F32, WD, B.ln1_b.data.data(), "ln1b");
                fng_t wq  = fng_w2d(enc, B.q_w.type, B.q_w.ne0, B.q_w.ne1, B.q_w.data.data(), "qw");
                fng_t bq  = fng_w1d(enc, FNG_T_F32, WD, B.q_b.data.data(), "qb");
                fng_t wk  = fng_w2d(enc, B.k_w.type, B.k_w.ne0, B.k_w.ne1, B.k_w.data.data(), "kw");
                fng_t bk  = fng_w1d(enc, FNG_T_F32, WD, B.k_b.data.data(), "kb");
                fng_t wv  = fng_w2d(enc, B.v_w.type, B.v_w.ne0, B.v_w.ne1, B.v_w.data.data(), "vw");
                fng_t bv  = fng_w1d(enc, FNG_T_F32, WD, B.v_b.data.data(), "vb");
                fng_t wo  = fng_w2d(enc, B.o_w.type, B.o_w.ne0, B.o_w.ne1, B.o_w.data.data(), "ow");
                fng_t bo  = fng_w1d(enc, FNG_T_F32, WD, B.o_b.data.data(), "ob");
                fng_t w2  = fng_w1d(enc, FNG_T_F32, WD, B.ln2_w.data.data(), "ln2w");
                fng_t b2v = fng_w1d(enc, FNG_T_F32, WD, B.ln2_b.data.data(), "ln2b");
                fng_t wu  = fng_w2d(enc, B.up_w.type, B.up_w.ne0, B.up_w.ne1, B.up_w.data.data(), "upw");
                fng_t bu  = fng_w1d(enc, FNG_T_F32, n_ff, B.up_b.data.data(), "upb");
                fng_t wd  = fng_w2d(enc, B.dn_w.type, B.dn_w.ne0, B.dn_w.ne1, B.dn_w.data.data(), "dnw");
                fng_t bd  = fng_w1d(enc, FNG_T_F32, WD, B.dn_b.data.data(), "dnb");

                fng_t n1 = layer_norm(g, x, w1, b1v, eps);
                fng_t Q  = n1 ? fng_add(g, fng_mul_mat(g, wq, n1), bq) : nullptr;
                fng_t K  = n1 ? fng_add(g, fng_mul_mat(g, wk, n1), bk) : nullptr;
                fng_t V  = n1 ? fng_add(g, fng_mul_mat(g, wv, n1), bv) : nullptr;

                // Strided [HD, P, NH] views out of [WD, P]
                const size_t hs = static_cast<size_t>(HD) * sizeof(float);
                const size_t ps = static_cast<size_t>(WD) * sizeof(float);
                Q = Q ? fng_view_3d(g, Q, HD, P, NH, ps, hs, 0) : nullptr;
                K = K ? fng_view_3d(g, K, HD, P, NH, ps, hs, 0) : nullptr;
                V = V ? fng_view_3d(g, V, HD, P, NH, ps, hs, 0) : nullptr;

                Q = Q ? apply_rope_2d_norm(g, Q, in_cos, in_sin, HD, P, NH) : nullptr;
                K = K ? apply_rope_2d_norm(g, K, in_cos, in_sin, HD, P, NH) : nullptr;

                const bool is_global = (il == n_layer - 1) || ((il + 1) % k_sparse_fac == 0);
                fng_t fa = (Q && K && V)
                               ? fng_flash_attn_mask(g, Q, K, V, is_global ? nullptr : in_msk, scale)
                               : nullptr;
                fng_t ac = fa ? fng_cont(g, fa) : nullptr;
                fng_t at = ac ? fng_reshape_2d(g, ac, WD, P) : nullptr;
                fng_t o  = at ? fng_add(g, fng_mul_mat(g, wo, at), bo) : nullptr;
                x = o ? fng_add(g, x, o) : nullptr;

                fng_t n2 = x ? layer_norm(g, x, w2, b2v, eps) : nullptr;
                fng_t up = n2 ? fng_add(g, fng_mul_mat(g, wu, n2), bu) : nullptr;
                fng_t gl = up ? fng_gelu_erf(g, up) : nullptr;
                fng_t dn = gl ? fng_add(g, fng_mul_mat(g, wd, gl), bd) : nullptr;
                x = dn ? fng_add(g, x, dn) : nullptr;
            }
            if (!x || fng_g_finish(g, x) != 0 || fng_g_run(g) != 0) {
                err = fng_enc_error(enc);
                fng_g_destroy(g);
                return false;
            }
            std::memcpy(res.data(), fng_g_out(g), res.size() * sizeof(float));
            fng_g_destroy(g);
        }

        // 4. Stage C: post_ln + inv_perm + 2x2 pixel-shuffle + 3-layer MLP (6144->4096->4096->6656)
        {
            fng_g_t g = fng_g_begin(enc, 256);
            if (!g) { err = fng_enc_error(enc); return false; }

            fng_t x      = fng_g_inp2d(g, FNG_T_F32, WD, P, res.data());
            fng_t in_inv = fng_g_inp1di(g, inv_perm.data(), P);
            fng_t in_ds  = fng_g_inp1di(g, ds_perm.data(), P);
            fng_t wpl    = fng_w1d(enc, FNG_T_F32, WD, post_ln_w.data.data(), "v.post_ln.w");
            fng_t bpl    = fng_w1d(enc, FNG_T_F32, WD, post_ln_b.data.data(), "v.post_ln.b");
            fng_t w0     = fng_w2d(enc, mm0_w.type, mm0_w.ne0, mm0_w.ne1, mm0_w.data.data(), "mm.0");
            fng_t w1     = fng_w2d(enc, mm1_w.type, mm1_w.ne0, mm1_w.ne1, mm1_w.data.data(), "mm.1");
            fng_t w2     = fng_w2d(enc, mm2_w.type, mm2_w.ne0, mm2_w.ne1, mm2_w.data.data(), "mm.2");

            x = layer_norm(g, x, wpl, bpl, eps);
            x = x ? fng_get_rows(g, x, in_inv) : nullptr;
            x = x ? fng_get_rows(g, x, in_ds) : nullptr;
            // Pixel-shuffle: [WD, 4, n_out] -> permute [4, WD, n_out] -> reshape [4*WD, n_out]
            x = x ? fng_reshape_3d(g, x, WD, 4, n_out) : nullptr;
            x = x ? fng_cont(g, fng_permute(g, x, 1, 0, 2, 3)) : nullptr;
            x = x ? fng_reshape_2d(g, x, WD * 4, n_out) : nullptr;

            x = x ? fng_mul_mat(g, w0, x) : nullptr;
            x = x ? fng_gelu_erf(g, x) : nullptr;
            x = x ? fng_mul_mat(g, w1, x) : nullptr;
            x = x ? fng_gelu_erf(g, x) : nullptr;
            x = x ? fng_mul_mat(g, w2, x) : nullptr;

            if (!x || fng_g_finish(g, x) != 0 || fng_g_run(g) != 0) {
                err = fng_enc_error(enc);
                fng_g_destroy(g);
                return false;
            }
            out.resize(static_cast<size_t>(n_out) * proj_dim);
            std::memcpy(out.data(), fng_g_out(g), out.size() * sizeof(float));
            fng_g_destroy(g);
        }

        return true;
    }
};

host_encoder::host_encoder() : p_(std::make_unique<impl>()) {}
host_encoder::~host_encoder() = default;

bool host_encoder::load(const std::string & mmproj_path, int32_t threads, int32_t cpus, int32_t cache_mb,
                        std::string & err) {
    std::string ptype;
    if (!fnfl_gguf_read_string(mmproj_path, "clip.vision.projector_type", ptype)) {
        err = "muse_vision: missing clip.vision.projector_type in " + mmproj_path;
        return false;
    }
    if (ptype != "muse-glimmer-1.5" && ptype != "muse-glimmer") {
        err = "muse_vision: unsupported projector_type '" + ptype + "' (expected muse-glimmer-1.5)";
        return false;
    }

    p_->swap_pos_wh = (ptype == "muse-glimmer");
    p_->n_layer     = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.block_count"));
    p_->n_embd      = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.embedding_length"));
    p_->n_ff        = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.feed_forward_length"));
    p_->n_head      = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.attention.head_count"));
    p_->proj_dim    = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.projection_dim"));
    p_->image_size  = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.image_size"));
    const int64_t ps = fnfl_gguf_read_int(mmproj_path, "clip.vision.patch_size");
    const int64_t ms = fnfl_gguf_read_int(mmproj_path, "clip.vision.spatial_merge_size");
    if (p_->n_layer <= 0 || p_->n_embd <= 0 || p_->n_ff <= 0 || p_->n_head <= 0 ||
        p_->proj_dim <= 0 || ps != k_patch_size || ms != k_merge_size) {
        err = "muse_vision: unexpected mmproj hyperparameters";
        return false;
    }
    if (p_->n_embd % p_->n_head != 0) {
        err = "muse_vision: n_embd must be divisible by n_head";
        return false;
    }
    p_->head_dim = p_->n_embd / p_->n_head;
    if (p_->head_dim <= 0 || p_->head_dim % 4 != 0) {
        err = "muse_vision: head_dim must be a multiple of 4";
        return false;
    }
    const int32_t side_toks = std::max(1, (p_->image_size > 0 ? p_->image_size : 896) / k_patch_hw);
    p_->max_tok = side_toks * side_toks;
    double eps_v = 1e-5;
    if (fnfl_gguf_read_float(mmproj_path, "clip.vision.attention.layer_norm_epsilon", eps_v)) {
        p_->eps = static_cast<float>(eps_v);
    }

    fnfl_gguf_dir dir;
    if (!fnfl_gguf_read_dir(mmproj_path, dir, err)) return false;

    std::unordered_map<std::string, const fnfl_gguf_tensor *> tmap;
    for (const auto & t : dir.tensors) tmap[t.name] = &t;

    FILE * f = std::fopen(mmproj_path.c_str(), "rb");
    if (!f) {
        err = "muse_vision: cannot open " + mmproj_path;
        return false;
    }

    auto read_raw = [&](const std::string & name, raw_weight & dst) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            err = "muse_vision: missing tensor " + name;
            return false;
        }
        const fnfl_gguf_tensor & t = *it->second;
        const int ft = fng_type_from_name(t.type_name);
        if (ft < 0) {
            err = "muse_vision: unsupported tensor type '" + t.type_name + "' for " + name;
            return false;
        }
        dst.type = ft;
        dst.ne0  = t.ne[0];
        dst.ne1  = t.ne[1] > 0 ? t.ne[1] : 1;
        dst.data.resize(t.bytes);
        if (std::fseek(f, static_cast<long>(t.offset), SEEK_SET) != 0 ||
            std::fread(dst.data.data(), 1, t.bytes, f) != t.bytes) {
            err = "muse_vision: read failed for " + name;
            return false;
        }
        return true;
    };

    auto check_f32_1d = [&](const std::string & name, const raw_weight & w, int64_t expected_len) -> bool {
        if (w.type != FNG_T_F32 || w.ne0 != expected_len || w.ne1 != 1 ||
            w.data.size() != static_cast<size_t>(expected_len) * sizeof(float)) {
            err = "muse_vision: tensor " + name + " must be F32[" + std::to_string(expected_len) + "]";
            return false;
        }
        return true;
    };
    auto check_mat_2d = [&](const std::string & name, const raw_weight & w, int64_t expected_k, int64_t expected_m) -> bool {
        if (w.ne0 != expected_k || (expected_m > 0 && w.ne1 != expected_m) || w.ne1 <= 0) {
            err = "muse_vision: tensor " + name + " shape [" + std::to_string(w.ne0) + "," + std::to_string(w.ne1) +
                  "] mismatch (expected [" + std::to_string(expected_k) + "," + std::to_string(expected_m) + "])";
            return false;
        }
        return true;
    };

    raw_weight pw0, pw1, pos_raw;
    if (!read_raw("v.patch_embd.weight", pw0) ||
        !read_raw("v.position_embd.weight", pos_raw) ||
        !read_raw("v.pre_ln.weight", p_->pre_ln_w) ||
        !read_raw("v.pre_ln.bias", p_->pre_ln_b) ||
        !read_raw("v.post_ln.weight", p_->post_ln_w) ||
        !read_raw("v.post_ln.bias", p_->post_ln_b) ||
        !read_raw("mm.0.weight", p_->mm0_w) ||
        !read_raw("mm.1.weight", p_->mm1_w) ||
        !read_raw("mm.2.weight", p_->mm2_w)) {
        std::fclose(f);
        return false;
    }
    if (!check_f32_1d("v.pre_ln.weight", p_->pre_ln_w, p_->n_embd) ||
        !check_f32_1d("v.pre_ln.bias", p_->pre_ln_b, p_->n_embd) ||
        !check_f32_1d("v.post_ln.weight", p_->post_ln_w, p_->n_embd) ||
        !check_f32_1d("v.post_ln.bias", p_->post_ln_b, p_->n_embd) ||
        !check_mat_2d("mm.0.weight", p_->mm0_w, static_cast<int64_t>(p_->n_embd) * 4, 0) ||
        !check_mat_2d("mm.1.weight", p_->mm1_w, p_->mm0_w.ne1, 0) ||
        !check_mat_2d("mm.2.weight", p_->mm2_w, p_->mm1_w.ne1, p_->proj_dim)) {
        std::fclose(f);
        return false;
    }
    const bool has_pw1 = (tmap.find("v.patch_embd.weight.1") != tmap.end());
    if (has_pw1 && !read_raw("v.patch_embd.weight.1", pw1)) {
        std::fclose(f);
        return false;
    }

    // Fold temporal patch conv weights for still images: w0 + w1
    if (pw0.type != FNG_T_F32 || pw0.data.size() != static_cast<size_t>(k_patch_vals) * p_->n_embd * sizeof(float)) {
        std::fclose(f);
        err = "muse_vision: unexpected v.patch_embd.weight shape/type";
        return false;
    }
    p_->patch_w.resize(static_cast<size_t>(k_patch_vals) * p_->n_embd);
    std::memcpy(p_->patch_w.data(), pw0.data.data(), pw0.data.size());
    if (has_pw1) {
        if (pw1.type != FNG_T_F32 || pw1.data.size() != pw0.data.size()) {
            std::fclose(f);
            err = "muse_vision: unexpected v.patch_embd.weight.1 shape/type";
            return false;
        }
        const float * s1 = reinterpret_cast<const float *>(pw1.data.data());
        for (size_t i = 0; i < p_->patch_w.size(); ++i) p_->patch_w[i] += s1[i];
    }

    if (pos_raw.type != FNG_T_F32 || pos_raw.ne0 != p_->n_embd || pos_raw.ne1 <= 0 ||
        pos_raw.data.size() != static_cast<size_t>(pos_raw.ne0) * static_cast<size_t>(pos_raw.ne1) * sizeof(float)) {
        std::fclose(f);
        err = "muse_vision: unexpected v.position_embd.weight shape/type";
        return false;
    }
    p_->pgrid = static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(pos_raw.ne1))));
    if (p_->pgrid <= 0 || static_cast<int64_t>(p_->pgrid) * p_->pgrid != pos_raw.ne1) {
        std::fclose(f);
        err = "muse_vision: v.position_embd.weight rows must form a square grid";
        return false;
    }
    p_->pos_emb.resize(pos_raw.data.size() / sizeof(float));
    std::memcpy(p_->pos_emb.data(), pos_raw.data.data(), pos_raw.data.size());

    p_->blk.resize(static_cast<size_t>(p_->n_layer));
    for (int32_t il = 0; il < p_->n_layer; ++il) {
        const std::string pfx = "v.blk." + std::to_string(il) + ".";
        vit_block_w &     B   = p_->blk[static_cast<size_t>(il)];
        if (!read_raw(pfx + "ln1.weight", B.ln1_w) ||
            !read_raw(pfx + "ln1.bias", B.ln1_b) ||
            !read_raw(pfx + "attn_q.weight", B.q_w) ||
            !read_raw(pfx + "attn_q.bias", B.q_b) ||
            !read_raw(pfx + "attn_k.weight", B.k_w) ||
            !read_raw(pfx + "attn_k.bias", B.k_b) ||
            !read_raw(pfx + "attn_v.weight", B.v_w) ||
            !read_raw(pfx + "attn_v.bias", B.v_b) ||
            !read_raw(pfx + "attn_out.weight", B.o_w) ||
            !read_raw(pfx + "attn_out.bias", B.o_b) ||
            !read_raw(pfx + "ln2.weight", B.ln2_w) ||
            !read_raw(pfx + "ln2.bias", B.ln2_b) ||
            !read_raw(pfx + "ffn_up.weight", B.up_w) ||
            !read_raw(pfx + "ffn_up.bias", B.up_b) ||
            !read_raw(pfx + "ffn_down.weight", B.dn_w) ||
            !read_raw(pfx + "ffn_down.bias", B.dn_b) ||
            !check_f32_1d(pfx + "ln1.weight", B.ln1_w, p_->n_embd) ||
            !check_f32_1d(pfx + "ln1.bias", B.ln1_b, p_->n_embd) ||
            !check_mat_2d(pfx + "attn_q.weight", B.q_w, p_->n_embd, p_->n_embd) ||
            !check_f32_1d(pfx + "attn_q.bias", B.q_b, p_->n_embd) ||
            !check_mat_2d(pfx + "attn_k.weight", B.k_w, p_->n_embd, p_->n_embd) ||
            !check_f32_1d(pfx + "attn_k.bias", B.k_b, p_->n_embd) ||
            !check_mat_2d(pfx + "attn_v.weight", B.v_w, p_->n_embd, p_->n_embd) ||
            !check_f32_1d(pfx + "attn_v.bias", B.v_b, p_->n_embd) ||
            !check_mat_2d(pfx + "attn_out.weight", B.o_w, p_->n_embd, p_->n_embd) ||
            !check_f32_1d(pfx + "attn_out.bias", B.o_b, p_->n_embd) ||
            !check_f32_1d(pfx + "ln2.weight", B.ln2_w, p_->n_embd) ||
            !check_f32_1d(pfx + "ln2.bias", B.ln2_b, p_->n_embd) ||
            !check_mat_2d(pfx + "ffn_up.weight", B.up_w, p_->n_embd, p_->n_ff) ||
            !check_f32_1d(pfx + "ffn_up.bias", B.up_b, p_->n_ff) ||
            !check_mat_2d(pfx + "ffn_down.weight", B.dn_w, p_->n_ff, p_->n_embd) ||
            !check_f32_1d(pfx + "ffn_down.bias", B.dn_b, p_->n_embd)) {
            std::fclose(f);
            return false;
        }
    }
    std::fclose(f);

    p_->threads = threads > 0 ? threads : 8;
    p_->cpus    = cpus;
    if (cpus > 0) {
        std::string note;
        fn::vision::host::request_cores(cpus, note, p_->cpu_places);
    }
    p_->enc = fng_enc_create(p_->threads);
    if (p_->enc == nullptr) {
        err = "muse_vision: fng_enc_create failed";
        return false;
    }
    if (cache_mb > 0) {
        p_->cache.set_capacity(static_cast<size_t>(cache_mb) << 20);
    }
    p_->loaded = true;

    std::fprintf(stderr,
                 "FNFL muse_vision: loaded %s (%dL D=%d FFN=%d %dH -> %d, max_tok=%d, threads=%d, cache=%d MiB, 0 MiB VRAM)\n",
                 ptype.c_str(), p_->n_layer, p_->n_embd, p_->n_ff, p_->n_head, p_->proj_dim,
                 p_->max_tok, p_->threads, cache_mb);
    return true;
}

bool    host_encoder::ready() const { return p_ && p_->loaded; }
int32_t host_encoder::max_tokens() const { return p_ ? p_->max_tok : 1024; }
int32_t host_encoder::proj_dim() const { return p_ ? p_->proj_dim : 6656; }

bool host_encoder::encode(const prepared_image & img, std::shared_ptr<const std::vector<float>> & out,
                          std::string & err) {
    if (!ready()) {
        err = "muse_vision: encoder not loaded";
        return false;
    }
    std::lock_guard<std::mutex> lk(p_->mu);

    fn::runtime::vision_cache_key key;
    key.digest     = img.digest;
    key.patch_hash = img.patch_hash;
    key.nx         = img.nx;
    key.ny         = img.ny;

    if (auto hit = p_->cache.find(key, true); hit != nullptr) {
        out = std::move(hit);
        return true;
    }

    auto emb = std::make_shared<std::vector<float>>();
    {
        fn::vision::host::core_scope aff(p_->cpus, p_->cpu_places);
        if (!p_->run_encode(img, *emb, err)) {
            return false;
        }
    }
    p_->cache.put(key, emb);
    out = std::move(emb);
    return true;
}

} // namespace fn::vision::muse
