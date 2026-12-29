// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Endless Entropy / Chinook contributors
//
// Host-CPU Pixtral / Mistral 5 Nano ViT vision encoder using fn/borrowed/ggml/bridge.h (fng_*).
// Keeps BF16 / F16 / F32 / Q8_0 / Q4_1 mmproj weights in host RAM (0 MiB VRAM).

#include "fn/vision/pixtral_vision.h"

#include "fn/borrowed/ggml/bridge.h"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/runtime/vision_cache.h"
#include "fn/vision/host_affinity.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace fn::vision::pixtral {
namespace {

constexpr int32_t k_block_chunk = 5;

int fng_type_from_name(const std::string & s) {
    if (s == "f32"  || s == "F32")  return FNG_T_F32;
    if (s == "f16"  || s == "F16")  return FNG_T_F16;
    if (s == "bf16" || s == "BF16") return FNG_T_BF16;
    if (s == "q4_1" || s == "Q4_1") return FNG_T_Q4_1;
    if (s == "q8_0" || s == "Q8_0") return FNG_T_Q8_0;
    return -1;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float bf16_to_f32(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct raw_weight {
    int                  type = FNG_T_F32;
    int64_t              ne0  = 0;
    int64_t              ne1  = 1;
    std::vector<uint8_t> data;
    bool                 present() const { return !data.empty(); }
};

struct vit_block_w {
    raw_weight ln1_w;
    raw_weight q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
    raw_weight ln2_w;
    raw_weight gate_w, gate_b, up_w, up_b, dn_w, dn_b;
};

// OpenCV INTER_CUBIC kernel (Keys cubic with a = -0.75)
inline double cubic_opencv_w(double x) {
    constexpr double a = -0.75;
    const double ax = std::fabs(x);
    if (ax <= 1.0) {
        return ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0;
    }
    if (ax < 2.0) {
        return ((a * ax - 5.0 * a) * ax + 8.0 * a) * ax - 4.0 * a;
    }
    return 0.0;
}

// Separable OpenCV-style bicubic resize to (tw, th) RGB8.
void resize_bicubic_opencv(const rgb8 & src, size2 t, rgb8 & dst) {
    dst.w = t.w;
    dst.h = t.h;
    dst.px.resize(static_cast<size_t>(t.w) * static_cast<size_t>(t.h) * 3);
    if (src.w == t.w && src.h == t.h) {
        dst.px = src.px;
        return;
    }

    // Horizontal pass: [src.h, t.w, 3] in float
    std::vector<float> tmp(static_cast<size_t>(src.h) * static_cast<size_t>(t.w) * 3);
    const double sx_scale = static_cast<double>(src.w) / static_cast<double>(t.w);
    const double sy_scale = static_cast<double>(src.h) / static_cast<double>(t.h);

    struct tap4 {
        int32_t idx[4];
        double  w[4];
    };
    auto build_taps = [](int32_t src_n, int32_t dst_n, double scale) {
        std::vector<tap4> taps(static_cast<size_t>(dst_n));
        for (int32_t i = 0; i < dst_n; ++i) {
            const double  sc = (static_cast<double>(i) + 0.5) * scale - 0.5;
            const int32_t c0 = static_cast<int32_t>(std::floor(sc));
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) {
                const int32_t p = c0 - 1 + k;
                taps[static_cast<size_t>(i)].idx[k] = std::max(0, std::min(src_n - 1, p));
                const double wk = cubic_opencv_w(sc - static_cast<double>(p));
                taps[static_cast<size_t>(i)].w[k] = wk;
                sum += wk;
            }
            if (sum != 0.0) {
                const double inv = 1.0 / sum;
                for (int k = 0; k < 4; ++k) taps[static_cast<size_t>(i)].w[k] *= inv;
            }
        }
        return taps;
    };

    const auto xtaps = build_taps(src.w, t.w, sx_scale);
    const auto ytaps = build_taps(src.h, t.h, sy_scale);

    for (int32_t y = 0; y < src.h; ++y) {
        const uint8_t * srow = src.px.data() + static_cast<size_t>(y) * src.w * 3;
        float *         drow = tmp.data() + static_cast<size_t>(y) * t.w * 3;
        for (int32_t x = 0; x < t.w; ++x) {
            const tap4 & tp = xtaps[static_cast<size_t>(x)];
            double acc[3] = {0.0, 0.0, 0.0};
            for (int k = 0; k < 4; ++k) {
                const uint8_t * sp = srow + static_cast<size_t>(tp.idx[k]) * 3;
                acc[0] += sp[0] * tp.w[k];
                acc[1] += sp[1] * tp.w[k];
                acc[2] += sp[2] * tp.w[k];
            }
            drow[x * 3 + 0] = static_cast<float>(acc[0]);
            drow[x * 3 + 1] = static_cast<float>(acc[1]);
            drow[x * 3 + 2] = static_cast<float>(acc[2]);
        }
    }

    // Vertical pass: [t.h, t.w, 3] -> uint8
    for (int32_t y = 0; y < t.h; ++y) {
        const tap4 & tp = ytaps[static_cast<size_t>(y)];
        uint8_t * drow = dst.px.data() + static_cast<size_t>(y) * t.w * 3;
        const float * r0 = tmp.data() + static_cast<size_t>(tp.idx[0]) * t.w * 3;
        const float * r1 = tmp.data() + static_cast<size_t>(tp.idx[1]) * t.w * 3;
        const float * r2 = tmp.data() + static_cast<size_t>(tp.idx[2]) * t.w * 3;
        const float * r3 = tmp.data() + static_cast<size_t>(tp.idx[3]) * t.w * 3;
        for (int32_t x = 0; x < t.w * 3; ++x) {
            const double v = r0[x] * tp.w[0] + r1[x] * tp.w[1] + r2[x] * tp.w[2] + r3[x] * tp.w[3];
            drow[x] = static_cast<uint8_t>(std::max(0.0, std::min(255.0, std::round(v))));
        }
    }
}

// Aspect-ratio-preserving longest-edge sizing aligned to (patch_size * merge_size),
// optionally bounded by max_tokens (merged tokens = nx * ny) to keep CPU ViT latency predictable.
size2 calc_pixtral_size(int32_t img_w, int32_t img_h, int32_t patch_size, int32_t merge_size,
                        int32_t max_edge, int32_t max_tokens) {
    if (img_w <= 0 || img_h <= 0 || patch_size <= 0 || merge_size <= 0) return {0, 0};
    const int32_t align = patch_size * merge_size;
    int32_t sw = img_w;
    int32_t sh = img_h;
    if (max_edge > 0 && std::max(sw, sh) > max_edge) {
        const double ratio = static_cast<double>(std::max(sw, sh)) / static_cast<double>(max_edge);
        sw = std::max<int32_t>(1, static_cast<int32_t>(std::floor(static_cast<double>(sw) / ratio)));
        sh = std::max<int32_t>(1, static_cast<int32_t>(std::floor(static_cast<double>(sh) / ratio)));
    }
    auto ceil_by = [align](double x) -> int32_t {
        return std::max(align, static_cast<int32_t>(std::ceil((x - 1e-6) / static_cast<double>(align))) * align);
    };
    auto floor_by = [align](double x) -> int32_t {
        return std::max(align, static_cast<int32_t>(std::floor((x + 1e-6) / static_cast<double>(align))) * align);
    };
    int32_t w_bar = ceil_by(static_cast<double>(sw));
    int32_t h_bar = ceil_by(static_cast<double>(sh));
    if (max_edge > 0) {
        const int32_t max_aligned = ((max_edge + align - 1) / align) * align;
        w_bar = std::min(w_bar, max_aligned);
        h_bar = std::min(h_bar, max_aligned);
    }
    if (max_tokens > 0) {
        const int64_t nx = w_bar / align;
        const int64_t ny = h_bar / align;
        if (nx * ny > static_cast<int64_t>(max_tokens)) {
            const double max_px = static_cast<double>(max_tokens) * static_cast<double>(align) * static_cast<double>(align);
            const double beta   = std::sqrt(static_cast<double>(sh) * static_cast<double>(sw) / max_px);
            w_bar = floor_by(static_cast<double>(sw) / beta);
            h_bar = floor_by(static_cast<double>(sh) / beta);
            while (static_cast<int64_t>(w_bar / align) * static_cast<int64_t>(h_bar / align) > max_tokens) {
                if (w_bar >= h_bar && w_bar > align) w_bar -= align;
                else if (h_bar > align)              h_bar -= align;
                else break;
            }
        }
    }
    return {w_bar, h_bar};
}

fng_t rms_norm(fng_g_t g, fng_t x, fng_t w, float eps) {
    fng_t n = fng_rms_norm(g, x, eps);
    return n ? fng_mul(g, n, w) : nullptr;
}

fng_t linear_opt_bias(fng_enc_t enc, fng_g_t g, const raw_weight & w, const raw_weight & b,
                      fng_t x, const char * wname, const char * bname) {
    fng_t wt = fng_w2d(enc, w.type, w.ne0, w.ne1, w.data.data(), wname);
    fng_t y  = wt ? fng_mul_mat(g, wt, x) : nullptr;
    if (y && b.present()) {
        fng_t bt = fng_w1d(enc, FNG_T_F32, b.ne0, b.data.data(), bname);
        y = bt ? fng_add(g, y, bt) : nullptr;
    }
    return y;
}

// Interleaved 2D NORM RoPE on [HD, P, NH] using precomputed [HD/2, P, 1] cos/sin tables.
// Matches mtmd_graph::build_rope_2d(..., interleave_freq = true):
//   - dims [0 .. HD/2-1]:    pairs rotated by pos_h * theta^(-4i / HD)
//   - dims [HD/2 .. HD-1]:   pairs rotated by pos_w * theta^(-(4i + 2) / HD)
fng_t apply_rope_2d_norm(fng_g_t g, fng_t x, fng_t in_cos, fng_t in_sin, int64_t HD, int64_t P, int64_t NH) {
    const int64_t half = HD / 2;
    const size_t  F4   = sizeof(float);
    fng_t xc   = fng_cont(g, x);
    fng_t x4   = xc ? fng_reshape_4d(g, xc, 2, half, P, NH) : nullptr;
    fng_t xp   = x4 ? fng_cont(g, fng_permute(g, x4, 3, 0, 1, 2)) : nullptr; // (half, P, NH, 2)
    fng_t xe   = xp ? fng_view_3d(g, xp, half, P, NH, static_cast<size_t>(half) * F4,
                                  static_cast<size_t>(half * P) * F4, 0) : nullptr;
    fng_t xo   = xp ? fng_view_3d(g, xp, half, P, NH, static_cast<size_t>(half) * F4,
                                  static_cast<size_t>(half * P) * F4,
                                  static_cast<size_t>(half * P * NH) * F4) : nullptr;
    fng_t re   = (xe && xo) ? fng_sub(g, fng_mul(g, xe, in_cos), fng_mul(g, xo, in_sin)) : nullptr;
    fng_t ro   = (xe && xo) ? fng_add(g, fng_mul(g, xe, in_sin), fng_mul(g, xo, in_cos)) : nullptr;
    fng_t re4  = re ? fng_reshape_4d(g, re, half, P, NH, 1) : nullptr;
    fng_t ro4  = ro ? fng_reshape_4d(g, ro, half, P, NH, 1) : nullptr;
    fng_t cat  = (re4 && ro4) ? fng_concat(g, re4, ro4, 3) : nullptr;         // (half, P, NH, 2)
    fng_t back = cat ? fng_cont(g, fng_permute(g, cat, 1, 2, 3, 0)) : nullptr; // (2, half, P, NH)
    return back ? fng_reshape_3d(g, back, HD, P, NH) : nullptr;
}

bool convert_to_f32_1d(const raw_weight & src, raw_weight & dst, std::string & err, const std::string & name) {
    dst.type = FNG_T_F32;
    dst.ne0  = src.ne0;
    dst.ne1  = 1;
    const size_t n = static_cast<size_t>(src.ne0);
    dst.data.resize(n * sizeof(float));
    float * out = reinterpret_cast<float *>(dst.data.data());
    if (src.type == FNG_T_F32) {
        if (src.data.size() != n * sizeof(float)) {
            err = "pixtral_vision: byte size mismatch for F32 tensor " + name;
            return false;
        }
        std::memcpy(out, src.data.data(), src.data.size());
        return true;
    }
    if (src.type == FNG_T_F16 || src.type == FNG_T_BF16) {
        if (src.data.size() != n * sizeof(uint16_t)) {
            err = "pixtral_vision: byte size mismatch for 16-bit tensor " + name;
            return false;
        }
        const uint16_t * in = reinterpret_cast<const uint16_t *>(src.data.data());
        for (size_t i = 0; i < n; ++i) {
            out[i] = (src.type == FNG_T_BF16) ? bf16_to_f32(in[i]) : f16_to_f32(in[i]);
        }
        return true;
    }
    err = "pixtral_vision: unsupported 1D tensor type for " + name;
    return false;
}

} // namespace

struct host_encoder::impl {
    int32_t n_layer      = 0;
    int32_t n_embd       = 0;
    int32_t n_ff         = 0;
    int32_t n_head       = 0;
    int32_t head_dim     = 0;
    int32_t proj_dim     = 0;
    int32_t patch_size   = 14;
    int32_t merge_size   = 2;
    int32_t preproc_size = 1540;
    int32_t max_tokens   = k_default_max_toks;
    float   eps          = 1e-5f;
    float   rope_theta   = 10000.0f;
    float   mean[3]      = {0.48145467f, 0.45782751f, 0.40821072f};
    float   std_[3]      = {0.26862955f, 0.26130259f, 0.27577710f};
    int32_t threads      = 8;
    int32_t cpus         = 0;
    std::vector<int> cpu_places;

    raw_weight               patch_w; // [3 * ps * ps, n_embd]
    raw_weight               patch_b; // optional [n_embd] F32
    raw_weight               pre_ln_w; // optional [n_embd] F32
    std::vector<vit_block_w> blocks;
    raw_weight               mm_input_norm_w;   // optional [n_embd] F32
    raw_weight               mm_patch_merger_w; // optional [merge*merge*n_embd, n_embd]
    raw_weight               mm1_w, mm1_b;      // [n_embd, proj_dim]
    raw_weight               mm2_w, mm2_b;      // [proj_dim, proj_dim]
    std::vector<float>       img_break;         // optional [proj_dim] F32

    fng_enc_t                           enc = nullptr;
    fn::runtime::vision_embedding_cache cache;
    std::mutex                          mu;

    ~impl() {
        if (enc) fng_enc_destroy(enc);
    }

    bool run_forward(const prepared_image & img, std::vector<float> & out, std::string & err) {
        const int64_t gw     = img.gw;
        const int64_t gh     = img.gh;
        const int64_t P      = gw * gh;
        const int64_t WD     = n_embd;
        const int64_t NH     = n_head;
        const int64_t HD     = head_dim;
        const int64_t half   = HD / 2;
        const int64_t half2  = half / 2;
        const int64_t nx     = img.nx;
        const int64_t ny     = img.ny;
        const int64_t n_mrg  = nx * ny;
        const int64_t pvals  = static_cast<int64_t>(3) * patch_size * patch_size;
        const float   scale  = 1.0f / std::sqrt(static_cast<float>(HD));

        // Precompute Pixtral 2D interleaved RoPE tables: [half, P]
        std::vector<float> cos_tab(static_cast<size_t>(P * half));
        std::vector<float> sin_tab(static_cast<size_t>(P * half));
        std::vector<double> freq_h(static_cast<size_t>(half2));
        std::vector<double> freq_w(static_cast<size_t>(half2));
        for (int64_t i = 0; i < half2; ++i) {
            freq_h[static_cast<size_t>(i)] = std::pow(static_cast<double>(rope_theta), -4.0 * static_cast<double>(i) / static_cast<double>(HD));
            freq_w[static_cast<size_t>(i)] = std::pow(static_cast<double>(rope_theta), -(4.0 * static_cast<double>(i) + 2.0) / static_cast<double>(HD));
        }
        for (int64_t py = 0; py < gh; ++py) {
            for (int64_t px = 0; px < gw; ++px) {
                const int64_t p = py * gw + px;
                float * cp = cos_tab.data() + static_cast<size_t>(p * half);
                float * sp = sin_tab.data() + static_cast<size_t>(p * half);
                for (int64_t i = 0; i < half2; ++i) {
                    const double ah = static_cast<double>(py) * freq_h[static_cast<size_t>(i)];
                    cp[i] = static_cast<float>(std::cos(ah));
                    sp[i] = static_cast<float>(std::sin(ah));
                    const double aw = static_cast<double>(px) * freq_w[static_cast<size_t>(i)];
                    cp[half2 + i] = static_cast<float>(std::cos(aw));
                    sp[half2 + i] = static_cast<float>(std::sin(aw));
                }
            }
        }

        // Stage A: patch embedding + optional pre_ln -> res [WD, P]
        std::vector<float> res(static_cast<size_t>(P * WD));
        {
            fng_g_t g = fng_g_begin(enc, 128);
            if (!g) { err = fng_enc_error(enc); return false; }
            fng_t in_p = fng_g_inp2d(g, FNG_T_F32, pvals, P, img.patches.data());
            fng_t x    = in_p ? linear_opt_bias(enc, g, patch_w, patch_b, in_p, "v.patch_embd.w", "v.patch_embd.b") : nullptr;
            if (x && pre_ln_w.present()) {
                fng_t wpln = fng_w1d(enc, FNG_T_F32, WD, pre_ln_w.data.data(), "v.pre_ln.w");
                x = wpln ? rms_norm(g, x, wpln, eps) : nullptr;
            }
            if (!x || fng_g_finish(g, x) != 0 || fng_g_run(g) != 0) {
                err = fng_enc_error(enc);
                fng_g_destroy(g);
                return false;
            }
            std::memcpy(res.data(), fng_g_out(g), res.size() * sizeof(float));
            fng_g_destroy(g);
        }

        // Stage B: 30 transformer blocks in chunks of k_block_chunk to bound peak RAM
        for (int32_t b0 = 0; b0 < n_layer; b0 += k_block_chunk) {
            const int32_t b1 = std::min(n_layer, b0 + k_block_chunk);
            fng_g_t g = fng_g_begin(enc, 1024);
            if (!g) { err = fng_enc_error(enc); return false; }

            fng_t x      = fng_g_inp2d(g, FNG_T_F32, WD, P, res.data());
            fng_t in_cos = fng_g_inp3d(g, FNG_T_F32, half, P, 1, cos_tab.data());
            fng_t in_sin = fng_g_inp3d(g, FNG_T_F32, half, P, 1, sin_tab.data());
            if (!x || !in_cos || !in_sin) {
                err = fng_enc_error(enc);
                fng_g_destroy(g);
                return false;
            }

            const size_t hs = static_cast<size_t>(HD) * sizeof(float);
            const size_t ps = static_cast<size_t>(WD) * sizeof(float);

            for (int32_t il = b0; il < b1; ++il) {
                const auto & B = blocks[static_cast<size_t>(il)];
                fng_t w1 = fng_w1d(enc, FNG_T_F32, WD, B.ln1_w.data.data(), "ln1w");
                fng_t n1 = (x && w1) ? rms_norm(g, x, w1, eps) : nullptr;

                fng_t Q = n1 ? linear_opt_bias(enc, g, B.q_w, B.q_b, n1, "qw", "qb") : nullptr;
                fng_t K = n1 ? linear_opt_bias(enc, g, B.k_w, B.k_b, n1, "kw", "kb") : nullptr;
                fng_t V = n1 ? linear_opt_bias(enc, g, B.v_w, B.v_b, n1, "vw", "vb") : nullptr;

                Q = Q ? fng_view_3d(g, Q, HD, P, NH, ps, hs, 0) : nullptr;
                K = K ? fng_view_3d(g, K, HD, P, NH, ps, hs, 0) : nullptr;
                V = V ? fng_view_3d(g, V, HD, P, NH, ps, hs, 0) : nullptr;

                Q = Q ? apply_rope_2d_norm(g, Q, in_cos, in_sin, HD, P, NH) : nullptr;
                K = K ? apply_rope_2d_norm(g, K, in_cos, in_sin, HD, P, NH) : nullptr;

                fng_t fa = (Q && K && V) ? fng_flash_attn(g, Q, K, V, scale) : nullptr;
                fng_t ac = fa ? fng_cont(g, fa) : nullptr;
                fng_t at = ac ? fng_reshape_2d(g, ac, WD, P) : nullptr;
                fng_t o  = at ? linear_opt_bias(enc, g, B.o_w, B.o_b, at, "ow", "ob") : nullptr;
                x = o ? fng_add(g, x, o) : nullptr;

                fng_t w2   = fng_w1d(enc, FNG_T_F32, WD, B.ln2_w.data.data(), "ln2w");
                fng_t n2   = (x && w2) ? rms_norm(g, x, w2, eps) : nullptr;
                fng_t gate = n2 ? linear_opt_bias(enc, g, B.gate_w, B.gate_b, n2, "gw", "gb") : nullptr;
                fng_t up   = n2 ? linear_opt_bias(enc, g, B.up_w, B.up_b, n2, "uw", "ub") : nullptr;
                fng_t sg   = gate ? fng_silu(g, gate) : nullptr;
                fng_t prod = (sg && up) ? fng_mul(g, sg, up) : nullptr;
                fng_t dn   = prod ? linear_opt_bias(enc, g, B.dn_w, B.dn_b, prod, "dw", "db") : nullptr;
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

        // Stage C: optional Mistral 3.1/5 spatial patch merger + 2-layer GELU MLP
        std::vector<float> merged(static_cast<size_t>(n_mrg) * static_cast<size_t>(proj_dim));
        {
            fng_g_t g = fng_g_begin(enc, 256);
            if (!g) { err = fng_enc_error(enc); return false; }

            fng_t x = fng_g_inp2d(g, FNG_T_F32, WD, P, res.data());

            if (mm_input_norm_w.present()) {
                fng_t win = fng_w1d(enc, FNG_T_F32, WD, mm_input_norm_w.data.data(), "mm.input_norm.w");
                x = (x && win) ? rms_norm(g, x, win, eps) : nullptr;
            }
            std::vector<int32_t> ds_perm;
            if (mm_patch_merger_w.present()) {
                const int32_t ms  = merge_size;
                const int32_t ms2 = ms * ms;
                ds_perm.resize(static_cast<size_t>(n_mrg) * static_cast<size_t>(ms2));
                size_t idx = 0;
                for (int64_t my = 0; my < ny; ++my) {
                    for (int64_t mx = 0; mx < nx; ++mx) {
                        for (int32_t ky = 0; ky < ms; ++ky) {
                            for (int32_t kx = 0; kx < ms; ++kx) {
                                ds_perm[idx++] = static_cast<int32_t>((my * ms + ky) * gw + (mx * ms + kx));
                            }
                        }
                    }
                }
                fng_t in_ds = fng_g_inp1di(g, ds_perm.data(), static_cast<int64_t>(ds_perm.size()));
                x = (x && in_ds) ? fng_get_rows(g, x, in_ds) : nullptr;
                // Reorder [WD, ms2, n_mrg] -> permute [ms2, WD, n_mrg] -> reshape [ms2 * WD, n_mrg]
                // Matches PyTorch nn.functional.unfold / ggml_im2col: index = c * ms2 + ky * ms + kx.
                x = x ? fng_reshape_3d(g, x, WD, ms2, n_mrg) : nullptr;
                x = x ? fng_cont(g, fng_permute(g, x, 1, 0, 2, 3)) : nullptr;
                x = x ? fng_reshape_2d(g, x, WD * ms2, n_mrg) : nullptr;
                fng_t wm = fng_w2d(enc, mm_patch_merger_w.type, mm_patch_merger_w.ne0, mm_patch_merger_w.ne1,
                                   mm_patch_merger_w.data.data(), "mm.patch_merger.w");
                x = (x && wm) ? fng_mul_mat(g, wm, x) : nullptr;
            }

            // 2-layer GELU MLP (LlavaMultiModalProjector)
            x = x ? linear_opt_bias(enc, g, mm1_w, mm1_b, x, "mm.1.w", "mm.1.b") : nullptr;
            x = x ? fng_gelu(g, x) : nullptr;
            x = x ? linear_opt_bias(enc, g, mm2_w, mm2_b, x, "mm.2.w", "mm.2.b") : nullptr;

            if (!x || fng_g_finish(g, x) != 0 || fng_g_run(g) != 0) {
                err = fng_enc_error(enc);
                fng_g_destroy(g);
                return false;
            }
            std::memcpy(merged.data(), fng_g_out(g), merged.size() * sizeof(float));
            fng_g_destroy(g);
        }

        // Splice [IMG_BREAK] after each row except the last row (matches pixtral.cpp)
        const size_t D = static_cast<size_t>(proj_dim);
        if (!img_break.empty()) {
            const size_t n_out = static_cast<size_t>(n_mrg + ny - 1);
            out.resize(n_out * D);
            size_t dst_row = 0;
            for (int64_t my = 0; my < ny; ++my) {
                const float * src_row = merged.data() + static_cast<size_t>(my * nx) * D;
                std::memcpy(out.data() + dst_row * D, src_row, static_cast<size_t>(nx) * D * sizeof(float));
                dst_row += static_cast<size_t>(nx);
                if (my + 1 < ny) {
                    std::memcpy(out.data() + dst_row * D, img_break.data(), D * sizeof(float));
                    ++dst_row;
                }
            }
        } else {
            out = std::move(merged);
        }
        return true;
    }
};

host_encoder::host_encoder() : p_(std::make_unique<impl>()) {}
host_encoder::~host_encoder() = default;

bool host_encoder::load(const std::string & mmproj_path, int32_t threads, int32_t cpus, int32_t cache_mb,
                        std::string & err) {
    // Reset any prior encoder state cleanly if load() is called again.
    p_ = std::make_unique<impl>();

    std::string ptype;
    if (!fnfl_gguf_read_string(mmproj_path, "clip.projector_type", ptype) &&
        !fnfl_gguf_read_string(mmproj_path, "clip.vision.projector_type", ptype)) {
        err = "pixtral_vision: missing clip.projector_type in " + mmproj_path;
        return false;
    }
    if (ptype != "pixtral") {
        err = "pixtral_vision: unsupported projector_type '" + ptype + "' (expected pixtral)";
        return false;
    }
    {
        std::vector<bool> bvals;
        if (fnfl_gguf_read_bools(mmproj_path, "clip.use_gelu", bvals) && !bvals.empty() && bvals[0]) {
            err = "pixtral_vision: unsupported ViT FFN activation (clip.use_gelu=true; expected SiLU/SwiGLU)";
            return false;
        }
        bvals.clear();
        if (fnfl_gguf_read_bools(mmproj_path, "clip.use_silu", bvals) && !bvals.empty() && !bvals[0]) {
            err = "pixtral_vision: unsupported ViT FFN activation (clip.use_silu=false; expected SiLU/SwiGLU)";
            return false;
        }
    }

    p_->n_layer  = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.block_count"));
    p_->n_embd   = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.embedding_length"));
    p_->n_ff     = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.feed_forward_length"));
    p_->n_head   = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.attention.head_count"));
    p_->proj_dim = static_cast<int32_t>(fnfl_gguf_read_int(mmproj_path, "clip.vision.projection_dim"));
    const int64_t ps = fnfl_gguf_read_int(mmproj_path, "clip.vision.patch_size");
    const int64_t ms = fnfl_gguf_read_int(mmproj_path, "clip.vision.spatial_merge_size");
    const int64_t psize = fnfl_gguf_read_int(mmproj_path, "clip.vision.preproc_image_size");
    const int64_t isize = fnfl_gguf_read_int(mmproj_path, "clip.vision.image_size");

    p_->patch_size   = (ps > 0) ? static_cast<int32_t>(ps) : 14;
    p_->merge_size   = (ms > 0) ? static_cast<int32_t>(ms) : 1;
    p_->preproc_size = (psize > 0) ? static_cast<int32_t>(psize) : ((isize > 0) ? static_cast<int32_t>(isize) : 1024);
    p_->max_tokens   = k_default_max_toks;
    if (const char * ev = std::getenv("CHINOOK_NEMOCHONK_VISION_MAX_TOKENS"); ev != nullptr && *ev != '\0') {
        char * end = nullptr;
        const long v = std::strtol(ev, &end, 10);
        if (end != ev && *end == '\0' && v >= 0 && v <= 16384) {
            p_->max_tokens = static_cast<int32_t>(v);
        }
    }

    if (p_->n_layer <= 0 || p_->n_embd <= 0 || p_->n_ff <= 0 || p_->n_head <= 0 || p_->proj_dim <= 0) {
        err = "pixtral_vision: invalid mmproj hyperparameters";
        return false;
    }
    if (p_->n_embd % p_->n_head != 0) {
        err = "pixtral_vision: n_embd must be divisible by n_head";
        return false;
    }
    p_->head_dim = p_->n_embd / p_->n_head;
    if (p_->head_dim % 4 != 0) {
        err = "pixtral_vision: head_dim must be a multiple of 4";
        return false;
    }

    double dv = 0.0;
    if (fnfl_gguf_read_float(mmproj_path, "clip.vision.attention.layer_norm_epsilon", dv) && dv > 0.0) {
        p_->eps = static_cast<float>(dv);
    }
    if (fnfl_gguf_read_float(mmproj_path, "clip.rope.freq_base", dv) && dv > 0.0) {
        p_->rope_theta = static_cast<float>(dv);
    }

    std::vector<double> fv;
    if (fnfl_gguf_read_floats(mmproj_path, "clip.vision.image_mean", fv) && fv.size() >= 3) {
        for (int c = 0; c < 3; ++c) p_->mean[c] = static_cast<float>(fv[static_cast<size_t>(c)]);
    }
    fv.clear();
    if (fnfl_gguf_read_floats(mmproj_path, "clip.vision.image_std", fv) && fv.size() >= 3) {
        for (int c = 0; c < 3; ++c) {
            if (fv[static_cast<size_t>(c)] <= 0.0) {
                err = "pixtral_vision: non-positive image_std";
                return false;
            }
            p_->std_[c] = static_cast<float>(fv[static_cast<size_t>(c)]);
        }
    }

    fnfl_gguf_dir dir;
    if (!fnfl_gguf_read_dir(mmproj_path, dir, err)) return false;

    std::unordered_map<std::string, const fnfl_gguf_tensor *> tmap;
    tmap.reserve(dir.tensors.size());
    for (const auto & t : dir.tensors) tmap.emplace(t.name, &t);

    FILE * f = std::fopen(mmproj_path.c_str(), "rb");
    if (!f) {
        err = "pixtral_vision: cannot open " + mmproj_path;
        return false;
    }
    auto close_f = [&]() {
        if (f) { std::fclose(f); f = nullptr; }
    };

    auto read_raw = [&](const std::string & name, bool required, raw_weight & out) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            if (required) {
                err = "pixtral_vision: missing tensor " + name;
                return false;
            }
            return true;
        }
        const fnfl_gguf_tensor & t = *it->second;
        const int ft = fng_type_from_name(t.type_name);
        if (ft < 0) {
            err = "pixtral_vision: unsupported tensor type '" + t.type_name + "' for " + name;
            return false;
        }
        const uint64_t rows = static_cast<uint64_t>(t.ne[1]) * static_cast<uint64_t>(t.ne[2]) * static_cast<uint64_t>(t.ne[3]);
        const uint64_t exp_bytes = static_cast<uint64_t>(fng_row_size(ft, t.ne[0])) * rows;
        if (t.bytes == 0 || t.bytes != exp_bytes) {
            err = "pixtral_vision: byte size mismatch for tensor " + name;
            return false;
        }
        out.type = ft;
        out.ne0  = t.ne[0];
        out.ne1  = t.ne[1];
        out.data.resize(static_cast<size_t>(t.bytes));
        if (fseeko(f, static_cast<off_t>(t.offset), SEEK_SET) != 0 ||
            std::fread(out.data.data(), 1, out.data.size(), f) != out.data.size()) {
            err = "pixtral_vision: read failed for " + name;
            return false;
        }
        return true;
    };

    auto read_f32_1d = [&](const std::string & name, int64_t expected_len, bool required, raw_weight & out) -> bool {
        raw_weight tmp;
        if (!read_raw(name, required, tmp)) return false;
        if (!tmp.present()) return true;
        auto it = tmap.find(name);
        if (tmp.ne0 != expected_len || tmp.ne1 != 1 || it->second->ne[2] != 1 || it->second->ne[3] != 1) {
            err = "pixtral_vision: tensor " + name + " must have shape [" + std::to_string(expected_len) + "]";
            return false;
        }
        return convert_to_f32_1d(tmp, out, err, name);
    };

    auto read_2d = [&](const std::string & name, int64_t exp_ne0, int64_t exp_ne1, bool required, raw_weight & out) -> bool {
        if (!read_raw(name, required, out)) return false;
        if (!out.present()) return true;
        auto it = tmap.find(name);
        if (out.ne0 != exp_ne0 || out.ne1 != exp_ne1 || it->second->ne[2] != 1 || it->second->ne[3] != 1) {
            err = "pixtral_vision: tensor " + name + " shape [" + std::to_string(out.ne0) + "," +
                  std::to_string(out.ne1) + "] != expected [" + std::to_string(exp_ne0) + "," +
                  std::to_string(exp_ne1) + "]";
            return false;
        }
        return true;
    };

    // v.patch_embd.weight: [patch_size, patch_size, 3, n_embd] -> view as [3 * ps * ps, n_embd]
    {
        auto it = tmap.find("v.patch_embd.weight");
        if (it == tmap.end()) {
            close_f();
            err = "pixtral_vision: missing v.patch_embd.weight";
            return false;
        }
        const fnfl_gguf_tensor & t = *it->second;
        const int64_t pvals = static_cast<int64_t>(3) * p_->patch_size * p_->patch_size;
        const bool ok4d = (t.ne[0] == p_->patch_size && t.ne[1] == p_->patch_size && t.ne[2] == 3 && t.ne[3] == p_->n_embd);
        const bool ok2d = (t.ne[0] == pvals && t.ne[1] == p_->n_embd && t.ne[2] == 1 && t.ne[3] == 1);
        if (!ok4d && !ok2d) {
            close_f();
            err = "pixtral_vision: unexpected v.patch_embd.weight shape";
            return false;
        }
        if (!read_raw("v.patch_embd.weight", true, p_->patch_w)) { close_f(); return false; }
        p_->patch_w.ne0 = pvals;
        p_->patch_w.ne1 = p_->n_embd;
    }

    if (!read_f32_1d("v.patch_embd.bias", p_->n_embd, false, p_->patch_b) ||
        !read_f32_1d("v.pre_ln.weight", p_->n_embd, false, p_->pre_ln_w)) {
        close_f();
        return false;
    }

    p_->blocks.resize(static_cast<size_t>(p_->n_layer));
    for (int32_t il = 0; il < p_->n_layer; ++il) {
        const std::string pfx = "v.blk." + std::to_string(il) + ".";
        auto & B = p_->blocks[static_cast<size_t>(il)];
        if (!read_f32_1d(pfx + "ln1.weight",      p_->n_embd, true,  B.ln1_w) ||
            !read_2d    (pfx + "attn_q.weight",   p_->n_embd, p_->n_embd, true,  B.q_w) ||
            !read_f32_1d(pfx + "attn_q.bias",     p_->n_embd, false, B.q_b) ||
            !read_2d    (pfx + "attn_k.weight",   p_->n_embd, p_->n_embd, true,  B.k_w) ||
            !read_f32_1d(pfx + "attn_k.bias",     p_->n_embd, false, B.k_b) ||
            !read_2d    (pfx + "attn_v.weight",   p_->n_embd, p_->n_embd, true,  B.v_w) ||
            !read_f32_1d(pfx + "attn_v.bias",     p_->n_embd, false, B.v_b) ||
            !read_2d    (pfx + "attn_out.weight", p_->n_embd, p_->n_embd, true,  B.o_w) ||
            !read_f32_1d(pfx + "attn_out.bias",   p_->n_embd, false, B.o_b) ||
            !read_f32_1d(pfx + "ln2.weight",      p_->n_embd, true,  B.ln2_w) ||
            !read_2d    (pfx + "ffn_gate.weight", p_->n_embd, p_->n_ff,   true,  B.gate_w) ||
            !read_f32_1d(pfx + "ffn_gate.bias",   p_->n_ff,   false, B.gate_b) ||
            !read_2d    (pfx + "ffn_up.weight",   p_->n_embd, p_->n_ff,   true,  B.up_w) ||
            !read_f32_1d(pfx + "ffn_up.bias",     p_->n_ff,   false, B.up_b) ||
            !read_2d    (pfx + "ffn_down.weight", p_->n_ff,   p_->n_embd, true,  B.dn_w) ||
            !read_f32_1d(pfx + "ffn_down.bias",   p_->n_embd, false, B.dn_b)) {
            close_f();
            return false;
        }
    }

    if (!read_f32_1d("mm.input_norm.weight", p_->n_embd, false, p_->mm_input_norm_w)) {
        close_f();
        return false;
    }
    const int64_t ms2 = static_cast<int64_t>(p_->merge_size) * p_->merge_size;
    if (p_->merge_size > 1) {
        if (!read_2d("mm.patch_merger.weight", p_->n_embd * ms2, p_->n_embd, true, p_->mm_patch_merger_w)) {
            close_f();
            return false;
        }
    }

    if (!read_2d    ("mm.1.weight", p_->n_embd,   p_->proj_dim, true,  p_->mm1_w) ||
        !read_f32_1d("mm.1.bias",   p_->proj_dim, false, p_->mm1_b) ||
        !read_2d    ("mm.2.weight", p_->proj_dim, p_->proj_dim, true,  p_->mm2_w) ||
        !read_f32_1d("mm.2.bias",   p_->proj_dim, false, p_->mm2_b)) {
        close_f();
        return false;
    }

    raw_weight brk_w;
    if (!read_f32_1d("v.token_embd.img_break", p_->proj_dim, false, brk_w)) {
        close_f();
        return false;
    }
    if (brk_w.present()) {
        p_->img_break.resize(static_cast<size_t>(p_->proj_dim));
        std::memcpy(p_->img_break.data(), brk_w.data.data(), p_->img_break.size() * sizeof(float));
    }

    close_f();

    p_->threads = threads > 0 ? threads : 8;
    p_->cpus    = cpus;
    if (cpus > 0) {
        std::string note;
        fn::vision::host::request_cores(cpus, note, p_->cpu_places);
    }
    p_->enc = fng_enc_create(p_->threads);
    if (!p_->enc) {
        err = "pixtral_vision: fng_enc_create failed";
        return false;
    }
    if (cache_mb > 0) {
        p_->cache.set_capacity(static_cast<size_t>(cache_mb) * 1024ull * 1024ull);
    } else {
        p_->cache.set_capacity(0);
    }

    std::fprintf(stderr,
                 "FNFL pixtral_vision: loaded %s (%dL D=%d FFN=%d %dH ps=%d merge=%dx%d -> %d, max_edge=%d, max_tok=%d, img_break=%s, threads=%d, cache=%d MiB, 0 MiB VRAM)\n",
                 mmproj_path.c_str(), p_->n_layer, p_->n_embd, p_->n_ff, p_->n_head, p_->patch_size,
                 p_->merge_size, p_->merge_size, p_->proj_dim, p_->preproc_size, p_->max_tokens,
                 p_->img_break.empty() ? "off" : "on", p_->threads, cache_mb);
    return true;
}

bool    host_encoder::ready() const { return p_ && p_->enc != nullptr; }
int32_t host_encoder::proj_dim() const { return p_ ? p_->proj_dim : 0; }
int32_t host_encoder::patch_size() const { return p_ ? p_->patch_size : 14; }
int32_t host_encoder::merge_size() const { return p_ ? p_->merge_size : 2; }
int32_t host_encoder::preproc_image_size() const { return p_ ? p_->preproc_size : 1540; }
bool    host_encoder::has_img_break() const { return p_ && !p_->img_break.empty(); }

status host_encoder::prepare_image(const uint8_t * data, size_t n, const limits & lim, prepared_image & out) const {
    out = prepared_image{};
    rgb8 dec;
    const status st = decode(data, n, lim, dec);
    if (st != status::ok) return st;

    const int32_t ps = p_->patch_size;
    const int32_t ms = p_->merge_size;
    const size2 tgt = calc_pixtral_size(dec.w, dec.h, ps, ms, p_->preproc_size, p_->max_tokens);
    if (tgt.w <= 0 || tgt.h <= 0) return status::empty;

    rgb8 rs;
    resize_bicubic_opencv(dec, tgt, rs);

    out.src        = {dec.w, dec.h};
    out.size       = tgt;
    out.patch_size = ps;
    out.merge_size = ms;
    out.gw         = tgt.w / ps;
    out.gh         = tgt.h / ps;
    out.nx         = out.gw / ms;
    out.ny         = out.gh / ms;
    out.n_tokens   = out.nx * out.ny + (has_img_break() ? (out.ny - 1) : 0);

    const int32_t pvals = 3 * ps * ps;
    out.patches.resize(static_cast<size_t>(out.gw) * static_cast<size_t>(out.gh) * static_cast<size_t>(pvals));

    const float inv255 = 1.0f / 255.0f;
    for (int32_t py = 0; py < out.gh; ++py) {
        for (int32_t px = 0; px < out.gw; ++px) {
            float * dst = out.patches.data() + static_cast<size_t>(py * out.gw + px) * static_cast<size_t>(pvals);
            for (int32_t c = 0; c < 3; ++c) {
                const float m = p_->mean[c];
                const float inv_s = 1.0f / p_->std_[c];
                float * dc = dst + static_cast<size_t>(c * ps * ps);
                for (int32_t ky = 0; ky < ps; ++ky) {
                    const uint8_t * srow = rs.px.data() + static_cast<size_t>((py * ps + ky) * rs.w + px * ps) * 3;
                    for (int32_t kx = 0; kx < ps; ++kx) {
                        const float v = static_cast<float>(srow[kx * 3 + c]) * inv255;
                        dc[ky * ps + kx] = (v - m) * inv_s;
                    }
                }
            }
        }
    }

    out.digest     = content_digest(data, n, tgt);
    out.patch_hash = fn::runtime::hash_vision_patch_rows(out.patches.data(), out.patches.size());
    return status::ok;
}

bool host_encoder::encode(const prepared_image & img, std::shared_ptr<const std::vector<float>> & out,
                          std::string & err) {
    if (!ready()) {
        err = "pixtral_vision: encoder not loaded";
        return false;
    }
    const int32_t ps = p_->patch_size;
    const int32_t ms = p_->merge_size;
    if (img.patch_size != ps || img.merge_size != ms ||
        img.gw <= 0 || img.gh <= 0 || img.nx <= 0 || img.ny <= 0 ||
        img.gw != img.nx * ms || img.gh != img.ny * ms) {
        err = "pixtral_vision: prepared image geometry does not match loaded encoder";
        return false;
    }
    const int64_t expected_toks = static_cast<int64_t>(img.nx) * img.ny + (has_img_break() ? (img.ny - 1) : 0);
    if (img.n_tokens != expected_toks) {
        err = "pixtral_vision: prepared image token count mismatch";
        return false;
    }
    const size_t expected_patches = static_cast<size_t>(img.gw) * static_cast<size_t>(img.gh) *
                                    static_cast<size_t>(3 * ps * ps);
    if (img.patches.size() != expected_patches) {
        err = "pixtral_vision: prepared image patch buffer size mismatch";
        return false;
    }

    fn::runtime::vision_cache_key key;
    key.digest     = img.digest;
    key.patch_hash = img.patch_hash;
    key.nx         = img.nx;
    key.ny         = img.ny;

    std::lock_guard<std::mutex> lk(p_->mu);
    if (auto hit = p_->cache.find(key)) {
        out = std::move(hit);
        return true;
    }

    std::vector<float> emb;
    {
        fn::vision::host::core_scope aff(p_->cpus, p_->cpu_places);
        if (!p_->run_forward(img, emb, err)) return false;
    }

    auto sp = std::make_shared<const std::vector<float>>(std::move(emb));
    p_->cache.put(key, sp);
    out = std::move(sp);
    return true;
}

bool host_encoder::self_test(std::string & err) {
    // 1. Check resize + token cap bounds (including exact multiples and 12MP photo cap).
    const size2 s_exact = calc_pixtral_size(333, 2035, 14, 2, 1540, 0);
    if (s_exact.w != 252 || s_exact.h != 1540) {
        err = "calc_pixtral_size exact-edge mismatch: got " + std::to_string(s_exact.w) + "x" + std::to_string(s_exact.h);
        return false;
    }
    const size2 s_cap = calc_pixtral_size(4032, 3024, 14, 2, 1540, 1024);
    if ((s_cap.w % 28) != 0 || (s_cap.h % 28) != 0 || (s_cap.w / 28) * (s_cap.h / 28) > 1024) {
        err = "calc_pixtral_size token cap violated";
        return false;
    }

    // 2. Synthetic 1-layer tiny Pixtral ViT (D=16, FFN=32, 2H, HD=8, ps=2, merge=2, proj=12)
    //    on a non-square 6x4 patch grid (nx=3, ny=2 -> 3*2 + 1 = 7 output tokens), verified against FP64 scalar math.
    host_encoder he;
    auto & im = *he.p_;
    im.n_layer = 1; im.n_embd = 16; im.n_ff = 32; im.n_head = 2; im.head_dim = 8;
    im.proj_dim = 12; im.patch_size = 2; im.merge_size = 2; im.preproc_size = 64;
    im.eps = 1e-5f; im.rope_theta = 10000.0f;
    im.enc = fng_enc_create(1);
    if (!im.enc) { err = "self_test: fng_enc_create failed"; return false; }

    auto fill_f32 = [](raw_weight & w, int64_t ne0, int64_t ne1, uint32_t seed, float scale) {
        w.type = FNG_T_F32; w.ne0 = ne0; w.ne1 = ne1;
        const size_t n = static_cast<size_t>(ne0 * ne1);
        w.data.resize(n * sizeof(float));
        float * p = reinterpret_cast<float *>(w.data.data());
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            p[i] = (static_cast<float>(static_cast<int32_t>(s >> 16) - 32768) / 32768.0f) * scale;
        }
    };
    auto fill_ones = [](raw_weight & w, int64_t ne0) {
        w.type = FNG_T_F32; w.ne0 = ne0; w.ne1 = 1;
        w.data.resize(static_cast<size_t>(ne0) * sizeof(float));
        float * p = reinterpret_cast<float *>(w.data.data());
        for (int64_t i = 0; i < ne0; ++i) p[i] = 0.8f + 0.03f * static_cast<float>(i);
    };

    const int64_t pvals = 3 * 2 * 2; // 12
    fill_f32(im.patch_w, pvals, im.n_embd, 101u, 0.25f);
    fill_ones(im.pre_ln_w, im.n_embd);
    im.blocks.resize(1);
    auto & B = im.blocks[0];
    fill_ones(B.ln1_w, im.n_embd);
    fill_f32(B.q_w, im.n_embd, im.n_embd, 201u, 0.2f);
    fill_f32(B.k_w, im.n_embd, im.n_embd, 202u, 0.2f);
    fill_f32(B.v_w, im.n_embd, im.n_embd, 203u, 0.2f);
    fill_f32(B.o_w, im.n_embd, im.n_embd, 204u, 0.2f);
    fill_ones(B.ln2_w, im.n_embd);
    fill_f32(B.gate_w, im.n_embd, im.n_ff, 205u, 0.2f);
    fill_f32(B.up_w,   im.n_embd, im.n_ff, 206u, 0.2f);
    fill_f32(B.dn_w,   im.n_ff, im.n_embd, 207u, 0.2f);
    fill_ones(im.mm_input_norm_w, im.n_embd);
    fill_f32(im.mm_patch_merger_w, im.n_embd * 4, im.n_embd, 301u, 0.15f);
    fill_f32(im.mm1_w, im.n_embd, im.proj_dim, 302u, 0.2f);
    fill_f32(im.mm2_w, im.proj_dim, im.proj_dim, 303u, 0.2f);
    im.img_break.resize(static_cast<size_t>(im.proj_dim));
    for (int i = 0; i < im.proj_dim; ++i) im.img_break[static_cast<size_t>(i)] = -0.5f + 0.1f * static_cast<float>(i);

    prepared_image pi;
    pi.patch_size = 2; pi.merge_size = 2;
    pi.gw = 6; pi.gh = 4; pi.nx = 3; pi.ny = 2;
    pi.n_tokens = 3 * 2 + (2 - 1); // 7
    pi.size = {12, 8}; pi.src = {12, 8};
    pi.patches.resize(static_cast<size_t>(pi.gw * pi.gh * pvals));
    for (size_t i = 0; i < pi.patches.size(); ++i) {
        pi.patches[i] = std::sin(static_cast<float>(i) * 0.17f);
    }

    std::shared_ptr<const std::vector<float>> got;
    if (!he.encode(pi, got, err)) return false;
    if (!got || got->size() != static_cast<size_t>(pi.n_tokens * im.proj_dim)) {
        err = "self_test: wrong output size";
        return false;
    }

    // Verify [IMG_BREAK] row (row index 3 between row 0 [0..2] and row 1 [4..6]) is exact.
    for (int d = 0; d < im.proj_dim; ++d) {
        const float v = (*got)[static_cast<size_t>(3 * im.proj_dim + d)];
        if (v != im.img_break[static_cast<size_t>(d)]) {
            err = "self_test: IMG_BREAK row mismatch";
            return false;
        }
    }

    // Independent FP64 scalar reference for the entire 1-block forward + 2x2 unfold + MLP
    auto wptr = [](const raw_weight & w) -> const float * { return reinterpret_cast<const float *>(w.data.data()); };
    const int P = pi.gw * pi.gh, D = im.n_embd, FF = im.n_ff, NH = im.n_head, HD = im.head_dim, PD = im.proj_dim;
    auto matmul = [](const std::vector<double> & X, const float * W, int rows_x, int K, int N) {
        std::vector<double> Y(static_cast<size_t>(rows_x * N), 0.0);
        for (int t = 0; t < rows_x; ++t) {
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += X[static_cast<size_t>(t * K + k)] * static_cast<double>(W[static_cast<size_t>(n * K + k)]);
                Y[static_cast<size_t>(t * N + n)] = s;
            }
        }
        return Y;
    };
    auto rmsn = [&](const std::vector<double> & X, const float * w, int rows_x, int dim) {
        std::vector<double> Y(X.size());
        for (int t = 0; t < rows_x; ++t) {
            double ss = 0.0;
            for (int d = 0; d < dim; ++d) { double v = X[static_cast<size_t>(t * dim + d)]; ss += v * v; }
            double inv = 1.0 / std::sqrt(ss / dim + static_cast<double>(im.eps));
            for (int d = 0; d < dim; ++d) Y[static_cast<size_t>(t * dim + d)] = X[static_cast<size_t>(t * dim + d)] * inv * w[d];
        }
        return Y;
    };

    std::vector<double> inp(pi.patches.begin(), pi.patches.end());
    std::vector<double> x = rmsn(matmul(inp, wptr(im.patch_w), P, static_cast<int>(pvals), D), wptr(im.pre_ln_w), P, D);
    {
        auto n1 = rmsn(x, wptr(B.ln1_w), P, D);
        auto Q  = matmul(n1, wptr(B.q_w), P, D, D);
        auto K  = matmul(n1, wptr(B.k_w), P, D, D);
        auto V  = matmul(n1, wptr(B.v_w), P, D, D);
        auto rope = [&](std::vector<double> & T) {
            for (int py = 0; py < pi.gh; ++py) {
                for (int px = 0; px < pi.gw; ++px) {
                    const int p = py * pi.gw + px;
                    for (int h = 0; h < NH; ++h) {
                        double * ptr = T.data() + static_cast<size_t>(p * D + h * HD);
                        for (int i = 0; i < HD / 4; ++i) {
                            const double ah = py * std::pow(10000.0, -4.0 * i / HD);
                            const double ch = std::cos(ah), sh = std::sin(ah);
                            const double e0 = ptr[2 * i], o0 = ptr[2 * i + 1];
                            ptr[2 * i]     = e0 * ch - o0 * sh;
                            ptr[2 * i + 1] = e0 * sh + o0 * ch;
                            const double aw = px * std::pow(10000.0, -(4.0 * i + 2.0) / HD);
                            const double cw = std::cos(aw), sw = std::sin(aw);
                            const int off = HD / 2 + 2 * i;
                            const double e1 = ptr[off], o1 = ptr[off + 1];
                            ptr[off]     = e1 * cw - o1 * sw;
                            ptr[off + 1] = e1 * sw + o1 * cw;
                        }
                    }
                }
            }
        };
        rope(Q); rope(K);
        std::vector<double> attn(static_cast<size_t>(P * D), 0.0);
        const double sc = 1.0 / std::sqrt(static_cast<double>(HD));
        for (int h = 0; h < NH; ++h) {
            for (int i = 0; i < P; ++i) {
                std::vector<double> wts(static_cast<size_t>(P));
                double mx = -1e30;
                for (int j = 0; j < P; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < HD; ++d) dot += Q[static_cast<size_t>(i * D + h * HD + d)] * K[static_cast<size_t>(j * D + h * HD + d)];
                    wts[static_cast<size_t>(j)] = dot * sc;
                    if (wts[static_cast<size_t>(j)] > mx) mx = wts[static_cast<size_t>(j)];
                }
                double sm = 0.0;
                for (int j = 0; j < P; ++j) { wts[static_cast<size_t>(j)] = std::exp(wts[static_cast<size_t>(j)] - mx); sm += wts[static_cast<size_t>(j)]; }
                for (int d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (int j = 0; j < P; ++j) acc += (wts[static_cast<size_t>(j)] / sm) * V[static_cast<size_t>(j * D + h * HD + d)];
                    attn[static_cast<size_t>(i * D + h * HD + d)] = acc;
                }
            }
        }
        auto o = matmul(attn, wptr(B.o_w), P, D, D);
        for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
        auto n2 = rmsn(x, wptr(B.ln2_w), P, D);
        auto gt = matmul(n2, wptr(B.gate_w), P, D, FF);
        auto up = matmul(n2, wptr(B.up_w), P, D, FF);
        for (size_t i = 0; i < gt.size(); ++i) gt[i] = (gt[i] / (1.0 + std::exp(-gt[i]))) * up[i];
        auto dn = matmul(gt, wptr(B.dn_w), P, FF, D);
        for (size_t i = 0; i < x.size(); ++i) x[i] += dn[i];
    }
    x = rmsn(x, wptr(im.mm_input_norm_w), P, D);
    // Explicit 2x2 unfold in PyTorch CHW order: c * 4 + ky * 2 + kx
    const int nm = pi.nx * pi.ny;
    std::vector<double> unf(static_cast<size_t>(nm * 4 * D), 0.0);
    for (int my = 0; my < pi.ny; ++my) {
        for (int mx = 0; mx < pi.nx; ++mx) {
            const int m = my * pi.nx + mx;
            for (int c = 0; c < D; ++c) {
                for (int ky = 0; ky < 2; ++ky) {
                    for (int kx = 0; kx < 2; ++kx) {
                        const int p = (my * 2 + ky) * pi.gw + (mx * 2 + kx);
                        unf[static_cast<size_t>(m * 4 * D + c * 4 + ky * 2 + kx)] = x[static_cast<size_t>(p * D + c)];
                    }
                }
            }
        }
    }
    auto mrg = matmul(unf, wptr(im.mm_patch_merger_w), nm, 4 * D, D);
    auto h1  = matmul(mrg, wptr(im.mm1_w), nm, D, PD);
    constexpr double k_s2pi = 0.7978845608028654;
    for (double & v : h1) v = 0.5 * v * (1.0 + std::tanh(k_s2pi * (v + 0.044715 * v * v * v)));
    auto ref = matmul(h1, wptr(im.mm2_w), nm, PD, PD);

    double max_abs = 0.0;
    for (int my = 0; my < pi.ny; ++my) {
        for (int mx = 0; mx < pi.nx; ++mx) {
            const int src_row = my * pi.nx + mx;
            const int got_row = my * (pi.nx + 1) + mx;
            for (int d = 0; d < PD; ++d) {
                const double g = static_cast<double>((*got)[static_cast<size_t>(got_row * PD + d)]);
                const double r = ref[static_cast<size_t>(src_row * PD + d)];
                if (!std::isfinite(g)) { err = "self_test: non-finite output"; return false; }
                max_abs = std::max(max_abs, std::fabs(g - r));
            }
        }
    }
    if (max_abs > 1e-4) {
        err = "self_test: scalar reference mismatch max_abs=" + std::to_string(max_abs);
        return false;
    }

    // 3. Reject mismatched prepared_image geometry cleanly.
    prepared_image bad = pi;
    bad.patch_size = 14;
    std::string dummy_err;
    if (he.encode(bad, got, dummy_err)) {
        err = "self_test: failed to reject mismatched prepared_image geometry";
        return false;
    }
    return true;
}

} // namespace fn::vision::pixtral
