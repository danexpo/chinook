// CPU unit tests for fn/borrowed/lora_merge.{h,cpp}:
// GGUF v3 LoRA parsing, error refusals, (alpha / r) * scale math, 2D / 3D / token_embd orientation,
// multi-adapter stacking, split_target_rows, quantize-merge-requantize accuracy, and slice bitwise identity.

#include "fn/borrowed/lora_merge.h"

#include "ggml.h"
#include "gguf.h"

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_fail;                                                                              \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

// Deterministic pseudo-random float in [-1, 1]
float det_val(uint64_t seed) {
    uint64_t x = seed * 0x9e3779b97f4a7c15ull + 0xbf58476d1ce4e5b9ull;
    x          = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x          = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x          = x ^ (x >> 31);
    return (static_cast<float>(x & 0xffffffu) / static_cast<float>(0x800000u)) - 1.0f;
}

struct synth_tensor {
    std::string          name;
    ggml_type            type  = GGML_TYPE_F32;
    int64_t              ne[4] = {1, 1, 1, 1};
    std::vector<uint8_t> bytes;
};

synth_tensor make_tensor(const std::string & name, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2,
                         const std::vector<float> & vals) {
    synth_tensor st;
    st.name  = name;
    st.type  = type;
    st.ne[0] = ne0;
    st.ne[1] = ne1;
    st.ne[2] = ne2;
    st.ne[3] = 1;
    const size_t nrows = static_cast<size_t>(ne1) * static_cast<size_t>(ne2);
    const size_t rb    = ggml_row_size(type, ne0);
    st.bytes.resize(nrows * rb);
    ggml_quantize_chunk(type, vals.data(), st.bytes.data(), 0, static_cast<int64_t>(nrows), ne0, nullptr);
    return st;
}

bool write_gguf(const std::string &               path,
                const std::string &               general_type,
                const std::string &               adapter_type,
                const std::string &               arch,
                bool                              set_alpha,
                float                             alpha,
                bool                              set_alora,
                const std::vector<synth_tensor> & tensors) {
    gguf_context * ctx = gguf_init_empty();
    if (!ctx) return false;
    if (!general_type.empty()) gguf_set_val_str(ctx, "general.type", general_type.c_str());
    if (!adapter_type.empty()) gguf_set_val_str(ctx, "adapter.type", adapter_type.c_str());
    if (!arch.empty()) gguf_set_val_str(ctx, "general.architecture", arch.c_str());
    if (set_alpha) gguf_set_val_f32(ctx, "adapter.lora.alpha", alpha);
    if (set_alora) {
        const uint32_t toks[2] = {1, 2};
        gguf_set_arr_data(ctx, "adapter.alora.invocation_tokens", GGUF_TYPE_UINT32, toks, 2);
    }

    ggml_init_params gp = {};
    gp.mem_size         = ggml_tensor_overhead() * (tensors.size() + 4) + 1024;
    gp.no_alloc         = true;
    ggml_context * gctx = ggml_init(gp);
    if (!gctx) {
        gguf_free(ctx);
        return false;
    }
    for (const auto & st : tensors) {
        int nd = 1;
        if (st.ne[2] > 1) nd = 3;
        else if (st.ne[1] > 1) nd = 2;
        ggml_tensor * t = ggml_new_tensor(gctx, st.type, nd, st.ne);
        ggml_set_name(t, st.name.c_str());
        gguf_add_tensor(ctx, t);
    }

    const size_t         meta_sz = gguf_get_meta_size(ctx);
    std::vector<uint8_t> meta(meta_sz);
    gguf_get_meta_data(ctx, meta.data());

    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char *>(meta.data()), static_cast<std::streamsize>(meta.size()));
    const size_t align = gguf_get_alignment(ctx);
    for (const auto & st : tensors) {
        ofs.write(reinterpret_cast<const char *>(st.bytes.data()), static_cast<std::streamsize>(st.bytes.size()));
        const size_t pad = (align - (st.bytes.size() % align)) % align;
        if (pad > 0) {
            std::vector<char> zeros(pad, 0);
            ofs.write(zeros.data(), static_cast<std::streamsize>(pad));
        }
    }
    ofs.close();
    ggml_free(gctx);
    gguf_free(ctx);
    return ofs.good();
}

std::vector<float> decode_f32(ggml_type type, const uint8_t * data, int64_t nel) {
    std::vector<float> out(static_cast<size_t>(nel));
    if (type == GGML_TYPE_F32) {
        std::memcpy(out.data(), data, static_cast<size_t>(nel) * sizeof(float));
    } else {
        ggml_get_type_traits(type)->to_float(data, out.data(), nel);
    }
    return out;
}

bool test_refusals(const std::string & tmpdir) {
    const int64_t in = 256, out = 64, r = 4;
    std::vector<float> fa(static_cast<size_t>(in * r), 0.1f);
    std::vector<float> fb(static_cast<size_t>(r * out), 0.2f);
    const auto ta = make_tensor("blk.0.attn_q.weight.lora_a", GGML_TYPE_F16, in, r, 1, fa);
    const auto tb = make_tensor("blk.0.attn_q.weight.lora_b", GGML_TYPE_F16, r, out, 1, fb);

    std::string err;
    fnfl_lora_set ls;

    // 1. Missing file
    CHECK(!ls.open({{tmpdir + "/does_not_exist.gguf", 1.0f}}, "qwen35", err), "missing file must fail");

    // 2. Wrong general.type
    const std::string p_bad_gt = tmpdir + "/bad_gt.gguf";
    CHECK(write_gguf(p_bad_gt, "model", "lora", "qwen35", true, 8.0f, false, {ta, tb}), "write bad_gt");
    CHECK(!ls.open({{p_bad_gt, 1.0f}}, "qwen35", err), "wrong general.type must fail");

    // 3. Wrong adapter.type
    const std::string p_bad_at = tmpdir + "/bad_at.gguf";
    CHECK(write_gguf(p_bad_at, "adapter", "control", "qwen35", true, 8.0f, false, {ta, tb}), "write bad_at");
    CHECK(!ls.open({{p_bad_at, 1.0f}}, "qwen35", err), "wrong adapter.type must fail");

    // 4. Architecture mismatch
    const std::string p_bad_arch = tmpdir + "/bad_arch.gguf";
    CHECK(write_gguf(p_bad_arch, "adapter", "lora", "llama", true, 8.0f, false, {ta, tb}), "write bad_arch");
    CHECK(!ls.open({{p_bad_arch, 1.0f}}, "qwen35", err), "arch mismatch must fail");

    // 5. aLoRA rejected
    const std::string p_alora = tmpdir + "/alora.gguf";
    CHECK(write_gguf(p_alora, "adapter", "lora", "qwen35", true, 8.0f, true, {ta, tb}), "write alora");
    CHECK(!ls.open({{p_alora, 1.0f}}, "qwen35", err), "alora must fail");

    // 6. Unexpected tensor suffix
    const std::string p_bad_sfx = tmpdir + "/bad_sfx.gguf";
    const auto tsfx = make_tensor("blk.0.attn_norm.weight", GGML_TYPE_F32, 256, 1, 1, std::vector<float>(256, 1.0f));
    CHECK(write_gguf(p_bad_sfx, "adapter", "lora", "qwen35", true, 8.0f, false, {ta, tb, tsfx}), "write bad_sfx");
    CHECK(!ls.open({{p_bad_sfx, 1.0f}}, "qwen35", err), "unexpected suffix must fail");

    // 7. Missing lora_b
    const std::string p_unpaired = tmpdir + "/unpaired.gguf";
    CHECK(write_gguf(p_unpaired, "adapter", "lora", "qwen35", true, 8.0f, false, {ta}), "write unpaired");
    CHECK(!ls.open({{p_unpaired, 1.0f}}, "qwen35", err), "missing lora_b must fail");

    // 8. Quantized LoRA tensor rejected
    const std::string p_q = tmpdir + "/quant_lora.gguf";
    const auto ta_q8 = make_tensor("blk.0.attn_q.weight.lora_a", GGML_TYPE_Q8_0, in, r, 1, fa);
    CHECK(write_gguf(p_q, "adapter", "lora", "qwen35", true, 8.0f, false, {ta_q8, tb}), "write quant_lora");
    CHECK(!ls.open({{p_q, 1.0f}}, "qwen35", err), "quantized lora_a must fail");

    // 9. Rank mismatch
    const std::string p_rmis = tmpdir + "/rank_mis.gguf";
    const auto tb8 = make_tensor("blk.0.attn_q.weight.lora_b", GGML_TYPE_F16, 8, out, 1, std::vector<float>(8 * out, 0.1f));
    CHECK(write_gguf(p_rmis, "adapter", "lora", "qwen35", true, 8.0f, false, {ta, tb8}), "write rank_mis");
    CHECK(!ls.open({{p_rmis, 1.0f}}, "qwen35", err), "rank mismatch must fail");

    // 10. Valid adapter: verify unconsumed target fails loud, and base shape mismatch fails loud
    const std::string p_ok = tmpdir + "/ok_refusal.gguf";
    CHECK(write_gguf(p_ok, "adapter", "lora", "qwen35", true, 8.0f, false, {ta, tb}), "write ok_refusal");
    CHECK(ls.open({{p_ok, 1.0f}}, "qwen35", err), "valid adapter open");
    CHECK(!ls.verify_all_consumed(err), "unconsumed tensor must fail verify_all_consumed");
    CHECK(err.find("blk.0.attn_q.weight") != std::string::npos, "error should name unconsumed tensor");
    CHECK(!ls.validate_tensor("blk.0.attn_q.weight", "F32", "F32", in * 2, out, 1, err), "shape mismatch must fail");
    CHECK(fnfl_lora_set::dst_format_requires_imatrix("IQ2_XXS"), "IQ2_XXS requires imatrix");
    CHECK(!fnfl_lora_set::dst_format_requires_imatrix("Q5_K"), "Q5_K does not require imatrix");
    CHECK(!ls.validate_tensor("blk.0.attn_q.weight", "Q8_0", "IQ2_XXS", in, out, 1, err), "IQ2_XXS dst must fail");

    ++g_pass;
    return true;
}

bool test_2d_math_and_stacking(const std::string & tmpdir) {
    const int64_t in = 256, out = 96; // intentionally asymmetric
    std::vector<float> base_w(static_cast<size_t>(in * out));
    for (size_t i = 0; i < base_w.size(); ++i) base_w[i] = 0.25f * det_val(1000 + i);

    // Adapter 1: r=4, alpha=16, user_scale=0.5 -> eff_scale = 2.0, targets t1 and t2
    const int64_t r1 = 4;
    std::vector<float> a1(static_cast<size_t>(in * r1)), b1(static_cast<size_t>(r1 * out));
    for (size_t i = 0; i < a1.size(); ++i) a1[i] = 0.3f * det_val(2000 + i);
    for (size_t i = 0; i < b1.size(); ++i) b1[i] = 0.3f * det_val(3000 + i);

    // Adapter 2: r=6, alpha absent (0), user_scale=0.75 -> eff_scale = 0.75, targets t2 only (tests disjoint/overlap)
    const int64_t r2 = 6;
    std::vector<float> a2(static_cast<size_t>(in * r2)), b2(static_cast<size_t>(r2 * out));
    for (size_t i = 0; i < a2.size(); ++i) a2[i] = 0.2f * det_val(4000 + i);
    for (size_t i = 0; i < b2.size(); ++i) b2[i] = 0.2f * det_val(5000 + i);

    const std::string p1 = tmpdir + "/stack1.gguf";
    const std::string p2 = tmpdir + "/stack2.gguf";
    CHECK(write_gguf(p1, "adapter", "lora", "qwen35", true, 16.0f, false, {
        make_tensor("blk.0.t1.weight.lora_a", GGML_TYPE_F32, in, r1, 1, a1),
        make_tensor("blk.0.t1.weight.lora_b", GGML_TYPE_F32, r1, out, 1, b1),
        make_tensor("blk.0.t2.weight.lora_a", GGML_TYPE_F32, in, r1, 1, a1),
        make_tensor("blk.0.t2.weight.lora_b", GGML_TYPE_F32, r1, out, 1, b1),
    }), "write stack1");
    CHECK(write_gguf(p2, "adapter", "lora", "qwen35", false, 0.0f, false, {
        make_tensor("blk.0.t2.weight.lora_a", GGML_TYPE_F32, in, r2, 1, a2),
        make_tensor("blk.0.t2.weight.lora_b", GGML_TYPE_F32, r2, out, 1, b2),
    }), "write stack2");

    std::string err;
    fnfl_lora_set ls;
    CHECK(ls.open({{p1, 0.5f}, {p2, 0.75f}}, "qwen35", err), err.c_str());

    std::vector<uint8_t> out1, out2;
    CHECK(ls.merge_tensor("blk.0.t1.weight", reinterpret_cast<const uint8_t *>(base_w.data()), "F32", "F32",
                          in, out, 1, out1, err), err.c_str());
    CHECK(ls.merge_tensor("blk.0.t2.weight", reinterpret_cast<const uint8_t *>(base_w.data()), "F32", "F32",
                          in, out, 1, out2, err), err.c_str());
    CHECK(ls.verify_all_consumed(err), err.c_str());

    const auto got1 = decode_f32(GGML_TYPE_F32, out1.data(), in * out);
    const auto got2 = decode_f32(GGML_TYPE_F32, out2.data(), in * out);

    double max_err1 = 0.0, max_err2 = 0.0;
    for (int64_t row = 0; row < out; ++row) {
        for (int64_t col = 0; col < in; ++col) {
            double d1 = 0.0;
            for (int64_t k = 0; k < r1; ++k) {
                d1 += static_cast<double>(b1[static_cast<size_t>(row * r1 + k)]) *
                      static_cast<double>(a1[static_cast<size_t>(k * in + col)]);
            }
            double d2 = 0.0;
            for (int64_t k = 0; k < r2; ++k) {
                d2 += static_cast<double>(b2[static_cast<size_t>(row * r2 + k)]) *
                      static_cast<double>(a2[static_cast<size_t>(k * in + col)]);
            }
            const size_t idx  = static_cast<size_t>(row * in + col);
            const double ref1 = static_cast<double>(base_w[idx]) + 2.0 * d1;
            const double ref2 = static_cast<double>(base_w[idx]) + 2.0 * d1 + 0.75 * d2;
            max_err1 = std::max(max_err1, std::fabs(got1[idx] - ref1));
            max_err2 = std::max(max_err2, std::fabs(got2[idx] - ref2));
        }
    }
    CHECK(max_err1 < 1e-5, "t1 F32 merge error too high");
    CHECK(max_err2 < 1e-5, "t2 stacked F32 merge error too high");

    ++g_pass;
    return true;
}

bool test_3d_experts_and_token_embd(const std::string & tmpdir) {
    // 3D expert tensor [in=256, out=32, n_exp=6], rank=4
    const int64_t in = 256, out = 32, n_exp = 6, r = 4;
    std::vector<float> base3(static_cast<size_t>(in * out * n_exp));
    std::vector<float> a3(static_cast<size_t>(in * r * n_exp));
    std::vector<float> b3(static_cast<size_t>(r * out * n_exp));
    for (size_t i = 0; i < base3.size(); ++i) base3[i] = 0.2f * det_val(10000 + i);
    for (size_t i = 0; i < a3.size(); ++i) a3[i] = 0.25f * det_val(20000 + i);
    for (size_t i = 0; i < b3.size(); ++i) b3[i] = 0.25f * det_val(30000 + i);

    // token_embd.weight [n_embd=256, n_vocab=48], lora_a [r=4, n_vocab=48], lora_b [r=4, n_embd=256]
    const int64_t n_embd = 256, n_vocab = 48;
    std::vector<float> base_e(static_cast<size_t>(n_embd * n_vocab));
    std::vector<float> ae(static_cast<size_t>(r * n_vocab));
    std::vector<float> be(static_cast<size_t>(r * n_embd));
    for (size_t i = 0; i < base_e.size(); ++i) base_e[i] = 0.2f * det_val(40000 + i);
    for (size_t i = 0; i < ae.size(); ++i) ae[i] = 0.3f * det_val(50000 + i);
    for (size_t i = 0; i < be.size(); ++i) be[i] = 0.3f * det_val(60000 + i);

    const std::string p = tmpdir + "/exp_embd.gguf";
    CHECK(write_gguf(p, "adapter", "lora", "qwen4exp", true, 8.0f, false, {
        make_tensor("blk.0.ffn_gate_exps.weight.lora_a", GGML_TYPE_F32, in, r, n_exp, a3),
        make_tensor("blk.0.ffn_gate_exps.weight.lora_b", GGML_TYPE_F32, r, out, n_exp, b3),
        make_tensor("token_embd.weight.lora_a", GGML_TYPE_F32, r, n_vocab, 1, ae),
        make_tensor("token_embd.weight.lora_b", GGML_TYPE_F32, r, n_embd, 1, be),
    }), "write exp_embd");

    std::string err;
    fnfl_lora_set ls;
    CHECK(ls.open({{p, 1.0f}}, "qwen4exp", err), err.c_str());

    std::vector<uint8_t> out3, oute;
    CHECK(ls.merge_tensor("blk.0.ffn_gate_exps.weight", reinterpret_cast<const uint8_t *>(base3.data()), "F32", "F32",
                          in, out, n_exp, out3, err), err.c_str());
    CHECK(ls.merge_tensor("token_embd.weight", reinterpret_cast<const uint8_t *>(base_e.data()), "F32", "F32",
                          n_embd, n_vocab, 1, oute, err), err.c_str());
    CHECK(ls.verify_all_consumed(err), err.c_str());

    const auto got3 = decode_f32(GGML_TYPE_F32, out3.data(), in * out * n_exp);
    const auto gote = decode_f32(GGML_TYPE_F32, oute.data(), n_embd * n_vocab);
    const double eff = 8.0 / static_cast<double>(r);

    double max_err3 = 0.0;
    for (int64_t e = 0; e < n_exp; ++e) {
        for (int64_t row = 0; row < out; ++row) {
            for (int64_t col = 0; col < in; ++col) {
                double d = 0.0;
                for (int64_t k = 0; k < r; ++k) {
                    d += static_cast<double>(b3[static_cast<size_t>((e * out + row) * r + k)]) *
                         static_cast<double>(a3[static_cast<size_t>((e * r + k) * in + col)]);
                }
                const size_t idx = static_cast<size_t>((e * out + row) * in + col);
                max_err3 = std::max(max_err3, std::fabs(got3[idx] - (base3[idx] + eff * d)));
            }
        }
    }
    CHECK(max_err3 < 1e-5, "3D expert merge error too high");

    double max_erre = 0.0;
    for (int64_t tok = 0; tok < n_vocab; ++tok) {
        for (int64_t emb = 0; emb < n_embd; ++emb) {
            double d = 0.0;
            for (int64_t k = 0; k < r; ++k) {
                d += static_cast<double>(ae[static_cast<size_t>(tok * r + k)]) *
                     static_cast<double>(be[static_cast<size_t>(emb * r + k)]);
            }
            const size_t idx = static_cast<size_t>(tok * n_embd + emb);
            max_erre = std::max(max_erre, std::fabs(gote[idx] - (base_e[idx] + eff * d)));
        }
    }
    CHECK(max_erre < 1e-5, "token_embd merge error too high");

    ++g_pass;
    return true;
}

bool test_split_rows_and_quant_formats_and_slice_identity(const std::string & tmpdir) {
    const int64_t in = 512, out_a = 64, out_b = 32, out = out_a + out_b, r = 8;
    std::vector<float> base_f32(static_cast<size_t>(in * out));
    std::vector<float> a_f32(static_cast<size_t>(in * r));
    std::vector<float> b_f32(static_cast<size_t>(r * out));
    for (size_t i = 0; i < base_f32.size(); ++i) base_f32[i] = 0.4f * det_val(70000 + i);
    for (size_t i = 0; i < a_f32.size(); ++i) a_f32[i] = 0.25f * det_val(80000 + i);
    for (size_t i = 0; i < b_f32.size(); ++i) b_f32[i] = 0.25f * det_val(90000 + i);

    // Reference F32 merged tensor (alpha=16, r=8, scale=1.0 -> eff_scale = 2.0)
    const double eff = 2.0;
    std::vector<float> ref_f32(static_cast<size_t>(in * out));
    for (int64_t row = 0; row < out; ++row) {
        for (int64_t col = 0; col < in; ++col) {
            double d = 0.0;
            for (int64_t k = 0; k < r; ++k) {
                d += static_cast<double>(b_f32[static_cast<size_t>(row * r + k)]) *
                     static_cast<double>(a_f32[static_cast<size_t>(k * in + col)]);
            }
            const size_t idx = static_cast<size_t>(row * in + col);
            ref_f32[idx]     = static_cast<float>(static_cast<double>(base_f32[idx]) + eff * d);
        }
    }

    const std::string p = tmpdir + "/quant_test.gguf";
    CHECK(write_gguf(p, "adapter", "lora", "qwen4exp", true, 16.0f, false, {
        make_tensor("blk.0.attn_qkv_gate.weight.lora_a", GGML_TYPE_F16, in, r, 1, a_f32),
        make_tensor("blk.0.attn_qkv_gate.weight.lora_b", GGML_TYPE_F16, r, out, 1, b_f32),
    }), "write quant_test");

    // 1. Test split_target_rows against unsplit merge
    {
        std::string err;
        fnfl_lora_set ls_full, ls_split;
        CHECK(ls_full.open({{p, 1.0f}}, "qwen4exp", err), err.c_str());
        CHECK(ls_split.open({{p, 1.0f}}, "qwen4exp", err), err.c_str());
        CHECK(ls_split.split_target_rows("blk.0.attn_qkv_gate.weight", "blk.0.attn_qkv.weight", out_a,
                                         "blk.0.attn_gate.weight", out_b, err), err.c_str());

        std::vector<uint8_t> m_full, m_a, m_b;
        CHECK(ls_full.merge_tensor("blk.0.attn_qkv_gate.weight", reinterpret_cast<const uint8_t *>(base_f32.data()),
                                   "F32", "F32", in, out, 1, m_full, err), err.c_str());
        CHECK(ls_split.merge_tensor("blk.0.attn_qkv.weight", reinterpret_cast<const uint8_t *>(base_f32.data()),
                                    "F32", "F32", in, out_a, 1, m_a, err), err.c_str());
        CHECK(ls_split.merge_tensor("blk.0.attn_gate.weight",
                                    reinterpret_cast<const uint8_t *>(base_f32.data() + out_a * in),
                                    "F32", "F32", in, out_b, 1, m_b, err), err.c_str());
        CHECK(ls_split.verify_all_consumed(err), err.c_str());
        CHECK(std::memcmp(m_full.data(), m_a.data(), m_a.size()) == 0, "split A must match full rows [0, out_a)");
        CHECK(std::memcmp(m_full.data() + m_a.size(), m_b.data(), m_b.size()) == 0,
              "split B must match full rows [out_a, out)");
    }

    // 2. Test quantize -> dequantize -> merge -> requantize across all deployed formats + cross-format conversion
    struct fmt_case {
        ggml_type    src;
        ggml_type    dst;
        const char * sname;
        const char * dname;
        double       max_rmse;
    };
    const fmt_case cases[] = {
        {GGML_TYPE_F32,    GGML_TYPE_F32,    "F32",    "F32",    0.002},
        {GGML_TYPE_F16,    GGML_TYPE_F16,    "F16",    "F16",    0.002},
        {GGML_TYPE_BF16,   GGML_TYPE_BF16,   "BF16",   "BF16",   0.005},
        {GGML_TYPE_F32,    GGML_TYPE_BF16,   "F32",    "BF16",   0.005},
        {GGML_TYPE_Q8_0,   GGML_TYPE_Q8_0,   "Q8_0",   "Q8_0",   0.005},
        {GGML_TYPE_Q6_K,   GGML_TYPE_Q6_K,   "Q6_K",   "Q6_K",   0.015},
        {GGML_TYPE_Q5_K,   GGML_TYPE_Q5_K,   "Q5_K",   "Q5_K",   0.025},
        {GGML_TYPE_Q4_K,   GGML_TYPE_Q4_K,   "Q4_K",   "Q4_K",   0.045},
        {GGML_TYPE_Q4_K,   GGML_TYPE_Q8_0,   "Q4_K",   "Q8_0",   0.035},
        {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS, "IQ4_XS", "IQ4_XS", 0.055},
        {GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, "IQ4_NL", "IQ4_NL", 0.055},
    };

    for (const auto & fc : cases) {
        const auto base_q = make_tensor("base", fc.src, in, out, 1, base_f32);
        std::string err;
        fnfl_lora_set ls;
        CHECK(ls.open({{p, 1.0f}}, "qwen4exp", err), err.c_str());

        std::vector<uint8_t> merged_q;
        CHECK(ls.merge_tensor("blk.0.attn_qkv_gate.weight", base_q.bytes.data(), fc.sname, fc.dname,
                              in, out, 1, merged_q, err), err.c_str());
        const auto got = decode_f32(fc.dst, merged_q.data(), in * out);

        double sse = 0.0, sse_unmerged = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double e  = static_cast<double>(got[i]) - static_cast<double>(ref_f32[i]);
            const double eu = static_cast<double>(base_f32[i]) - static_cast<double>(ref_f32[i]);
            sse += e * e;
            sse_unmerged += eu * eu;
        }
        const double rmse          = std::sqrt(sse / static_cast<double>(got.size()));
        const double rmse_unmerged = std::sqrt(sse_unmerged / static_cast<double>(got.size()));
        if (rmse > fc.max_rmse || rmse >= rmse_unmerged * 0.25) {
            std::fprintf(stderr, "FAIL: %s -> %s rmse=%.6f (limit=%.6f, unmerged=%.6f)\n",
                         fc.sname, fc.dname, rmse, fc.max_rmse, rmse_unmerged);
            ++g_fail;
            return false;
        }

        // 3. Slice merge bitwise identity vs full merge + slice (multi-range rows & block-aligned cols)
        const std::vector<std::pair<int32_t, int32_t>> r_ranges = {{4, 12}, {40, 20}};
        const std::vector<std::pair<int32_t, int32_t>> c_ranges = {{256, 256}};
        const int64_t slice_rows = 32;
        const size_t  full_rb    = ggml_row_size(fc.dst, in);
        const size_t  slice_rb   = ggml_row_size(fc.dst, 256);
        const size_t  col_boff   = ggml_row_size(fc.dst, 256);

        std::vector<uint8_t> slice_got(static_cast<size_t>(slice_rows) * slice_rb);
        CHECK(ls.merge_2d_slice("blk.0.attn_qkv_gate.weight", base_q.bytes.data(), fc.sname, fc.dname,
                                in, out, r_ranges, c_ranges, slice_got.data(), slice_got.size(), err),
              err.c_str());

        std::vector<uint8_t> slice_ref(static_cast<size_t>(slice_rows) * slice_rb);
        int64_t dr = 0;
        for (auto [r0, rn] : r_ranges) {
            for (int32_t i = 0; i < rn; ++i, ++dr) {
                std::memcpy(slice_ref.data() + static_cast<size_t>(dr) * slice_rb,
                            merged_q.data() + static_cast<size_t>(r0 + i) * full_rb + col_boff, slice_rb);
            }
        }
        if (std::memcmp(slice_got.data(), slice_ref.data(), slice_ref.size()) != 0) {
            std::fprintf(stderr, "FAIL: %s -> %s slice merge not bitwise identical to full merge\n",
                         fc.sname, fc.dname);
            ++g_fail;
            return false;
        }
    }

    ++g_pass;
    return true;
}

bool test_hardening_and_tok_embd_slice(const std::string & tmpdir) {
    const int64_t n_embd  = 64;
    const int64_t n_vocab = 24;
    const int64_t rank    = 4;
    const float   alpha   = 8.0f;

    std::vector<float> a_f(static_cast<size_t>(rank * n_vocab));
    std::vector<float> b_f(static_cast<size_t>(rank * n_embd));
    std::vector<float> w_f(static_cast<size_t>(n_embd * n_vocab));
    for (size_t i = 0; i < a_f.size(); ++i) a_f[i] = 0.25f * det_val(4100 + i);
    for (size_t i = 0; i < b_f.size(); ++i) b_f[i] = 0.25f * det_val(4300 + i);
    for (size_t i = 0; i < w_f.size(); ++i) w_f[i] = 0.40f * det_val(4700 + i);

    const std::string p = tmpdir + "/tok_slice.gguf";
    CHECK(write_gguf(p, "adapter", "lora", "qwen35", true, alpha, false, {
        make_tensor("token_embd.weight.lora_a", GGML_TYPE_F16, rank, n_vocab, 1, a_f),
        make_tensor("token_embd.weight.lora_b", GGML_TYPE_F16, rank, n_embd, 1, b_f),
    }), "write tok_slice.gguf");

    // 1. Non-finite user scale rejected
    {
        std::string err;
        fnfl_lora_set ls;
        CHECK(!ls.open({{p, std::numeric_limits<float>::quiet_NaN()}}, "qwen35", err), "expected NaN scale refusal");
        CHECK(!ls.open({{p, std::numeric_limits<float>::infinity()}}, "qwen35", err), "expected Inf scale refusal");
    }

    // 2. target_names(), bad split_target_rows, and empty slice ranges rejected
    std::string err;
    fnfl_lora_set ls;
    CHECK(ls.open({{p, 1.0f}}, "qwen35", err), err.c_str());
    const auto tnames = ls.target_names();
    CHECK(tnames.size() == 1 && tnames[0] == "token_embd.weight", "unexpected target_names()");
    CHECK(!ls.split_target_rows("token_embd.weight", "a", 0, "b", n_vocab, err), "expected non-positive split refusal");
    CHECK(ls.has_target("token_embd.weight"), "failed split_target_rows should not erase target");

    const auto base_q = make_tensor("tok", GGML_TYPE_Q8_0, n_embd, n_vocab, 1, w_f);
    std::vector<uint8_t> dummy(64);
    CHECK(!ls.merge_2d_slice("token_embd.weight", base_q.bytes.data(), "Q8_0", "Q8_0", n_embd, n_vocab,
                             {}, {{0, 32}}, dummy.data(), dummy.size(), err),
          "expected empty row_ranges refusal");
    CHECK(!ls.merge_2d_slice("token_embd.weight", base_q.bytes.data(), "Q8_0", "Q8_0", n_embd, n_vocab,
                             {{0, 4}}, {}, dummy.data(), dummy.size(), err),
          "expected empty col_ranges refusal");

    // 3. token_embd.weight merge_2d_slice bitwise identical to full merge_tensor + slice
    std::vector<uint8_t> full_q;
    CHECK(ls.merge_tensor("token_embd.weight", base_q.bytes.data(), "Q8_0", "Q8_0",
                          n_embd, n_vocab, 1, full_q, err), err.c_str());

    const std::vector<std::pair<int32_t, int32_t>> r_ranges = {{2, 5}, {14, 6}};
    const std::vector<std::pair<int32_t, int32_t>> c_ranges = {{32, 32}};
    const int64_t slice_rows = 11;
    const size_t  full_rb    = ggml_row_size(GGML_TYPE_Q8_0, n_embd);
    const size_t  slice_rb   = ggml_row_size(GGML_TYPE_Q8_0, 32);
    const size_t  col_boff   = ggml_row_size(GGML_TYPE_Q8_0, 32);

    std::vector<uint8_t> slice_got(static_cast<size_t>(slice_rows) * slice_rb);
    CHECK(ls.merge_2d_slice("token_embd.weight", base_q.bytes.data(), "Q8_0", "Q8_0", n_embd, n_vocab,
                            r_ranges, c_ranges, slice_got.data(), slice_got.size(), err),
          err.c_str());

    std::vector<uint8_t> slice_ref(static_cast<size_t>(slice_rows) * slice_rb);
    int64_t dr = 0;
    for (auto [r0, rn] : r_ranges) {
        for (int32_t i = 0; i < rn; ++i, ++dr) {
            std::memcpy(slice_ref.data() + static_cast<size_t>(dr) * slice_rb,
                        full_q.data() + static_cast<size_t>(r0 + i) * full_rb + col_boff, slice_rb);
        }
    }
    CHECK(std::memcmp(slice_got.data(), slice_ref.data(), slice_ref.size()) == 0,
          "token_embd slice merge not bitwise identical to full merge");

    ++g_pass;
    return true;
}

} // namespace

int main() {
    char tmpl[] = "/tmp/fnfl-lora-test-XXXXXX";
    char * dir  = mkdtemp(tmpl);
    if (dir == nullptr) {
        std::fprintf(stderr, "FAIL: mkdtemp failed\n");
        return 1;
    }
    const std::string tmpdir(dir);

    test_refusals(tmpdir);
    test_2d_math_and_stacking(tmpdir);
    test_3d_experts_and_token_embd(tmpdir);
    test_split_rows_and_quant_formats_and_slice_identity(tmpdir);
    test_hardening_and_tok_embd_slice(tmpdir);

    std::error_code ec;
    std::filesystem::remove_all(tmpdir, ec);

    std::printf("fnfl-lora-test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
