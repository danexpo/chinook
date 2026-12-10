// Host side of the Inkling 2 DSpark drafter (inkling2_dspark.h): GGUF parsing and validation ("dflash" DSpark exports
// and verbatim "inkling2-mtp" files), the upload, the context ingestion, the block forward and the Markov chain.
// The kernels are inkling2_dspark.cu (fn::inkling2::dspark_kern).

#include "fn/inkling2/inkling2_dspark.h"
#include "fn/borrowed/gguf_tensors.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace fn::inkling2 {
namespace {

namespace dk = dspark_kern;

constexpr int32_t k_ring_margin = 128; // sliding layers: ring cells = W + this
constexpr int32_t k_frnn_ring   = 32;  // f_rnn rows kept (positions)
constexpr int32_t k_fold_rows   = 16384;
constexpr size_t  k_max_fwd_graphs = 32; // forward_block graphs kept (split buckets); beyond: eager

// FNFL_INK_DSPARK_GRAPHS (else FNFL_INK_GRAPHS) = 0 turns the drafter's graphs off
bool env_graphs() {
    if (const char * e = std::getenv("FNFL_INK_DSPARK_GRAPHS")) {
        return std::atoi(e) != 0;
    }
    if (const char * e = std::getenv("FNFL_INK_GRAPHS")) {
        return std::atoi(e) != 0;
    }
    return true;
}

// captures body() on st into exec; false (nothing run, stream left uncapturing): capture or instantiation failed
template <class Body> bool capture_graph(cudaStream_t st, Body && body, cudaGraphExec_t & exec) {
    exec = nullptr;
    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool        ok = body();
    cudaGraph_t       g  = nullptr;
    const cudaError_t e  = cudaStreamEndCapture(st, &g);
    if (!ok || e != cudaSuccess || !g) {
        if (g) {
            (void) cudaGraphDestroy(g);
        }
        (void) cudaGetLastError();
        return false;
    }
    const cudaError_t ei = cudaGraphInstantiate(&exec, g, 0);
    (void) cudaGraphDestroy(g);
    if (ei != cudaSuccess || !exec) {
        exec = nullptr;
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

// ---- host decoders ----
float h2f(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u;
    uint32_t       u;
    if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else if (e) {
        u = s | ((e + 112) << 23) | (m << 13);
    } else if (!m) {
        u = s;
    } else {
        int32_t  k  = -1;
        uint32_t mm = m;
        do {
            mm <<= 1;
            ++k;
        } while (!(mm & 1024u));
        u = s | (static_cast<uint32_t>(112 - k) << 23) | ((mm & 1023u) << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float bf2f(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool supported_fmt(qfmt f) {
    switch (f) {
        case qfmt::f32:
        case qfmt::f16:
        case qfmt::bf16:
        case qfmt::q8_0:
        case qfmt::q4_0:
        case qfmt::q5_0:
        case qfmt::q4_k:
        case qfmt::q5_k:
        case qfmt::q6_k: return true;
        default:         return false;
    }
}

int64_t n_elems(const fnfl_gguf_tensor & t) {
    return t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
}

// the values of a small tensor as F32 (F32 / F16 / BF16 / Q8_0)
bool host_f32(const fnfl_gguf_tensor & t, const uint8_t * p, std::vector<float> & out, std::string & err) {
    const qfmt    f = qfmt_from_name(t.type_name);
    const int64_t n = n_elems(t);
    out.resize(static_cast<size_t>(n));
    if (f == qfmt::f32) {
        std::memcpy(out.data(), p, static_cast<size_t>(n) * 4);
    } else if (f == qfmt::f16 || f == qfmt::bf16) {
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t h = static_cast<uint16_t>(p[2 * i] | (p[2 * i + 1] << 8));
            out[static_cast<size_t>(i)] = f == qfmt::f16 ? h2f(h) : bf2f(h);
        }
    } else if (f == qfmt::q8_0 && n % 32 == 0) {
        for (int64_t b = 0; b < n / 32; ++b, p += 34) {
            const float sc = h2f(static_cast<uint16_t>(p[0] | (p[1] << 8)));
            for (int32_t j = 0; j < 32; ++j) {
                out[static_cast<size_t>(b * 32 + j)] = sc * static_cast<float>(static_cast<int8_t>(p[2 + j]));
            }
        }
    } else {
        err = "dspark: " + t.name + " is " + t.type_name + " (F32, F16, BF16 or Q8_0 read on the host)";
        return false;
    }
    return true;
}

// tensor roles of a draft layer and of the head, by file flavour
enum lrole : int32_t {
    r_attn_norm, r_ffn_norm, r_ctx_norm, r_q_norm, r_k_norm, r_k_ctx_norm,
    r_wq, r_wk, r_wv, r_wo, r_wk_ctx, r_wv_ctx, r_gate, r_up, r_down, r_ctx_mix, r_n_lrole
};

const char * const k_dflash_layer[r_n_lrole] = {
    "attn_norm.weight", "ffn_norm.weight", "ctx_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
    "attn_k_ctx_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "attn_k_ctx.weight", "attn_v_ctx.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ctx_mix.weight"};

const char * const k_mtp_layer[r_n_lrole] = {
    "input_layernorm.weight", "post_attention_layernorm.weight", "dflare_norm.weight", "self_attn.q_norm.weight",
    "self_attn.k_norm.weight", "self_attn.k_norm_ctx.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
    "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.k_proj_ctx.weight", "self_attn.v_proj_ctx.weight",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", nullptr};

// the parsed file: info plus every tensor the drafter reads
struct parsed {
    dspark_info                                       info;
    std::unordered_map<std::string, fnfl_gguf_tensor> by_name;
    std::string                                       mtp_prefix; // "mtp." or "" (inkling2-mtp)
    const fnfl_gguf_tensor * layer[k_dspark_max_layer][r_n_lrole] = {};
    const fnfl_gguf_tensor * out_norm = nullptr, * tok_norm = nullptr, * mask = nullptr;
    const fnfl_gguf_tensor * mk_mix = nullptr, * mk_norm = nullptr, * fuse = nullptr;
    const fnfl_gguf_tensor * w1 = nullptr, * w2 = nullptr, * w2_b = nullptr;
    const fnfl_gguf_tensor * jp = nullptr, * jp_b = nullptr, * hout = nullptr, * hout_b = nullptr;
    uint64_t file_bytes = 0;
};

const fnfl_gguf_tensor * find(const parsed & p, const std::string & n) {
    auto it = p.by_name.find(n);
    return it == p.by_name.end() ? nullptr : &it->second;
}

bool read_num(const std::string & path, const std::string & key, double & out) {
    if (fnfl_gguf_read_float(path, key, out)) {
        return true;
    }
    if (!fnfl_gguf_has_key(path, key)) {
        return false;
    }
    const int64_t v = fnfl_gguf_read_int(path, key);
    if (v < 0) {
        return false;
    }
    out = static_cast<double>(v);
    return true;
}

bool read_bool(const std::string & path, const std::string & key, bool & out) {
    std::vector<bool> v;
    if (fnfl_gguf_read_bools(path, key, v) && v.size() == 1) {
        out = v[0];
        return true;
    }
    std::string s;
    if (fnfl_gguf_read_string(path, key, s)) {
        out = s == "true" || s == "1";
        return true;
    }
    const int64_t i = fnfl_gguf_read_int(path, key);
    if (i >= 0) {
        out = i != 0;
        return true;
    }
    return false;
}

// checks a 2-D matrix [rows (out), cols (in)] or a vector of n (rows = 0)
bool want(const fnfl_gguf_tensor * t, const std::string & what, int64_t cols, int64_t rows, bool matrix,
          std::string & err) {
    if (!t) {
        err = "dspark: missing tensor " + what;
        return false;
    }
    const bool shape_ok = rows > 0 ? (t->ne[0] == cols && t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1)
                                   : (n_elems(*t) == cols);
    if (!shape_ok) {
        err = "dspark: " + t->name + " has shape [" + std::to_string(t->ne[0]) + ", " + std::to_string(t->ne[1]) +
              "], expected [" + std::to_string(cols) + ", " + std::to_string(rows > 0 ? rows : 1) + "]";
        return false;
    }
    const qfmt f = qfmt_from_name(t->type_name);
    if (matrix ? !supported_fmt(f) : !(f == qfmt::f32 || f == qfmt::f16 || f == qfmt::bf16 || f == qfmt::q8_0)) {
        err = "dspark: " + t->name + " is " + t->type_name + " (not supported here)";
        return false;
    }
    if (matrix && (cols % std::max(1, qfmt_block_elems(f)) != 0 || cols % 32 != 0)) {
        err = "dspark: " + t->name + ": row length " + std::to_string(cols) + " is not a multiple of its block";
        return false;
    }
    return true;
}

void softmax_rows(std::vector<float> & v, int32_t n_rows, int32_t n) {
    for (int32_t r = 0; r < n_rows; ++r) {
        float * x  = v.data() + static_cast<size_t>(r) * n;
        float   mx = x[0];
        for (int32_t i = 1; i < n; ++i) {
            mx = std::max(mx, x[i]);
        }
        double s = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            x[i] = std::exp(x[i] - mx);
            s += x[i];
        }
        for (int32_t i = 0; i < n; ++i) {
            x[i] = static_cast<float>(x[i] / s);
        }
    }
}

// metadata + tensor directory -> parsed (no tensor data, except the small mixes read through `data` when given)
bool parse(const std::string & path, int32_t n_embd, int32_t n_vocab_out, int32_t n_visits, parsed & p,
           const uint8_t * data, std::string & err) {
    dspark_info & in = p.info;
    if (!fnfl_gguf_read_string(path, "general.architecture", in.arch)) {
        err = "dspark: " + path + ": no general.architecture";
        return false;
    }
    const bool mtp = in.arch == "inkling2-mtp";
    if (!mtp && in.arch != "dflash") {
        err = "dspark: " + path + " is '" + in.arch + "' (a DSpark drafter is 'dflash' or 'inkling2-mtp')";
        return false;
    }
    fnfl_gguf_dir dir;
    if (!fnfl_gguf_read_dir(path, dir, err)) {
        return false;
    }
    p.file_bytes = dir.file_bytes;
    for (const auto & t : dir.tensors) {
        p.by_name[t.name] = t;
        in.weight_bytes += t.bytes;
    }

    const std::string a = in.arch + ".";
    auto num = [&](const char * key, double & out, bool required) {
        if (read_num(path, a + key, out)) {
            return true;
        }
        if (required) {
            err = "dspark: " + path + ": no " + a + key;
        }
        return false;
    };
    double v = 0.0;
    std::vector<int64_t> ints;

    if (!mtp) {
        // ---- llama.cpp's dflash DSpark export ----
        if (!num("embedding_length", v, true)) return false;
        in.n_embd = static_cast<int32_t>(v);
        if (!num("block_count", v, true)) return false;
        in.n_layer = static_cast<int32_t>(v);
        if (!num("feed_forward_length", v, true)) return false;
        in.n_ff = static_cast<int32_t>(v);
        if (!num("attention.head_count", v, true)) return false;
        in.n_head = static_cast<int32_t>(v);
        if (!num("attention.head_count_kv", v, true)) return false;
        in.n_head_kv = static_cast<int32_t>(v);
        in.head_dim = in.n_embd / std::max(1, in.n_head);
        if (num("attention.key_length", v, false)) in.head_dim = static_cast<int32_t>(v);
        if (num("attention.value_length", v, false) && static_cast<int32_t>(v) != in.head_dim) {
            err = "dspark: key and value lengths differ";
            return false;
        }
        if (num("rope.dimension_count", v, false) && static_cast<int32_t>(v) != in.head_dim) {
            err = "dspark: partial RoPE (rope.dimension_count != head dim) is not supported";
            return false;
        }
        if (!num("attention.layer_norm_rms_epsilon", v, true)) return false;
        in.rms_eps = static_cast<float>(v);
        in.rope_theta = 10000.0f;
        if (num("rope.freq_base", v, false)) in.rope_theta = static_cast<float>(v);
        if (num("final_logit_softcapping", v, false)) in.softcap = static_cast<float>(v);
        if (!num("block_size", v, true)) return false;
        in.block_size = static_cast<int32_t>(v);
        in.n_swa = 0;
        if (num("attention.sliding_window", v, false) && v > 0) {
            in.n_swa = static_cast<int32_t>(v) - 1; // llama.cpp n_swa sees n_swa - 1 positions before the query
        }
        in.is_swa.assign(static_cast<size_t>(std::max(0, in.n_layer)), false);
        if (in.n_swa > 0) {
            std::vector<bool> pat;
            if (!fnfl_gguf_read_bools(path, a + "attention.sliding_window_pattern", pat) ||
                static_cast<int32_t>(pat.size()) != in.n_layer) {
                err = "dspark: sliding_window without a per-layer sliding_window_pattern";
                return false;
            }
            in.is_swa = pat;
        }
        if (!fnfl_gguf_read_ints(path, a + "target_layers", ints) || ints.empty()) {
            err = "dspark: no " + a + "target_layers";
            return false;
        }
        bool b = false;
        in.sample_from_anchor = read_bool(path, a + "sample_from_anchor", b) ? b : true; // llama.cpp's default
        in.has_markov_context = read_bool(path, a + "has_markov_context", b) && b;
        if (read_bool(path, a + "has_confidence_head", b) && b) {
            err = "dspark: the confidence head is not supported";
            return false;
        }
        std::string act;
        if (fnfl_gguf_read_string(path, a + "hidden_act", act) && act != "silu") {
            err = "dspark: hidden_act '" + act + "' (silu only)";
            return false;
        }
        for (const char * k : {"embedding_scale", "attention.scale", "attention.value_scale",
                               "hyper_connection_count", "attention.kv_lora_rank", "rope.scaling.type"}) {
            if (fnfl_gguf_has_key(path, a + k)) {
                err = std::string("dspark: ") + a + k + " is not supported (base DSpark backbone only)";
                return false;
            }
        }
        for (const char * k : {"d2t", "output.weight", "fc.weight", "conf_proj.weight", "selector_hidden.weight"}) {
            if (find(p, k)) {
                err = std::string("dspark: ") + k + " is not supported (DSpark with the target's head only)";
                return false;
            }
        }
        if (find(p, "rope_freqs.weight")) {
            err = "dspark: rope_freqs.weight is not supported";
            return false;
        }
        if (!find(p, "markov_w1.weight")) {
            err = "dspark: no markov_w1.weight (a DFlash, not DSpark, drafter)";
            return false;
        }
        for (int32_t l = 0; l < std::min(in.n_layer, k_dspark_max_layer); ++l) {
            for (int32_t r = 0; r < r_n_lrole; ++r) {
                p.layer[l][r] = find(p, "blk." + std::to_string(l) + "." + k_dflash_layer[r]);
            }
            for (const char * k : {"attn_sinks.weight", "post_attention_norm.weight", "post_ffw_norm.weight",
                                   "layer_output_scale.weight", "rope_freqs.weight"}) {
                if (find(p, "blk." + std::to_string(l) + "." + k)) {
                    err = "dspark: blk." + std::to_string(l) + "." + k + " is not supported";
                    return false;
                }
            }
        }
        p.out_norm = find(p, "output_norm.weight");
        p.tok_norm = find(p, "token_embd_norm.weight");
        p.mask     = find(p, "mask_embd.weight");
        p.mk_mix   = find(p, "markov_ctx_mix.weight");
        p.mk_norm  = find(p, "markov_ctx_norm.weight");
        p.w1       = find(p, "markov_w1.weight");
        p.w2       = find(p, "markov_w2.weight");
        p.w2_b     = find(p, "markov_w2.bias");
        p.jp       = find(p, "joint_proj.weight");
        p.jp_b     = find(p, "joint_proj.bias");
    } else {
        // ---- inkling2-mtp: the checkpoint's mtp.safetensors under its own names ----
        p.mtp_prefix = find(p, "mtp.norm.weight") || find(p, "mtp.fuse_weight") ? "mtp." : "";
        const std::string & m = p.mtp_prefix;
        if (!num("hidden_size", v, true)) return false;
        in.n_embd = static_cast<int32_t>(v);
        if (!num("num_hidden_layers", v, true)) return false;
        in.n_layer = static_cast<int32_t>(v);
        if (!num("intermediate_size", v, true)) return false;
        in.n_ff = static_cast<int32_t>(v);
        if (!num("num_attention_heads", v, true)) return false;
        in.n_head = static_cast<int32_t>(v);
        if (!num("num_key_value_heads", v, true)) return false;
        in.n_head_kv = static_cast<int32_t>(v);
        in.head_dim = 128;
        if (num("head_dim", v, false)) in.head_dim = static_cast<int32_t>(v);
        in.rms_eps = 1e-6f;
        if (num("rms_norm_eps", v, false)) in.rms_eps = static_cast<float>(v);
        in.rope_theta = 1e6f;
        if (num("rope_theta", v, false)) in.rope_theta = static_cast<float>(v);
        in.softcap = 30.0f; // Inkling 2's final_logit_softcapping (the drafts are greedy: the order is unchanged)
        if (num("final_logit_softcapping", v, false)) in.softcap = static_cast<float>(v);
        if (!num("block_size", v, true)) return false;
        in.block_size = static_cast<int32_t>(v);
        in.n_swa = 0;
        if (num("sliding_window_size", v, false)) in.n_swa = static_cast<int32_t>(v); // W itself here
        in.is_swa.assign(static_cast<size_t>(std::max(0, in.n_layer)), false);
        if (fnfl_gguf_read_ints(path, a + "local_layer_ids", ints)) {
            for (int64_t id : ints) {
                if (id < 0 || id >= in.n_layer) {
                    err = "dspark: local_layer_ids out of range";
                    return false;
                }
                in.is_swa[static_cast<size_t>(id)] = in.n_swa > 0;
            }
        }
        if (!fnfl_gguf_read_ints(path, a + "target_layer_ids", ints) || ints.empty()) {
            err = "dspark: no " + a + "target_layer_ids";
            return false;
        }
        std::string head;
        if (fnfl_gguf_read_string(path, a + "markov_head_type", head) && head != "rnn_hidden") {
            err = "dspark: markov_head_type '" + head + "' (rnn_hidden only)";
            return false;
        }
        in.sample_from_anchor = false;
        in.has_markov_context = true;
        for (int32_t l = 0; l < std::min(in.n_layer, k_dspark_max_layer); ++l) {
            for (int32_t r = 0; r < r_n_lrole; ++r) {
                if (k_mtp_layer[r]) {
                    p.layer[l][r] = find(p, m + "layers." + std::to_string(l) + "." + k_mtp_layer[r]);
                }
            }
        }
        p.out_norm = find(p, m + "norm.weight");
        p.mask     = find(p, m + "mask_embed");
        if (!p.mask) p.mask = find(p, m + "mask_embed.weight");
        p.fuse     = find(p, m + "fuse_weight");
        p.mk_norm  = find(p, m + "markov_head.dflare_norm.weight");
        p.w1       = find(p, m + "markov_head.markov_w1.weight");
        p.jp       = find(p, m + "markov_head.rnn_proj.weight");
        p.jp_b     = find(p, m + "markov_head.rnn_proj.bias");
        p.hout     = find(p, m + "markov_head.hidden_out.weight");
        p.hout_b   = find(p, m + "markov_head.hidden_out.bias");
        in.needs_fold = true;
    }
    in.target_layers.assign(ints.begin(), ints.end());

    // ---- shape checks ----
    const int32_t C = in.n_embd, H = in.n_head, KV = in.n_head_kv, hd = in.head_dim, F = in.n_ff;
    const int32_t nt = static_cast<int32_t>(in.target_layers.size());
    if (n_embd > 0 && C != n_embd) {
        err = "dspark: drafter width " + std::to_string(C) + " != the target's " + std::to_string(n_embd);
        return false;
    }
    if (in.n_layer < 1 || in.n_layer > k_dspark_max_layer) {
        err = "dspark: " + std::to_string(in.n_layer) + " layers (1.." + std::to_string(k_dspark_max_layer) + ")";
        return false;
    }
    for (int32_t l = 0; l < in.n_layer; ++l) {
        if (in.is_swa[static_cast<size_t>(l)] && in.n_swa <= 0) {
            err = "dspark: sliding-window layer " + std::to_string(l) + " requires n_swa > 0";
            return false;
        }
    }
    if (hd != 128 || H <= 0 || KV <= 0 || H % KV != 0 || H * hd <= 0 || C % 32 != 0 || F % 32 != 0) {
        err = "dspark: unsupported attention shape (head_dim " + std::to_string(hd) + ", heads " + std::to_string(H) +
              "/" + std::to_string(KV) + ")";
        return false;
    }
    if (in.block_size < 2 || in.block_size > k_dspark_max_block || in.block_size * (H / KV) > 48) {
        err = "dspark: block_size " + std::to_string(in.block_size) + " with GQA group " + std::to_string(H / KV) +
              " (block x group <= 48)";
        return false;
    }
    if (nt < 1 || nt > k_dspark_max_taps) {
        err = "dspark: " + std::to_string(nt) + " target layers (1.." + std::to_string(k_dspark_max_taps) + ")";
        return false;
    }
    for (int32_t i = 0; i < nt; ++i) {
        const int32_t id = in.target_layers[static_cast<size_t>(i)];
        if (id < 0 || (i > 0 && id <= in.target_layers[static_cast<size_t>(i - 1)]) || (n_visits > 0 && id > n_visits)) {
            err = "dspark: target layer ids must be increasing within [0, n_visits]";
            return false;
        }
    }
    if (n_visits > 0 && in.target_layers.back() != n_visits) {
        err = "dspark: the last target layer is " + std::to_string(in.target_layers.back()) +
              ", the target has " + std::to_string(n_visits) + " layer visits (the final norm output)";
        return false;
    }
    if (in.has_markov_context && in.sample_from_anchor) {
        err = "dspark: f_rnn (has_markov_context) needs sample_from_anchor = false";
        return false;
    }

    for (int32_t l = 0; l < in.n_layer; ++l) {
        const auto ** t = p.layer[l];
        const std::string ls = "layer " + std::to_string(l) + " ";
        if (!want(t[r_attn_norm], ls + "attn_norm", C, 0, false, err) ||
            !want(t[r_ffn_norm], ls + "ffn_norm", C, 0, false, err) ||
            !want(t[r_ctx_norm], ls + "ctx_norm", C, 0, false, err) ||
            !want(t[r_q_norm], ls + "q_norm", hd, 0, false, err) ||
            !want(t[r_k_norm], ls + "k_norm", hd, 0, false, err) ||
            !want(t[r_k_ctx_norm], ls + "k_ctx_norm", hd, 0, false, err) ||
            !want(t[r_wq], ls + "wq", C, static_cast<int64_t>(H) * hd, true, err) ||
            !want(t[r_wk], ls + "wk", C, static_cast<int64_t>(KV) * hd, true, err) ||
            !want(t[r_wv], ls + "wv", C, static_cast<int64_t>(KV) * hd, true, err) ||
            !want(t[r_wo], ls + "wo", static_cast<int64_t>(H) * hd, C, true, err) ||
            !want(t[r_wk_ctx], ls + "wk_ctx", C, static_cast<int64_t>(KV) * hd, true, err) ||
            !want(t[r_wv_ctx], ls + "wv_ctx", C, static_cast<int64_t>(KV) * hd, true, err) ||
            !want(t[r_gate], ls + "ffn_gate", C, F, true, err) ||
            !want(t[r_up], ls + "ffn_up", C, F, true, err) ||
            !want(t[r_down], ls + "ffn_down", F, C, true, err)) {
            return false;
        }
        if (!mtp && !want(t[r_ctx_mix], ls + "ctx_mix", nt, 0, false, err)) {
            return false;
        }
    }
    if (!want(p.out_norm, "output_norm", C, 0, false, err)) {
        return false;
    }
    if (p.tok_norm && !want(p.tok_norm, "token_embd_norm", C, 0, false, err)) {
        return false;
    }
    in.has_tok_norm = p.tok_norm != nullptr;
    const int32_t n_mask = in.block_size - 1;
    if (!p.mask || !(n_elems(*p.mask) == static_cast<int64_t>(C) * n_mask || n_elems(*p.mask) == C)) {
        err = "dspark: no mask embedding of " + std::to_string(C) + " x " + std::to_string(n_mask);
        return false;
    }
    if (!want(p.mask, "mask_embd", n_elems(*p.mask), 0, false, err)) {
        return false;
    }
    if (!p.w1 || p.w1->ne[2] != 1) {
        err = "dspark: no markov_w1";
        return false;
    }
    const int32_t R = static_cast<int32_t>(p.w1->ne[0]);
    in.markov_rank  = R;
    in.n_vocab_w1   = static_cast<int32_t>(p.w1->ne[1]);
    if (R <= 0 || R % 32 != 0 || !want(p.w1, "markov_w1", R, in.n_vocab_w1, true, err)) {
        if (err.empty()) err = "dspark: markov rank " + std::to_string(R) + " (a multiple of 32)";
        return false;
    }
    if (n_vocab_out > 0 && in.n_vocab_w1 < n_vocab_out) {
        err = "dspark: markov_w1 has " + std::to_string(in.n_vocab_w1) + " rows, the target vocabulary " +
              std::to_string(n_vocab_out);
        return false;
    }
    in.rnn_head = p.jp != nullptr;
    if (in.rnn_head) {
        const int64_t n_joint = (in.has_markov_context ? 2 * static_cast<int64_t>(C) : C) + 2 * static_cast<int64_t>(R);
        if (!want(p.jp, "joint_proj", n_joint, 3 * static_cast<int64_t>(R), true, err) ||
            !want(p.jp_b, "joint_proj.bias", 3 * static_cast<int64_t>(R), 0, false, err)) {
            return false;
        }
    } else if (in.has_markov_context) {
        err = "dspark: has_markov_context without the rnn head (joint_proj)";
        return false;
    }
    if (in.has_markov_context) {
        if (!want(p.mk_norm, "markov_ctx_norm", C, 0, false, err)) {
            return false;
        }
        if (!mtp && !want(p.mk_mix, "markov_ctx_mix", nt, 0, false, err)) {
            return false;
        }
    }
    if (!mtp) {
        if (!p.w2) {
            err = "dspark: no markov_w2";
            return false;
        }
        in.n_vocab_w2 = static_cast<int32_t>(p.w2->ne[1]);
        if (!want(p.w2, "markov_w2", R, in.n_vocab_w2, true, err)) {
            return false;
        }
        if (n_vocab_out > 0 && in.n_vocab_w2 != n_vocab_out) {
            err = "dspark: markov_w2 has " + std::to_string(in.n_vocab_w2) + " rows, the target vocabulary " +
                  std::to_string(n_vocab_out) + " (a drafter of another model?)";
            return false;
        }
        if (p.w2_b && !want(p.w2_b, "markov_w2.bias", in.n_vocab_w2, 0, false, err)) {
            return false;
        }
    } else {
        if (!want(p.fuse, "fuse_weight", static_cast<int64_t>(nt) * (in.n_layer + 1), 0, false, err) ||
            !want(p.hout, "hidden_out", R, C, false, err) || !want(p.hout_b, "hidden_out.bias", C, 0, false, err)) {
            return false;
        }
        if (p.fuse->ne[0] != nt) {
            err = "dspark: fuse_weight is not [" + std::to_string(in.n_layer + 1) + "][" + std::to_string(nt) + "]";
            return false;
        }
    }

    // ---- the mixes (small: read when the data is mapped) ----
    if (data) {
        std::vector<float> f;
        in.ctx_mix.assign(static_cast<size_t>(in.n_layer) * nt, 0.0f);
        if (!mtp) {
            for (int32_t l = 0; l < in.n_layer; ++l) {
                if (!host_f32(*p.layer[l][r_ctx_mix], data + p.layer[l][r_ctx_mix]->offset, f, err)) {
                    return false;
                }
                std::copy(f.begin(), f.end(), in.ctx_mix.begin() + static_cast<size_t>(l) * nt);
            }
            if (in.has_markov_context) {
                if (!host_f32(*p.mk_mix, data + p.mk_mix->offset, in.markov_mix, err)) {
                    return false;
                }
            }
        } else {
            if (!host_f32(*p.fuse, data + p.fuse->offset, f, err)) {
                return false;
            }
            softmax_rows(f, in.n_layer + 1, nt); // the converter's softmax(fuse_weight, -1)
            std::copy(f.begin(), f.begin() + static_cast<size_t>(in.n_layer) * nt, in.ctx_mix.begin());
            in.markov_mix.assign(f.begin() + static_cast<size_t>(in.n_layer) * nt, f.end());
        }
    }
    return true;
}

struct mapped_file {
    int       fd   = -1;
    void *    mem  = nullptr;
    size_t    size = 0;
    ~mapped_file() {
        if (mem && mem != MAP_FAILED) munmap(mem, size);
        if (fd >= 0) close(fd);
    }
    bool open_map(const std::string & path, std::string & err) {
        fd = ::open(path.c_str(), O_RDONLY);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) != 0) {
            err = "dspark: cannot open " + path;
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        mem  = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mem == MAP_FAILED) {
            mem = nullptr;
            err = "dspark: mmap failed on " + path;
            return false;
        }
        return true;
    }
    const uint8_t * data() const { return static_cast<const uint8_t *>(mem); }
};

bool cu_ok(cudaError_t e, const char * what, std::string & err) {
    if (e == cudaSuccess) {
        return true;
    }
    err = std::string("dspark: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

struct dev_guard {
    int prev = -1;
    explicit dev_guard(int32_t d) {
        if (cudaGetDevice(&prev) != cudaSuccess) prev = -1;
        (void) cudaSetDevice(d);
    }
    ~dev_guard() {
        if (prev >= 0) (void) cudaSetDevice(prev);
    }
};

} // namespace

struct dspark_layer {
    bool          swa = false;
    const float * attn_norm = nullptr, * ffn_norm = nullptr, * ctx_norm = nullptr;
    const float * q_norm = nullptr, * k_norm = nullptr, * k_ctx_norm = nullptr;
    qmat          wq, wk, wv, wo, wk_ctx, wv_ctx, gate, up, down;
    float         mix[k_dspark_max_taps] = {};
    uint16_t *    kc = nullptr, * vc = nullptr; // FP16 [n_kv][cells][hd]
    int32_t       cells = 0;
    bool          ring  = false;
};

struct dspark_drafter::impl {
    dspark_info info;
    std::string path;
    int32_t     device = 0, n_vocab_out = 0, n_visits = 0, max_ctx = 0;
    int32_t     B = 0, beg = 1, nd_max = 0;
    int32_t     kv_pos = 0;
    int32_t     ring_lo   = 0; // lowest valid position still held in sliding ring caches
    int32_t     swa_cells = 0; // ring cell count for sliding layers (0 if no sliding layers)
    bool        loaded = false;

    std::vector<void *> allocs;
    size_t              bytes = 0;

    std::vector<dspark_layer> L;
    const float * out_norm = nullptr, * tok_norm = nullptr, * mk_norm = nullptr;
    float         mk_mix[k_dspark_max_taps] = {};
    float *       mask = nullptr; // [B - 1][C]
    qmat          w1, w2, jp;
    const float * w2_b = nullptr, * jp_b = nullptr;
    // inkling2-mtp fold
    float *    hout_t   = nullptr; // [R][C]: hidden_out's columns
    float *    hout_b   = nullptr; // [C]
    uint16_t * fold_w   = nullptr; // BF16 [n_vocab_out][R]
    float *    fold_b   = nullptr; // [n_vocab_out]
    float *    fold_tmp = nullptr; // [R][k_fold_rows]
    int64_t    folded   = 0;
    bool       fold_done = false;

    // scratch
    float * x = nullptr, * nrm = nullptr, * q = nullptr, * k = nullptr, * v = nullptr, * ao = nullptr;
    float * a = nullptr, * g = nullptr, * u = nullptr, * hid = nullptr, * part = nullptr;
    float * cm = nullptr, * ck = nullptr, * cv = nullptr; // ingest [8][...]
    float * frnn = nullptr;                               // [k_frnn_ring][C]
    int32_t frnn_pos[k_frnn_ring];
    float * joint = nullptr, * gj = nullptr, * state = nullptr, * latent = nullptr;
    float * base = nullptr;
    int64_t base_ld = 0;
    float * am_v = nullptr;
    int32_t * am_i = nullptr, * d_prev = nullptr, * d_tok = nullptr;
    int32_t * d_meta = nullptr; // [0] block pos, [1] ring_lo (forward_block), [2] f_rnn ring slot (Markov), [3] spare

    // graphs (see inkling2_dspark.h): forward_block per attention split bucket key, Markov per n_draft
    bool use_graphs   = true;
    bool graph_warned = false;
    std::vector<std::pair<uint64_t, cudaGraphExec_t>> g_fwd;
    cudaGraphExec_t g_mk[9] = {};

    void destroy_graphs() {
        for (auto & kv : g_fwd) {
            if (kv.second) {
                (void) cudaGraphExecDestroy(kv.second);
            }
        }
        g_fwd.clear();
        for (cudaGraphExec_t & e : g_mk) {
            if (e) {
                (void) cudaGraphExecDestroy(e);
            }
            e = nullptr;
        }
    }

    void graph_failed(const char * what) {
        use_graphs = false;
        if (!graph_warned) {
            graph_warned = true;
            std::fprintf(stderr, "dspark: %s graph capture failed; running the drafter eagerly\n", what);
        }
    }

    template <class T> bool alloc(T *& p, size_t n, std::string & err) {
        void * m = nullptr;
        if (!cu_ok(cudaMalloc(&m, std::max<size_t>(1, n) * sizeof(T)), "cudaMalloc", err)) {
            return false;
        }
        allocs.push_back(m);
        bytes += std::max<size_t>(1, n) * sizeof(T);
        p = static_cast<T *>(m);
        return true;
    }

    void free_all() {
        destroy_graphs(); // the graphs reference the buffers below
        for (void * m : allocs) {
            (void) cudaFree(m);
        }
        allocs.clear();
        bytes = 0;
    }

    bool up_mat(const fnfl_gguf_tensor & t, const uint8_t * data, qmat & m, std::string & err) {
        m.fmt       = qfmt_from_name(t.type_name);
        m.cols      = static_cast<int32_t>(t.ne[0]);
        m.rows      = static_cast<int32_t>(t.ne[1]);
        m.row_bytes = qfmt_row_bytes(m.fmt, m.cols);
        if (m.row_bytes * m.rows != static_cast<int64_t>(t.bytes)) {
            err = "dspark: " + t.name + ": byte size mismatch";
            return false;
        }
        uint8_t * d = nullptr;
        if (!alloc(d, t.bytes, err) ||
            !cu_ok(cudaMemcpy(d, data + t.offset, t.bytes, cudaMemcpyHostToDevice), "upload", err)) {
            return false;
        }
        m.data = d;
        return true;
    }

    bool up_f32(const std::vector<float> & h, float *& d, std::string & err) {
        return alloc(d, h.size(), err) &&
               cu_ok(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "upload", err);
    }

    bool up_vec(const fnfl_gguf_tensor & t, const uint8_t * data, const float *& d, std::string & err) {
        std::vector<float> h;
        float *            p = nullptr;
        if (!host_f32(t, data + t.offset, h, err) || !up_f32(h, p, err)) {
            return false;
        }
        d = p;
        return true;
    }

    const float * frnn_row(int32_t pos) const {
        if (!info.has_markov_context) {
            return nullptr;
        }
        if (pos < 0 || frnn_pos[pos % k_frnn_ring] != pos) {
            return nullptr;
        }
        return frnn + static_cast<int64_t>(pos % k_frnn_ring) * info.n_embd;
    }
};

dspark_drafter::dspark_drafter() : p_(std::make_unique<impl>()) {}

dspark_drafter::~dspark_drafter() {
    unload();
}

void dspark_drafter::unload() {
    if (!p_) {
        return;
    }
    if (!p_->allocs.empty()) {
        dev_guard dg(p_->device);
        p_->free_all();
    }
    const int32_t dev = p_->device;
    p_                = std::make_unique<impl>();
    p_->device        = dev;
}

bool dspark_drafter::inspect(const std::string & path, int32_t n_embd, int32_t n_vocab_out, int32_t n_visits,
                             dspark_info & info, std::string & err) {
    mapped_file mf;
    if (!mf.open_map(path, err)) {
        return false;
    }
    parsed p;
    if (!parse(path, n_embd, n_vocab_out, n_visits, p, mf.data(), err)) {
        return false;
    }
    if (p.file_bytes > mf.size) {
        err = "dspark: " + path + " is truncated";
        return false;
    }
    info = p.info;
    return true;
}

bool dspark_drafter::load(const std::string & path, int32_t device, int32_t n_embd, int32_t n_vocab_out,
                          int32_t n_visits, int32_t max_ctx, std::string & err) {
    unload();
    impl & s = *p_;
    s.device = device;
    if (n_embd <= 0 || n_vocab_out <= 0 || max_ctx <= 0) {
        err = "dspark: load needs the target's n_embd, vocabulary and a context length";
        return false;
    }
    mapped_file mf;
    if (!mf.open_map(path, err)) {
        return false;
    }
    parsed p;
    if (!parse(path, n_embd, n_vocab_out, n_visits, p, mf.data(), err)) {
        return false;
    }
    if (p.file_bytes > mf.size) {
        err = "dspark: " + path + " is truncated";
        return false;
    }
    const uint8_t * data = mf.data();
    s.info        = p.info;
    s.path        = path;
    s.n_vocab_out = n_vocab_out;
    s.n_visits    = n_visits;
    s.max_ctx     = max_ctx;
    const dspark_info & in = s.info;
    s.B      = in.block_size;
    s.beg    = in.sample_from_anchor ? 0 : 1;
    s.nd_max = std::min(s.B - s.beg, 8);
    s.use_graphs = env_graphs();
    for (int32_t & fp : s.frnn_pos) {
        fp = -1;
    }

    dev_guard     dg(device);
    const int32_t C = in.n_embd, H = in.n_head, KV = in.n_head_kv, hd = in.head_dim, F = in.n_ff;
    const int32_t R = in.markov_rank, nt = static_cast<int32_t>(in.target_layers.size());
    auto fail = [&]() {
        s.free_all();
        s.loaded = false;
        return false;
    };

    // ---- weights ----
    s.L.resize(static_cast<size_t>(in.n_layer));
    for (int32_t l = 0; l < in.n_layer; ++l) {
        dspark_layer &  dl = s.L[static_cast<size_t>(l)];
        const auto ** t  = p.layer[l];
        dl.swa = in.is_swa[static_cast<size_t>(l)] && in.n_swa > 0;
        if (!s.up_vec(*t[r_attn_norm], data, dl.attn_norm, err) || !s.up_vec(*t[r_ffn_norm], data, dl.ffn_norm, err) ||
            !s.up_vec(*t[r_ctx_norm], data, dl.ctx_norm, err) || !s.up_vec(*t[r_q_norm], data, dl.q_norm, err) ||
            !s.up_vec(*t[r_k_norm], data, dl.k_norm, err) || !s.up_vec(*t[r_k_ctx_norm], data, dl.k_ctx_norm, err) ||
            !s.up_mat(*t[r_wq], data, dl.wq, err) || !s.up_mat(*t[r_wk], data, dl.wk, err) ||
            !s.up_mat(*t[r_wv], data, dl.wv, err) || !s.up_mat(*t[r_wo], data, dl.wo, err) ||
            !s.up_mat(*t[r_wk_ctx], data, dl.wk_ctx, err) || !s.up_mat(*t[r_wv_ctx], data, dl.wv_ctx, err) ||
            !s.up_mat(*t[r_gate], data, dl.gate, err) || !s.up_mat(*t[r_up], data, dl.up, err) ||
            !s.up_mat(*t[r_down], data, dl.down, err)) {
            return fail();
        }
        for (int32_t i = 0; i < nt; ++i) {
            dl.mix[i] = in.ctx_mix[static_cast<size_t>(l) * nt + i];
        }
        // context caches: full layers hold every position (+ the block), sliding layers a ring
        const int32_t full_cells = max_ctx + s.B;
        dl.cells = dl.swa ? std::min(full_cells, in.n_swa + k_ring_margin) : full_cells;
        dl.ring  = dl.cells < full_cells;
        if (dl.ring) {
            s.swa_cells = dl.cells;
        }
        const size_t n = static_cast<size_t>(KV) * dl.cells * hd;
        if (!s.alloc(dl.kc, n, err) || !s.alloc(dl.vc, n, err)) {
            return fail();
        }
    }
    if (!s.up_vec(*p.out_norm, data, s.out_norm, err)) {
        return fail();
    }
    if (p.tok_norm && !s.up_vec(*p.tok_norm, data, s.tok_norm, err)) {
        return fail();
    }
    {
        std::vector<float> mk;
        if (!host_f32(*p.mask, data + p.mask->offset, mk, err)) {
            return fail();
        }
        std::vector<float> rows(static_cast<size_t>(s.B - 1) * C);
        for (int32_t r = 0; r < s.B - 1; ++r) {
            const float * src = mk.size() == static_cast<size_t>(C) ? mk.data() : mk.data() + static_cast<size_t>(r) * C;
            std::copy(src, src + C, rows.begin() + static_cast<size_t>(r) * C);
        }
        if (!s.up_f32(rows, s.mask, err)) {
            return fail();
        }
    }
    if (in.has_markov_context) {
        if (!s.up_vec(*p.mk_norm, data, s.mk_norm, err)) {
            return fail();
        }
        for (int32_t i = 0; i < nt; ++i) {
            s.mk_mix[i] = in.markov_mix[static_cast<size_t>(i)];
        }
    }
    if (!s.up_mat(*p.w1, data, s.w1, err)) {
        return fail();
    }
    if (in.rnn_head && (!s.up_mat(*p.jp, data, s.jp, err) || !s.up_vec(*p.jp_b, data, s.jp_b, err))) {
        return fail();
    }
    if (!in.needs_fold) {
        if (!s.up_mat(*p.w2, data, s.w2, err) || (p.w2_b && !s.up_vec(*p.w2_b, data, s.w2_b, err))) {
            return fail();
        }
        s.fold_done = true;
    } else {
        // hidden_out [C rows][R cols] -> its columns as rows [R][C] (the fold's activation rows)
        std::vector<float> ho, hb;
        if (!host_f32(*p.hout, data + p.hout->offset, ho, err) || !host_f32(*p.hout_b, data + p.hout_b->offset, hb, err)) {
            return fail();
        }
        std::vector<float> ht(static_cast<size_t>(R) * C);
        for (int32_t c = 0; c < C; ++c) {
            for (int32_t r = 0; r < R; ++r) {
                ht[static_cast<size_t>(r) * C + c] = ho[static_cast<size_t>(c) * R + r];
            }
        }
        if (!s.up_f32(ht, s.hout_t, err) || !s.up_f32(hb, s.hout_b, err) ||
            !s.alloc(s.fold_w, static_cast<size_t>(n_vocab_out) * R, err) ||
            !s.alloc(s.fold_b, static_cast<size_t>(n_vocab_out), err)) {
            return fail();
        }
        s.w2.data      = reinterpret_cast<const uint8_t *>(s.fold_w);
        s.w2.fmt       = qfmt::bf16;
        s.w2.rows      = n_vocab_out;
        s.w2.cols      = R;
        s.w2.row_bytes = static_cast<int64_t>(R) * 2;
        s.w2_b         = s.fold_b;
        s.fold_done    = false;
    }

    // ---- scratch ----
    const size_t Bz = static_cast<size_t>(s.B);
    const size_t qn = static_cast<size_t>(H) * hd, kn = static_cast<size_t>(KV) * hd;
    const int32_t max_keys = max_ctx + s.B;
    s.base_ld       = (static_cast<int64_t>(n_vocab_out) + 255) / 256 * 256;
    if (!s.alloc(s.x, Bz * C, err) || !s.alloc(s.nrm, Bz * C, err) || !s.alloc(s.q, Bz * qn, err) ||
        !s.alloc(s.k, Bz * kn, err) || !s.alloc(s.v, Bz * kn, err) || !s.alloc(s.ao, Bz * qn, err) ||
        !s.alloc(s.a, Bz * C, err) || !s.alloc(s.g, Bz * F, err) || !s.alloc(s.u, Bz * F, err) ||
        !s.alloc(s.hid, Bz * C, err) ||
        !s.alloc(s.part, static_cast<size_t>(dk::attn_part_floats(s.B, H, hd, dk::attn_splits_pow2(max_keys))), err) ||
        !s.alloc(s.cm, 8u * C, err) || !s.alloc(s.ck, 8u * kn, err) || !s.alloc(s.cv, 8u * kn, err) ||
        !s.alloc(s.frnn, static_cast<size_t>(k_frnn_ring) * C, err) ||
        !s.alloc(s.joint, static_cast<size_t>(2 * R + 2 * C), err) || !s.alloc(s.gj, static_cast<size_t>(3 * R), err) ||
        !s.alloc(s.state, static_cast<size_t>(R), err) || !s.alloc(s.latent, static_cast<size_t>(R), err) ||
        !s.alloc(s.base, static_cast<size_t>(s.nd_max) * s.base_ld, err) ||
        !s.alloc(s.am_v, static_cast<size_t>(std::max(256, dk::gemv_argmax_parts(s.w2))), err) ||
        !s.alloc(s.am_i, static_cast<size_t>(std::max(256, dk::gemv_argmax_parts(s.w2))), err) ||
        !s.alloc(s.d_prev, 1, err) || !s.alloc(s.d_tok, 8, err) || !s.alloc(s.d_meta, 4, err)) {
        return fail();
    }
    if (!cu_ok(cudaDeviceSynchronize(), "load", err)) {
        return fail();
    }
    s.loaded = true;
    return true;
}

bool dspark_drafter::loaded() const { return p_->loaded; }
int32_t dspark_drafter::device() const { return p_->device; }
int32_t dspark_drafter::block_size() const { return p_->B; }
int32_t dspark_drafter::max_draft() const { return p_->nd_max; }
int32_t dspark_drafter::kv_pos() const { return p_->kv_pos; }
int32_t dspark_drafter::max_ctx() const { return p_->max_ctx; }
size_t dspark_drafter::vram_bytes() const { return p_->bytes; }
const std::vector<int32_t> & dspark_drafter::target_layers() const { return p_->info.target_layers; }
int32_t dspark_drafter::n_taps() const { return static_cast<int32_t>(p_->info.target_layers.size()); }
const dspark_info & dspark_drafter::info() const { return p_->info; }
bool dspark_drafter::uses_markov_head() const { return p_->loaded; }
bool dspark_drafter::needs_head_fold() const { return p_->loaded && !p_->fold_done; }
const float * dspark_drafter::draft_hidden() const {
    return p_->hid ? p_->hid + static_cast<int64_t>(p_->beg) * p_->info.n_embd : nullptr;
}
float * dspark_drafter::base_logits() { return p_->base; }
int64_t dspark_drafter::base_logits_ld() const { return p_->base_ld; }
const int32_t * dspark_drafter::draft_tokens_dev() const { return p_->d_tok; }

std::string dspark_drafter::summary() const {
    const impl &        s  = *p_;
    const dspark_info & in = s.info;
    if (!s.loaded) {
        return "dspark: not loaded";
    }
    std::string taps;
    for (size_t i = 0; i < in.target_layers.size(); ++i) {
        taps += (i ? "," : "") + std::to_string(in.target_layers[i]);
    }
    std::string swa;
    for (size_t i = 0; i < in.is_swa.size(); ++i) {
        swa += in.is_swa[i] ? "S" : "F";
    }
    const qfmt wf = s.L.empty() ? qfmt::unknown : s.L[0].wq.fmt;
    char       buf[512];
    std::snprintf(buf, sizeof(buf),
                  "dspark %s: %d layers [%s] C=%d heads %d/%d hd %d ff %d %s, block %d (%d drafts), W %d, taps [%s], "
                  "markov rank %d%s%s, softcap %.1f, ctx %d, %.1f MiB on device %d%s",
                  in.arch.c_str(), in.n_layer, swa.c_str(), in.n_embd, in.n_head, in.n_head_kv, in.head_dim, in.n_ff,
                  qfmt_name(wf), in.block_size, s.nd_max, in.n_swa, taps.c_str(), in.markov_rank,
                  in.rnn_head ? " rnn" : "", in.has_markov_context ? " f_rnn" : "", in.softcap, s.max_ctx,
                  static_cast<double>(s.bytes) / (1024.0 * 1024.0), s.device,
                  s.fold_done ? "" : " (head fold pending)");
    return buf;
}

bool dspark_drafter::fold_head(const qmat & lm, int32_t row0, void * stream, std::string & err, int32_t lm_device) {
    impl & s = *p_;
    if (!s.loaded || !s.info.needs_fold) {
        err = "dspark: no head fold needed";
        return false;
    }
    const int32_t C = s.info.n_embd, R = s.info.markov_rank;
    if (lm.cols != C || !dk::gemv_supported(lm.fmt) || lm.cols % std::max(1, qfmt_block_elems(lm.fmt)) != 0) {
        err = std::string("dspark: the head fold reads an LM head of ") + std::to_string(C) + " columns in F32 / F16 / "
              "BF16 / Q8_0 / Q4_0 / Q5_0 / Q4_K / Q5_K / Q6_K (got " + qfmt_name(lm.fmt) + ")";
        return false;
    }
    dev_guard dg(s.device);
    if (!s.fold_tmp && !s.alloc(s.fold_tmp, static_cast<size_t>(R) * k_fold_rows, err)) {
        return false;
    }
    const bool         remote = lm_device >= 0 && lm_device != s.device;
    const cudaStream_t st     = static_cast<cudaStream_t>(stream);
    uint8_t *          stage  = nullptr;
    float *            s_sc   = nullptr;
    auto cleanup = [&]() {
        if (stage != nullptr || s_sc != nullptr) {
            (void) cudaStreamSynchronize(st);
            if (stage != nullptr) {
                (void) cudaFree(stage);
            }
            if (s_sc != nullptr) {
                (void) cudaFree(s_sc);
            }
        }
    };
    if (remote) {
        if (!cu_ok(cudaMalloc(&stage, static_cast<size_t>(k_fold_rows) * static_cast<size_t>(lm.row_bytes)),
                   "fold stage", err)) {
            return false;
        }
        if (lm.scale != nullptr && lm.scale_n > 0) {
            const size_t sc_cnt = static_cast<size_t>(lm.scale_n > 1 ? k_fold_rows : 1);
            if (!cu_ok(cudaMalloc(&s_sc, sc_cnt * sizeof(float)), "fold scale stage", err)) {
                cleanup();
                return false;
            }
        }
    }
    const int32_t n_rows = std::min(lm.rows, s.n_vocab_out - row0); // padded rows past the vocabulary are dropped
    for (int32_t r0 = 0; r0 < n_rows; r0 += k_fold_rows) {
        const int32_t n   = std::min(k_fold_rows, n_rows - r0);
        qmat          sub = lm;
        sub.rows          = n;
        if (remote) {
            if (!cu_ok(cudaMemcpyPeerAsync(stage, s.device, lm.data + static_cast<int64_t>(r0) * lm.row_bytes,
                                           lm_device, static_cast<size_t>(n) * static_cast<size_t>(lm.row_bytes), st),
                       "fold peer copy", err)) {
                cleanup();
                return false;
            }
            sub.data = stage;
            if (lm.scale != nullptr && lm.scale_n > 0) {
                const int32_t sc_off = lm.scale_n > 1 ? r0 : 0;
                const int32_t sc_n   = lm.scale_n > 1 ? n : 1;
                if (!cu_ok(cudaMemcpyPeerAsync(s_sc, s.device, lm.scale + sc_off, lm_device,
                                               static_cast<size_t>(sc_n) * sizeof(float), st),
                           "fold scale peer copy", err)) {
                    cleanup();
                    return false;
                }
                sub.scale   = s_sc;
                sub.scale_n = sc_n;
            }
        } else {
            sub.data = lm.data + static_cast<int64_t>(r0) * lm.row_bytes;
            if (lm.scale != nullptr && lm.scale_n > 1) {
                sub.scale   = lm.scale + r0;
                sub.scale_n = n;
            }
        }
        // fold[v][r] = lm[v] . hidden_out[:, r]: 8 activation rows (columns of hidden_out) a pass
        for (int32_t k0 = 0; k0 < R; k0 += 8) {
            const int32_t nb = std::min(8, R - k0);
            if (!dk::gemv(sub, s.hout_t + static_cast<int64_t>(k0) * C, C, s.fold_tmp + static_cast<int64_t>(k0) * n, n,
                          nb, stream)) {
                cleanup();
                err = "dspark: fold gemv failed";
                return false;
            }
        }
        dk::transpose_to_bf16(s.fold_tmp, n, R, n, s.fold_w + static_cast<int64_t>(row0 + r0) * R, stream);
        if (!dk::gemv(sub, s.hout_b, C, s.fold_b + row0 + r0, n, 1, stream)) {
            cleanup();
            err = "dspark: fold bias gemv failed";
            return false;
        }
    }
    cleanup();
    s.folded += std::max(0, n_rows);
    return cu_ok(cudaGetLastError(), "fold", err);
}

bool dspark_drafter::finish_fold(void * stream, std::string & err) {
    impl & s = *p_;
    if (!s.loaded) {
        err = "dspark: not loaded";
        return false;
    }
    if (s.fold_done) {
        return true;
    }
    if (s.folded != s.n_vocab_out) {
        err = "dspark: the head fold covered " + std::to_string(s.folded) + " of " + std::to_string(s.n_vocab_out) +
              " rows";
        return false;
    }
    dev_guard dg(s.device);
    if (!cu_ok(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)), "fold", err)) {
        return false;
    }
    s.fold_done = true;
    return true;
}

void dspark_drafter::reset(void * /*stream*/) {
    impl & s  = *p_;
    s.kv_pos  = 0;
    s.ring_lo = 0;
    for (int32_t & fp : s.frnn_pos) {
        fp = -1;
    }
}

void dspark_drafter::truncate(int32_t new_pos, void * /*stream*/) {
    impl & s = *p_;
    new_pos  = std::max(0, new_pos);
    if (new_pos >= s.kv_pos) {
        return;
    }
    s.kv_pos = new_pos;
    for (int32_t & fp : s.frnn_pos) {
        if (fp >= new_pos) {
            fp = -1;
        }
    }
    // If new_pos is at or below the sliding ring's valid floor, all positions < new_pos were already
    // evicted and subsequent writes starting at new_pos will be valid in the ring.
    if (new_pos <= s.ring_lo) {
        s.ring_lo = new_pos;
    }
}

bool dspark_drafter::ingest_context(int32_t pos_start, int32_t n_tok, const float * const * h_taps, int32_t ld,
                                    void * stream) {
    impl & s = *p_;
    if (!s.loaded || n_tok <= 0 || pos_start < 0 || pos_start > s.kv_pos || pos_start + n_tok > s.max_ctx || !h_taps) {
        return false;
    }
    if (pos_start < s.kv_pos) {
        truncate(pos_start, stream);
    }
    dev_guard           dg(s.device);
    const dspark_info & in = s.info;
    const int32_t       C = in.n_embd, KV = in.n_head_kv, hd = in.head_dim;
    const int32_t       nt = static_cast<int32_t>(in.target_layers.size());
    const int32_t       kn = KV * hd;
    for (int32_t t0 = 0; t0 < n_tok; t0 += 8) {
        const int32_t T  = std::min(8, n_tok - t0);
        const int32_t p0 = pos_start + t0;
        dk::mix_args  ma;
        ma.n_taps = nt;
        ma.ld     = ld;
        for (int32_t i = 0; i < nt; ++i) {
            ma.taps[i] = h_taps[i] + static_cast<int64_t>(t0) * ld;
        }
        for (dspark_layer & dl : s.L) {
            std::copy(dl.mix, dl.mix + nt, ma.w);
            dk::mix_norm(ma, T, C, dl.ctx_norm, in.rms_eps, s.cm, C, stream);
            dk::gemv(dl.wk_ctx, s.cm, C, s.ck, kn, T, stream);
            dk::gemv(dl.wv_ctx, s.cm, C, s.cv, kn, T, stream);
            dk::head_args hk;
            hk.v = s.ck; hk.ldv = kn; hk.n_head = KV; hk.hd = hd; hk.w = dl.k_ctx_norm; hk.eps = in.rms_eps;
            hk.rope = true; hk.theta = in.rope_theta; hk.pos0 = p0;
            hk.cache = dl.kc; hk.cells = dl.cells; hk.ring = dl.ring;
            dk::head_norm_rope(hk, T, stream);
            dk::head_args hv = hk;
            hv.v = s.cv; hv.w = nullptr; hv.rope = false; hv.cache = dl.vc;
            dk::head_norm_rope(hv, T, stream);
        }
        // f_rnn of the rows the ring keeps
        if (in.has_markov_context) {
            const int32_t first = std::max(t0, n_tok - k_frnn_ring);
            if (first < t0 + T) {
                std::copy(s.mk_mix, s.mk_mix + nt, ma.w);
                dk::mix_norm(ma, T, C, s.mk_norm, in.rms_eps, s.cm, C, stream);
                for (int32_t t = first; t < t0 + T; ++t) {
                    const int32_t pos  = pos_start + t;
                    const int32_t slot = pos % k_frnn_ring;
                    dk::copy_rows(s.frnn + static_cast<int64_t>(slot) * C, C, s.cm + static_cast<int64_t>(t - t0) * C, C,
                                  1, C, stream);
                    s.frnn_pos[slot] = pos;
                }
            }
        }
    }
    s.kv_pos = pos_start + n_tok;
    if (s.swa_cells > 0) {
        s.ring_lo = std::max(s.ring_lo, s.kv_pos - s.swa_cells);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool dspark_drafter::forward_block(int32_t pos, const float * anchor_embd, bool anchor_is_raw, int32_t n_draft,
                                   void * stream) {
    impl & s = *p_;
    if (!s.loaded || !s.fold_done || !anchor_embd || pos != s.kv_pos || pos > s.max_ctx || n_draft < 1 ||
        n_draft > s.nd_max) {
        return false;
    }
    const dspark_info & in = s.info;
    if (in.has_markov_context && !s.frnn_row(pos - 1)) {
        return false;
    }
    if (anchor_is_raw && !s.tok_norm) {
        return false;
    }
    dev_guard          dg(s.device);
    const int32_t      C = in.n_embd, H = in.n_head, KV = in.n_head_kv, hd = in.head_dim, F = in.n_ff, B = s.B;
    const int32_t      qn = H * hd, kn = KV * hd;
    const float        scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const cudaStream_t st    = static_cast<cudaStream_t>(stream);

    // the step's host rule (also evaluated on the device from d_meta): keys [lo, pos + B) a layer; the attention split
    // count is the power-of-two bucket of the key count, so one graph serves every position of a bucket
    if (s.swa_cells > 0) {
        s.ring_lo = std::max(s.ring_lo, pos + B - s.swa_cells);
    }
    int32_t  n_split[k_dspark_max_layer] = {};
    uint64_t key                         = 0;
    for (size_t l = 0; l < s.L.size(); ++l) {
        const dspark_layer & dl = s.L[l];
        int32_t              lo = 0;
        if (dl.swa) {
            // block_uniform window of the anchor: keys [pos - W, pos); never below what the ring still holds
            lo = std::max(pos - in.n_swa, 0);
            if (dl.ring) {
                lo = std::max(lo, s.ring_lo);
            }
        }
        n_split[l] = dk::attn_splits_pow2(pos + B - lo);
        int32_t lg = 0;
        while ((1 << lg) < n_split[l]) {
            ++lg;
        }
        key |= static_cast<uint64_t>(lg) << (3 * l);
    }

    // eager prep: the anchor row (any anchor_embd pointer) and {pos, ring_lo}
    dk::block_prep(s.x, anchor_embd, anchor_is_raw ? s.tok_norm : nullptr, in.rms_eps, C, s.d_meta, pos, s.ring_lo,
                   stream);

    // rows 1 .. B - 1: the mask rows; then the layers (every position-dependent value read from d_meta)
    auto body = [&]() -> bool {
        bool ok = true;
        dk::copy_rows(s.x + C, C, s.mask, C, B - 1, C, stream);
        for (size_t l = 0; l < s.L.size(); ++l) {
            dspark_layer & dl = s.L[l];
            dk::rms_rows(s.x, C, dl.attn_norm, in.rms_eps, s.nrm, C, B, C, stream);
            ok = dk::gemv(dl.wq, s.nrm, C, s.q, qn, B, stream) && ok;
            ok = dk::gemv(dl.wk, s.nrm, C, s.k, kn, B, stream) && ok;
            ok = dk::gemv(dl.wv, s.nrm, C, s.v, kn, B, stream) && ok;
            dk::head_args hq;
            hq.v = s.q; hq.ldv = qn; hq.n_head = H; hq.hd = hd; hq.w = dl.q_norm; hq.eps = in.rms_eps;
            hq.rope = true; hq.theta = in.rope_theta; hq.pos0 = 0; hq.d_pos = s.d_meta;
            dk::head_norm_rope(hq, B, stream);
            dk::head_args hk = hq;
            hk.v = s.k; hk.ldv = kn; hk.n_head = KV; hk.w = dl.k_norm;
            hk.cache = dl.kc; hk.cells = dl.cells; hk.ring = dl.ring;
            dk::head_norm_rope(hk, B, stream);
            dk::head_args hv = hk;
            hv.v = s.v; hv.w = nullptr; hv.rope = false; hv.cache = dl.vc;
            dk::head_norm_rope(hv, B, stream);

            dk::attn_args aa;
            aa.q = s.q; aa.ldq = qn; aa.kc = dl.kc; aa.vc = dl.vc; aa.cells = dl.cells; aa.ring = dl.ring;
            aa.n_q = H; aa.n_kv = KV; aa.hd = hd; aa.scale = scale;
            aa.d_meta  = s.d_meta;
            aa.swa_w   = dl.swa ? in.n_swa : 0;
            aa.n_split = n_split[l];
            dk::attention(aa, B, s.part, s.ao, qn, stream);
            ok = dk::gemv(dl.wo, s.ao, qn, s.a, C, B, stream) && ok;
            dk::add_rows(s.x, s.a, B, C, stream);

            dk::rms_rows(s.x, C, dl.ffn_norm, in.rms_eps, s.nrm, C, B, C, stream);
            ok = dk::gemv(dl.gate, s.nrm, C, s.g, F, B, stream) && ok;
            ok = dk::gemv(dl.up, s.nrm, C, s.u, F, B, stream) && ok;
            dk::silu_mul(s.g, s.u, B, F, stream);
            ok = dk::gemv(dl.down, s.g, F, s.a, C, B, stream) && ok;
            dk::add_rows(s.x, s.a, B, C, stream);
        }
        dk::rms_rows(s.x, C, s.out_norm, in.rms_eps, s.hid, C, B, C, stream);
        return ok;
    };

    if (s.use_graphs) {
        cudaGraphExec_t exec = nullptr;
        for (const auto & kv : s.g_fwd) {
            if (kv.first == key) {
                exec = kv.second;
                break;
            }
        }
        if (!exec && s.g_fwd.size() < k_max_fwd_graphs) {
            if (capture_graph(st, body, exec)) {
                s.g_fwd.emplace_back(key, exec);
            } else {
                s.graph_failed("forward_block");
            }
        }
        if (exec) {
            return cudaGraphLaunch(exec, st) == cudaSuccess && cudaGetLastError() == cudaSuccess;
        }
    }
    const bool ok = body();
    return ok && cudaGetLastError() == cudaSuccess;
}

bool dspark_drafter::markov_draft_async(int32_t anchor_token, int32_t n_draft, const float * logits, int64_t ld,
                                        void * stream) {
    impl & s = *p_;
    if (!s.loaded || !s.fold_done || n_draft < 1 || n_draft > s.nd_max) {
        return false;
    }
    if (!logits) {
        logits = s.base;
        ld     = s.base_ld;
    }
    const dspark_info & in = s.info;
    dev_guard           dg(s.device);
    const int32_t       C = in.n_embd, R = in.markov_rank;
    const float *       f_rnn = in.has_markov_context ? s.frnn_row(s.kv_pos - 1) : nullptr;
    if (in.has_markov_context && !f_rnn) {
        return false;
    }
    const float        cap = in.has_markov_context ? in.softcap : 0.0f; // llama.cpp: softcap after the bias with f_rnn only
    const cudaStream_t st  = static_cast<cudaStream_t>(stream);
    const int32_t      n_vocab = std::min(s.n_vocab_out, s.w2.rows);
    const int32_t      slot    = in.has_markov_context ? (s.kv_pos - 1) % k_frnn_ring : -1;
    int32_t *          d_slot  = s.d_meta + 2;

    // eager prep: prev = the anchor, state = 0, the f_rnn ring slot of position kv_pos - 1
    dk::markov_prep(s.d_prev, anchor_token, s.state, R, d_slot, slot, stream);

    auto body = [&]() -> bool {
        for (int32_t j = 0; j < n_draft; ++j) {
            const int32_t i  = s.beg + j;
            const float * hi = s.hid + static_cast<int64_t>(i) * C;
            if (!dk::markov_joint_ring(s.state, s.w1, s.d_prev, hi, in.has_markov_context ? s.frnn : nullptr, d_slot, R,
                                       C, s.joint, stream)) {
                return false;
            }
            const float * lat = s.joint + R; // a plain Markov head: the bias reads markov_w1[prev] itself
            if (in.rnn_head) {
                if (!dk::gemv(s.jp, s.joint, s.jp.cols, s.gj, 3 * R, 1, stream)) {
                    return false;
                }
                dk::markov_gru(s.gj, s.jp_b, s.state, s.latent, R, stream);
                lat = s.latent;
            }
            // col = softcap(base_j + w2 latent + w2.bias), argmax fused into the w2 GEMV
            if (!dk::gemv_argmax(s.w2, lat, logits + static_cast<int64_t>(j) * ld, s.w2_b, n_vocab, cap, s.am_v,
                                 s.am_i, s.d_tok + j, s.d_prev, stream)) {
                return false;
            }
        }
        return true;
    };

    // the graph bakes the logits pointer: base_logits() only
    if (s.use_graphs && logits == s.base && ld == s.base_ld) {
        cudaGraphExec_t & exec = s.g_mk[n_draft];
        if (!exec && !capture_graph(st, body, exec)) {
            s.graph_failed("markov_draft");
        }
        if (exec) {
            return cudaGraphLaunch(exec, st) == cudaSuccess && cudaGetLastError() == cudaSuccess;
        }
    }
    const bool ok = body();
    return ok && cudaGetLastError() == cudaSuccess;
}

bool dspark_drafter::markov_draft(int32_t anchor_token, int32_t n_draft, const float * logits, int64_t ld,
                                  dspark_draft_out & out, void * stream) {
    out.n = 0;
    if (!markov_draft_async(anchor_token, n_draft, logits, ld, stream)) {
        return false;
    }
    dev_guard          dg(p_->device);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(out.tokens, p_->d_tok, static_cast<size_t>(n_draft) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                        st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
    }
    out.n = n_draft;
    return true;
}

bool dspark_drafter::draft_block(int32_t pos, int32_t anchor_token, const float * anchor_embd, bool anchor_is_raw,
                                 int32_t max_d, const qmat & lm_head, dspark_draft_out & out, void * stream) {
    impl & s = *p_;
    out.n    = 0;
    const int32_t n = std::min(max_d, s.nd_max);
    if (n < 1 || lm_head.cols != s.info.n_embd || lm_head.rows < s.n_vocab_out) {
        return false;
    }
    if (!forward_block(pos, anchor_embd, anchor_is_raw, n, stream)) {
        return false;
    }
    dev_guard dg(s.device);
    qmat      lm = lm_head;
    lm.rows      = s.n_vocab_out; // the padded rows past the vocabulary are never drafted
    if (!dk::gemv(lm, draft_hidden(), s.info.n_embd, s.base, static_cast<int32_t>(s.base_ld), n, stream)) {
        return false;
    }
    return markov_draft(anchor_token, n, s.base, s.base_ld, out, stream);
}

} // namespace fn::inkling2
