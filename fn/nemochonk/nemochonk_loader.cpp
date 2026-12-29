// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#include "fn/nemochonk/nemochonk.h"

#include "fn/borrowed/gguf_meta.h"
#include "fn/borrowed/gguf_tensors.h"

#include <cstdio>
#include <sys/stat.h>
#include <unordered_map>

namespace fn::nemochonk {

namespace {

bool is_supported_trunk_quant(const std::string & raw_type) {
    const std::string type_name = normalize_quant_name(raw_type);
    return type_name == "q8_0"    || type_name == "q6_k"    || type_name == "q5_k"    ||
           type_name == "q4_k"    || type_name == "q3_k"    || type_name == "q2_k"    ||
           type_name == "q5_0"    || type_name == "q5_1"    || type_name == "q4_0"    ||
           type_name == "q4_1"    || type_name == "iq4_xs"  || type_name == "iq4_nl"  ||
           type_name == "iq3_s"   || type_name == "iq3_xxs" || type_name == "iq2_s"   ||
           type_name == "iq2_xs"  || type_name == "iq2_xxs" || type_name == "f16"     ||
           type_name == "bf16"    || type_name == "f32";
}

bool is_supported_float_quant(const std::string & raw_type) {
    const std::string type_name = normalize_quant_name(raw_type);
    return type_name == "f32" || type_name == "f16" || type_name == "bf16";
}

bool require_tensor(
        const std::unordered_map<std::string, const NemochonkTensorEntry *> & by_name,
        const std::string & name,
        const char * expected_type,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        std::string & err) {
    auto it = by_name.find(name);
    if (it == by_name.end()) {
        err = "missing expected nemochonk tensor: " + name;
        return false;
    }
    const NemochonkTensorEntry & t = *it->second;
    if (expected_type != nullptr && t.type_name != normalize_quant_name(expected_type)) {
        err = "nemochonk tensor '" + name + "' has unsupported type '" + t.type_name +
              "' (expected '" + expected_type + "')";
        return false;
    }
    if ((ne0 > 0 && t.ne[0] != ne0) || (ne1 > 0 && t.ne[1] != ne1) || (ne2 > 0 && t.ne[2] != ne2)) {
        err = "nemochonk tensor '" + name + "' has unexpected shape [" +
              std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) + ", " + std::to_string(t.ne[2]) +
              "] (expected [" + std::to_string(ne0) + ", " + std::to_string(ne1) + ", " + std::to_string(ne2) + "])";
        return false;
    }
    return true;
}

bool require_trunk_tensor(
        const std::unordered_map<std::string, const NemochonkTensorEntry *> & by_name,
        const std::string & name,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        std::string & err) {
    if (!require_tensor(by_name, name, nullptr, ne0, ne1, ne2, err)) return false;
    const NemochonkTensorEntry & t = *by_name.at(name);
    if (!is_supported_trunk_quant(t.type_name)) {
        err = "nemochonk trunk tensor '" + name + "' has unsupported quant type '" + t.type_name + "'";
        return false;
    }
    return true;
}

bool require_expert_tensor(
        const std::unordered_map<std::string, const NemochonkTensorEntry *> & by_name,
        const std::string & name,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        ExpertFmt & out_fmt,
        std::string & err) {
    if (!require_tensor(by_name, name, nullptr, ne0, ne1, ne2, err)) return false;
    const NemochonkTensorEntry & t = *by_name.at(name);
    if (!expert_fmt_from_name(t.type_name, out_fmt)) {
        err = "nemochonk routed expert tensor '" + name + "' has unsupported quant type '" + t.type_name +
              "' (supported: mxfp4, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq4_xs, q2_k, q3_k, q4_k, q5_k, q6_k)";
        return false;
    }
    return true;
}

std::string blk_name(int layer, const char * suffix) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "blk.%d.%s", layer, suffix);
    return std::string(buf);
}

} // namespace

bool load_manifest(const std::string & gguf_path, NemochonkManifest & out, std::string & err) {
    out = NemochonkManifest{};
    out.path = gguf_path;

    struct stat st{};
    if (::stat(gguf_path.c_str(), &st) != 0 || st.st_size <= 0) {
        err = "cannot stat nemochonk GGUF: " + gguf_path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    fnfl_gguf_meta meta;
    if (!fnfl_gguf_read_meta(gguf_path, meta, err)) {
        return false;
    }
    if (meta.arch != "nemochonk") {
        err = "expected general.architecture == 'nemochonk', got '" + meta.arch + "'";
        return false;
    }

    auto & c = out.cfg;
    c.n_layer       = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.block_count");
    c.n_layer_nextn = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.nextn_predict_layers");
    if (c.n_layer_nextn < 0) c.n_layer_nextn = 0;
    c.n_trunk_layers = c.n_layer - c.n_layer_nextn;
    c.n_ctx_train   = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.context_length");
    c.n_embd        = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.embedding_length");
    c.n_vocab       = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.vocab_size");
    c.n_hc          = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.hyper_connection.count");

    c.n_head           = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.attention.head_count");
    c.d_head           = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.attention.key_length");
    c.indexer_n_head   = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.attention.indexer.head_count");
    c.indexer_head_dim = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.attention.indexer.key_length");
    c.indexer_top_k    = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.attention.indexer.top_k");

    c.ssm_n_group = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.ssm.group_count");
    c.ssm_d_state = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.ssm.state_size");
    c.ssm_d_inner = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.ssm.inner_size");
    c.ssm_conv_k  = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.ssm.conv_kernel");

    c.n_expert        = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.expert_count");
    c.n_expert_used   = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.expert_used_count");
    c.n_expert_shared = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.expert_shared_count");
    c.moe_latent_size = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.moe_latent_size");
    c.expert_gating_func = (int32_t) fnfl_gguf_read_int(gguf_path, "nemochonk.expert_gating_func");

    double fval = 0.0;
    if (fnfl_gguf_read_float(gguf_path, "nemochonk.expert_weights_scale", fval)) {
        c.expert_weights_scale = (float) fval;
    }
    if (fnfl_gguf_read_float(gguf_path, "nemochonk.attention.layer_norm_rms_epsilon", fval)) {
        c.rms_eps = (float) fval;
    }
    if (fnfl_gguf_read_float(gguf_path, "nemochonk.attention.layer_norm_epsilon", fval)) {
        c.ln_eps = (float) fval;
    }
    std::vector<bool> bvals;
    if (fnfl_gguf_read_bools(gguf_path, "nemochonk.expert_weights_norm", bvals) && !bvals.empty()) {
        c.expert_weights_norm = bvals[0];
    }
    std::string bias_space;
    if (!fnfl_gguf_read_string(gguf_path, "nemochonk.router_bias_space", bias_space) ||
        (bias_space != "score" && bias_space != "logit")) {
        err = "unsupported or missing nemochonk.router_bias_space: '" + bias_space + "'";
        return false;
    }
    c.router_bias_on_logits = (bias_space == "logit");

    // Validate Volta kernel geometry constants so incompatible checkpoints fail cleanly at load time.
    if (c.n_layer <= 0 || c.n_trunk_layers <= 0 || c.n_layer_nextn > 1 ||
        c.n_embd != 3072 || c.n_vocab <= 0 || (c.n_vocab % 2) != 0 ||
        c.n_hc != 3 || c.n_head != 16 || c.d_head != 256 ||
        c.indexer_n_head != 4 || c.indexer_head_dim != 128 || c.indexer_top_k <= 0 || c.indexer_top_k > 2048 ||
        c.ssm_n_group != 24 || c.ssm_d_state != 128 || c.ssm_conv_k != 4 ||
        c.ssm_d_inner != 64 * c.ssm_n_group ||
        c.n_expert != 512 || c.n_expert_used != 10 || c.moe_latent_size != 768) {
        err = "unsupported nemochonk hyperparameter configuration for NemoChonk-Volta kernels";
        return false;
    }

    std::vector<int64_t> ff_arr, ff_exp_arr, kv_arr;
    if (!fnfl_gguf_read_ints(gguf_path, "nemochonk.feed_forward_length", ff_arr) ||
        !fnfl_gguf_read_ints(gguf_path, "nemochonk.expert_feed_forward_length", ff_exp_arr) ||
        !fnfl_gguf_read_ints(gguf_path, "nemochonk.attention.head_count_kv", kv_arr)) {
        err = "missing per-layer nemochonk arrays (feed_forward_length / expert_feed_forward_length / head_count_kv)";
        return false;
    }
    if ((int32_t) ff_arr.size() < c.n_layer || (int32_t) ff_exp_arr.size() < c.n_layer ||
        (int32_t) kv_arr.size() < c.n_layer) {
        err = "per-layer nemochonk array shorter than block_count";
        return false;
    }

    fnfl_gguf_dir dir;
    if (!fnfl_gguf_read_dir(gguf_path, dir, err)) {
        return false;
    }

    std::unordered_map<std::string, const NemochonkTensorEntry *> by_name;
    by_name.reserve(dir.tensors.size());
    out.tensors.reserve(dir.tensors.size());
    for (const auto & t : dir.tensors) {
        if (t.offset > file_size || t.bytes > file_size - t.offset) {
            err = "nemochonk tensor '" + t.name + "' extends past end of GGUF file (" +
                  std::to_string(t.offset) + " + " + std::to_string(t.bytes) + " > " +
                  std::to_string(file_size) + ")";
            return false;
        }
        NemochonkTensorEntry e;
        e.name = t.name;
        e.type_name = normalize_quant_name(t.type_name);
        for (int k = 0; k < 4; ++k) e.ne[k] = t.ne[k];
        e.offset = t.offset;
        e.bytes = t.bytes;
        out.total_tensor_bytes += t.bytes;
        out.tensors.push_back(std::move(e));
    }
    for (const auto & e : out.tensors) {
        by_name[e.name] = &e;
    }

    const bool has_trunk_blk0 = (by_name.find("blk.0.attn_norm.weight") != by_name.end());
    c.is_mtp          = (c.n_layer_nextn > 0) && !has_trunk_blk0;
    c.has_bundled_mtp = (c.n_layer_nextn > 0) && has_trunk_blk0;

    c.n_ff.resize(c.n_layer);
    c.n_ff_exp.resize(c.n_layer);
    c.n_head_kv.resize(c.n_layer);
    c.layer_kind.resize(c.n_layer);
    c.moe_up_fmt.assign(c.n_layer, ExpertFmt::MXFP4);
    c.moe_dn_fmt.assign(c.n_layer, ExpertFmt::MXFP4);

    const int32_t start_layer = c.is_mtp ? c.n_trunk_layers : 0;
    for (int32_t i = 0; i < c.n_layer; ++i) {
        c.n_ff[i]      = (int32_t) ff_arr[i];
        c.n_ff_exp[i]  = (int32_t) ff_exp_arr[i];
        c.n_head_kv[i] = (int32_t) kv_arr[i];
        if ((c.is_mtp || c.has_bundled_mtp) && i >= c.n_trunk_layers) {
            c.layer_kind[i] = LayerKind::MTP_DSA_MOE;
            out.count_mtp++;
        } else if (c.n_head_kv[i] == 0) {
            if (c.n_ff[i] > 0) {
                c.layer_kind[i] = LayerKind::GDP_DENSE;
                if (i >= start_layer) out.count_gdp_dense++;
            } else if (c.n_ff_exp[i] > 0) {
                c.layer_kind[i] = LayerKind::GDP_MOE;
                if (i >= start_layer) out.count_gdp_moe++;
            } else {
                c.layer_kind[i] = LayerKind::GDP_ONLY;
                if (i >= start_layer) out.count_gdp_only++;
            }
        } else {
            c.layer_kind[i] = LayerKind::DSA_MOE;
            if (i >= start_layer) out.count_dsa_moe++;
        }
    }

    const int64_t D = c.n_embd;
    const int64_t V = c.n_vocab;
    const int64_t D_lat = c.moe_latent_size;

    if (!require_trunk_tensor(by_name, "token_embd.weight", D, V, 1, err)) return false;
    if (!require_trunk_tensor(by_name, "output.weight", D, V, 1, err)) return false;
    if (!c.is_mtp) {
        if (!require_tensor(by_name, "output_norm.weight", "f32", D, 1, 1, err)) return false;
        if (!require_tensor(by_name, "hc_head_read.weight", "f32", 3, 1, 1, err)) return false;
    }

    for (int32_t i = start_layer; i < c.n_layer; ++i) {
        if (!require_tensor(by_name, blk_name(i, "attn_norm.weight"), "f32", D, 1, 1, err)) return false;
        const LayerKind kind = c.layer_kind[i];
        if (kind == LayerKind::MTP_DSA_MOE) {
            if (!require_trunk_tensor(by_name, blk_name(i, "nextn.eh_proj.weight"), 2 * D, D, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "nextn.enorm.weight"), "f32", D, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "nextn.hnorm.weight"), "f32", D, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "nextn.shared_head_norm.weight"), "f32", D, 1, 1, err)) return false;
        } else {
            if (!require_tensor(by_name, blk_name(i, "hc_attn_read.weight"), "f32", 3, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "hc_attn_write.weight"), "f32", 3, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "hc_attn_mix.weight"), nullptr, 3, 3, 1, err)) return false;
            if (!is_supported_float_quant(by_name.at(blk_name(i, "hc_attn_mix.weight"))->type_name)) {
                err = "nemochonk hc_attn_mix tensor '" + blk_name(i, "hc_attn_mix.weight") + "' has unsupported type '" +
                      by_name.at(blk_name(i, "hc_attn_mix.weight"))->type_name + "'";
                return false;
            }
        }

        const bool is_gdp = (kind == LayerKind::GDP_DENSE || kind == LayerKind::GDP_ONLY || kind == LayerKind::GDP_MOE);
        if (is_gdp) {
            if (!require_trunk_tensor(by_name, blk_name(i, "attn_q.weight"), D, 3072, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "attn_k.weight"), D, 9216, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "attn_v.weight"), D, 4608, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "attn_gate.weight"), D, 1536, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "attn_output.weight"), 1536, D, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "ssm_conv1d.weight"), "f32", 4, 16896, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "ssm_alpha.weight"), D, 24, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "ssm_beta.weight"), D, 72, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "ssm_a.weight"), "f32", 24, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "ssm_dt.bias"), "f32", 24, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "ssm_norm.weight"), "f32", 1536, 1, 1, err)) return false;
        } else {
            if (!require_trunk_tensor(by_name, blk_name(i, "attn_q.weight"), D, 4096, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "attn_k.weight"), D, 256, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "attn_v.weight"), D, 256, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "attn_output.weight"), 4096, D, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "indexer.attn_q_b.weight"), D, 512, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "indexer.attn_k.weight"), D, 128, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "indexer.proj.weight"), D, 4, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "indexer.q_norm.weight"), "f32", D, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "indexer.q_norm.bias"), "f32", D, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "indexer.k_norm.weight"), "f32", 128, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "indexer.k_norm.bias"), "f32", 128, 1, 1, err)) return false;
        }

        if (kind == LayerKind::GDP_DENSE) {
            if (c.n_ff[i] != 12288) {
                err = "unsupported nemochonk dense FFN width at layer " + std::to_string(i) +
                      ": " + std::to_string(c.n_ff[i]) + " (expected 12288)";
                return false;
            }
            if (!require_tensor(by_name, blk_name(i, "ffn_norm.weight"), "f32", D, 1, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "ffn_up.weight"), D, 12288, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "ffn_down.weight"), 12288, D, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "hc_ffn_read.weight"), "f32", 3, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "hc_ffn_write.weight"), "f32", 3, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "hc_ffn_mix.weight"), nullptr, 3, 3, 1, err)) return false;
            if (!is_supported_float_quant(by_name.at(blk_name(i, "hc_ffn_mix.weight"))->type_name)) {
                err = "nemochonk hc_ffn_mix tensor '" + blk_name(i, "hc_ffn_mix.weight") + "' has unsupported type '" +
                      by_name.at(blk_name(i, "hc_ffn_mix.weight"))->type_name + "'";
                return false;
            }
        } else if (kind == LayerKind::DSA_MOE || kind == LayerKind::GDP_MOE || kind == LayerKind::MTP_DSA_MOE) {
            if (c.n_ff_exp[i] != 4096) {
                err = "unsupported nemochonk MoE expert FFN width at layer " + std::to_string(i) +
                      ": " + std::to_string(c.n_ff_exp[i]) + " (expected 4096)";
                return false;
            }
            if (!require_tensor(by_name, blk_name(i, "ffn_norm.weight"), "f32", D, 1, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "ffn_gate_inp.weight"), nullptr, D, c.n_expert, 1, err)) return false;
            if (!is_supported_float_quant(by_name.at(blk_name(i, "ffn_gate_inp.weight"))->type_name)) {
                err = "nemochonk router tensor '" + blk_name(i, "ffn_gate_inp.weight") + "' has unsupported type '" +
                      by_name.at(blk_name(i, "ffn_gate_inp.weight"))->type_name + "'";
                return false;
            }
            if (!require_tensor(by_name, blk_name(i, "exp_probs_b.bias"), "f32", c.n_expert, 1, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "ffn_latent_down.weight"), D, D_lat, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "ffn_latent_up.weight"), D_lat, D, 1, err)) return false;
            if (!require_tensor(by_name, blk_name(i, "ffn_routed_norm.weight"), "f32", D_lat, 1, 1, err)) return false;
            if (!require_expert_tensor(by_name, blk_name(i, "ffn_up_exps.weight"), D_lat, 4096, c.n_expert, c.moe_up_fmt[i], err)) return false;
            if (!require_expert_tensor(by_name, blk_name(i, "ffn_down_exps.weight"), 4096, D_lat, c.n_expert, c.moe_dn_fmt[i], err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "ffn_up_shexp.weight"), D, 4096, 1, err)) return false;
            if (!require_trunk_tensor(by_name, blk_name(i, "ffn_down_shexp.weight"), 4096, D, 1, err)) return false;
            if (kind != LayerKind::MTP_DSA_MOE) {
                if (!require_tensor(by_name, blk_name(i, "ffn_pre_exp_norm.weight"), "f32", D, 1, 1, err)) return false;
                if (!require_tensor(by_name, blk_name(i, "hc_moe_read.weight"), "f32", 3, 1, 1, err)) return false;
                if (!require_tensor(by_name, blk_name(i, "hc_ffn_read.weight"), "f32", 3, 1, 1, err)) return false;
                if (!require_tensor(by_name, blk_name(i, "hc_ffn_write.weight"), "f32", 3, 1, 1, err)) return false;
                if (!require_tensor(by_name, blk_name(i, "hc_ffn_mix.weight"), "f32", 3, 3, 1, err)) return false;
            }
        }
    }

    return true;
}

std::string format_manifest_summary(const NemochonkManifest & m) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "nemochonk (%s): layers=%d (GDP+Dense=%d, GDP-only=%d, DSA+MoE=%d, GDP+MoE=%d, MTP=%d), "
        "embd=%d, vocab=%d, experts=%d(top-%d, lat=%d, scale=%.2f), "
        "tensors=%zu, weights=%.3f GB (TP=2 ~%.2f GB/card)",
        m.cfg.is_mtp ? "MTP" : (m.cfg.has_bundled_mtp ? "trunk+MTP" : "trunk"),
        m.cfg.n_layer,
        m.count_gdp_dense, m.count_gdp_only, m.count_dsa_moe, m.count_gdp_moe, m.count_mtp,
        m.cfg.n_embd, m.cfg.n_vocab,
        m.cfg.n_expert, m.cfg.n_expert_used, m.cfg.moe_latent_size, m.cfg.expert_weights_scale,
        m.tensors.size(),
        (double) m.total_tensor_bytes / 1e9,
        (double) m.total_tensor_bytes / 2e9);
    return std::string(buf);
}

} // namespace fn::nemochonk
