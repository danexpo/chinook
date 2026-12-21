// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
#include "fn/nemochonk/nemochonk.h"

#include "fn/borrowed/gguf_meta.h"
#include "fn/borrowed/gguf_tensors.h"

#include <cstdio>
#include <unordered_map>

namespace fn::nemochonk {

namespace {

bool require_tensor(
        const std::unordered_map<std::string, const fnfl_gguf_tensor *> & by_name,
        const std::string & name,
        std::string & err) {
    if (by_name.find(name) == by_name.end()) {
        err = "missing expected nemochonk tensor: " + name;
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

    if (c.n_layer <= 0 || c.n_embd <= 0 || c.ssm_d_state != 128 || c.ssm_conv_k != 4 || c.n_hc != 3 ||
        c.ssm_d_inner != 64 * c.ssm_n_group) {
        err = "unsupported nemochonk hyperparameter configuration";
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

    std::unordered_map<std::string, const fnfl_gguf_tensor *> by_name;
    by_name.reserve(dir.tensors.size());
    out.tensors.reserve(dir.tensors.size());
    for (const auto & t : dir.tensors) {
        by_name[t.name] = &t;
        NemochonkTensorEntry e;
        e.name = t.name;
        e.type_name = t.type_name;
        for (int k = 0; k < 4; ++k) e.ne[k] = t.ne[k];
        e.offset = t.offset;
        e.bytes = t.bytes;
        out.total_tensor_bytes += t.bytes;
        out.tensors.push_back(std::move(e));
    }

    const bool has_trunk_blk0 = (by_name.find("blk.0.attn_norm.weight") != by_name.end());
    c.is_mtp          = (c.n_layer_nextn > 0) && !has_trunk_blk0;
    c.has_bundled_mtp = (c.n_layer_nextn > 0) && has_trunk_blk0;

    c.n_ff.resize(c.n_layer);
    c.n_ff_exp.resize(c.n_layer);
    c.n_head_kv.resize(c.n_layer);
    c.layer_kind.resize(c.n_layer);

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

    if (!require_tensor(by_name, "token_embd.weight", err)) return false;
    if (!require_tensor(by_name, "output.weight", err)) return false;
    if (!c.is_mtp) {
        if (!require_tensor(by_name, "output_norm.weight", err)) return false;
        if (!require_tensor(by_name, "hc_head_read.weight", err)) return false;
    }

    for (int32_t i = start_layer; i < c.n_layer; ++i) {
        if (!require_tensor(by_name, blk_name(i, "attn_norm.weight"), err)) return false;
        const LayerKind kind = c.layer_kind[i];
        if (kind == LayerKind::MTP_DSA_MOE) {
            if (!require_tensor(by_name, blk_name(i, "nextn.eh_proj.weight"), err)) return false;
            if (!require_tensor(by_name, blk_name(i, "nextn.enorm.weight"), err)) return false;
            if (!require_tensor(by_name, blk_name(i, "nextn.hnorm.weight"), err)) return false;
            if (!require_tensor(by_name, blk_name(i, "nextn.shared_head_norm.weight"), err)) return false;
        } else {
            if (!require_tensor(by_name, blk_name(i, "hc_attn_read.weight"), err)) return false;
            if (!require_tensor(by_name, blk_name(i, "hc_attn_write.weight"), err)) return false;
            if (!require_tensor(by_name, blk_name(i, "hc_attn_mix.weight"), err)) return false;
        }

        const bool is_gdp = (kind == LayerKind::GDP_DENSE || kind == LayerKind::GDP_ONLY || kind == LayerKind::GDP_MOE);
        if (is_gdp) {
            for (const char * s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                                   "attn_output.weight", "ssm_conv1d.weight", "ssm_alpha.weight", "ssm_beta.weight",
                                   "ssm_a.weight", "ssm_dt.bias", "ssm_norm.weight"}) {
                if (!require_tensor(by_name, blk_name(i, s), err)) return false;
            }
        } else {
            for (const char * s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                   "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.proj.weight",
                                   "indexer.q_norm.weight", "indexer.q_norm.bias",
                                   "indexer.k_norm.weight", "indexer.k_norm.bias"}) {
                if (!require_tensor(by_name, blk_name(i, s), err)) return false;
            }
        }

        if (kind == LayerKind::GDP_DENSE) {
            for (const char * s : {"ffn_norm.weight", "ffn_up.weight", "ffn_down.weight",
                                   "hc_ffn_read.weight", "hc_ffn_write.weight", "hc_ffn_mix.weight"}) {
                if (!require_tensor(by_name, blk_name(i, s), err)) return false;
            }
        } else if (kind == LayerKind::DSA_MOE || kind == LayerKind::GDP_MOE || kind == LayerKind::MTP_DSA_MOE) {
            for (const char * s : {"ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias",
                                   "ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_routed_norm.weight",
                                   "ffn_up_exps.weight", "ffn_down_exps.weight",
                                   "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
                if (!require_tensor(by_name, blk_name(i, s), err)) return false;
            }
            if (kind != LayerKind::MTP_DSA_MOE) {
                for (const char * s : {"ffn_pre_exp_norm.weight", "hc_moe_read.weight",
                                       "hc_ffn_read.weight", "hc_ffn_write.weight", "hc_ffn_mix.weight"}) {
                    if (!require_tensor(by_name, blk_name(i, s), err)) return false;
                }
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
