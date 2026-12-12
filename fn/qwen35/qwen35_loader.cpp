// Dynamic multi-shard GGUF loader for Qwen3.5 / Qwen3.8 dense-hybrid models (TP=1 and TP=2).

#include "fn/qwen35/qwen35_types.h"
#include "fn/qwen35/qwen35_kernels.cuh"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/borrowed/lora_merge.h"
#include "fn/kernels/experts/grids.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace fn::qwen35 {
namespace {

bool cuda_ok(cudaError_t e, const char * what, std::string & err) {
    if (e == cudaSuccess) return true;
    err = std::string("qwen35: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

struct mapped_shard {
    int            fd   = -1;
    const uint8_t *base = nullptr;
    size_t         size = 0;

    ~mapped_shard() {
        if (base != nullptr && base != MAP_FAILED) {
            munmap(const_cast<uint8_t *>(base), size);
        }
        if (fd >= 0) close(fd);
    }
};

struct tensor_loc {
    int32_t          shard = 0;
    fnfl_gguf_tensor info;
    qfmt             fmt   = qfmt::unknown;
    std::string      dst_type_name; // resident type name (equals info.type_name unless promoted for LoRA merge)
};

constexpr size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// A planned copy from a mapped shard (or streaming LoRA merge producer) into a card's contiguous weight slab
struct copy_op {
    const uint8_t * src   = nullptr;
    size_t          dst   = 0;
    size_t          bytes = 0;
    std::function<bool(uint8_t * out, size_t bytes, std::string & err)> fill;
};

struct slab_builder {
    size_t               cursor = 0;
    std::vector<copy_op> ops;
    // Small host staging for non-contiguous sliced tensors (e.g. row-parallel or GDN modulo-striped)
    std::vector<std::vector<uint8_t>> staged;

    size_t add_raw(const uint8_t * src, size_t bytes) {
        const size_t off = align256(cursor);
        cursor = off + bytes;
        ops.push_back({src, off, bytes, nullptr});
        return off;
    }

    size_t add_staged(std::vector<uint8_t> && buf) {
        const size_t off = align256(cursor);
        const size_t sz  = buf.size();
        cursor = off + sz;
        staged.push_back(std::move(buf));
        ops.push_back({staged.back().data(), off, sz, nullptr});
        return off;
    }

    size_t add_fill(size_t bytes, std::function<bool(uint8_t *, size_t, std::string &)> fn) {
        const size_t off = align256(cursor);
        cursor = off + bytes;
        ops.push_back({nullptr, off, bytes, std::move(fn)});
        return off;
    }
};

// Slice a 2D tensor [cols, rows] along rows using contiguous [row0, row0 + n_rows)
qmat plan_row_slice(slab_builder & sb, const tensor_loc & tl, const uint8_t * shard_base,
                    int32_t row0, int32_t n_rows, size_t & out_off, fnfl_lora_set * loras = nullptr) {
    const int32_t cols  = static_cast<int32_t>(tl.info.ne[0]);
    const int64_t rb    = qfmt_row_bytes(tl.fmt, cols);
    const size_t  bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(rb);
    if (loras != nullptr && loras->has_target(tl.info.name)) {
        const uint8_t * src_base = shard_base + tl.info.offset;
        const std::string tname  = tl.info.name;
        const std::string stype  = tl.info.type_name;
        const std::string dtype  = tl.dst_type_name;
        const int64_t     ne0    = tl.info.ne[0];
        const int64_t     ne1    = tl.info.ne[1];
        out_off = sb.add_fill(bytes, [=](uint8_t * out, size_t n, std::string & err) {
            return loras->merge_2d_slice(tname, src_base, stype, dtype, ne0, ne1, {{row0, n_rows}}, {{0, cols}}, out, n, err);
        });
        loras->mark_consumed(tl.info.name);
        return {nullptr, tl.fmt, n_rows, cols, static_cast<int32_t>(rb)};
    }
    const uint8_t * p = shard_base + tl.info.offset + static_cast<size_t>(row0) * rb;
    out_off = sb.add_raw(p, bytes);
    return {nullptr, tl.fmt, n_rows, cols, static_cast<int32_t>(rb)};
}

// Slice a 2D tensor [cols, rows] along cols (row-parallel) taking byte segments [(c0, cn), ...] per row
qmat plan_col_stripes(slab_builder & sb, const tensor_loc & tl, const uint8_t * shard_base,
                      const std::vector<std::pair<int32_t, int32_t>> & col_ranges, size_t & out_off,
                      fnfl_lora_set * loras = nullptr) {
    const int32_t total_cols = static_cast<int32_t>(tl.info.ne[0]);
    const int32_t rows       = static_cast<int32_t>(tl.info.ne[1]);
    int32_t dst_cols = 0;
    for (auto [c0, cn] : col_ranges) dst_cols += cn;
    const int64_t dst_rb = qfmt_row_bytes(tl.fmt, dst_cols);
    if (loras != nullptr && loras->has_target(tl.info.name)) {
        const uint8_t * src_base = shard_base + tl.info.offset;
        const std::string tname  = tl.info.name;
        const std::string stype  = tl.info.type_name;
        const std::string dtype  = tl.dst_type_name;
        const int64_t     ne0    = tl.info.ne[0];
        const int64_t     ne1    = tl.info.ne[1];
        const size_t      bytes  = static_cast<size_t>(rows) * static_cast<size_t>(dst_rb);
        out_off = sb.add_fill(bytes, [=](uint8_t * out, size_t n, std::string & err) {
            return loras->merge_2d_slice(tname, src_base, stype, dtype, ne0, ne1, {{0, rows}}, col_ranges, out, n, err);
        });
        loras->mark_consumed(tl.info.name);
        return {nullptr, tl.fmt, rows, dst_cols, static_cast<int32_t>(dst_rb)};
    }

    const int64_t src_rb = qfmt_row_bytes(tl.fmt, total_cols);
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * dst_rb);
    const uint8_t * src_base = shard_base + tl.info.offset;
    for (int32_t r = 0; r < rows; ++r) {
        const uint8_t * sr = src_base + static_cast<size_t>(r) * src_rb;
        uint8_t *       dr = buf.data() + static_cast<size_t>(r) * dst_rb;
        size_t          doff = 0;
        for (auto [c0, cn] : col_ranges) {
            const size_t sb_off = static_cast<size_t>(qfmt_row_bytes(tl.fmt, c0));
            const size_t sb_len = static_cast<size_t>(qfmt_row_bytes(tl.fmt, cn));
            std::memcpy(dr + doff, sr + sb_off, sb_len);
            doff += sb_len;
        }
    }
    out_off = sb.add_staged(std::move(buf));
    return {nullptr, tl.fmt, rows, dst_cols, static_cast<int32_t>(dst_rb)};
}

// Slice a 2D tensor [cols, rows] along rows taking multiple row ranges [(r0, rn), ...]
qmat plan_row_stripes(slab_builder & sb, const tensor_loc & tl, const uint8_t * shard_base,
                      const std::vector<std::pair<int32_t, int32_t>> & row_ranges, size_t & out_off,
                      fnfl_lora_set * loras = nullptr) {
    const int32_t cols = static_cast<int32_t>(tl.info.ne[0]);
    const int64_t rb   = qfmt_row_bytes(tl.fmt, cols);
    int32_t dst_rows = 0;
    for (auto [r0, rn] : row_ranges) dst_rows += rn;
    if (loras != nullptr && loras->has_target(tl.info.name)) {
        const uint8_t * src_base = shard_base + tl.info.offset;
        const std::string tname  = tl.info.name;
        const std::string stype  = tl.info.type_name;
        const std::string dtype  = tl.dst_type_name;
        const int64_t     ne0    = tl.info.ne[0];
        const int64_t     ne1    = tl.info.ne[1];
        const size_t      bytes  = static_cast<size_t>(dst_rows) * static_cast<size_t>(rb);
        out_off = sb.add_fill(bytes, [=](uint8_t * out, size_t n, std::string & err) {
            return loras->merge_2d_slice(tname, src_base, stype, dtype, ne0, ne1, row_ranges, {{0, cols}}, out, n, err);
        });
        loras->mark_consumed(tl.info.name);
        return {nullptr, tl.fmt, dst_rows, cols, static_cast<int32_t>(rb)};
    }

    std::vector<uint8_t> buf(static_cast<size_t>(dst_rows) * rb);
    const uint8_t * src_base = shard_base + tl.info.offset;
    size_t doff = 0;
    for (auto [r0, rn] : row_ranges) {
        const size_t len = static_cast<size_t>(rn) * rb;
        std::memcpy(buf.data() + doff, src_base + static_cast<size_t>(r0) * rb, len);
        doff += len;
    }
    out_off = sb.add_staged(std::move(buf));
    return {nullptr, tl.fmt, dst_rows, cols, static_cast<int32_t>(rb)};
}

// Slice a 1D F32 tensor taking ranges [(i0, n), ...]
size_t plan_f32_stripes(slab_builder & sb, const tensor_loc & tl, const uint8_t * shard_base,
                        const std::vector<std::pair<int32_t, int32_t>> & ranges) {
    int32_t total = 0;
    for (auto [i0, n] : ranges) total += n;
    std::vector<uint8_t> buf(static_cast<size_t>(total) * 4);
    const uint8_t * src = shard_base + tl.info.offset;
    size_t doff = 0;
    for (auto [i0, n] : ranges) {
        std::memcpy(buf.data() + doff, src + static_cast<size_t>(i0) * 4, static_cast<size_t>(n) * 4);
        doff += static_cast<size_t>(n) * 4;
    }
    return sb.add_staged(std::move(buf));
}

// Slice 2D F32 ssm_conv1d [d_conv, conv_ch] taking channel ranges
size_t plan_conv1d_stripes(slab_builder & sb, const tensor_loc & tl, const uint8_t * shard_base,
                           int32_t d_conv, const std::vector<std::pair<int32_t, int32_t>> & ch_ranges) {
    int32_t total_ch = 0;
    for (auto [c0, cn] : ch_ranges) total_ch += cn;
    const size_t rb = static_cast<size_t>(d_conv) * 4;
    std::vector<uint8_t> buf(static_cast<size_t>(total_ch) * rb);
    const uint8_t * src = shard_base + tl.info.offset;
    size_t doff = 0;
    for (auto [c0, cn] : ch_ranges) {
        std::memcpy(buf.data() + doff, src + static_cast<size_t>(c0) * rb, static_cast<size_t>(cn) * rb);
        doff += static_cast<size_t>(cn) * rb;
    }
    return sb.add_staged(std::move(buf));
}

// Build V-head stripe ranges for card c (modulo-grouped over ssm_n_group so local head l reads group l % n_group_card)
std::vector<std::pair<int32_t, int32_t>> gdn_v_head_ranges(const hparams & hp, int32_t c, int32_t n_cards, int32_t scale) {
    if (n_cards == 1) {
        return {{0, hp.ssm_dt_rank * scale}};
    }
    const int32_t g_card = hp.ssm_n_group / n_cards; // 8
    const int32_t mult   = hp.ssm_dt_rank / hp.ssm_n_group; // 3 for 27B (48/16), 2 for 32/16
    std::vector<std::pair<int32_t, int32_t>> out;
    out.reserve(mult);
    for (int32_t m = 0; m < mult; ++m) {
        const int32_t h0 = m * hp.ssm_n_group + c * g_card;
        out.push_back({h0 * scale, g_card * scale});
    }
    return out;
}

// Build QKV channel ranges for card c: [Q_card | K_card | V_card]
std::vector<std::pair<int32_t, int32_t>> gdn_qkv_ranges(const hparams & hp, int32_t c, int32_t n_cards) {
    const int32_t kd = hp.ssm_n_group * hp.ssm_d_state; // 2048
    if (n_cards == 1) {
        return {{0, 2 * kd + hp.ssm_d_inner}};
    }
    const int32_t kd_card = kd / n_cards; // 1024
    std::vector<std::pair<int32_t, int32_t>> out;
    out.push_back({c * kd_card, kd_card});        // Q
    out.push_back({kd + c * kd_card, kd_card});   // K
    auto vr = gdn_v_head_ranges(hp, c, n_cards, hp.ssm_d_state);
    for (auto [v0, vn] : vr) {
        out.push_back({2 * kd + v0, vn});         // V stripes
    }
    return out;
}

struct layer_offs {
    size_t attn_norm = 0, post_attn_norm = 0;
    size_t attn_q = 0, attn_k = 0, attn_v = 0, attn_out = 0, attn_q_norm = 0, attn_k_norm = 0;
    size_t attn_qkv = 0, attn_gate = 0, ssm_alpha = 0, ssm_beta = 0;
    size_t ssm_a = 0, ssm_dt = 0, ssm_conv1d = 0, ssm_norm = 0, ssm_out = 0;
    size_t ffn_gate = 0, ffn_up = 0, ffn_down = 0;
};

struct mtp_offs {
    size_t enorm = 0, hnorm = 0, eh_proj = 0, shared_head_norm = 0;
    layer_offs block;
};

} // namespace

void free_card(card_ctx & c) {
    (void)cudaSetDevice(c.device);
    for (int32_t b = 1; b <= k_max_verify; ++b) {
        if (c.graph_exec[b]) {
            (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(c.graph_exec[b]));
            c.graph_exec[b] = nullptr;
        }
    }
    if (c.mtp_exec) {
        (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(c.mtp_exec));
        c.mtp_exec = nullptr;
    }
    if (c.blas) {
        cublasDestroy(static_cast<cublasHandle_t>(c.blas));
        c.blas = nullptr;
    }
    if (c.stream) {
        (void)cudaStreamDestroy(static_cast<cudaStream_t>(c.stream));
        c.stream = nullptr;
    }
    auto dfree = [](auto *& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    auto hfree = [](auto *& p) { if (p) { (void)cudaFreeHost(p); p = nullptr; } };
    dfree(c.weight_slab);
    dfree(c.draft_subset_ids);
    dfree(c.k_cache);
    dfree(c.v_cache);
    dfree(c.gdn_state);
    dfree(c.gdn_conv);
    dfree(c.gdn_rec_k);
    dfree(c.gdn_rec_v);
    dfree(c.gdn_rec_gb);
    dfree(c.gdn_rec_conv);
    dfree(c.x_buf);
    dfree(c.x_norm);
    dfree(c.h_nextn);
    dfree(c.mtp_x);
    dfree(c.mtp_eh);
    dfree(c.q_full);
    dfree(c.q_buf);
    dfree(c.gate_buf);
    dfree(c.k_tmp);
    dfree(c.v_tmp);
    dfree(c.attn_out);
    dfree(c.qkv_buf);
    dfree(c.z_buf);
    dfree(c.ab_buf);
    dfree(c.ffn_g);
    dfree(c.ffn_u);
    dfree(c.partial);
    dfree(c.logits);
    dfree(c.x_q8);
    dfree(c.w_f16);
    dfree(c.a_f16);
    dfree(c.attn_part);
    dfree(c.gdn_prefill_ws);
    dfree(c.d_tokens);
    dfree(c.d_prefill_tok);
    dfree(c.d_pos);
    dfree(c.d_mtp_pos);
    dfree(c.d_n_accept);
    dfree(c.d_argmax_id);
    dfree(c.d_argmax_v);
    if (c.p2p.host_mem) {
        hfree(c.p2p.send_buf);
        hfree(c.p2p.flag_loc);
    } else {
        dfree(c.p2p.send_buf);
        dfree(c.p2p.flag_loc);
    }
    dfree(c.p2p.seq_dev);
    hfree(c.h_tokens);
    hfree(c.h_argmax_id);
    hfree(c.h_argmax_v);
    hfree(c.h_embd_stage);
}

bool load_weights(const std::string & model_path,
                  const std::string & draft_subset_path,
                  int32_t n_cards,
                  const int32_t * devices,
                  int32_t n_ctx,
                  bool load_mtp,
                  bool host_embd_req,
                  hparams & hp,
                  host_embd_table & host_embd,
                  std::vector<card_ctx> & cards,
                  uint64_t & total_params,
                  uint64_t & total_file_bytes,
                  std::string & err,
                  const kern::attn_cli_overrides * attn_cli,
                  const std::vector<fnfl_lora_adapter> * lora_adapters) {
    if (n_cards != 1 && n_cards != 2) {
        err = "qwen35: only 1 or 2 cards supported";
        return false;
    }

    // 1. Read GGUF shard directories
    std::vector<std::string> shard_paths;
    if (!fnfl_gguf_shard_paths(model_path, shard_paths, err)) {
        return false;
    }

    auto read_i = [&](const char * k, int32_t def) -> int32_t {
        const int64_t v = fnfl_gguf_read_int(shard_paths[0], k);
        return v >= 0 ? static_cast<int32_t>(v) : def;
    };
    auto read_f = [&](const char * k, float def) -> float {
        double v = 0.0;
        return fnfl_gguf_read_float(shard_paths[0], k, v) ? static_cast<float>(v) : def;
    };

    if (fnfl_gguf_has_key(shard_paths[0], "prism.hadamard.block_size") ||
        fnfl_gguf_has_key(shard_paths[0], "prism.hadamard.axis")) {
        err = "qwen35: this GGUF uses Prism Hadamard-rotated weights (prism.hadamard.*), which Chinook does not implement";
        return false;
    }

    const int32_t block_count = read_i("qwen35.block_count", -1);
    hp.n_nextn        = read_i("qwen35.nextn_predict_layers", 0);
    if (block_count <= 0) {
        err = "qwen35: missing qwen35.block_count";
        return false;
    }
    // Check whether blk.<block_count - 1> is MTP (llama.cpp GGUFs store block_count = 65 with nextn = 1)
    hp.n_layer        = block_count - hp.n_nextn;
    hp.n_ctx_train    = read_i("qwen35.context_length", 262144);
    hp.n_embd         = read_i("qwen35.embedding_length", 5120);
    hp.n_ff           = read_i("qwen35.feed_forward_length", 17408);
    hp.n_head         = read_i("qwen35.attention.head_count", 24);
    hp.n_head_kv      = read_i("qwen35.attention.head_count_kv", 4);
    hp.head_dim       = read_i("qwen35.attention.key_length", 256);
    hp.n_rot          = read_i("qwen35.rope.dimension_count", 64);
    hp.rope_freq_base = read_f("qwen35.rope.freq_base", 10000000.0f);
    hp.rms_eps        = read_f("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    hp.full_attn_int  = read_i("qwen35.full_attention_interval", 4);
    hp.ssm_d_conv     = read_i("qwen35.ssm.conv_kernel", 4);
    hp.ssm_d_state    = read_i("qwen35.ssm.state_size", 128);
    hp.ssm_n_group    = read_i("qwen35.ssm.group_count", 16);
    hp.ssm_dt_rank    = read_i("qwen35.ssm.time_step_rank", 48);
    hp.ssm_d_inner    = read_i("qwen35.ssm.inner_size", hp.ssm_dt_rank * hp.ssm_d_state);
    const int32_t value_length = read_i("qwen35.attention.value_length", hp.head_dim);

    // Explicit per-layer layout (qwen35.attention.recurrent_layers, n_layer + n_nextn bools; the MTP block is
    // non-recurrent). llama.cpp's qwen35 loader prefers it over full_attention_interval; so do we.
    hp.full_mask.clear();
    {
        std::vector<bool> rec;
        if (fnfl_gguf_read_bools(shard_paths[0], "qwen35.attention.recurrent_layers", rec)) {
            if (static_cast<int32_t>(rec.size()) < hp.n_layer) {
                err = "qwen35: qwen35.attention.recurrent_layers has " + std::to_string(rec.size()) +
                      " entries for " + std::to_string(hp.n_layer) + " layers";
                return false;
            }
            hp.full_mask.resize(static_cast<size_t>(hp.n_layer));
            for (int32_t i = 0; i < hp.n_layer; ++i) hp.full_mask[static_cast<size_t>(i)] = rec[static_cast<size_t>(i)] ? 0 : 1;
        }
    }

    // What the kernels support (qwen35_kernels.cu): attention head_dim <= 256 in warps (one thread an element),
    // GDN head 128 (a warp's float4 per state row), 4-tap conv, partial NeoX RoPE inside the head
    auto bad_dims = [&](const std::string & what) {
        err = "qwen35: unsupported model shape: " + what;
        return false;
    };
    if (hp.n_layer <= 0) return bad_dims("n_layer " + std::to_string(hp.n_layer));
    if (hp.n_embd <= 0 || hp.n_embd % 32 != 0) return bad_dims("n_embd " + std::to_string(hp.n_embd) + " (needs a multiple of 32)");
    if (hp.n_ff <= 0 || hp.n_ff % 32 != 0) return bad_dims("n_ff " + std::to_string(hp.n_ff) + " (needs a multiple of 32)");
    if (hp.head_dim <= 0 || hp.head_dim > 256 || hp.head_dim % 32 != 0 || value_length != hp.head_dim) {
        return bad_dims("head_dim " + std::to_string(hp.head_dim) + "/" + std::to_string(value_length) +
                        " (needs key_length == value_length, a multiple of 32, <= 256)");
    }
    if (hp.n_rot <= 0 || hp.n_rot > hp.head_dim || hp.n_rot % 2 != 0) return bad_dims("rope dims " + std::to_string(hp.n_rot));
    if (hp.n_head <= 0 || hp.n_head_kv <= 0 || hp.n_head % hp.n_head_kv != 0) {
        return bad_dims("heads " + std::to_string(hp.n_head) + "/" + std::to_string(hp.n_head_kv));
    }
    if (hp.ssm_d_state != 128) return bad_dims("ssm.state_size " + std::to_string(hp.ssm_d_state) + " (needs 128)");
    if (hp.ssm_d_conv != 4) return bad_dims("ssm.conv_kernel " + std::to_string(hp.ssm_d_conv) + " (needs 4)");
    if (hp.ssm_n_group <= 0 || hp.ssm_dt_rank <= 0 || hp.ssm_dt_rank % hp.ssm_n_group != 0 ||
        hp.ssm_d_inner != hp.ssm_dt_rank * hp.ssm_d_state) {
        return bad_dims("ssm groups " + std::to_string(hp.ssm_n_group) + " / v heads " + std::to_string(hp.ssm_dt_rank) +
                        " / inner " + std::to_string(hp.ssm_d_inner));
    }
    if (hp.full_mask.empty() && hp.full_attn_int <= 0) return bad_dims("full_attention_interval " + std::to_string(hp.full_attn_int));
    if (hp.n_full_layers() == 0 || hp.n_gdn_layers() == 0) {
        return bad_dims(std::to_string(hp.n_full_layers()) + " attention + " + std::to_string(hp.n_gdn_layers()) + " GDN layers");
    }

    // TP=2 shards heads, GDN groups, D and n_ff in halves (the quant-block alignment of each sliced tensor is checked
    // per tensor below)
    if (n_cards == 2 &&
        (hp.n_embd % 64 != 0 || hp.n_ff % 64 != 0 || hp.n_head % 2 != 0 || hp.n_head_kv % 2 != 0 ||
         hp.ssm_n_group % 2 != 0)) {
        err = "qwen35: model dimensions not cleanly divisible for TP=2 (D " + std::to_string(hp.n_embd) + ", FFN " +
              std::to_string(hp.n_ff) + ", heads " + std::to_string(hp.n_head) + "/" + std::to_string(hp.n_head_kv) +
              ", GDN groups " + std::to_string(hp.ssm_n_group) + "): run it on one card (--fnfl-single-card N)";
        return false;
    }

    // 2. Index all tensors across shards & mmap files
    std::vector<mapped_shard> shards(shard_paths.size());
    std::unordered_map<std::string, tensor_loc> tmap;
    total_params     = 0;
    total_file_bytes = 0;

    for (size_t s = 0; s < shard_paths.size(); ++s) {
        fnfl_gguf_dir dir;
        if (!fnfl_gguf_read_dir(shard_paths[s], dir, err)) return false;

        struct stat st{};
        const int fd = open(shard_paths[s].c_str(), O_RDONLY);
        if (fd < 0 || fstat(fd, &st) != 0) {
            if (fd >= 0) close(fd);
            err = "qwen35: cannot open " + shard_paths[s];
            return false;
        }
        void * mem = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        if (mem == MAP_FAILED) {
            close(fd);
            err = "qwen35: mmap failed on " + shard_paths[s];
            return false;
        }
        shards[s].fd   = fd;
        shards[s].base = static_cast<const uint8_t *>(mem);
        shards[s].size = static_cast<size_t>(st.st_size);
        total_file_bytes += static_cast<uint64_t>(st.st_size);

        for (const auto & t : dir.tensors) {
            const qfmt f = qfmt_from_name(t.type_name);
            if (f == qfmt::unknown) {
                err = "qwen35: unsupported quant type '" + t.type_name + "' on tensor " + t.name;
                return false;
            }
            if (t.offset > shards[s].size || t.bytes > shards[s].size - t.offset) {
                err = "qwen35: tensor '" + t.name + "' exceeds shard size in " + shard_paths[s];
                return false;
            }
            uint64_t nel = 1;
            for (int d = 0; d < 4; ++d) nel *= static_cast<uint64_t>(std::max<int64_t>(1, t.ne[d]));
            total_params += nel;
            tmap[t.name] = {static_cast<int32_t>(s), t, f, t.type_name};
        }
    }

    // Check if MTP block blk.<n_layer> is actually present
    const std::string mtp_eh_name = "blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight";
    const bool file_mtp = (hp.n_nextn > 0) && (tmap.find(mtp_eh_name) != tmap.end());
    if (!file_mtp) hp.n_nextn = 0;
    const bool has_mtp = load_mtp && file_mtp;

    // Optional load-time LoRA adapters (validated eagerly before any GPU allocation; merged streaming per slice)
    fnfl_lora_set loras;
    timespec lora_ts0{};
    clock_gettime(CLOCK_MONOTONIC, &lora_ts0);
    if (lora_adapters != nullptr && !lora_adapters->empty()) {
        if (!loras.open(*lora_adapters, "qwen35", err)) {
            return false;
        }
        const int64_t conv_dim = 2 * static_cast<int64_t>(hp.ssm_n_group) * hp.ssm_d_state + hp.ssm_d_inner;
        for (int32_t il = 0; il <= hp.n_layer; ++il) {
            const std::string pfx = "blk." + std::to_string(il) + ".";
            if (!loras.split_target_rows(pfx + "attn_qkv_gate.weight", pfx + "attn_qkv.weight", conv_dim,
                                         pfx + "attn_gate.weight", hp.ssm_d_inner, err) ||
                !loras.split_target_rows(pfx + "ssm_beta_alpha.weight", pfx + "ssm_beta.weight", hp.ssm_dt_rank,
                                         pfx + "ssm_alpha.weight", hp.ssm_dt_rank, err)) {
                return false;
            }
        }
        const std::string mtp_pfx = "blk." + std::to_string(hp.n_layer) + ".";
        for (const std::string & tname : loras.target_names()) {
            if (!has_mtp && tname.rfind(mtp_pfx, 0) == 0) {
                err = "qwen35: LoRA targets MTP draft tensor '" + tname + "' while MTP drafting is disabled";
                return false;
            }
            if (tmap.find(tname) == tmap.end()) {
                err = "qwen35: LoRA adapter targets missing tensor '" + tname + "'";
                return false;
            }
        }
        int32_t n_promoted = 0;
        for (auto & kv : tmap) {
            tensor_loc & tl = kv.second;
            if (!loras.has_target(kv.first)) {
                continue;
            }
            if (fnfl_lora_set::dst_format_requires_imatrix(tl.info.type_name)) {
                tl.fmt           = qfmt::q8_0;
                tl.dst_type_name = "Q8_0";
                ++n_promoted;
            }
            if (!loras.validate_tensor(kv.first, tl.info.type_name, tl.dst_type_name, tl.info.ne[0], tl.info.ne[1],
                                       tl.info.ne[2], err)) {
                return false;
            }
        }
        if (n_promoted > 0) {
            std::fprintf(stderr, "FNFL qwen35: LoRA promoted %d imatrix-required tensor(s) to Q8_0\n", n_promoted);
        }
    }
    fnfl_lora_set * lora_ptr = loras.empty() ? nullptr : &loras;

    auto find_t = [&](const std::string & name, const tensor_loc *& out) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            err = "qwen35: missing tensor '" + name + "'";
            return false;
        }
        out = &it->second;
        return true;
    };

    // A tensor's shape [ne0, ne1] and format: a 2-D matmul weight in any supported format, or a 1-D/2-D F32 vector
    auto expect = [&](const tensor_loc * tl, int64_t ne0, int64_t ne1, bool f32_only) -> bool {
        const auto & ne = tl->info.ne;
        if (ne[0] != ne0 || ne[1] != ne1 || ne[2] != 1 || ne[3] != 1) {
            err = "qwen35: tensor '" + tl->info.name + "' has shape [" + std::to_string(ne[0]) + ", " +
                  std::to_string(ne[1]) + ", " + std::to_string(ne[2]) + ", " + std::to_string(ne[3]) +
                  "], expected [" + std::to_string(ne0) + ", " + std::to_string(ne1) + "]";
            return false;
        }
        if (f32_only && tl->fmt != qfmt::f32) {
            err = "qwen35: tensor '" + tl->info.name + "' is " + qfmt_name(tl->fmt) + ", expected F32";
            return false;
        }
        if (!f32_only && qfmt_row_bytes(tl->fmt, ne0) <= 0) {
            err = "qwen35: tensor '" + tl->info.name + "' row of " + std::to_string(ne0) + " is not whole " +
                  qfmt_name(tl->fmt) + " blocks";
            return false;
        }
        return true;
    };
    // Column (K) slices of a quantized row must start and end on a quant block
    auto cols_ok = [&](const tensor_loc * tl, const std::vector<std::pair<int32_t, int32_t>> & ranges) -> bool {
        int32_t be = qfmt_block_elems(tl->fmt);
        if (lora_ptr != nullptr && lora_ptr->has_target(tl->info.name) && tl->info.block_elems > be) {
            be = tl->info.block_elems;
        }
        for (auto [c0, cn] : ranges) {
            if (be <= 0 || c0 % be != 0 || cn % be != 0) {
                err = "qwen35: tensor '" + tl->info.name + "' (" + qfmt_name(tl->fmt) + ", " + std::to_string(be) +
                      "-value blocks) cannot be split at column " + std::to_string(c0) + " + " + std::to_string(cn) +
                      " for TP=" + std::to_string(n_cards) + ": run it on one card (--fnfl-single-card N)";
                return false;
            }
        }
        return true;
    };

    const tensor_loc * tl_embd = nullptr;
    if (!find_t("token_embd.weight", tl_embd)) return false;
    hp.n_vocab = static_cast<int32_t>(tl_embd->info.ne[1]);
    if (hp.n_vocab <= 0 || !expect(tl_embd, hp.n_embd, hp.n_vocab, false)) return false;

    // Host-RAM token_embd: decode reads only 1..k_max_verify rows per step, so the embedding can live in host RAM and
    // be dequantized on the CPU. Tied output (no output.weight, e.g. Qwen3.5-2B): the LM head is token_embd's rows,
    // sliced along the vocab into its own GPU copy, while the embedding lookup reads D-columns. One card: the two are
    // the same [n_vocab, D] bytes, so the lookup aliases the LM head (no second copy, nothing for host RAM to save).
    // TP=2: the column shard is a second copy, which host_embd moves to host RAM like an untied one.
    host_embd = host_embd_table{};
    const bool embd_tied = (tmap.find("output.weight") == tmap.end());
    if (host_embd_req && embd_tied && n_cards == 1) {
        std::fprintf(stderr, "FNFL qwen35: host_embd requested but token_embd.weight is tied to the LM head on one "
                             "card: the lookup already shares the LM head's VRAM, keeping it on the GPU\n");
    } else if (host_embd_req) {
        const int32_t cols = static_cast<int32_t>(tl_embd->info.ne[0]);
        const int64_t rb   = qfmt_row_bytes(tl_embd->fmt, cols);
        const mapped_shard & sh = shards[tl_embd->shard];
        if (cols != hp.n_embd || rb <= 0 || tl_embd->info.offset + tl_embd->info.bytes > sh.size || tl_embd->fmt == qfmt::unknown) {
            err = "qwen35: token_embd.weight has an unexpected shape for host_embd";
            return false;
        }
        host_embd.fmt       = tl_embd->fmt;
        host_embd.rows      = hp.n_vocab;
        host_embd.cols      = cols;
        host_embd.row_bytes = rb;
        host_embd.saved_bytes_per_card =
            static_cast<uint64_t>(hp.n_vocab) * static_cast<uint64_t>(std::max<int64_t>(0, qfmt_row_bytes(tl_embd->fmt, cols / n_cards)));
        if (lora_ptr != nullptr && lora_ptr->has_target("token_embd.weight")) {
            if (!lora_ptr->merge_tensor("token_embd.weight", sh.base + tl_embd->info.offset, tl_embd->info.type_name,
                                        tl_embd->dst_type_name, cols, hp.n_vocab, 1, host_embd.data, err)) {
                return false;
            }
        } else {
            const size_t nb = static_cast<size_t>(hp.n_vocab) * static_cast<size_t>(rb);
            host_embd.data.assign(sh.base + tl_embd->info.offset, sh.base + tl_embd->info.offset + nb);
        }
    }

    const tensor_loc * tl_out = embd_tied ? tl_embd : &tmap["output.weight"];
    if (!expect(tl_out, hp.n_embd, hp.n_vocab, false)) return false;
    const tensor_loc * tl_onorm = nullptr;
    if (!find_t("output_norm.weight", tl_onorm) || !expect(tl_onorm, hp.n_embd, 1, true)) return false;
    // Single card + tied: the embedding lookup reads the LM head's bytes (same [n_vocab, D] rows)
    const bool embd_alias = embd_tied && n_cards == 1 && !host_embd.active();

    // Optional draft subset IDs
    std::vector<int32_t> subset_ids;
    if (!draft_subset_path.empty()) {
        std::ifstream ifs(draft_subset_path);
        int32_t id = 0;
        while (ifs >> id) {
            if (id >= 0 && id < hp.n_vocab) subset_ids.push_back(id);
        }
        std::sort(subset_ids.begin(), subset_ids.end());
        subset_ids.erase(std::unique(subset_ids.begin(), subset_ids.end()), subset_ids.end());
    }

    // Enable P2P access between the 2 GPUs if TP=2; fall back to mapped pinned host memory when P2P is unavailable
    bool host_mem = false;
    if (n_cards == 2) {
        const char * fx = std::getenv("FNFL_Q35_HOST_AR");
        if (fx != nullptr && *fx != '\0' && std::strcmp(fx, "0") != 0) {
            host_mem = true;
            std::fprintf(stderr, "FNFL qwen35: all-reduce forced through mapped host memory (FNFL_Q35_HOST_AR)\n");
        } else {
            int can01 = 0, can10 = 0;
            (void)cudaDeviceCanAccessPeer(&can01, devices[0], devices[1]);
            (void)cudaDeviceCanAccessPeer(&can10, devices[1], devices[0]);
            host_mem = !(can01 && can10);
            for (int c = 0; c < 2 && !host_mem; ++c) {
                if (!cuda_ok(cudaSetDevice(devices[c]), "cudaSetDevice", err)) return false;
                const cudaError_t pe = cudaDeviceEnablePeerAccess(devices[1 - c], 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                    std::fprintf(stderr, "FNFL qwen35: peer access failed (%s): all-reduce through host memory\n",
                                 cudaGetErrorString(pe));
                    host_mem = true;
                }
                (void)cudaGetLastError();
            }
            if (host_mem) {
                std::fprintf(stderr, "FNFL qwen35: no GPU peer access: all-reduce goes through mapped host memory\n");
            }
        }
    }

    cards.clear();
    cards.resize(n_cards);

    const int32_t D           = hp.n_embd;
    const int32_t D_card      = D / n_cards;
    const int32_t n_ff_card   = hp.n_ff / n_cards;
    const int32_t n_head_card = hp.n_head / n_cards;
    const int32_t n_kv_card   = hp.n_head_kv / n_cards;
    const int32_t v_head_card = hp.ssm_dt_rank / n_cards;
    const int32_t g_card      = hp.ssm_n_group / n_cards;
    const int32_t v_dim_card  = v_head_card * hp.ssm_d_state;
    const int32_t conv_ch_card = 2 * g_card * hp.ssm_d_state + v_dim_card;
    const int32_t n_full      = hp.n_full_layers();
    const int32_t n_gdn       = hp.n_gdn_layers();
    const int32_t n_kv_layers = n_full + (has_mtp ? 1 : 0);

    // Opt-in KV format / RoPE scaling (CLI overrides or CHINOOK_QWEN35_KV_FMT / CHINOOK_ROPE_*): sizes the KV cache below
    kern::attn_cfg acfg;
    if (!kern::attn_cfg_from_env(hp, acfg, err, attn_cli)) return false;

    // TP column splits of token_embd (D) must fall on its quant blocks
    if (!host_embd.active() && !embd_alias && !cols_ok(tl_embd, {{0, D_card}})) return false;

    // IQ grid tables (17 KB, staged once and copied into every card's slab: qmat::aux)
    std::vector<uint8_t> grid_host(static_cast<size_t>(k_grid_bytes));
    {
        const int32_t goff[5] = {k_grid_iq2xxs, k_grid_iq2xs, k_grid_iq2s, k_grid_iq3xxs, k_grid_iq3s};
        for (int32_t i = 0; i < 5; ++i) {
            const size_t gb = fn::experts::grid_src_bytes[i];
            const size_t lim = static_cast<size_t>(i + 1 < 5 ? goff[i + 1] : k_grid_bytes) - static_cast<size_t>(goff[i]);
            if (gb != lim) {
                err = "qwen35: IQ grid table " + std::to_string(i) + " has " + std::to_string(gb) + " bytes, expected " +
                      std::to_string(lim);
                return false;
            }
            std::memcpy(grid_host.data() + goff[i], fn::experts::grid_src[i], gb);
        }
    }

    // 3. Plan & upload weights for each card
    for (int32_t c = 0; c < n_cards; ++c) {
        card_ctx & cc = cards[c];
        cc.device   = devices[c];
        cc.card_idx = c;
        cc.n_cards  = n_cards;
        cc.n_ctx    = n_ctx;

        if (!cuda_ok(cudaSetDevice(cc.device), "cudaSetDevice", err)) return false;

        slab_builder sb;

        // IQ grid tables first (256-aligned in the slab)
        const size_t off_grid = sb.add_raw(grid_host.data(), grid_host.size());

        // token_embd: sharded along D (cols) -> [n_vocab, D_card] (skipped entirely when it lives in host RAM, and
        // on one card with a tied output, where it aliases the LM head below)
        size_t off_embd = 0;
        if (!host_embd.active() && !embd_alias) {
            cc.tok_embd = plan_col_stripes(sb, *tl_embd, shards[tl_embd->shard].base, {{c * D_card, D_card}}, off_embd, lora_ptr);
        }

        // output_norm: replicated [D]
        const size_t off_onorm = sb.add_raw(shards[tl_onorm->shard].base + tl_onorm->info.offset, static_cast<size_t>(D) * 4);

        // output.weight (or tied token_embd.weight): sharded along vocab (rows)
        const int32_t v0 = (hp.n_vocab / n_cards) * c;
        const int32_t vn = (c == n_cards - 1) ? (hp.n_vocab - v0) : (hp.n_vocab / n_cards);
        cc.vocab_off = v0;
        cc.vocab_n   = vn;
        size_t off_head = 0;
        cc.lm_head = plan_row_slice(sb, *tl_out, shards[tl_out->shard].base, v0, vn, off_head, lora_ptr);

        // Optional draft subset LM head for this card's vocab slice
        size_t off_dhead = 0;
        std::vector<int32_t> card_sub_ids;
        if (!subset_ids.empty()) {
            std::vector<std::pair<int32_t, int32_t>> ranges;
            for (int32_t id : subset_ids) {
                if (id >= v0 && id < v0 + vn) {
                    card_sub_ids.push_back(id);
                    if (!ranges.empty() && ranges.back().first + ranges.back().second == id) {
                        ranges.back().second += 1;
                    } else {
                        ranges.push_back({id, 1});
                    }
                }
            }
            if (!card_sub_ids.empty()) {
                cc.draft_lm_head  = plan_row_stripes(sb, *tl_out, shards[tl_out->shard].base, ranges, off_dhead, lora_ptr);
                cc.draft_subset_n = static_cast<int32_t>(card_sub_ids.size());
            }
        }

        // Helper to plan one decoder block (either target layer il or MTP block blk.<n_layer>)
        auto plan_block = [&](int32_t il, bool is_full, int32_t attn_i, int32_t gdn_i,
                              layer_weights & lw, layer_offs & lo) -> bool {
            lw.is_full  = is_full;
            lw.attn_idx = attn_i;
            lw.gdn_idx  = gdn_i;
            const std::string p = "blk." + std::to_string(il) + ".";

            // find + shape/format check: m = matmul weight [ne0, ne1], v = F32 vector
            const tensor_loc * tl = nullptr;
            auto m = [&](const char * n, int64_t ne0, int64_t ne1) {
                return find_t(p + n, tl) && expect(tl, ne0, ne1, false);
            };
            auto v = [&](const char * n, int64_t ne0, int64_t ne1) {
                return find_t(p + n, tl) && expect(tl, ne0, ne1, true);
            };
            if (!v("attn_norm.weight", D, 1)) return false;
            lo.attn_norm = sb.add_raw(shards[tl->shard].base + tl->info.offset, static_cast<size_t>(D) * 4);
            if (!v("post_attention_norm.weight", D, 1)) return false;
            lo.post_attn_norm = sb.add_raw(shards[tl->shard].base + tl->info.offset, static_cast<size_t>(D) * 4);

            if (is_full) {
                const int32_t q_rows_c  = n_head_card * 2 * hp.head_dim;
                const int32_t kv_rows_c = n_kv_card * hp.head_dim;
                const int32_t o_cols_c  = n_head_card * hp.head_dim;

                if (!m("attn_q.weight", D, static_cast<int64_t>(hp.n_head) * 2 * hp.head_dim)) return false;
                lw.attn_q = plan_row_slice(sb, *tl, shards[tl->shard].base, c * q_rows_c, q_rows_c, lo.attn_q, lora_ptr);

                if (!m("attn_k.weight", D, static_cast<int64_t>(hp.n_head_kv) * hp.head_dim)) return false;
                lw.attn_k = plan_row_slice(sb, *tl, shards[tl->shard].base, c * kv_rows_c, kv_rows_c, lo.attn_k, lora_ptr);

                if (!m("attn_v.weight", D, static_cast<int64_t>(hp.n_head_kv) * hp.head_dim)) return false;
                lw.attn_v = plan_row_slice(sb, *tl, shards[tl->shard].base, c * kv_rows_c, kv_rows_c, lo.attn_v, lora_ptr);

                if (!m("attn_output.weight", static_cast<int64_t>(hp.n_head) * hp.head_dim, D) ||
                    !cols_ok(tl, {{c * o_cols_c, o_cols_c}})) return false;
                lw.attn_out = plan_col_stripes(sb, *tl, shards[tl->shard].base, {{c * o_cols_c, o_cols_c}}, lo.attn_out, lora_ptr);

                if (!v("attn_q_norm.weight", hp.head_dim, 1)) return false;
                lo.attn_q_norm = sb.add_raw(shards[tl->shard].base + tl->info.offset, static_cast<size_t>(hp.head_dim) * 4);

                if (!v("attn_k_norm.weight", hp.head_dim, 1)) return false;
                lo.attn_k_norm = sb.add_raw(shards[tl->shard].base + tl->info.offset, static_cast<size_t>(hp.head_dim) * 4);
            } else {
                const auto qkv_r = gdn_qkv_ranges(hp, c, n_cards);
                const auto vh_r  = gdn_v_head_ranges(hp, c, n_cards, 1);
                const auto vc_r  = gdn_v_head_ranges(hp, c, n_cards, hp.ssm_d_state);
                const int64_t conv_dim = 2 * static_cast<int64_t>(hp.ssm_n_group) * hp.ssm_d_state + hp.ssm_d_inner;

                if ((tmap.find(p + "attn_qkv.weight") == tmap.end() &&
                     tmap.find(p + "attn_qkv_gate.weight") != tmap.end()) ||
                    (tmap.find(p + "ssm_alpha.weight") == tmap.end() &&
                     tmap.find(p + "ssm_beta_alpha.weight") != tmap.end())) {
                    err = "qwen35: " + p + " uses the fused attn_qkv_gate / ssm_beta_alpha tensors (newer converter); "
                          "this engine reads the separate attn_qkv / attn_gate / ssm_alpha / ssm_beta layout";
                    return false;
                }

                if (!m("attn_qkv.weight", D, conv_dim)) return false;
                lw.attn_qkv = plan_row_stripes(sb, *tl, shards[tl->shard].base, qkv_r, lo.attn_qkv, lora_ptr);

                if (!m("attn_gate.weight", D, hp.ssm_d_inner)) return false;
                lw.attn_gate = plan_row_stripes(sb, *tl, shards[tl->shard].base, vc_r, lo.attn_gate, lora_ptr);

                if (!m("ssm_alpha.weight", D, hp.ssm_dt_rank)) return false;
                lw.ssm_alpha = plan_row_stripes(sb, *tl, shards[tl->shard].base, vh_r, lo.ssm_alpha, lora_ptr);

                if (!m("ssm_beta.weight", D, hp.ssm_dt_rank)) return false;
                lw.ssm_beta = plan_row_stripes(sb, *tl, shards[tl->shard].base, vh_r, lo.ssm_beta, lora_ptr);

                if (!v("ssm_a", hp.ssm_dt_rank, 1)) return false;
                lo.ssm_a = plan_f32_stripes(sb, *tl, shards[tl->shard].base, vh_r);

                if (!v("ssm_dt.bias", hp.ssm_dt_rank, 1)) return false;
                lo.ssm_dt = plan_f32_stripes(sb, *tl, shards[tl->shard].base, vh_r);

                if (!v("ssm_conv1d.weight", hp.ssm_d_conv, conv_dim)) return false;
                lo.ssm_conv1d = plan_conv1d_stripes(sb, *tl, shards[tl->shard].base, hp.ssm_d_conv, qkv_r);

                if (!v("ssm_norm.weight", hp.ssm_d_state, 1)) return false;
                lo.ssm_norm = sb.add_raw(shards[tl->shard].base + tl->info.offset, static_cast<size_t>(hp.ssm_d_state) * 4);

                if (!m("ssm_out.weight", hp.ssm_d_inner, D) || !cols_ok(tl, vc_r)) return false;
                lw.ssm_out = plan_col_stripes(sb, *tl, shards[tl->shard].base, vc_r, lo.ssm_out, lora_ptr);
            }

            // Dense SwiGLU FFN
            if (!m("ffn_gate.weight", D, hp.n_ff)) return false;
            lw.ffn_gate = plan_row_slice(sb, *tl, shards[tl->shard].base, c * n_ff_card, n_ff_card, lo.ffn_gate, lora_ptr);

            if (!m("ffn_up.weight", D, hp.n_ff)) return false;
            lw.ffn_up = plan_row_slice(sb, *tl, shards[tl->shard].base, c * n_ff_card, n_ff_card, lo.ffn_up, lora_ptr);

            if (!m("ffn_down.weight", hp.n_ff, D) || !cols_ok(tl, {{c * n_ff_card, n_ff_card}})) return false;
            lw.ffn_down = plan_col_stripes(sb, *tl, shards[tl->shard].base, {{c * n_ff_card, n_ff_card}}, lo.ffn_down, lora_ptr);

            return true;
        };

        cc.layers.resize(hp.n_layer);
        std::vector<layer_offs> loffs(hp.n_layer);
        int32_t ai = 0, gi = 0;
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            const bool is_full = hp.is_full_attn(il);
            if (!plan_block(il, is_full, is_full ? ai++ : -1, is_full ? -1 : gi++, cc.layers[il], loffs[il])) {
                return false;
            }
        }

        mtp_offs moffs{};
        if (has_mtp) {
            cc.mtp.present = true;
            const std::string mp = "blk." + std::to_string(hp.n_layer) + ".";
            const tensor_loc * tl = nullptr;
            if (!find_t(mp + "nextn.enorm.weight", tl) || !expect(tl, D, 1, true)) return false;
            moffs.enorm = sb.add_raw(shards[tl->shard].base + tl->info.offset, static_cast<size_t>(D) * 4);

            if (!find_t(mp + "nextn.hnorm.weight", tl) || !expect(tl, D, 1, true)) return false;
            moffs.hnorm = sb.add_raw(shards[tl->shard].base + tl->info.offset, static_cast<size_t>(D) * 4);

            if (!find_t(mp + "nextn.eh_proj.weight", tl) || !expect(tl, 2 * static_cast<int64_t>(D), D, false)) return false;
            // Replicated [D, 2*D] on each card to save a P2P round-trip per MTP step
            cc.mtp.eh_proj = plan_row_slice(sb, *tl, shards[tl->shard].base, 0, D, moffs.eh_proj, lora_ptr);

            if (tmap.find(mp + "nextn.shared_head_head.weight") != tmap.end() && c == 0) {
                std::fprintf(stderr, "FNFL qwen35: %snextn.shared_head_head.weight present but unused: the MTP draft "
                                     "head projects through the target LM head\n", mp.c_str());
            }
            if (tmap.find(mp + "nextn.shared_head_norm.weight") != tmap.end()) {
                tl = &tmap[mp + "nextn.shared_head_norm.weight"];
                if (!expect(tl, D, 1, true)) return false;
                moffs.shared_head_norm = sb.add_raw(shards[tl->shard].base + tl->info.offset, static_cast<size_t>(D) * 4);
            } else {
                moffs.shared_head_norm = off_onorm;
            }

            if (!plan_block(hp.n_layer, true, n_full, -1, cc.mtp.block, moffs.block)) {
                return false;
            }
        }

        // Verify every LoRA target was actually planned before touching VRAM or spending CPU time merging
        if (c == 0 && lora_ptr != nullptr && !lora_ptr->verify_all_consumed(err)) {
            return false;
        }

        // Allocate single contiguous weight slab on device and copy via pinned staging
        cc.weight_bytes = align256(sb.cursor);
        if (!cuda_ok(cudaMalloc(&cc.weight_slab, cc.weight_bytes), "cudaMalloc weight_slab", err)) return false;
        if (!cuda_ok(cudaStreamCreate(reinterpret_cast<cudaStream_t *>(&cc.stream)), "cudaStreamCreate", err)) return false;
        if (cublasCreate(reinterpret_cast<cublasHandle_t *>(&cc.blas)) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(static_cast<cublasHandle_t>(cc.blas), static_cast<cudaStream_t>(cc.stream)) != CUBLAS_STATUS_SUCCESS) {
            err = "qwen35: blas handle init failed";
            return false;
        }
#ifdef FNFL_PASCAL
        (void) cublasSetMathMode(static_cast<cublasHandle_t>(cc.blas), CUBLAS_DEFAULT_MATH);
#else
        (void) cublasSetMathMode(static_cast<cublasHandle_t>(cc.blas), CUBLAS_TENSOR_OP_MATH);
#endif

        const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
        std::vector<uint8_t> fill_buf;
        for (const auto & op : sb.ops) {
            if (op.fill) {
                fill_buf.resize(op.bytes);
                if (!op.fill(fill_buf.data(), op.bytes, err)) {
                    return false;
                }
                if (!cuda_ok(cudaMemcpyAsync(cc.weight_slab + op.dst, fill_buf.data(), op.bytes,
                                             cudaMemcpyHostToDevice, st),
                             "cudaMemcpyAsync lora weights", err) ||
                    !cuda_ok(cudaStreamSynchronize(st), "cudaStreamSynchronize lora weights", err)) {
                    return false;
                }
            } else if (!cuda_ok(cudaMemcpyAsync(cc.weight_slab + op.dst, op.src, op.bytes, cudaMemcpyHostToDevice, st),
                                "cudaMemcpyAsync weights", err)) {
                return false;
            }
        }
        if (!cuda_ok(cudaStreamSynchronize(st), "cudaStreamSynchronize weights", err)) return false;

        // Bind device pointers
        auto ptr  = [&](size_t off) -> const uint8_t * { return cc.weight_slab + off; };
        auto fptr = [&](size_t off) -> const float *   { return reinterpret_cast<const float *>(cc.weight_slab + off); };

        const uint8_t * grid = ptr(off_grid);
        cc.output_norm   = fptr(off_onorm);
        cc.lm_head.data  = ptr(off_head);
        cc.lm_head.aux   = grid;
        if (embd_alias) {
            cc.tok_embd = cc.lm_head; // one card: [n_vocab, D] rows of the same tensor
        } else {
            cc.tok_embd.data = host_embd.active() ? nullptr : ptr(off_embd);
            cc.tok_embd.aux  = grid;
        }
        if (cc.draft_subset_n > 0) {
            cc.draft_lm_head.data = ptr(off_dhead);
            cc.draft_lm_head.aux  = grid;
            if (!cuda_ok(cudaMalloc(&cc.draft_subset_ids, static_cast<size_t>(cc.draft_subset_n) * sizeof(int32_t)),
                         "cudaMalloc draft_subset_ids", err)) return false;
            if (!cuda_ok(cudaMemcpy(cc.draft_subset_ids, card_sub_ids.data(),
                                    static_cast<size_t>(cc.draft_subset_n) * sizeof(int32_t), cudaMemcpyHostToDevice),
                         "cudaMemcpy draft_subset_ids", err)) return false;
        }

        auto bind_block = [&](layer_weights & lw, const layer_offs & lo) {
            for (qmat * q : {&lw.attn_q, &lw.attn_k, &lw.attn_v, &lw.attn_out, &lw.attn_qkv, &lw.attn_gate,
                             &lw.ssm_alpha, &lw.ssm_beta, &lw.ssm_out, &lw.ffn_gate, &lw.ffn_up, &lw.ffn_down}) {
                q->aux = grid;
            }
            lw.attn_norm      = fptr(lo.attn_norm);
            lw.post_attn_norm = fptr(lo.post_attn_norm);
            if (lw.is_full) {
                lw.attn_q.data   = ptr(lo.attn_q);
                lw.attn_k.data   = ptr(lo.attn_k);
                lw.attn_v.data   = ptr(lo.attn_v);
                lw.attn_out.data = ptr(lo.attn_out);
                lw.attn_q_norm   = fptr(lo.attn_q_norm);
                lw.attn_k_norm   = fptr(lo.attn_k_norm);
            } else {
                lw.attn_qkv.data  = ptr(lo.attn_qkv);
                lw.attn_gate.data = ptr(lo.attn_gate);
                lw.ssm_alpha.data = ptr(lo.ssm_alpha);
                lw.ssm_beta.data  = ptr(lo.ssm_beta);
                lw.ssm_a          = fptr(lo.ssm_a);
                lw.ssm_dt_bias    = fptr(lo.ssm_dt);
                lw.ssm_conv1d     = fptr(lo.ssm_conv1d);
                lw.ssm_norm       = fptr(lo.ssm_norm);
                lw.ssm_out.data   = ptr(lo.ssm_out);
            }
            lw.ffn_gate.data = ptr(lo.ffn_gate);
            lw.ffn_up.data   = ptr(lo.ffn_up);
            lw.ffn_down.data = ptr(lo.ffn_down);
        };

        for (int32_t il = 0; il < hp.n_layer; ++il) {
            bind_block(cc.layers[il], loffs[il]);
        }
        if (has_mtp) {
            cc.mtp.enorm            = fptr(moffs.enorm);
            cc.mtp.hnorm            = fptr(moffs.hnorm);
            cc.mtp.eh_proj.data     = ptr(moffs.eh_proj);
            cc.mtp.eh_proj.aux      = grid;
            cc.mtp.shared_head_norm = fptr(moffs.shared_head_norm);
            bind_block(cc.mtp.block, moffs.block);
        }

        // 4. Allocate KV cache, GDN state, activation scratch, prefill buffers, and P2P buffers
        auto alloc = [&](auto *& p, size_t count, const char * name) -> bool {
            if (count == 0) { p = nullptr; return true; }
            return cuda_ok(cudaMalloc(&p, count * sizeof(*p)), name, err);
        };

        // uint16_t elements; packed formats keep the uint16_t * cache and use kv_row_bytes(fmt) / 2 a head row
        const size_t kv_elems = static_cast<size_t>(n_kv_layers) * kern::kv_layer_u16(acfg.fmt, n_ctx, n_kv_card, hp.head_dim);
        if (!alloc(cc.k_cache, kv_elems, "k_cache") || !alloc(cc.v_cache, kv_elems, "v_cache")) return false;

        const size_t gdn_s_elems = static_cast<size_t>(n_gdn) * v_head_card * hp.ssm_d_state * hp.ssm_d_state;
        const size_t gdn_c_elems = static_cast<size_t>(n_gdn) * (hp.ssm_d_conv - 1) * conv_ch_card;
        if (!alloc(cc.gdn_state, gdn_s_elems, "gdn_state") ||
            !alloc(cc.gdn_conv,  gdn_c_elems, "gdn_conv")) return false;
        (void)cudaMemset(cc.gdn_state, 0, gdn_s_elems * sizeof(float));
        (void)cudaMemset(cc.gdn_conv,  0, gdn_c_elems * sizeof(float));

        constexpr size_t vb = static_cast<size_t>(k_max_verify);
        if (!alloc(cc.gdn_rec_k,    static_cast<size_t>(n_gdn) * vb * g_card * hp.ssm_d_state, "gdn_rec_k") ||
            !alloc(cc.gdn_rec_v,    static_cast<size_t>(n_gdn) * vb * v_dim_card, "gdn_rec_v") ||
            !alloc(cc.gdn_rec_gb,   static_cast<size_t>(n_gdn) * vb * v_head_card * 2, "gdn_rec_gb") ||
            !alloc(cc.gdn_rec_conv, static_cast<size_t>(n_gdn) * vb * conv_ch_card, "gdn_rec_conv")) return false;

        const size_t mr = static_cast<size_t>(k_prefill_chunk);
        const size_t max_k = static_cast<size_t>(std::max({2 * D, n_ff_card, n_head_card * hp.head_dim, conv_ch_card}));
        const size_t max_w_f16 = std::max({
            static_cast<size_t>(n_ff_card) * D,
            static_cast<size_t>(2 * D) * D,
            static_cast<size_t>(n_head_card * 2 * hp.head_dim) * D,
            static_cast<size_t>(conv_ch_card) * D
        });
        // Q8_1 block: 36 bytes per 32 elements (32 int8 + 2 FP16 {d, s})
        const size_t q8_row_bytes = (max_k / 32) * 36;

        if (!alloc(cc.x_buf,     mr * D, "x_buf") ||
            !alloc(cc.x_norm,    mr * D, "x_norm") ||
            !alloc(cc.h_nextn,   vb * D, "h_nextn") ||
            (has_mtp && !alloc(cc.mtp_x,     vb * D, "mtp_x")) ||
            (has_mtp && !alloc(cc.mtp_eh,    mr * 2 * D, "mtp_eh")) ||
            !alloc(cc.q_full,    mr * n_head_card * 2 * hp.head_dim, "q_full") ||
            !alloc(cc.q_buf,     mr * n_head_card * hp.head_dim, "q_buf") ||
            !alloc(cc.gate_buf,  mr * n_head_card * hp.head_dim, "gate_buf") ||
            !alloc(cc.k_tmp,     mr * n_kv_card * hp.head_dim, "k_tmp") ||
            !alloc(cc.v_tmp,     mr * n_kv_card * hp.head_dim, "v_tmp") ||
            !alloc(cc.attn_out,  mr * n_head_card * hp.head_dim, "attn_out") ||
            !alloc(cc.qkv_buf,   mr * conv_ch_card, "qkv_buf") ||
            !alloc(cc.z_buf,     mr * v_dim_card, "z_buf") ||
            !alloc(cc.ab_buf,    mr * 2 * v_head_card, "ab_buf") ||
            !alloc(cc.ffn_g,     mr * n_ff_card, "ffn_g") ||
            !alloc(cc.ffn_u,     mr * n_ff_card, "ffn_u") ||
            !alloc(cc.partial,   mr * D, "partial") ||
            !alloc(cc.logits,    vb * std::max(vn, 1), "logits") ||
            !alloc(cc.x_q8,      vb * q8_row_bytes, "x_q8") ||
            !alloc(cc.w_f16,     max_w_f16, "w_f16") ||
            !alloc(cc.a_f16,     mr * max_k, "a_f16") ||
            !alloc(cc.attn_part, vb * n_head_card * 32 * (hp.head_dim + 2), "attn_part") ||
            !alloc(cc.gdn_prefill_ws, n_gdn > 0 ? gdn_prefill_ws_floats(k_prefill_chunk, conv_ch_card, v_head_card) : 0, "gdn_prefill_ws") ||
            !alloc(cc.d_tokens,      vb, "d_tokens") ||
            !alloc(cc.d_prefill_tok, mr + 1, "d_prefill_tok") ||
            !alloc(cc.d_pos,         1, "d_pos") ||
            (has_mtp && !alloc(cc.d_mtp_pos,   1, "d_mtp_pos")) ||
            !alloc(cc.d_n_accept,  1, "d_n_accept") ||
            !alloc(cc.d_argmax_id, vb, "d_argmax_id") ||
            !alloc(cc.d_argmax_v,  vb, "d_argmax_v")) {
            return false;
        }

        if (!cuda_ok(cudaMallocHost(&cc.h_tokens,    vb * sizeof(int32_t)), "h_tokens", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_argmax_id, vb * sizeof(int32_t)), "h_argmax_id", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_argmax_v,  vb * sizeof(float)),   "h_argmax_v", err)) {
            return false;
        }
        if (host_embd.active() &&
            !cuda_ok(cudaMallocHost(&cc.h_embd_stage, static_cast<size_t>(k_host_embd_rows) * D * sizeof(float)),
                     "h_embd_stage", err)) {
            return false;
        }

        if (n_cards == 2) {
            cc.p2p.slot_stride = static_cast<int32_t>(mr * D);
            cc.p2p.host_mem    = host_mem;
            if (!alloc(cc.p2p.seq_dev, 32, "p2p.seq_dev")) return false;
            if (host_mem) {
                const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
                if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.send_buf), 4 * mr * D * sizeof(float), fl),
                             "cudaHostAlloc p2p.send_buf", err) ||
                    !cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.flag_loc), 2048, fl),
                             "cudaHostAlloc p2p.flag_loc", err)) return false;
                std::memset(cc.p2p.flag_loc, 0, 2048);
                void * dv = nullptr;
                if (!cuda_ok(cudaHostGetDevicePointer(&dv, cc.p2p.send_buf, 0), "host send view", err)) return false;
                if (dv != cc.p2p.send_buf) {
                    err = "qwen35: mapped host memory without unified addressing is not supported";
                    return false;
                }
            } else {
                if (!alloc(cc.p2p.send_buf, 4 * mr * D, "p2p.send_buf")) return false; // 4 slots (see the kernels)
#ifdef FNFL_HIP
                if (!cuda_ok(hipExtMallocWithFlags(reinterpret_cast<void **>(&cc.p2p.flag_loc), 2048, hipDeviceMallocUncached),
                             "hipExtMallocWithFlags p2p.flag_loc", err)) return false;
#else
                if (!alloc(cc.p2p.flag_loc, 512, "p2p.flag_loc")) return false;
#endif
                (void)cudaMemset(cc.p2p.flag_loc, 0, 2048);
            }
            (void)cudaMemset(cc.p2p.seq_dev,  0, 32 * sizeof(uint32_t));
        }
    }

    // Wire cross-card P2P pointers
    if (n_cards == 2) {
        cards[0].p2p.peer_buf = cards[1].p2p.send_buf;
        cards[0].p2p.flag_rem = cards[1].p2p.flag_loc;
        cards[1].p2p.peer_buf = cards[0].p2p.send_buf;
        cards[1].p2p.flag_rem = cards[0].p2p.flag_loc;
    }

    if (lora_ptr != nullptr) {
        if (!lora_ptr->verify_all_consumed(err)) {
            return false;
        }
        timespec lora_ts1{};
        clock_gettime(CLOCK_MONOTONIC, &lora_ts1);
        const double sec = (lora_ts1.tv_sec - lora_ts0.tv_sec) + (lora_ts1.tv_nsec - lora_ts0.tv_nsec) * 1e-9;
        std::fprintf(stderr, "FNFL qwen35: LoRA merged %zu target tensor(s) across %d card(s) in %.2f s (%s)\n",
                     lora_ptr->n_targets(), n_cards, sec, lora_ptr->summary().c_str());
        std::fflush(stderr);
    }

    return true;
}

namespace kern {

namespace {

bool env_str(const char * name, std::string & out) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') return false;
    out = v;
    return true;
}

bool env_num(const char * name, double & out, std::string & err) {
    std::string v;
    if (!env_str(name, v)) return true;
    char *       end = nullptr;
    const double r   = std::strtod(v.c_str(), &end);
    if (end == v.c_str() || *end != '\0' || !std::isfinite(r)) {
        err = std::string("qwen35: ") + name + "=" + v + " is not a finite number";
        return false;
    }
    out = r;
    return true;
}

} // namespace

bool attn_cfg_from_env(const hparams & hp, attn_cfg & cfg, std::string & err, const attn_cli_overrides * cli) {
    cfg = attn_cfg{};
    std::string v;
    const bool has_cli_kv = cli != nullptr && !cli->kv_format.empty();
    if (has_cli_kv) {
        v = cli->kv_format;
    }
    if (has_cli_kv || env_str("CHINOOK_QWEN35_KV_FMT", v)) {
        if (v == "fp16" || v == "f16") {
            cfg.fmt = kv_fmt::f16;
        } else if (v == "fwht_q4") {
            cfg.fmt = kv_fmt::fwht_q4;
        } else if (v == "fwht_q3") {
            cfg.fmt = kv_fmt::fwht_q3;
        } else if (has_cli_kv && (v == "bf16" || v == "q8")) {
            std::fprintf(stderr, "qwen35: warning: --fnfl-kv-format %s is not used by qwen35; keeping fp16\n",
                         v.c_str());
            cfg.fmt = kv_fmt::f16;
        } else {
            err = std::string("qwen35: ") + (has_cli_kv ? "--fnfl-kv-format " : "CHINOOK_QWEN35_KV_FMT=") + v +
                  " is not fp16, fwht_q4 or fwht_q3";
            return false;
        }
    }
    fn::kv::rope_cfg & r = cfg.rope;
    const bool has_cli_rope = cli != nullptr && !cli->rope_scale.empty();
    if (has_cli_rope) {
        v = cli->rope_scale;
    }
    if (has_cli_rope || env_str("CHINOOK_ROPE_SCALE", v)) {
        if (v == "none") {
            r.mode = fn::kv::rope_none;
        } else if (v == "yarn") {
            r.mode = fn::kv::rope_yarn;
        } else if (v == "ntk") {
            r.mode = fn::kv::rope_ntk;
        } else if (v == "dca") {
            r.mode = fn::kv::rope_dca;
        } else {
            err = std::string("qwen35: ") + (has_cli_rope ? "--fnfl-rope-scale " : "CHINOOK_ROPE_SCALE=") + v +
                  " is not none, yarn, ntk or dca";
            return false;
        }
    }
    double factor = 1.0, orig = hp.n_ctx_train, bf = 32.0, bs = 1.0, chunk = -1.0, local = -1.0;
    if (!env_num("CHINOOK_ROPE_FACTOR", factor, err) || !env_num("CHINOOK_ROPE_ORIG_CTX", orig, err) ||
        !env_num("CHINOOK_ROPE_BETA_FAST", bf, err) || !env_num("CHINOOK_ROPE_BETA_SLOW", bs, err) ||
        !env_num("CHINOOK_ROPE_DCA_CHUNK", chunk, err) || !env_num("CHINOOK_ROPE_DCA_LOCAL", local, err)) {
        return false;
    }
    if (cli != nullptr) {
        if (cli->rope_factor > 0.0f) factor = static_cast<double>(cli->rope_factor);
        if (cli->rope_orig_ctx > 0) orig = static_cast<double>(cli->rope_orig_ctx);
        if (cli->rope_dca_chunk > 0) chunk = static_cast<double>(cli->rope_dca_chunk);
        if (cli->rope_dca_local >= 0) local = static_cast<double>(cli->rope_dca_local);
    }
    if (!std::isfinite(factor) || !std::isfinite(orig) || !std::isfinite(bf) || !std::isfinite(bs) ||
        factor < 1.0 || orig < 1.0 || bf <= bs) {
        err = "qwen35: rope factor must be finite >= 1, orig_ctx >= 1, beta_fast > beta_slow";
        return false;
    }
    if (r.mode == fn::kv::rope_none) {
        std::string tmp;
        const bool has_orig_override =
            (cli != nullptr && cli->rope_orig_ctx > 0) || env_str("CHINOOK_ROPE_ORIG_CTX", tmp);
        if (factor > 1.0 || has_orig_override || chunk > 0.0 || local >= 0.0) {
            std::fprintf(stderr,
                         "qwen35: warning: RoPE numeric overrides were set while rope_scale is none; ignoring them\n");
        }
    }
    r.factor    = static_cast<float>(factor);
    r.orig_ctx  = static_cast<int32_t>(orig);
    r.beta_fast = static_cast<float>(bf);
    r.beta_slow = static_cast<float>(bs);
    if (r.mode == fn::kv::rope_dca) {
        r.dca_chunk = chunk > 0.0 ? static_cast<int32_t>(chunk) : r.orig_ctx;
        r.dca_local = local >= 0.0 ? static_cast<int32_t>(local) : r.dca_chunk / 8;
        if (r.dca_chunk < 2 || r.dca_local < 0 || r.dca_local >= r.dca_chunk) {
            err = "qwen35: DCA needs CHINOOK_ROPE_DCA_CHUNK >= 2 and 0 <= CHINOOK_ROPE_DCA_LOCAL < chunk";
            return false;
        }
    }
    fn::kv::rope_cfg_finalize(r, hp.rope_freq_base, hp.n_rot);
    if ((cfg.fmt != kv_fmt::f16 || r.mode == fn::kv::rope_dca) && hp.head_dim != 128 && hp.head_dim != 256) {
        err = "qwen35: CHINOOK_QWEN35_KV_FMT / DCA need head_dim 128 or 256, the model has " +
              std::to_string(hp.head_dim);
        return false;
    }
    return true;
}

std::string attn_cfg_describe(const attn_cfg & cfg) {
    const char * f = cfg.fmt == kv_fmt::fwht_q4 ? "fwht_q4" : (cfg.fmt == kv_fmt::fwht_q3 ? "fwht_q3" : "fp16");
    const fn::kv::rope_cfg & r = cfg.rope;
    std::string s = std::string("KV ") + f;
    char buf[160];
    switch (r.mode) {
        case fn::kv::rope_yarn:
            std::snprintf(buf, sizeof(buf), ", RoPE yarn x%.3g (orig %d, beta %.3g/%.3g, mscale %.4f)",
                          static_cast<double>(r.factor), r.orig_ctx, static_cast<double>(r.beta_fast),
                          static_cast<double>(r.beta_slow), static_cast<double>(r.mscale));
            s += buf;
            break;
        case fn::kv::rope_ntk:
            std::snprintf(buf, sizeof(buf), ", RoPE dynamic NTK x%.3g (orig %d)", static_cast<double>(r.factor),
                          r.orig_ctx);
            s += buf;
            break;
        case fn::kv::rope_dca:
            std::snprintf(buf, sizeof(buf), ", RoPE dual-chunk (chunk %d, local %d)", r.dca_chunk, r.dca_local);
            s += buf;
            break;
        default:
            s += ", RoPE standard";
            break;
    }
    return s;
}

} // namespace kern

} // namespace fn::qwen35
