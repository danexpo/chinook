// GGUF loader of the BailingMoE3 engine (general.architecture "bailingmoe3": Ling-3.2-Air / Flash, 124B-A5.5B):
// KDA (Kimi Delta Attention) and MLA layers, leading dense SwiGLU blocks, a grouped sigmoid router over 512 experts
// plus a shared expert. Sharded for TP=2 (KDA / MLA heads, dense / shared FFN rows and columns, experts by ID, vocab
// rows; the MLA input projection kv_a and its compressed KV cache replicated) or whole on one card. The NextN (MTP)
// block(s) after the trunk are skipped.

#include "fn/bailingmoe3/bailingmoe3_types.h"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/kernels/experts/grids.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace fn::bailingmoe3 {
namespace {

bool cuda_ok(cudaError_t e, const char * what, std::string & err) {
    if (e == cudaSuccess) {
        return true;
    }
    err = std::string("bailingmoe3: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

struct mapped_shard {
    int             fd   = -1;
    const uint8_t * base = nullptr;
    size_t          size = 0;

    mapped_shard() = default;
    mapped_shard(const mapped_shard &) = delete;
    mapped_shard & operator=(const mapped_shard &) = delete;

    ~mapped_shard() {
        if (base != nullptr) {
            munmap(const_cast<uint8_t *>(base), size);
        }
        if (fd >= 0) {
            close(fd);
        }
    }
};

struct tensor_loc {
    const uint8_t *  base = nullptr; // the tensor's bytes in the mapped shard
    fnfl_gguf_tensor info;
    qfmt             fmt  = qfmt::unknown;
};

// one GGUF (all its shards) mapped and indexed by tensor name
struct gguf_file {
    std::vector<std::string>                    paths;
    std::vector<std::unique_ptr<mapped_shard>>  shards;
    std::unordered_map<std::string, tensor_loc> tmap;
    uint64_t                                    params = 0;
    uint64_t                                    bytes  = 0;

    bool open(const std::string & path, std::string & err) {
        if (!fnfl_gguf_shard_paths(path, paths, err)) {
            return false;
        }
        for (const std::string & p : paths) {
            fnfl_gguf_dir dir;
            if (!fnfl_gguf_read_dir(p, dir, err)) {
                return false;
            }
            auto       ms = std::make_unique<mapped_shard>();
            struct stat st{};
            ms->fd = ::open(p.c_str(), O_RDONLY);
            if (ms->fd < 0 || fstat(ms->fd, &st) != 0) {
                err = "bailingmoe3: cannot open " + p;
                return false;
            }
            void * mem = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, ms->fd, 0);
            if (mem == MAP_FAILED) {
                err = "bailingmoe3: mmap failed on " + p;
                return false;
            }
            ms->base = static_cast<const uint8_t *>(mem);
            ms->size = static_cast<size_t>(st.st_size);
            bytes += static_cast<uint64_t>(st.st_size);
            for (const auto & t : dir.tensors) {
                const qfmt f = qfmt_from_name(t.type_name);
                uint64_t   nel = 1;
                for (int d = 0; d < 4; ++d) {
                    nel *= static_cast<uint64_t>(std::max<int64_t>(1, t.ne[d]));
                }
                params += nel;
                if (t.offset + t.bytes > ms->size) {
                    err = "bailingmoe3: tensor " + t.name + " runs past the end of " + p;
                    return false;
                }
                tmap[t.name] = {ms->base + t.offset, t, f};
            }
            shards.push_back(std::move(ms));
        }
        return true;
    }

    const tensor_loc * get(const std::string & name) const {
        auto it = tmap.find(name);
        return it == tmap.end() ? nullptr : &it->second;
    }

    int32_t read_i(const std::string & key, int32_t def) const {
        const int64_t v = fnfl_gguf_read_int(paths[0], key);
        return v >= 0 ? static_cast<int32_t>(v) : def;
    }

    float read_f(const std::string & key, float def) const {
        double v = 0.0;
        return fnfl_gguf_read_float(paths[0], key, v) ? static_cast<float>(v) : def;
    }

    // a per-layer key: an array of n, or one scalar for every layer
    bool read_layer_ints(const std::string & key, int32_t n, int32_t * out, std::string & err) const {
        std::vector<int64_t> v;
        if (fnfl_gguf_read_ints(paths[0], key, v) && static_cast<int32_t>(v.size()) == n) {
            for (int32_t i = 0; i < n; ++i) {
                out[i] = static_cast<int32_t>(v[i]);
            }
            return true;
        }
        const int64_t s = fnfl_gguf_read_int(paths[0], key);
        if (s < 0) {
            err = "bailingmoe3: missing " + key;
            return false;
        }
        for (int32_t i = 0; i < n; ++i) {
            out[i] = static_cast<int32_t>(s);
        }
        return true;
    }
};

constexpr size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

struct copy_op {
    const uint8_t * src   = nullptr;
    size_t          dst   = 0;
    size_t          bytes = 0;
};

// a card's weights planned as copies into one slab (offsets 256-byte aligned); repacked tensors staged on the host
struct slab_builder {
    size_t                            cursor = 0;
    std::vector<copy_op>              ops;
    std::vector<std::vector<uint8_t>> staged;

    size_t add_raw(const uint8_t * src, size_t bytes) {
        const size_t off = align256(cursor);
        cursor           = off + bytes;
        ops.push_back({src, off, bytes});
        return off;
    }

    size_t add_staged(std::vector<uint8_t> && buf) {
        const size_t off = align256(cursor);
        cursor           = off + buf.size();
        staged.push_back(std::move(buf));
        ops.push_back({staged.back().data(), off, staged.back().size()});
        return off;
    }
};

// the matrix's rows [r0, r0 + n) (GGUF ne[0] = cols, ne[1] = rows), whole rows
qmat rows_of(const tensor_loc & t, int32_t r0, int32_t n, slab_builder & sb, size_t & off) {
    const int32_t cols = static_cast<int32_t>(t.info.ne[0]);
    const int64_t rb   = qfmt_row_bytes(t.fmt, cols);
    off                = sb.add_raw(t.base + static_cast<size_t>(r0) * rb, static_cast<size_t>(n) * rb);
    return {nullptr, t.fmt, n, cols, static_cast<int32_t>(rb)};
}

// several row ranges of several matrices (same format and cols) packed one after another
qmat rows_packed(const std::vector<std::pair<const tensor_loc *, std::pair<int32_t, int32_t>>> & parts,
                 slab_builder & sb, size_t & off) {
    const tensor_loc & t0   = *parts[0].first;
    const int32_t      cols = static_cast<int32_t>(t0.info.ne[0]);
    const int64_t      rb   = qfmt_row_bytes(t0.fmt, cols);
    int32_t            rows = 0;
    for (const auto & p : parts) {
        rows += p.second.second;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * rb);
    size_t               d = 0;
    for (const auto & p : parts) {
        const size_t len = static_cast<size_t>(p.second.second) * rb;
        std::memcpy(buf.data() + d, p.first->base + static_cast<size_t>(p.second.first) * rb, len);
        d += len;
    }
    off = sb.add_staged(std::move(buf));
    return {nullptr, t0.fmt, rows, cols, static_cast<int32_t>(rb)};
}

// the matrix's columns [c0, c0 + n) of every row (row-parallel split), repacked
qmat cols_of(const tensor_loc & t, int32_t c0, int32_t n, slab_builder & sb, size_t & off) {
    const int32_t cols = static_cast<int32_t>(t.info.ne[0]);
    const int32_t rows = static_cast<int32_t>(t.info.ne[1]);
    if (c0 == 0 && n == cols) {
        return rows_of(t, 0, rows, sb, off);
    }
    const int64_t        src_rb = qfmt_row_bytes(t.fmt, cols);
    const int64_t        dst_rb = qfmt_row_bytes(t.fmt, n);
    const size_t         skip   = static_cast<size_t>(qfmt_row_bytes(t.fmt, c0));
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * dst_rb);
    for (int32_t r = 0; r < rows; ++r) {
        std::memcpy(buf.data() + static_cast<size_t>(r) * dst_rb, t.base + static_cast<size_t>(r) * src_rb + skip,
                    static_cast<size_t>(dst_rb));
    }
    off = sb.add_staged(std::move(buf));
    return {nullptr, t.fmt, rows, n, static_cast<int32_t>(dst_rb)};
}

bool splits_ok(qfmt f, int32_t cols_part) {
    const int32_t be = qfmt_block_elems(f);
    return be > 0 && cols_part % be == 0;
}

bool is_float(qfmt f) {
    return f == qfmt::f32 || f == qfmt::f16 || f == qfmt::bf16;
}

// a per-layer float key: an array of n, or one scalar for every layer (absent: def)
void read_layer_floats(const gguf_file & f, const std::string & key, int32_t n, float * out, float def) {
    std::vector<double> v;
    if (fnfl_gguf_read_floats(f.paths[0], key, v) && !v.empty()) {
        for (int32_t i = 0; i < n; ++i) {
            out[i] = static_cast<float>(v[std::min<size_t>(static_cast<size_t>(i), v.size() - 1)]);
        }
        return;
    }
    const float s = f.read_f(key, def);
    for (int32_t i = 0; i < n; ++i) {
        out[i] = s;
    }
}

using part_list = std::vector<std::pair<const tensor_loc *, std::pair<int32_t, int32_t>>>;

bool same_fmt_cols(const part_list & parts) {
    for (const auto & p : parts) {
        if (p.first->fmt != parts[0].first->fmt || p.first->info.ne[0] != parts[0].first->info.ne[0]) {
            return false;
        }
    }
    return true;
}

} // namespace

void free_card(card_ctx & c) {
    (void) cudaSetDevice(c.device);
    for (auto & g : c.graph_target) {
        if (g != nullptr) {
            (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g));
            g = nullptr;
        }
    }
    if (c.ev_route != nullptr) {
        (void) cudaEventDestroy(static_cast<cudaEvent_t>(c.ev_route));
        c.ev_route = nullptr;
    }
    if (c.blas != nullptr) {
        cublasDestroy(static_cast<cublasHandle_t>(c.blas));
        c.blas = nullptr;
    }
    if (c.stream != nullptr) {
        (void) cudaStreamDestroy(static_cast<cudaStream_t>(c.stream));
        c.stream = nullptr;
    }
    auto dfree = [](auto *& p) {
        if (p != nullptr) {
            (void) cudaFree(p);
            p = nullptr;
        }
    };
    auto hfree = [](auto *& p) {
        if (p != nullptr) {
            (void) cudaFreeHost(p);
            p = nullptr;
        }
    };
    dfree(c.weight_slab);
    dfree(c.grid);
    for (auto & p : c.mla_cache) {
        dfree(p);
    }
    c.mla_cache.clear();
    dfree(c.kda_S);
    dfree(c.kda_conv);
    dfree(c.kda_prefill_ws);
    dfree(c.ckpt_S);
    dfree(c.ckpt_conv);
    dfree(c.rec_x);
    dfree(c.rec_k);
    dfree(c.rec_v);
    dfree(c.rec_g);
    dfree(c.rec_b);
    dfree(c.d_n_acc);
    dfree(c.x);
    dfree(c.xn);
    dfree(c.q8_x);
    dfree(c.xm);
    dfree(c.q8_m);
    dfree(c.h_out);
    dfree(c.q8_h);
    dfree(c.proj);
    dfree(c.conv_o);
    dfree(c.gbuf);
    dfree(c.bbuf);
    dfree(c.mix_o);
    dfree(c.q8_o);
    dfree(c.q_att);
    dfree(c.q8_q);
    dfree(c.mla_v);
    dfree(c.q8_v);
    dfree(c.attn_part);
    dfree(c.part_a);
    dfree(c.part_f);
    dfree(c.gu);
    dfree(c.mlp_h);
    dfree(c.q8_f);
    dfree(c.rlogits);
    dfree(c.sel_e);
    dfree(c.sel_w);
    dfree(c.tiles);
    dfree(c.tiles_n);
    dfree(c.moe_exp_cnt);
    dfree(c.moe_exp_off);
    dfree(c.moe_grp_tok);
    dfree(c.moe_grp_slot);
    dfree(c.moe_hq);
    dfree(c.moe_gf);
    dfree(c.moe_y);
    dfree(c.logits);
    dfree(c.w_f16);
    dfree(c.a_f16);
    dfree(c.a_scale);
    dfree(c.d_tok_pf);
    dfree(c.d_tokens);
    dfree(c.d_pos);
    dfree(c.d_argmax_id);
    dfree(c.d_argmax_v);
    dfree(c.d_final_id);
    if (c.p2p.host_mem) {
        hfree(c.p2p.send_buf);
        hfree(c.p2p.flag_loc);
        hfree(c.p2p.xbuf);
    } else {
        dfree(c.p2p.send_buf);
        dfree(c.p2p.flag_loc);
        dfree(c.p2p.xbuf);
    }
    dfree(c.p2p.seq_dev);
    hfree(c.h_tokens);
    hfree(c.h_meta);
    hfree(c.h_argmax_id);
    hfree(c.h_moe_cnt);
    hfree(c.h_moe_off);
}

bool load_weights(const std::string & model_path, int32_t n_cards, const int32_t * devices, int32_t n_ctx,
                  hparams & hp, std::vector<card_ctx> & cards, load_result & lr, std::string & err) {
    if (n_cards != 1 && n_cards != 2) {
        err = "bailingmoe3: only 1 or 2 cards are supported";
        return false;
    }
    gguf_file tf;
    if (!tf.open(model_path, err)) {
        return false;
    }
    {
        std::string arch;
        fnfl_gguf_read_string(tf.paths[0], "general.architecture", arch);
        if (arch != "bailingmoe3") {
            err = "bailingmoe3: the model is '" + arch + "', not bailingmoe3";
            return false;
        }
    }
    const std::string a = "bailingmoe3.";
    hp.n_layer_all  = tf.read_i(a + "block_count", -1);
    const int32_t nextn = std::max(0, tf.read_i(a + "nextn_predict_layers", 0));
    hp.n_layer      = hp.n_layer_all - nextn;
    hp.n_ctx_train  = tf.read_i(a + "context_length", 262144);
    hp.n_embd       = tf.read_i(a + "embedding_length", -1);
    hp.n_head       = tf.read_i(a + "attention.head_count", -1);
    hp.rms_eps      = tf.read_f(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    hp.kda_hd       = tf.read_i(a + "kda.head_dim", -1);
    hp.d_conv       = tf.read_i(a + "ssm.conv_kernel", -1);
    hp.gate_lb      = tf.read_f(a + "kda.gate_lower_bound", 0.0f);
    hp.kv_lora      = tf.read_i(a + "attention.kv_lora_rank", -1);
    hp.q_lora       = std::max(0, tf.read_i(a + "attention.q_lora_rank", 0));
    hp.n_rot        = tf.read_i(a + "rope.dimension_count", -1);
    hp.qk_head      = tf.read_i(a + "attention.key_length_mla", -1);
    hp.v_head       = tf.read_i(a + "attention.value_length_mla", -1);
    hp.qk_nope      = hp.qk_head - hp.n_rot;
    hp.freq_base    = tf.read_f(a + "rope.freq_base", 10000.0f);
    hp.freq_scale   = 1.0f;
    hp.n_dense_lead = std::max(0, tf.read_i(a + "leading_dense_block_count", 0));
    hp.n_expert     = tf.read_i(a + "expert_count", 0);
    hp.n_expert_used = tf.read_i(a + "expert_used_count", 0);
    hp.n_group      = std::max(1, tf.read_i(a + "expert_group_count", 1));
    hp.n_group_used = std::max(1, tf.read_i(a + "expert_group_used_count", hp.n_group));
    hp.w_scale      = tf.read_f(a + "expert_weights_scale", 1.0f);
    hp.gating       = tf.read_i(a + "expert_gating_func", 1);
    {
        std::vector<bool> nb;
        hp.w_norm = fnfl_gguf_read_bools(tf.paths[0], a + "expert_weights_norm", nb) && !nb.empty() && nb[0];
    }
    if (hp.n_layer_all <= 0 || hp.n_layer <= 0 || hp.n_layer > k_max_layers || hp.n_embd <= 0 || hp.n_head <= 0) {
        err = "bailingmoe3: missing or out-of-range block_count / embedding_length / head_count";
        return false;
    }
    const int32_t D = hp.n_embd;
    if (D % 256 != 0 || D > k_max_embd) {
        err = "bailingmoe3: embedding_length must be a multiple of 256 and at most " + std::to_string(k_max_embd);
        return false;
    }
    if (hp.kda_hd != k_kda_hd || hp.d_conv != 4 || !(hp.gate_lb < 0.0f)) {
        err = "bailingmoe3: KDA needs kda.head_dim 128, ssm.conv_kernel 4 and a negative kda.gate_lower_bound";
        return false;
    }
    if (hp.q_lora > 0) {
        err = "bailingmoe3: q_lora_rank > 0 (attn_q_a / attn_q_b) is not supported";
        return false;
    }
    if (hp.kv_lora != k_mla_lat || hp.n_rot != k_mla_rot || hp.qk_nope <= 0 || hp.qk_nope % 32 != 0 ||
        hp.v_head <= 0 || hp.v_head % 32 != 0 || hp.v_head > 1024) {
        err = "bailingmoe3: MLA needs kv_lora_rank 512, rope.dimension_count 64 and 32-multiple nope / value heads";
        return false;
    }
    if (fnfl_gguf_has_key(tf.paths[0], a + "rope.dimension_sections")) {
        err = "bailingmoe3: M-RoPE (rope.dimension_sections: the VL model) is not supported";
        return false;
    }
    {
        std::string st;
        if (fnfl_gguf_read_string(tf.paths[0], a + "rope.scaling.type", st) && !st.empty() && st != "none") {
            err = "bailingmoe3: rope.scaling.type '" + st + "' is not supported";
            return false;
        }
    }
    if (hp.n_head % n_cards != 0) {
        err = "bailingmoe3: head_count not divisible by the cards";
        return false;
    }
    if (hp.n_expert <= 0 || hp.n_expert > k_max_experts || hp.n_expert % n_cards != 0 || hp.n_expert_used <= 0 ||
        hp.n_expert_used > k_top_k_max || (hp.gating != 1 && hp.gating != 2)) {
        err = "bailingmoe3: unsupported expert configuration (count <= 512, used <= 16, softmax / sigmoid gating)";
        return false;
    }
    if (hp.n_group > 1 && (hp.n_group > 32 || hp.n_expert % hp.n_group != 0 || (hp.n_expert / hp.n_group) % 32 != 0 ||
                           hp.n_group_used > hp.n_group ||
                           hp.n_group_used * (hp.n_expert / hp.n_group) < hp.n_expert_used)) {
        err = "bailingmoe3: unsupported expert groups (<= 32 groups of a multiple of 32 experts)";
        return false;
    }
    {
        std::vector<int64_t> kv;
        if (!fnfl_gguf_read_ints(tf.paths[0], a + "attention.head_count_kv", kv) ||
            static_cast<int32_t>(kv.size()) < hp.n_layer) {
            err = "bailingmoe3: attention.head_count_kv must be a per-layer array (0: KDA layers)";
            return false;
        }
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            hp.is_kda[il] = kv[il] == 0;
        }
    }
    {
        std::vector<int32_t> ff(hp.n_layer_all, 0), ffe(hp.n_layer_all, 0);
        if (!tf.read_layer_ints(a + "feed_forward_length", hp.n_layer_all, ff.data(), err) ||
            !tf.read_layer_ints(a + "expert_feed_forward_length", hp.n_layer_all, ffe.data(), err)) {
            return false;
        }
        hp.n_ff     = ff[0];
        hp.n_ff_exp = 0;
        for (int32_t il = hp.n_dense_lead; il < hp.n_layer; ++il) {
            if (hp.n_ff_exp == 0) {
                hp.n_ff_exp = ffe[il];
            } else if (ffe[il] != hp.n_ff_exp) {
                err = "bailingmoe3: per-layer expert_feed_forward_length values differ";
                return false;
            }
        }
    }
    hp.n_ff_shexp = tf.read_i(a + "expert_shared_feed_forward_length", 0);
    if (hp.n_ff_shexp <= 0) {
        hp.n_ff_shexp = hp.n_ff_exp * std::max(1, tf.read_i(a + "expert_shared_count", 1));
    }
    if (hp.n_ff_exp <= 0 || hp.n_ff_exp % 32 != 0 || hp.n_ff_shexp % 32 != 0) {
        err = "bailingmoe3: expert / shared feed_forward_length must be multiples of 32";
        return false;
    }
    read_layer_floats(tf, a + "swiglu_clamp_exp", hp.n_layer, hp.clamp_exp, 0.0f);
    read_layer_floats(tf, a + "swiglu_clamp_shexp", hp.n_layer, hp.clamp_shexp, 0.0f);

    const tensor_loc * t_embd = tf.get("token_embd.weight");
    const tensor_loc * t_out  = tf.get("output.weight");
    const tensor_loc * t_on   = tf.get("output_norm.weight");
    if (t_embd == nullptr || t_on == nullptr) {
        err = "bailingmoe3: missing token_embd.weight or output_norm.weight";
        return false;
    }
    hp.n_vocab = static_cast<int32_t>(t_embd->info.ne[1]);
    if (t_embd->info.ne[0] != D || (t_out != nullptr && (t_out->info.ne[0] != D || t_out->info.ne[1] != hp.n_vocab))) {
        err = "bailingmoe3: token_embd / output shapes do not match embedding_length";
        return false;
    }

    // P2P access for TP=2; fall back to mapped pinned host memory when GPU P2P is unavailable
    bool host_mem = false;
    if (n_cards == 2) {
        const char * fx = std::getenv("FNFL_BM3_HOST_AR");
        if (fx != nullptr && *fx != '\0' && std::strcmp(fx, "0") != 0) {
            host_mem = true;
            std::fprintf(stderr, "FNFL bailingmoe3: all-reduce forced through mapped host memory (FNFL_BM3_HOST_AR)\n");
        } else {
            int can01 = 0, can10 = 0;
            (void) cudaDeviceCanAccessPeer(&can01, devices[0], devices[1]);
            (void) cudaDeviceCanAccessPeer(&can10, devices[1], devices[0]);
            host_mem = !(can01 && can10);
            for (int c = 0; c < 2 && !host_mem; ++c) {
                if (!cuda_ok(cudaSetDevice(devices[c]), "cudaSetDevice", err)) {
                    return false;
                }
                const cudaError_t pe = cudaDeviceEnablePeerAccess(devices[1 - c], 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                    std::fprintf(stderr, "FNFL bailingmoe3: peer access failed (%s): all-reduce through host memory\n",
                                 cudaGetErrorString(pe));
                    host_mem = true;
                }
                (void) cudaGetLastError();
            }
            if (host_mem) {
                std::fprintf(stderr, "FNFL bailingmoe3: no GPU peer access: all-reduce goes through mapped host memory\n");
            }
        }
    }

    if (n_ctx <= 0) {
        n_ctx = hp.n_ctx_train;
    }
    lr.n_ctx         = n_ctx;
    lr.file_bytes    = tf.bytes;
    lr.total_params  = tf.params;
    lr.nextn_skipped = nextn;
    lr.n_kda         = 0;
    lr.n_mla         = 0;
    for (int32_t il = 0; il < hp.n_layer; ++il) {
        (hp.is_kda[il] ? lr.n_kda : lr.n_mla) += 1;
    }

    const int32_t n_h  = hp.n_head / n_cards;
    const int32_t hd   = hp.kda_hd;
    const int32_t ch   = n_h * hd;
    const int32_t qkh  = hp.qk_head;
    const int32_t kvw  = hp.kv_lora + hp.n_rot; // 576
    // the input projections' row (KDA and MLA share proj): q|k|v|f|g ch each + beta n_h; q n_h*qk_head|gate n_h|kv_a
    const int32_t kda_ld = 5 * ch + n_h;
    const int32_t mla_ld = n_h * qkh + n_h + kvw;
    const int32_t proj_ld = (std::max(kda_ld, mla_ld) + 3) & ~3;
    if (hp.n_ff % n_cards != 0) {
        err = "bailingmoe3: feed_forward_length not divisible by the cards";
        return false;
    }

    cards.clear();
    cards.resize(n_cards);
    for (int32_t c = 0; c < n_cards; ++c) {
        card_ctx & cc = cards[c];
        cc.device     = devices[c];
        cc.card_idx   = c;
        cc.n_cards    = n_cards;
        cc.n_h        = n_h;
        cc.proj_ld    = proj_ld;
        if (!cuda_ok(cudaSetDevice(cc.device), "cudaSetDevice", err)) {
            return false;
        }
        slab_builder sb;

        // vocab rows of the LM head and of the embedding table (untied or tied)
        const int32_t vchunk = hp.n_vocab / n_cards;
        cc.vocab_off         = vchunk * c;
        cc.vocab_n           = c == n_cards - 1 ? hp.n_vocab - cc.vocab_off : vchunk;
        size_t o_head        = 0;
        cc.lm_head           = rows_of(t_out != nullptr ? *t_out : *t_embd, cc.vocab_off, cc.vocab_n, sb, o_head);
        size_t o_embd        = o_head;
        qmat   embd          = cc.lm_head;
        if (t_out != nullptr) {
            embd = rows_of(*t_embd, cc.vocab_off, cc.vocab_n, sb, o_embd);
        }
        const size_t o_onorm = sb.add_raw(t_on->base, static_cast<size_t>(D) * 4);
        cc.exp_n             = hp.n_expert / n_cards;
        cc.exp_off           = cc.exp_n * c;

        struct loffs {
            size_t attn_norm = 0, ffn_norm = 0;
            size_t w_in = 0, wq = 0, wk = 0, wv = 0, wf = 0, wg = 0, wbeta = 0;
            size_t conv_w = 0, dt_bias = 0, ssm_a = 0, ssm_norm = 0;
            size_t w_mla = 0, wq_mla = 0, wgate = 0, wkv_a = 0, kv_norm = 0, wk_b = 0, wv_b = 0;
            size_t wo = 0, gate = 0, up = 0, down = 0;
            size_t gate_inp = 0, probs_b = 0, egate = 0, eup = 0, edown = 0, sh_gate = 0, sh_up = 0, sh_down = 0;
        };
        std::vector<loffs> lo(hp.n_layer);
        cc.layers.assign(hp.n_layer, layer_weights{});

        auto need = [&](const std::string & n, const tensor_loc *& t) -> bool {
            t = tf.get(n);
            if (t == nullptr) {
                err = "bailingmoe3: missing tensor '" + n + "'";
                return false;
            }
            if (t->fmt == qfmt::unknown) {
                err = "bailingmoe3: unsupported type '" + t->info.type_name + "' of " + n;
                return false;
            }
            return true;
        };
        auto vec = [&](const std::string & n, int64_t off_el, int64_t len, size_t & off) -> bool {
            const tensor_loc * t = nullptr;
            if (!need(n, t)) {
                return false;
            }
            int64_t nel = 1;
            for (int d = 0; d < 4; ++d) {
                nel *= std::max<int64_t>(1, t->info.ne[d]);
            }
            if (t->fmt != qfmt::f32 || off_el + len > nel) {
                err = "bailingmoe3: " + n + " is not F32 with " + std::to_string(off_el + len) + " values";
                return false;
            }
            off = sb.add_raw(t->base + static_cast<size_t>(off_el) * 4, static_cast<size_t>(len) * 4);
            return true;
        };
        auto shape2 = [&](const tensor_loc * t, int64_t cols, int64_t rows, const std::string & n) -> bool {
            if (t->info.ne[0] != cols || t->info.ne[1] != rows) {
                err = "bailingmoe3: " + n + " is [" + std::to_string(t->info.ne[0]) + ", " +
                      std::to_string(t->info.ne[1]) + "], expected [" + std::to_string(cols) + ", " +
                      std::to_string(rows) + "]";
                return false;
            }
            return true;
        };

        int32_t kda_i = 0, mla_i = 0;
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            layer_weights &   lw = cc.layers[il];
            loffs &           o  = lo[il];
            const std::string p  = "blk." + std::to_string(il) + ".";
            const std::string ps = "blk." + std::to_string(il) + ".";
            lw.is_kda            = hp.is_kda[il];
            lw.n_h               = n_h;
            lw.ch                = ch;
            if (!vec(p + "attn_norm.weight", 0, D, o.attn_norm) || !vec(p + "ffn_norm.weight", 0, D, o.ffn_norm)) {
                return false;
            }
            const tensor_loc * t_o = nullptr;
            if (!need(p + "attn_output.weight", t_o)) {
                return false;
            }
            if (lw.is_kda) {
                lw.kda_idx = kda_i++;
                const int32_t      di    = hp.n_head * hd;
                const tensor_loc * t_qkv = tf.get(p + "attn_qkv.weight");
                const tensor_loc *t_q = nullptr, *t_k = nullptr, *t_v = nullptr, *t_f = nullptr, *t_g = nullptr,
                                 *t_b = nullptr;
                int32_t q0 = c * ch, k0 = c * ch, v0 = c * ch;
                if (t_qkv != nullptr) {
                    if (!shape2(t_qkv, D, 3 * di, p + "attn_qkv.weight")) {
                        return false;
                    }
                    t_q = t_k = t_v = t_qkv;
                    k0 += di;
                    v0 += 2 * di;
                } else if (!need(p + "attn_q.weight", t_q) || !need(p + "attn_k.weight", t_k) ||
                           !need(p + "attn_v.weight", t_v) || !shape2(t_q, D, di, p + "attn_q.weight") ||
                           !shape2(t_k, D, di, p + "attn_k.weight") || !shape2(t_v, D, di, p + "attn_v.weight")) {
                    return false;
                }
                if (!need(p + "ssm_f_a.weight", t_f) || !need(p + "ssm_g_a.weight", t_g) ||
                    !need(p + "ssm_beta.weight", t_b) || !shape2(t_f, D, di, p + "ssm_f_a.weight") ||
                    !shape2(t_g, D, di, p + "ssm_g_a.weight") || !shape2(t_b, D, hp.n_head, p + "ssm_beta.weight") ||
                    !shape2(t_o, di, D, p + "attn_output.weight")) {
                    return false;
                }
                const part_list parts = {{t_q, {q0, ch}}, {t_k, {k0, ch}}, {t_v, {v0, ch}},
                                         {t_f, {c * ch, ch}}, {t_g, {c * ch, ch}}, {t_b, {c * n_h, n_h}}};
                if (same_fmt_cols(parts)) {
                    lw.w_in      = rows_packed(parts, sb, o.w_in);
                    lw.in_merged = true;
                } else {
                    lw.wq    = rows_of(*t_q, q0, ch, sb, o.wq);
                    lw.wk    = rows_of(*t_k, k0, ch, sb, o.wk);
                    lw.wv    = rows_of(*t_v, v0, ch, sb, o.wv);
                    lw.wf    = rows_of(*t_f, c * ch, ch, sb, o.wf);
                    lw.wg    = rows_of(*t_g, c * ch, ch, sb, o.wg);
                    lw.wbeta = rows_of(*t_b, c * n_h, n_h, sb, o.wbeta);
                }
                lw.in_ld = proj_ld;
                // conv taps [3 ch][4]: the card's q, then k, then v channels
                {
                    const char * names[3] = {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"};
                    std::vector<uint8_t> buf(static_cast<size_t>(3) * ch * 4 * sizeof(float));
                    for (int32_t s = 0; s < 3; ++s) {
                        const tensor_loc * t_c = nullptr;
                        if (!need(p + names[s], t_c)) {
                            return false;
                        }
                        if (t_c->fmt != qfmt::f32 || t_c->info.ne[0] != 4 || t_c->info.ne[1] * t_c->info.ne[2] != di) {
                            err = "bailingmoe3: " + p + names[s] + " is not F32 [4, 1, d_inner]";
                            return false;
                        }
                        std::memcpy(buf.data() + static_cast<size_t>(s) * ch * 4 * sizeof(float),
                                    t_c->base + static_cast<size_t>(c) * ch * 4 * sizeof(float),
                                    static_cast<size_t>(ch) * 4 * sizeof(float));
                    }
                    o.conv_w = sb.add_staged(std::move(buf));
                }
                if (!vec(p + "ssm_dt.bias", static_cast<int64_t>(c) * ch, ch, o.dt_bias) ||
                    !vec(p + "ssm_a", static_cast<int64_t>(c) * n_h, n_h, o.ssm_a) ||
                    !vec(p + "ssm_norm.weight", 0, hd, o.ssm_norm)) {
                    return false;
                }
                if (!splits_ok(t_o->fmt, ch)) {
                    err = "bailingmoe3: layer " + std::to_string(il) + ": attn_output's " + qfmt_name(t_o->fmt) +
                          " blocks do not split by heads (use --fnfl-single-card N)";
                    return false;
                }
                lw.wo = cols_of(*t_o, c * ch, ch, sb, o.wo);
            } else {
                lw.mla_idx = mla_i++;
                const tensor_loc *t_q = nullptr, *t_gt = nullptr, *t_kv = nullptr, *t_kb = nullptr, *t_vb = nullptr;
                if (!need(p + "attn_q.weight", t_q) || !need(p + "attn_gate.weight", t_gt) ||
                    !need(p + "attn_kv_a_mqa.weight", t_kv) || !need(p + "attn_k_b.weight", t_kb) ||
                    !need(p + "attn_v_b.weight", t_vb) || !shape2(t_q, D, hp.n_head * qkh, p + "attn_q.weight") ||
                    !shape2(t_gt, D, hp.n_head, p + "attn_gate.weight") ||
                    !shape2(t_kv, D, kvw, p + "attn_kv_a_mqa.weight") ||
                    !shape2(t_o, hp.n_head * hp.v_head, D, p + "attn_output.weight")) {
                    return false;
                }
                if (t_kb->info.ne[0] != hp.qk_nope || t_kb->info.ne[1] != hp.kv_lora || t_kb->info.ne[2] != hp.n_head ||
                    t_vb->info.ne[0] != hp.kv_lora || t_vb->info.ne[1] != hp.v_head || t_vb->info.ne[2] != hp.n_head) {
                    err = "bailingmoe3: layer " + std::to_string(il) + ": attn_k_b / attn_v_b shapes";
                    return false;
                }
                const part_list parts = {{t_q, {c * n_h * qkh, n_h * qkh}}, {t_gt, {c * n_h, n_h}}, {t_kv, {0, kvw}}};
                if (same_fmt_cols(parts)) {
                    lw.w_mla      = rows_packed(parts, sb, o.w_mla);
                    lw.mla_merged = true;
                } else {
                    lw.wq_mla = rows_of(*t_q, c * n_h * qkh, n_h * qkh, sb, o.wq_mla);
                    lw.wgate  = rows_of(*t_gt, c * n_h, n_h, sb, o.wgate);
                    lw.wkv_a  = rows_of(*t_kv, 0, kvw, sb, o.wkv_a);
                }
                lw.mla_ld = proj_ld;
                if (!vec(p + "attn_kv_a_norm.weight", 0, hp.kv_lora, o.kv_norm)) {
                    return false;
                }
                // per-head absorptions: head h's [kv_lora rows, qk_nope cols] / [v_head rows, kv_lora cols]
                const qmat kb = rows_of(*t_kb, c * n_h * hp.kv_lora, n_h * hp.kv_lora, sb, o.wk_b);
                lw.wk_b       = {nullptr, kb.fmt, hp.kv_lora, hp.qk_nope, kb.row_bytes};
                lw.wkb_hs     = static_cast<size_t>(hp.kv_lora) * kb.row_bytes;
                const qmat vb = rows_of(*t_vb, c * n_h * hp.v_head, n_h * hp.v_head, sb, o.wv_b);
                lw.wv_b       = {nullptr, vb.fmt, hp.v_head, hp.kv_lora, vb.row_bytes};
                lw.wvb_hs     = static_cast<size_t>(hp.v_head) * vb.row_bytes;
                if (!splits_ok(t_o->fmt, n_h * hp.v_head)) {
                    err = "bailingmoe3: layer " + std::to_string(il) + ": attn_output's " + qfmt_name(t_o->fmt) +
                          " blocks do not split by heads (use --fnfl-single-card N)";
                    return false;
                }
                lw.wo = cols_of(*t_o, c * n_h * hp.v_head, n_h * hp.v_head, sb, o.wo);
            }

            // FFN
            lw.is_moe = il >= hp.n_dense_lead;
            if (!lw.is_moe) {
                const tensor_loc *t_g = nullptr, *t_u = nullptr, *t_d = nullptr;
                if (!need(p + "ffn_gate.weight", t_g) || !need(p + "ffn_up.weight", t_u) ||
                    !need(p + "ffn_down.weight", t_d) || !shape2(t_g, D, hp.n_ff, p + "ffn_gate.weight") ||
                    !shape2(t_u, D, hp.n_ff, p + "ffn_up.weight") || !shape2(t_d, hp.n_ff, D, p + "ffn_down.weight")) {
                    return false;
                }
                lw.n_ff = hp.n_ff / n_cards;
                if (!splits_ok(t_d->fmt, lw.n_ff)) {
                    err = "bailingmoe3: layer " + std::to_string(il) + ": ffn_down's " + qfmt_name(t_d->fmt) +
                          " blocks do not split over the cards (use --fnfl-single-card N)";
                    return false;
                }
                lw.ffn_gate = rows_of(*t_g, c * lw.n_ff, lw.n_ff, sb, o.gate);
                lw.ffn_up   = rows_of(*t_u, c * lw.n_ff, lw.n_ff, sb, o.up);
                lw.ffn_down = cols_of(*t_d, c * lw.n_ff, lw.n_ff, sb, o.down);
                continue;
            }
            const tensor_loc *t_gi = nullptr, *t_eg = nullptr, *t_eu = nullptr, *t_ed = nullptr;
            if (!need(p + "ffn_gate_inp.weight", t_gi) || !need(p + "ffn_gate_exps.weight", t_eg) ||
                !need(p + "ffn_up_exps.weight", t_eu) || !need(p + "ffn_down_exps.weight", t_ed)) {
                return false;
            }
            if (t_gi->fmt != qfmt::f32 || !shape2(t_gi, D, hp.n_expert, p + "ffn_gate_inp.weight")) {
                if (err.empty()) {
                    err = "bailingmoe3: layer " + std::to_string(il) + ": ffn_gate_inp must be F32";
                }
                return false;
            }
            lw.gate_inp = rows_of(*t_gi, 0, hp.n_expert, sb, o.gate_inp);
            if (!vec(p + "exp_probs_b.bias", 0, hp.n_expert, o.probs_b)) {
                return false;
            }
            const int32_t nf = hp.n_ff_exp;
            if (t_eg->info.ne[0] != D || t_eg->info.ne[1] != nf || t_eg->info.ne[2] != hp.n_expert ||
                t_eu->info.ne[0] != D || t_eu->info.ne[1] != nf || t_eu->info.ne[2] != hp.n_expert ||
                t_ed->info.ne[0] != nf || t_ed->info.ne[1] != D || t_ed->info.ne[2] != hp.n_expert) {
                err = "bailingmoe3: layer " + std::to_string(il) + ": routed expert shapes";
                return false;
            }
            if (is_float(t_eg->fmt) || is_float(t_eu->fmt) || is_float(t_ed->fmt)) {
                err = "bailingmoe3: layer " + std::to_string(il) + ": float routed experts are not supported";
                return false;
            }
            const qmat mg          = rows_of(*t_eg, cc.exp_off * nf, cc.exp_n * nf, sb, o.egate);
            const qmat mu          = rows_of(*t_eu, cc.exp_off * nf, cc.exp_n * nf, sb, o.eup);
            lw.exp_gu.gate_fmt     = mg.fmt;
            lw.exp_gu.up_fmt       = mu.fmt;
            lw.exp_gu.gate_rb      = mg.row_bytes;
            lw.exp_gu.up_rb        = mu.row_bytes;
            lw.exp_gu.gate_stride  = static_cast<size_t>(nf) * mg.row_bytes;
            lw.exp_gu.up_stride    = static_cast<size_t>(nf) * mu.row_bytes;
            lw.exp_gu.n_ff         = nf;
            lw.exp_gu.cols         = D;
            const qmat dm          = rows_of(*t_ed, cc.exp_off * D, cc.exp_n * D, sb, o.edown);
            lw.exp_down.fmt        = t_ed->fmt;
            lw.exp_down.rows       = D;
            lw.exp_down.cols       = nf;
            lw.exp_down.row_bytes  = dm.row_bytes;
            lw.exp_down.exp_stride = static_cast<size_t>(D) * dm.row_bytes;
            // the shared expert: rows / columns split when its down blocks allow, else whole on card 0
            const tensor_loc *t_sg = nullptr, *t_su = nullptr, *t_sd = nullptr;
            if (!need(ps + "ffn_gate_shexp.weight", t_sg) || !need(ps + "ffn_up_shexp.weight", t_su) ||
                !need(ps + "ffn_down_shexp.weight", t_sd) ||
                !shape2(t_sg, D, hp.n_ff_shexp, ps + "ffn_gate_shexp.weight") ||
                !shape2(t_su, D, hp.n_ff_shexp, ps + "ffn_up_shexp.weight") ||
                !shape2(t_sd, hp.n_ff_shexp, D, ps + "ffn_down_shexp.weight")) {
                return false;
            }
            const bool split = n_cards > 1 && splits_ok(t_sd->fmt, hp.n_ff_shexp / n_cards) &&
                               hp.n_ff_shexp % (32 * n_cards) == 0;
            if (split) {
                lw.sh_on   = true;
                lw.n_ff_sh = hp.n_ff_shexp / n_cards;
                lw.sh_gate = rows_of(*t_sg, c * lw.n_ff_sh, lw.n_ff_sh, sb, o.sh_gate);
                lw.sh_up   = rows_of(*t_su, c * lw.n_ff_sh, lw.n_ff_sh, sb, o.sh_up);
                lw.sh_down = cols_of(*t_sd, c * lw.n_ff_sh, lw.n_ff_sh, sb, o.sh_down);
            } else if (c == 0) {
                lw.sh_on   = true;
                lw.n_ff_sh = hp.n_ff_shexp;
                lw.sh_gate = rows_of(*t_sg, 0, lw.n_ff_sh, sb, o.sh_gate);
                lw.sh_up   = rows_of(*t_su, 0, lw.n_ff_sh, sb, o.sh_up);
                lw.sh_down = cols_of(*t_sd, 0, lw.n_ff_sh, sb, o.sh_down);
            }
        }
        cc.n_kda = kda_i;

        // upload
        cc.weight_bytes = align256(sb.cursor);
        if (!cuda_ok(cudaMalloc(&cc.weight_slab, cc.weight_bytes), "cudaMalloc weights", err)) {
            return false;
        }
        if (!cuda_ok(cudaStreamCreateWithFlags(reinterpret_cast<cudaStream_t *>(&cc.stream), cudaStreamNonBlocking),
                     "cudaStreamCreate", err)) {
            return false;
        }
        if (cublasCreate(reinterpret_cast<cublasHandle_t *>(&cc.blas)) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(static_cast<cublasHandle_t>(cc.blas), static_cast<cudaStream_t>(cc.stream)) !=
                CUBLAS_STATUS_SUCCESS) {
            err = "bailingmoe3: BLAS handle init failed";
            return false;
        }
#ifdef FNFL_PASCAL
        (void) cublasSetMathMode(static_cast<cublasHandle_t>(cc.blas), CUBLAS_DEFAULT_MATH);
#else
        (void) cublasSetMathMode(static_cast<cublasHandle_t>(cc.blas), CUBLAS_TENSOR_OP_MATH);
#endif
        const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
        for (const auto & op : sb.ops) {
            if (!cuda_ok(cudaMemcpyAsync(cc.weight_slab + op.dst, op.src, op.bytes, cudaMemcpyHostToDevice, st),
                         "upload weights", err)) {
                return false;
            }
        }
        if (!cuda_ok(cudaStreamSynchronize(st), "upload weights", err)) {
            return false;
        }
        sb.staged.clear();

        auto ptr  = [&](size_t off) -> const uint8_t * { return cc.weight_slab + off; };
        auto fptr = [&](size_t off) -> const float * { return reinterpret_cast<const float *>(cc.weight_slab + off); };
        cc.lm_head.data  = ptr(o_head);
        cc.tok_embd      = embd;
        cc.tok_embd.data = ptr(o_embd);
        cc.output_norm   = fptr(o_onorm);
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            layer_weights & lw = cc.layers[il];
            const loffs &   o  = lo[il];
            lw.attn_norm       = fptr(o.attn_norm);
            lw.ffn_norm        = fptr(o.ffn_norm);
            lw.wo.data         = ptr(o.wo);
            if (lw.is_kda) {
                if (lw.in_merged) {
                    lw.w_in.data = ptr(o.w_in);
                } else {
                    lw.wq.data    = ptr(o.wq);
                    lw.wk.data    = ptr(o.wk);
                    lw.wv.data    = ptr(o.wv);
                    lw.wf.data    = ptr(o.wf);
                    lw.wg.data    = ptr(o.wg);
                    lw.wbeta.data = ptr(o.wbeta);
                }
                lw.conv_w   = fptr(o.conv_w);
                lw.dt_bias  = fptr(o.dt_bias);
                lw.ssm_a    = fptr(o.ssm_a);
                lw.ssm_norm = fptr(o.ssm_norm);
            } else {
                if (lw.mla_merged) {
                    lw.w_mla.data = ptr(o.w_mla);
                } else {
                    lw.wq_mla.data = ptr(o.wq_mla);
                    lw.wgate.data  = ptr(o.wgate);
                    lw.wkv_a.data  = ptr(o.wkv_a);
                }
                lw.kv_norm   = fptr(o.kv_norm);
                lw.wk_b.data = ptr(o.wk_b);
                lw.wv_b.data = ptr(o.wv_b);
            }
            if (!lw.is_moe) {
                lw.ffn_gate.data = ptr(o.gate);
                lw.ffn_up.data   = ptr(o.up);
                lw.ffn_down.data = ptr(o.down);
            } else {
                lw.gate_inp.data   = ptr(o.gate_inp);
                lw.probs_b         = fptr(o.probs_b);
                lw.exp_gu.gate     = ptr(o.egate);
                lw.exp_gu.up       = ptr(o.eup);
                lw.exp_down.data   = ptr(o.edown);
                if (lw.sh_on) {
                    lw.sh_gate.data = ptr(o.sh_gate);
                    lw.sh_up.data   = ptr(o.sh_up);
                    lw.sh_down.data = ptr(o.sh_down);
                }
            }
        }

        // the IQ grids (offsets k_grid_*)
        {
            std::vector<uint32_t> g(k_grid_words, 0u);
            std::memcpy(g.data() + k_grid_iq3s, fn::experts::iq3s_grid, sizeof(fn::experts::iq3s_grid));
            std::memcpy(g.data() + k_grid_iq2xxs, fn::experts::iq2xxs_grid, sizeof(fn::experts::iq2xxs_grid));
            std::memcpy(g.data() + k_grid_iq2xs, fn::experts::iq2xs_grid, sizeof(fn::experts::iq2xs_grid));
            std::memcpy(g.data() + k_grid_iq2s, fn::experts::iq2s_grid, sizeof(fn::experts::iq2s_grid));
            std::memcpy(g.data() + k_grid_iq3xxs, fn::experts::iq3xxs_grid, sizeof(fn::experts::iq3xxs_grid));
            if (!cuda_ok(cudaMalloc(&cc.grid, k_grid_words * sizeof(uint32_t)), "cudaMalloc grid", err) ||
                !cuda_ok(cudaMemcpy(cc.grid, g.data(), k_grid_words * sizeof(uint32_t), cudaMemcpyHostToDevice),
                         "upload grid", err)) {
                return false;
            }
        }

        auto alloc = [&](auto *& p, size_t count, const char * name) -> bool {
            if (count == 0) {
                p = nullptr;
                return true;
            }
            return cuda_ok(cudaMalloc(&p, count * sizeof(*p)), name, err);
        };

        // MLA compressed KV caches (replicated) and the KDA states
        cc.cells = n_ctx;
        cc.mla_cache.assign(mla_i, nullptr);
        for (int32_t i = 0; i < mla_i; ++i) {
            const size_t n = static_cast<size_t>(n_ctx) * k_mla_row;
            if (!alloc(cc.mla_cache[i], n, "MLA KV cache")) {
                return false;
            }
            (void) cudaMemset(cc.mla_cache[i], 0, n * sizeof(uint16_t));
        }
        const size_t s_n  = static_cast<size_t>(cc.n_kda) * n_h * hd * hd;
        const size_t cv_n = static_cast<size_t>(cc.n_kda) * 3 * 3 * ch;
        const size_t rb   = static_cast<size_t>(cc.n_kda) * k_max_b;
        // Chunk-32 WY KDA prefill workspace: per (chunk, head): W[32,128] + U[32,128] + Q_sc[32,128] +
        // K_end[32,128] + P[32,32] + eg_end[128] = 17,536 floats
        const size_t wy_chunks = static_cast<size_t>((k_prefill_chunk + 31) / 32);
        const size_t kda_ws_n  = (cc.n_kda > 0 && hd == 128) ? wy_chunks * static_cast<size_t>(n_h) * 17536 : 0;
        if (!alloc(cc.kda_S, s_n, "KDA state") || !alloc(cc.kda_conv, cv_n, "KDA conv") ||
            !alloc(cc.kda_prefill_ws, kda_ws_n, "KDA prefill ws") ||
            !alloc(cc.ckpt_S, s_n, "KDA checkpoint") || !alloc(cc.ckpt_conv, cv_n, "KDA conv checkpoint") ||
            !alloc(cc.rec_x, rb * 3 * ch, "rec_x") || !alloc(cc.rec_k, rb * ch, "rec_k") ||
            !alloc(cc.rec_v, rb * ch, "rec_v") || !alloc(cc.rec_g, rb * ch, "rec_g") ||
            !alloc(cc.rec_b, rb * n_h, "rec_b") || !alloc(cc.d_n_acc, 1, "d_n_acc")) {
            return false;
        }
        if (s_n > 0) {
            (void) cudaMemset(cc.kda_S, 0, s_n * sizeof(float));
            (void) cudaMemset(cc.kda_conv, 0, cv_n * sizeof(float));
        }
        (void) cudaMemset(cc.d_n_acc, 0, sizeof(int32_t));

        // scratch
        const size_t mr      = static_cast<size_t>(k_prefill_chunk);
        int32_t      nff_max = std::max(1, hp.n_ff_exp);
        size_t       wf16    = 2 * static_cast<size_t>(hp.n_ff_exp) * D;
        for (const layer_weights & lw : cc.layers) {
            nff_max = std::max({nff_max, lw.n_ff, lw.n_ff_sh});
            wf16    = std::max({wf16, static_cast<size_t>(kda_ld) * D, static_cast<size_t>(mla_ld) * D,
                                static_cast<size_t>(D) * std::max(ch, n_h * hp.v_head),
                                static_cast<size_t>(n_h) * hp.kv_lora * std::max(hp.qk_nope, hp.v_head),
                                static_cast<size_t>(std::max(lw.n_ff, lw.n_ff_sh)) * D});
        }
        const int32_t mix_w  = std::max(ch, n_h * hp.kv_lora);
        const size_t  a_k    = static_cast<size_t>(std::max({D, ch, nff_max, n_h * hp.qk_nope, n_h * hp.kv_lora,
                                                              n_h * hp.v_head}));
        const int32_t top_k  = hp.n_expert_used;
        cc.max_tiles         = static_cast<int32_t>(mr) * top_k / k_moe_tb + std::min<int32_t>(cc.exp_n, mr * top_k) + 1;
        const size_t  q8_d   = q8a_row_bytes(D);
        cc.w_f16_n           = wf16;
        cc.a_f16_n           = mr * a_k;
        if (!alloc(cc.x, mr * D, "x") || !alloc(cc.xn, mr * D, "xn") || !alloc(cc.q8_x, mr * q8_d, "q8_x") ||
            !alloc(cc.xm, mr * D, "xm") || !alloc(cc.q8_m, mr * q8_d, "q8_m") || !alloc(cc.h_out, mr * D, "h_out") ||
            !alloc(cc.q8_h, mr * q8_d, "q8_h") || !alloc(cc.proj, mr * proj_ld, "proj") ||
            !alloc(cc.conv_o, mr * 3 * ch, "conv_o") || !alloc(cc.gbuf, mr * ch, "gbuf") ||
            !alloc(cc.bbuf, mr * n_h, "bbuf") || !alloc(cc.mix_o, mr * mix_w, "mix_o") ||
            !alloc(cc.q8_o, static_cast<size_t>(k_max_b) * q8a_row_bytes(mix_w), "q8_o") ||
            !alloc(cc.q_att, mr * n_h * k_mla_row, "q_att") ||
            !alloc(cc.q8_q, static_cast<size_t>(k_max_b) * q8a_row_bytes(n_h * hp.qk_nope), "q8_q") ||
            !alloc(cc.mla_v, mr * n_h * hp.v_head, "mla_v") ||
            !alloc(cc.q8_v, static_cast<size_t>(k_max_b) * q8a_row_bytes(n_h * hp.v_head), "q8_v") ||
            !alloc(cc.attn_part, static_cast<size_t>(k_max_b) * n_h * k_mla_splits * (k_mla_lat + 2), "attn_part") ||
            !alloc(cc.part_a, mr * D, "part_a") || !alloc(cc.part_f, mr * D, "part_f") ||
            !alloc(cc.gu, mr * 2 * nff_max, "gu") || !alloc(cc.mlp_h, mr * nff_max, "mlp_h") ||
            !alloc(cc.q8_f, static_cast<size_t>(k_max_b) * q8a_row_bytes(nff_max), "q8_f") ||
            !alloc(cc.rlogits, mr * hp.n_expert, "rlogits") || !alloc(cc.sel_e, mr * top_k, "sel_e") ||
            !alloc(cc.sel_w, mr * top_k, "sel_w") ||
            !alloc(cc.tiles, static_cast<size_t>(cc.max_tiles) * (2 + 2 * k_moe_tb), "tiles") ||
            !alloc(cc.tiles_n, 1, "tiles_n") ||
            !alloc(cc.moe_exp_cnt, static_cast<size_t>(cc.exp_n + 1), "moe_exp_cnt") ||
            !alloc(cc.moe_exp_off, static_cast<size_t>(cc.exp_n), "moe_exp_off") ||
            !alloc(cc.moe_grp_tok, mr * top_k, "moe_grp_tok") ||
            !alloc(cc.moe_grp_slot, mr * top_k, "moe_grp_slot") ||
            !alloc(cc.moe_hq, static_cast<size_t>(cc.max_tiles) * k_moe_tb * q8a_row_bytes(hp.n_ff_exp), "moe_hq") ||
            !alloc(cc.moe_gf, static_cast<size_t>(cc.max_tiles) * k_moe_tb * hp.n_ff_exp, "moe_gf") ||
            !alloc(cc.moe_y, mr * top_k * D, "moe_y") ||
            !alloc(cc.logits, static_cast<size_t>(k_max_b) * cc.vocab_n, "logits") ||
            !alloc(cc.w_f16, cc.w_f16_n, "w_f16") || !alloc(cc.a_f16, cc.a_f16_n, "a_f16") ||
            !alloc(cc.a_scale, mr, "a_scale") || !alloc(cc.d_tok_pf, mr, "d_tok_pf") ||
            !alloc(cc.d_tokens, static_cast<size_t>(k_max_b), "d_tokens") || !alloc(cc.d_pos, 1, "d_pos") ||
            !alloc(cc.d_argmax_id, k_max_b, "d_argmax_id") || !alloc(cc.d_argmax_v, k_max_b, "d_argmax_v") ||
            !alloc(cc.d_final_id, k_max_b, "d_final_id")) {
            return false;
        }
        cudaEvent_t ev = nullptr;
        if (!cuda_ok(cudaMallocHost(&cc.h_tokens, k_max_b * sizeof(int32_t)), "h_tokens", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_meta, 4 * sizeof(int32_t)), "h_meta", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_argmax_id, k_max_b * sizeof(int32_t)), "h_argmax_id", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_moe_cnt, static_cast<size_t>(cc.exp_n + 1) * sizeof(int32_t)), "h_moe_cnt",
                     err) ||
            !cuda_ok(cudaMallocHost(&cc.h_moe_off, static_cast<size_t>(cc.exp_n) * sizeof(int32_t)), "h_moe_off",
                     err) ||
            !cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ev_route", err)) {
            return false;
        }
        cc.ev_route = ev;
        (void) cudaMemset(cc.d_pos, 0, sizeof(int32_t));
        (void) cudaMemset(cc.d_tokens, 0, k_max_b * sizeof(int32_t));
        (void) cudaMemset(cc.part_f, 0, mr * D * sizeof(float));

        if (n_cards == 2) {
            // ping-pong send slots of the largest exchange: k_prefill_chunk rows of [FFN | MoE] partials
            cc.p2p.slot_stride      = static_cast<int64_t>(mr) * 2 * D;
            cc.p2p.host_mem         = host_mem;
            const size_t flag_bytes = static_cast<size_t>(k_ar_blocks + 1) * k_flag_stride * sizeof(uint32_t);
            const size_t send_bytes = 2 * static_cast<size_t>(cc.p2p.slot_stride) * sizeof(float);
            if (!alloc(cc.p2p.seq_dev, k_ar_blocks + 1, "p2p seq")) {
                return false;
            }
            if (host_mem) {
                const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
                if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.send_buf), send_bytes, fl), "host send", err) ||
                    !cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.flag_loc), flag_bytes, fl), "host flags", err) ||
                    !cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.xbuf), 32 * sizeof(float), fl), "host xbuf", err)) {
                    return false;
                }
                std::memset(cc.p2p.flag_loc, 0, flag_bytes);
                std::memset(cc.p2p.xbuf, 0, 32 * sizeof(float));
                void * dv = nullptr;
                if (!cuda_ok(cudaHostGetDevicePointer(&dv, cc.p2p.send_buf, 0), "host send view", err)) {
                    return false;
                }
                if (dv != cc.p2p.send_buf) {
                    err = "bailingmoe3: mapped host memory without unified addressing is not supported";
                    return false;
                }
            } else {
                if (!alloc(cc.p2p.send_buf, 2 * static_cast<size_t>(cc.p2p.slot_stride), "p2p send") ||
                    !alloc(cc.p2p.xbuf, 32, "p2p xbuf")) {
                    return false;
                }
#ifdef FNFL_HIP
                if (!cuda_ok(hipExtMallocWithFlags(reinterpret_cast<void **>(&cc.p2p.flag_loc), flag_bytes,
                                                   hipDeviceMallocUncached),
                             "hipExtMallocWithFlags p2p flags", err)) {
                    return false;
                }
#else
                if (!cuda_ok(cudaMalloc(&cc.p2p.flag_loc, flag_bytes), "cudaMalloc p2p flags", err)) {
                    return false;
                }
#endif
                (void) cudaMemset(cc.p2p.flag_loc, 0, flag_bytes);
                (void) cudaMemset(cc.p2p.xbuf, 0, 32 * sizeof(float));
            }
            (void) cudaMemset(cc.p2p.seq_dev, 0, (k_ar_blocks + 1) * sizeof(uint32_t));
        }
        if (!cuda_ok(cudaDeviceSynchronize(), "scratch init", err)) {
            return false;
        }
    }
    if (n_cards == 2) {
        cards[0].p2p.peer_buf  = cards[1].p2p.send_buf;
        cards[0].p2p.flag_rem  = cards[1].p2p.flag_loc;
        cards[0].p2p.peer_xbuf = cards[1].p2p.xbuf;
        cards[1].p2p.peer_buf  = cards[0].p2p.send_buf;
        cards[1].p2p.flag_rem  = cards[0].p2p.flag_loc;
        cards[1].p2p.peer_xbuf = cards[0].p2p.xbuf;
    }
    return true;
}

} // namespace fn::bailingmoe3
