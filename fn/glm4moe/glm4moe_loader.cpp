// GGUF loader of the GLM-4.5 MoE engine (general.architecture "glm4moe": GLM-4.5, 4.5-Air, 4.6, 4.7), sharded for
// TP=2 (heads, dense / shared-expert rows and columns at a block-aligned split, routed experts by ID, vocab rows) or
// whole on one card. The bundled NextN/MTP blocks (blk.n_layer .. block_count - 1) are never looked up.

#include "fn/glm4moe/glm4moe_types.h"
#include "fn/glm4moe/glm4moe_kernels.cuh"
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
#include <numeric>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace fn::glm4moe {
namespace {

bool cuda_ok(cudaError_t e, const char * what, std::string & err) {
    if (e == cudaSuccess) {
        return true;
    }
    err = std::string("glm4moe: ") + what + ": " + cudaGetErrorString(e);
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
            auto        ms = std::make_unique<mapped_shard>();
            struct stat st{};
            ms->fd = ::open(p.c_str(), O_RDONLY);
            if (ms->fd < 0 || fstat(ms->fd, &st) != 0) {
                err = "glm4moe: cannot open " + p;
                return false;
            }
            void * mem = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, ms->fd, 0);
            if (mem == MAP_FAILED) {
                err = "glm4moe: mmap failed on " + p;
                return false;
            }
            ms->base = static_cast<const uint8_t *>(mem);
            ms->size = static_cast<size_t>(st.st_size);
            bytes += static_cast<uint64_t>(st.st_size);
            for (const auto & t : dir.tensors) {
                const qfmt f   = qfmt_from_name(t.type_name);
                uint64_t   nel = 1;
                for (int d = 0; d < 4; ++d) {
                    nel *= static_cast<uint64_t>(std::max<int64_t>(1, t.ne[d]));
                }
                params += nel;
                if (t.offset + t.bytes > ms->size) {
                    err = "glm4moe: tensor " + t.name + " runs past the end of " + p;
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

    bool read_b(const std::string & key, bool def) const {
        std::vector<bool> v;
        if (fnfl_gguf_read_bools(paths[0], key, v) && !v.empty()) {
            return v[0];
        }
        const int64_t i = fnfl_gguf_read_int(paths[0], key);
        return i >= 0 ? i != 0 : def;
    }

    // a per-layer key: an array of n, or one scalar for every layer
    bool read_layer_ints(const std::string & key, int32_t n, int32_t * out, std::string & err) const {
        std::vector<int64_t> v;
        if (fnfl_gguf_read_ints(paths[0], key, v) && static_cast<int32_t>(v.size()) >= n && v.size() > 1) {
            for (int32_t i = 0; i < n; ++i) {
                out[i] = static_cast<int32_t>(v[i]);
            }
            return true;
        }
        const int64_t s = fnfl_gguf_read_int(paths[0], key);
        if (s < 0) {
            err = "glm4moe: missing " + key;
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

// the GEMV kernels' column granularity of a format (K-quant / IQ superblocks: 256; Q2_0: 64; the rest: 32)
int32_t gemv_cols_align(qfmt f) {
    return std::max<int32_t>(32, qfmt_block_elems(f));
}

// card 0's share of a row-parallel FFN of n rows: the half aligned down to lcm(down's block, 32) (so both shares are
// whole blocks of ffn_down's columns and whole q8 activation blocks)
int32_t ffn_split(int32_t n, qfmt down_fmt, int32_t n_cards) {
    if (n_cards == 1) {
        return n;
    }
    const int32_t a = std::lcm(gemv_cols_align(down_fmt), 32);
    return (n / 2) / a * a;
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
    for (auto & p : c.k_cache) {
        dfree(p);
    }
    for (auto & p : c.v_cache) {
        dfree(p);
    }
    c.k_cache.clear();
    c.v_cache.clear();
    dfree(c.x);
    dfree(c.xn_a);
    dfree(c.xn_m);
    dfree(c.q8_a);
    dfree(c.q8_m);
    dfree(c.h_out);
    dfree(c.q8_h);
    dfree(c.qkv);
    dfree(c.q_rope);
    dfree(c.attn_o);
    dfree(c.q8_o);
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
    c.p2p = p2p_card{};
    hfree(c.h_tokens);
    hfree(c.h_meta);
    hfree(c.h_argmax_id);
    hfree(c.h_moe_cnt);
    hfree(c.h_moe_off);
}

bool load_weights(const std::string & model_path, int32_t n_cards, const int32_t * devices, int32_t n_ctx,
                  hparams & hp, std::vector<card_ctx> & cards, load_result & lr, std::string & err) {
    if (n_cards != 1 && n_cards != 2) {
        err = "glm4moe: only 1 or 2 cards are supported";
        return false;
    }
    gguf_file tf;
    if (!tf.open(model_path, err)) {
        return false;
    }
    {
        std::string arch;
        fnfl_gguf_read_string(tf.paths[0], "general.architecture", arch);
        if (arch != "glm4moe") {
            err = "glm4moe: general.architecture is '" + arch + "', not glm4moe";
            return false;
        }
    }
    const std::string a = "glm4moe.";
    hp.n_layer_all     = tf.read_i(a + "block_count", -1);
    hp.n_nextn         = tf.read_i(a + "nextn_predict_layers", 0);
    hp.n_layer         = hp.n_layer_all - hp.n_nextn;
    hp.n_ctx_train     = tf.read_i(a + "context_length", 131072);
    hp.n_embd          = tf.read_i(a + "embedding_length", -1);
    hp.n_head          = tf.read_i(a + "attention.head_count", -1);
    hp.hd              = tf.read_i(a + "attention.key_length", hp.n_head > 0 ? hp.n_embd / hp.n_head : -1);
    const int32_t hd_v = tf.read_i(a + "attention.value_length", hp.hd);
    hp.n_rot           = tf.read_i(a + "rope.dimension_count", hp.hd);
    hp.freq_base       = tf.read_f(a + "rope.freq_base", 10000.0f);
    hp.rms_eps         = tf.read_f(a + "attention.layer_norm_rms_epsilon", 1e-5f);
    hp.n_expert        = tf.read_i(a + "expert_count", 0);
    hp.n_expert_used   = tf.read_i(a + "expert_used_count", 0);
    hp.n_expert_shared = tf.read_i(a + "expert_shared_count", 0);
    hp.n_ff_exp        = tf.read_i(a + "expert_feed_forward_length", 0);
    hp.n_dense_lead    = tf.read_i(a + "leading_dense_block_count", 0);
    if (hp.n_ff_exp <= 0 && hp.n_expert_used > 0) {
        hp.n_ff_exp = tf.read_i(a + "feed_forward_length", 0) / hp.n_expert_used; // llama-model: n_ff / n_expert_used
    }
    {
        std::vector<int64_t> fe; // expert_feed_forward_length may be a per-layer array: the trunk must be uniform
        if (fnfl_gguf_read_ints(tf.paths[0], a + "expert_feed_forward_length", fe) && fe.size() > 1) {
            for (int32_t il = hp.n_dense_lead; il < std::min<int32_t>(hp.n_layer_all - hp.n_nextn, static_cast<int32_t>(fe.size())); ++il) {
                if (fe[il] != fe[std::max(hp.n_dense_lead, 0)]) {
                    err = "glm4moe: per-layer expert_feed_forward_length values differ (not supported)";
                    return false;
                }
            }
            hp.n_ff_exp = static_cast<int32_t>(fe[std::min<size_t>(static_cast<size_t>(std::max(hp.n_dense_lead, 0)), fe.size() - 1)]);
        }
    }
    hp.w_scale         = tf.read_f(a + "expert_weights_scale", 1.0f);
    hp.w_norm          = tf.read_b(a + "expert_weights_norm", false);
    hp.gating          = tf.read_i(a + "expert_gating_func", 0);
    if (hp.gating == 0) {
        hp.gating = 2; // llama-model.cpp (LLM_ARCH_GLM4_MOE): absent -> LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
    }
    const int32_t n_group = tf.read_i(a + "expert_group_count", 0);
    if (hp.n_layer <= 0 || hp.n_layer > k_max_layers || hp.n_nextn < 0 || hp.n_embd <= 0 || hp.n_head <= 0) {
        err = "glm4moe: missing or out-of-range block_count / nextn_predict_layers / embedding_length / head_count";
        return false;
    }
    {
        std::string rs;
        if (fnfl_gguf_read_string(tf.paths[0], a + "rope.scaling.type", rs) && rs != "none" && !rs.empty()) {
            if (rs != "linear") {
                err = "glm4moe: rope.scaling.type '" + rs + "' is not supported (none / linear)";
                return false;
            }
            const float f = tf.read_f(a + "rope.scaling.factor", 1.0f);
            hp.freq_scale = f > 0.0f ? 1.0f / f : 1.0f;
        }
        std::vector<int64_t> sections;
        if (fnfl_gguf_read_ints(tf.paths[0], a + "rope.dimension_sections", sections)) {
            // M-RoPE (use_mrope): with text positions (all sections at pos) it is NeoX over the same dims
            std::fprintf(stderr, "FNFL glm4moe: rope.dimension_sections set: text-only positions (NeoX-equivalent)\n");
        }
    }
    const int32_t D = hp.n_embd;
    if (D % 128 != 0 || D > k_max_embd) {
        err = "glm4moe: embedding_length must be a multiple of 128 and at most " + std::to_string(k_max_embd);
        return false;
    }
    if (hd_v != hp.hd || !kern::attention_hd_ok(hp.hd) || hp.n_rot <= 0 || hp.n_rot > hp.hd || hp.n_rot % 2 != 0) {
        err = "glm4moe: head size " + std::to_string(hp.hd) + " (value " + std::to_string(hd_v) + ", rope dims " +
              std::to_string(hp.n_rot) + ") not supported (64 / 128 / 256, key == value, even rope dims <= head)";
        return false;
    }
    if (hp.n_expert <= 0 || hp.n_expert > k_max_expert || hp.n_expert_used <= 0 || hp.n_expert_used > k_top_k_max ||
        hp.n_expert_used > 32 || hp.n_expert % n_cards != 0 || hp.n_ff_exp <= 0 || hp.n_ff_exp % 32 != 0 ||
        hp.n_expert_shared < 0 || hp.gating < 1 || hp.gating > 2 || n_group > 1 || hp.n_dense_lead < 0 ||
        hp.n_dense_lead > hp.n_layer) {
        err = "glm4moe: unsupported expert configuration (experts " + std::to_string(hp.n_expert) + ", used " +
              std::to_string(hp.n_expert_used) + ", ff " + std::to_string(hp.n_ff_exp) + ", gating " +
              std::to_string(hp.gating) + ", groups " + std::to_string(n_group) + ")";
        return false;
    }
    if (hp.n_head % n_cards != 0) {
        err = "glm4moe: head_count not divisible by the cards";
        return false;
    }
    if (!tf.read_layer_ints(a + "attention.head_count_kv", hp.n_layer, hp.n_head_kv, err) ||
        !tf.read_layer_ints(a + "feed_forward_length", hp.n_layer, hp.n_ff, err)) {
        return false;
    }
    for (int32_t il = 0; il < hp.n_layer; ++il) {
        if (hp.n_head_kv[il] <= 0 || hp.n_head_kv[il] % n_cards != 0 || hp.n_head % hp.n_head_kv[il] != 0 ||
            hp.n_ff[il] % 32 != 0) {
            err = "glm4moe: layer " + std::to_string(il) + ": KV heads or feed_forward_length do not split over " +
                  std::to_string(n_cards) + " card(s)";
            return false;
        }
    }

    const tensor_loc * t_embd = tf.get("token_embd.weight");
    const tensor_loc * t_out  = tf.get("output.weight");
    const tensor_loc * t_on   = tf.get("output_norm.weight");
    if (t_embd == nullptr || t_on == nullptr) {
        err = "glm4moe: missing token_embd.weight or output_norm.weight";
        return false;
    }
    if (!kern::fmt_supported(t_embd->fmt) || (t_out != nullptr && !kern::fmt_supported(t_out->fmt))) {
        err = "glm4moe: unsupported token_embd / output type";
        return false;
    }
    hp.n_vocab = static_cast<int32_t>(t_embd->info.ne[1]);
    if (t_embd->info.ne[0] != D || (t_out != nullptr && (t_out->info.ne[0] != D || t_out->info.ne[1] != hp.n_vocab))) {
        err = "glm4moe: token_embd / output shapes do not match embedding_length";
        return false;
    }

    // the all-reduce transport between the two cards: P2P when both see each other, else mapped pinned host memory
    bool host_mem = false;
    if (n_cards == 2) {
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
                std::fprintf(stderr, "FNFL glm4moe: peer access failed (%s): all-reduce through host memory\n",
                             cudaGetErrorString(pe));
                host_mem = true;
            }
            (void) cudaGetLastError();
        }
        if (host_mem) {
            std::fprintf(stderr, "FNFL glm4moe: no GPU peer access: the all-reduce goes through mapped host memory\n");
        }
    }
    if (const char * fx = std::getenv("FNFL_GLM_HOST_AR"); fx != nullptr && *fx != '\0' && std::strcmp(fx, "0") != 0 &&
        n_cards == 2) {
        host_mem = true; // force the fallback (testing)
    }
    lr.p2p_host = host_mem;

    if (n_ctx <= 0) {
        n_ctx = hp.n_ctx_train;
    }
    lr.n_ctx        = n_ctx;
    lr.file_bytes   = tf.bytes;
    lr.total_params = tf.params;

    cards.clear();
    cards.resize(n_cards);
    for (int32_t c = 0; c < n_cards; ++c) {
        card_ctx & cc = cards[c];
        cc.device     = devices[c];
        cc.card_idx   = c;
        cc.n_cards    = n_cards;
        if (!cuda_ok(cudaSetDevice(cc.device), "cudaSetDevice", err)) {
            return false;
        }
        slab_builder sb;

        // vocab rows of the embedding and the LM head (tied: output = token_embd)
        const int32_t vchunk = hp.n_vocab / n_cards;
        cc.vocab_off         = vchunk * c;
        cc.vocab_n           = c == n_cards - 1 ? hp.n_vocab - cc.vocab_off : vchunk;
        size_t o_head = 0, o_embd = 0;
        cc.lm_head  = rows_of(t_out != nullptr ? *t_out : *t_embd, cc.vocab_off, cc.vocab_n, sb, o_head);
        cc.tok_embd = cc.lm_head;
        o_embd      = o_head;
        if (t_out != nullptr) {
            cc.tok_embd = rows_of(*t_embd, cc.vocab_off, cc.vocab_n, sb, o_embd);
        }
        if (t_on->fmt != qfmt::f32 || t_on->info.ne[0] != D) {
            err = "glm4moe: output_norm.weight is not F32 [D]";
            return false;
        }
        const size_t o_onorm = sb.add_raw(t_on->base, static_cast<size_t>(D) * 4);

        cc.exp_n   = hp.n_expert / n_cards;
        cc.exp_off = cc.exp_n * c;

        struct loffs {
            size_t attn_norm = 0, post_attn = 0, q_norm = 0, k_norm = 0, bq = 0, bk = 0, bv = 0;
            size_t wq = 0, wk = 0, wv = 0, wqkv = 0, wo = 0, gate = 0, up = 0, down = 0;
            size_t gate_inp = 0, probs_b = 0, egate = 0, eup = 0, edown = 0;
            bool   has_qn = false, has_kn = false, has_bq = false, has_bk = false, has_bv = false, has_pb = false;
        };
        std::vector<loffs> lo(hp.n_layer);
        cc.layers.assign(hp.n_layer, layer_weights{});

        auto need = [&](const std::string & n, const tensor_loc *& t) -> bool {
            t = tf.get(n);
            if (t == nullptr) {
                err = "glm4moe: missing tensor '" + n + "'";
                return false;
            }
            if (!kern::fmt_supported(t->fmt)) {
                err = "glm4moe: unsupported type '" + t->info.type_name + "' of " + n;
                return false;
            }
            return true;
        };
        // an F32 vector [len] (whole, or the slice [s0, s0 + n) when n > 0)
        auto vec = [&](const std::string & n, int64_t len, size_t & off, bool optional, bool & has, int64_t s0 = 0,
                       int64_t sn = 0) -> bool {
            const tensor_loc * t = tf.get(n);
            has                  = false;
            if (t == nullptr) {
                if (optional) {
                    return true;
                }
                err = "glm4moe: missing tensor '" + n + "'";
                return false;
            }
            if (t->fmt != qfmt::f32 || t->info.ne[0] != len) {
                err = "glm4moe: " + n + " is not F32 [" + std::to_string(len) + "]";
                return false;
            }
            const int64_t cnt = sn > 0 ? sn : len;
            off               = sb.add_raw(t->base + static_cast<size_t>(s0) * 4, static_cast<size_t>(cnt) * 4);
            has               = true;
            return true;
        };

        for (int32_t il = 0; il < hp.n_layer; ++il) {
            layer_weights &   lw = cc.layers[il];
            loffs &           o  = lo[il];
            const std::string p  = "blk." + std::to_string(il) + ".";
            const int32_t     hd = hp.hd;
            lw.is_moe            = hp.is_moe(il);
            lw.n_q               = hp.n_head / n_cards;
            lw.n_kv              = hp.n_head_kv[il] / n_cards;
            const int32_t qr = lw.n_q * hd, kr = lw.n_kv * hd;
            const int32_t Q = hp.n_head * hd, K = hp.n_head_kv[il] * hd;
            bool          has = false;

            if (!vec(p + "attn_norm.weight", D, o.attn_norm, false, has) ||
                !vec(p + "post_attention_norm.weight", D, o.post_attn, false, has) ||
                !vec(p + "attn_q_norm.weight", hd, o.q_norm, true, o.has_qn) ||
                !vec(p + "attn_k_norm.weight", hd, o.k_norm, true, o.has_kn)) {
                return false;
            }

            // Q / K / V: separate (GLM GGUFs) or fused attn_qkv; biases attn_{q,k,v}.bias or attn_qkv.bias
            const tensor_loc * t_qkv = tf.get(p + "attn_qkv.weight");
            const tensor_loc * t_o   = nullptr;
            if (!need(p + "attn_output.weight", t_o)) {
                return false;
            }
            if (t_o->info.ne[0] != Q || t_o->info.ne[1] != D) {
                err = "glm4moe: layer " + std::to_string(il) + ": attn_output shape";
                return false;
            }
            if (t_qkv != nullptr) {
                if (!kern::fmt_supported(t_qkv->fmt) || t_qkv->info.ne[0] != D || t_qkv->info.ne[1] != Q + 2 * K) {
                    err = "glm4moe: layer " + std::to_string(il) + ": attn_qkv shape or type";
                    return false;
                }
                lw.wqkv       = rows_packed({{t_qkv, {c * qr, qr}}, {t_qkv, {Q + c * kr, kr}}, {t_qkv, {Q + K + c * kr, kr}}},
                                            sb, o.wqkv);
                lw.qkv_merged = true;
                const tensor_loc * t_b = tf.get(p + "attn_qkv.bias");
                if (t_b != nullptr) {
                    if (t_b->fmt != qfmt::f32 || t_b->info.ne[0] != Q + 2 * K) {
                        err = "glm4moe: layer " + std::to_string(il) + ": attn_qkv.bias shape";
                        return false;
                    }
                    o.bq     = sb.add_raw(t_b->base + static_cast<size_t>(c) * qr * 4, static_cast<size_t>(qr) * 4);
                    o.bk     = sb.add_raw(t_b->base + static_cast<size_t>(Q + c * kr) * 4, static_cast<size_t>(kr) * 4);
                    o.bv     = sb.add_raw(t_b->base + static_cast<size_t>(Q + K + c * kr) * 4, static_cast<size_t>(kr) * 4);
                    o.has_bq = o.has_bk = o.has_bv = true;
                }
            } else {
                const tensor_loc *t_q = nullptr, *t_k = nullptr, *t_v = nullptr;
                if (!need(p + "attn_q.weight", t_q) || !need(p + "attn_k.weight", t_k) || !need(p + "attn_v.weight", t_v)) {
                    return false;
                }
                if (t_q->info.ne[0] != D || t_k->info.ne[0] != D || t_v->info.ne[0] != D || t_q->info.ne[1] != Q ||
                    t_k->info.ne[1] != K || t_v->info.ne[1] != K) {
                    err = "glm4moe: layer " + std::to_string(il) + ": attention shapes do not match the header";
                    return false;
                }
                if (t_q->fmt == t_k->fmt && t_k->fmt == t_v->fmt) {
                    lw.wqkv       = rows_packed({{t_q, {c * qr, qr}}, {t_k, {c * kr, kr}}, {t_v, {c * kr, kr}}}, sb, o.wqkv);
                    lw.qkv_merged = true;
                } else {
                    lw.wq = rows_of(*t_q, c * qr, qr, sb, o.wq);
                    lw.wk = rows_of(*t_k, c * kr, kr, sb, o.wk);
                    lw.wv = rows_of(*t_v, c * kr, kr, sb, o.wv);
                }
                if (!vec(p + "attn_q.bias", Q, o.bq, true, o.has_bq, static_cast<int64_t>(c) * qr, qr) ||
                    !vec(p + "attn_k.bias", K, o.bk, true, o.has_bk, static_cast<int64_t>(c) * kr, kr) ||
                    !vec(p + "attn_v.bias", K, o.bv, true, o.has_bv, static_cast<int64_t>(c) * kr, kr)) {
                    return false;
                }
            }
            if (!splits_ok(t_o->fmt, qr) || qr % gemv_cols_align(t_o->fmt) != 0) {
                err = "glm4moe: layer " + std::to_string(il) + ": attn_output's " + qfmt_name(t_o->fmt) +
                      " blocks do not split by heads (use --fnfl-single-card N)";
                return false;
            }
            lw.wo = cols_of(*t_o, c * qr, qr, sb, o.wo);

            // the dense FFN (leading layers) or the shared expert (MoE layers): row-parallel at a block-aligned split
            const std::string sfx = lw.is_moe ? "_shexp.weight" : ".weight";
            const int32_t     nff = lw.is_moe ? hp.n_ff_exp * hp.n_expert_shared : hp.n_ff[il];
            const tensor_loc *t_g = nullptr, *t_u = nullptr, *t_d = nullptr;
            if (nff > 0) {
                if (!need(p + "ffn_gate" + sfx, t_g) || !need(p + "ffn_up" + sfx, t_u) || !need(p + "ffn_down" + sfx, t_d)) {
                    return false;
                }
                if (t_g->info.ne[0] != D || t_g->info.ne[1] != nff || t_u->info.ne[0] != D || t_u->info.ne[1] != nff ||
                    t_d->info.ne[0] != nff || t_d->info.ne[1] != D) {
                    err = "glm4moe: layer " + std::to_string(il) + ": ffn" + (lw.is_moe ? " shexp" : "") + " shapes";
                    return false;
                }
                const int32_t s0    = ffn_split(nff, t_d->fmt, n_cards);
                const int32_t f0    = c == 0 ? 0 : s0;
                const int32_t fn    = c == 0 ? s0 : nff - s0;
                if (fn <= 0 || !splits_ok(t_d->fmt, fn) || fn % gemv_cols_align(t_d->fmt) != 0 || fn % 32 != 0) {
                    err = "glm4moe: layer " + std::to_string(il) + ": ffn_down's " + qfmt_name(t_d->fmt) +
                          " blocks do not split " + std::to_string(nff) + " columns over " + std::to_string(n_cards) +
                          " card(s) (use --fnfl-single-card N)";
                    return false;
                }
                if (il == 0) {
                    lr.ffn_split = s0;
                }
                lw.n_ff     = fn;
                lw.ffn_gate = rows_of(*t_g, f0, fn, sb, o.gate);
                lw.ffn_up   = rows_of(*t_u, f0, fn, sb, o.up);
                lw.ffn_down = cols_of(*t_d, f0, fn, sb, o.down);
            }

            if (lw.is_moe) {
                const tensor_loc * t_gi = nullptr;
                if (!need(p + "ffn_gate_inp.weight", t_gi)) {
                    return false;
                }
                if (t_gi->info.ne[0] != D || t_gi->info.ne[1] != hp.n_expert) {
                    err = "glm4moe: layer " + std::to_string(il) + ": ffn_gate_inp must be [D, n_expert]";
                    return false;
                }
                lw.gate_inp = rows_of(*t_gi, 0, hp.n_expert, sb, o.gate_inp);
                if (!vec(p + "exp_probs_b.bias", hp.n_expert, o.probs_b, true, o.has_pb)) {
                    return false;
                }
                const int32_t      nf   = hp.n_ff_exp;
                const tensor_loc * t_gu = tf.get(p + "ffn_gate_up_exps.weight");
                const tensor_loc * t_ed = nullptr;
                if (!need(p + "ffn_down_exps.weight", t_ed)) {
                    return false;
                }
                if (t_ed->info.ne[0] != nf || t_ed->info.ne[1] != D || t_ed->info.ne[2] != hp.n_expert) {
                    err = "glm4moe: layer " + std::to_string(il) + ": ffn_down_exps shape";
                    return false;
                }
                if (t_gu != nullptr) {
                    if (!kern::fmt_supported(t_gu->fmt) || t_gu->info.ne[0] != D || t_gu->info.ne[1] != 2 * nf ||
                        t_gu->info.ne[2] != hp.n_expert) {
                        err = "glm4moe: layer " + std::to_string(il) + ": ffn_gate_up_exps shape or type";
                        return false;
                    }
                    const int64_t rb     = qfmt_row_bytes(t_gu->fmt, D);
                    const qmat    m      = rows_of(*t_gu, cc.exp_off * 2 * nf, cc.exp_n * 2 * nf, sb, o.egate);
                    lw.exp_gu.fmt        = t_gu->fmt;
                    lw.exp_gu.cols       = D;
                    lw.exp_gu.n_ff       = nf;
                    lw.exp_gu.row_bytes  = m.row_bytes;
                    lw.exp_gu.exp_stride = static_cast<size_t>(2 * nf) * rb;
                    o.eup                = o.egate + static_cast<size_t>(nf) * rb;
                } else {
                    const tensor_loc *t_eg = nullptr, *t_eu = nullptr;
                    if (!need(p + "ffn_gate_exps.weight", t_eg) || !need(p + "ffn_up_exps.weight", t_eu)) {
                        return false;
                    }
                    if (t_eg->fmt != t_eu->fmt || t_eg->info.ne[0] != D || t_eg->info.ne[1] != nf ||
                        t_eg->info.ne[2] != hp.n_expert || t_eu->info.ne[0] != D || t_eu->info.ne[1] != nf ||
                        t_eu->info.ne[2] != hp.n_expert) {
                        err = "glm4moe: layer " + std::to_string(il) + ": ffn_gate_exps / ffn_up_exps shapes or formats";
                        return false;
                    }
                    const int64_t rb = qfmt_row_bytes(t_eg->fmt, D);
                    (void) rows_of(*t_eg, cc.exp_off * nf, cc.exp_n * nf, sb, o.egate);
                    (void) rows_of(*t_eu, cc.exp_off * nf, cc.exp_n * nf, sb, o.eup);
                    lw.exp_gu.fmt        = t_eg->fmt;
                    lw.exp_gu.cols       = D;
                    lw.exp_gu.n_ff       = nf;
                    lw.exp_gu.row_bytes  = static_cast<int32_t>(rb);
                    lw.exp_gu.exp_stride = static_cast<size_t>(nf) * rb;
                }
                if (qfmt_is_float(lw.exp_gu.fmt) || qfmt_is_float(t_ed->fmt)) {
                    err = "glm4moe: layer " + std::to_string(il) + ": float routed experts are not supported";
                    return false;
                }
                if (nf % gemv_cols_align(t_ed->fmt) != 0 || D % gemv_cols_align(lw.exp_gu.fmt) != 0) {
                    err = "glm4moe: layer " + std::to_string(il) + ": expert widths do not fit their blocks";
                    return false;
                }
                const qmat dm          = rows_of(*t_ed, cc.exp_off * D, cc.exp_n * D, sb, o.edown);
                lw.exp_down.fmt        = t_ed->fmt;
                lw.exp_down.rows       = D;
                lw.exp_down.cols       = nf;
                lw.exp_down.row_bytes  = dm.row_bytes;
                lw.exp_down.exp_stride = static_cast<size_t>(D) * dm.row_bytes;
            } else if (tf.get(p + "ffn_gate_inp.weight") != nullptr) {
                err = "glm4moe: layer " + std::to_string(il) + " has a router but is below leading_dense_block_count";
                return false;
            }
        }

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
            err = "glm4moe: BLAS handle init failed";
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
        cc.tok_embd.data = ptr(o_embd);
        cc.output_norm   = fptr(o_onorm);
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            layer_weights & lw = cc.layers[il];
            const loffs &   o  = lo[il];
            lw.attn_norm       = fptr(o.attn_norm);
            lw.post_attn_norm  = fptr(o.post_attn);
            lw.q_norm          = o.has_qn ? fptr(o.q_norm) : nullptr;
            lw.k_norm          = o.has_kn ? fptr(o.k_norm) : nullptr;
            lw.bq              = o.has_bq ? fptr(o.bq) : nullptr;
            lw.bk              = o.has_bk ? fptr(o.bk) : nullptr;
            lw.bv              = o.has_bv ? fptr(o.bv) : nullptr;
            if (lw.qkv_merged) {
                lw.wqkv.data = ptr(o.wqkv);
            } else {
                lw.wq.data = ptr(o.wq);
                lw.wk.data = ptr(o.wk);
                lw.wv.data = ptr(o.wv);
            }
            lw.wo.data = ptr(o.wo);
            if (lw.n_ff > 0) {
                lw.ffn_gate.data = ptr(o.gate);
                lw.ffn_up.data   = ptr(o.up);
                lw.ffn_down.data = ptr(o.down);
            }
            if (lw.is_moe) {
                lw.gate_inp.data = ptr(o.gate_inp);
                lw.exp_probs_b   = o.has_pb ? fptr(o.probs_b) : nullptr;
                lw.exp_gu.gate   = ptr(o.egate);
                lw.exp_gu.up     = ptr(o.eup);
                lw.exp_down.data = ptr(o.edown);
            }
        }

        // the packed IQ grids
        {
            std::vector<uint32_t> g(k_grid_words, 0u);
            std::memcpy(g.data() + k_grid_iq3s_off, fn::experts::iq3s_grid, 512 * sizeof(uint32_t));
            std::memcpy(g.data() + k_grid_iq3xxs_off, fn::experts::iq3xxs_grid, 256 * sizeof(uint32_t));
            std::memcpy(g.data() + k_grid_iq2xxs_off, fn::experts::iq2xxs_grid, 256 * sizeof(uint64_t));
            std::memcpy(g.data() + k_grid_iq2xs_off, fn::experts::iq2xs_grid, 512 * sizeof(uint64_t));
            std::memcpy(g.data() + k_grid_iq2s_off, fn::experts::iq2s_grid, 1024 * sizeof(uint64_t));
            if (!cuda_ok(cudaMalloc(&cc.grid, k_grid_words * sizeof(uint32_t)), "cudaMalloc grid", err) ||
                !cuda_ok(cudaMemcpy(cc.grid, g.data(), k_grid_words * sizeof(uint32_t), cudaMemcpyHostToDevice),
                         "upload grid", err)) {
                return false;
            }
        }

        // KV caches (FP16, head-major [n_kv][n_ctx][hd])
        cc.k_cache.assign(hp.n_layer, nullptr);
        cc.v_cache.assign(hp.n_layer, nullptr);
        cc.kv_cells = n_ctx;
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            const size_t n = static_cast<size_t>(n_ctx) * cc.layers[il].n_kv * hp.hd;
            if (!cuda_ok(cudaMalloc(&cc.k_cache[il], n * 2), "cudaMalloc K cache", err) ||
                !cuda_ok(cudaMalloc(&cc.v_cache[il], n * 2), "cudaMalloc V cache", err)) {
                return false;
            }
            (void) cudaMemset(cc.k_cache[il], 0, n * 2);
            (void) cudaMemset(cc.v_cache[il], 0, n * 2);
        }

        // scratch
        auto alloc = [&](auto *& p, size_t count, const char * name) -> bool {
            if (count == 0) {
                p = nullptr;
                return true;
            }
            return cuda_ok(cudaMalloc(&p, count * sizeof(*p)), name, err);
        };
        const size_t mr     = static_cast<size_t>(k_prefill_chunk);
        int32_t      qkv_ld = 0, qo_max = 0, nff_max = 0, nq_max = 0;
        size_t       wf16   = static_cast<size_t>(hp.n_expert) * D; // a non-F32 router
        int32_t      k_max  = D;
        for (const layer_weights & lw : cc.layers) {
            const int32_t rows = (lw.n_q + 2 * lw.n_kv) * hp.hd;
            qkv_ld             = std::max(qkv_ld, rows);
            qo_max             = std::max(qo_max, lw.n_q * hp.hd);
            nff_max            = std::max(nff_max, lw.n_ff);
            nq_max             = std::max(nq_max, lw.n_q);
            wf16 = std::max({wf16, static_cast<size_t>(rows) * D, static_cast<size_t>(D) * lw.n_q * hp.hd,
                             static_cast<size_t>(lw.n_ff) * D});
            k_max = std::max({k_max, lw.n_q * hp.hd, lw.n_ff});
        }
        const int32_t top_k = hp.n_expert_used;
        qkv_ld              = std::max(qkv_ld, D);
        nff_max             = std::max(nff_max, hp.n_ff_exp);
        wf16                = std::max(wf16, 2 * static_cast<size_t>(hp.n_ff_exp) * D);
        k_max               = std::max(k_max, hp.n_ff_exp);
        cc.max_tiles        = static_cast<int32_t>(mr) * top_k / k_moe_tb + cc.exp_n + 1;
        const size_t q8_d   = q8a_row_bytes(D);
        if (!alloc(cc.x, mr * D, "x") || !alloc(cc.xn_a, mr * D, "xn_a") || !alloc(cc.xn_m, mr * D, "xn_m") ||
            !alloc(cc.h_out, mr * D, "h_out") || !alloc(cc.q8_a, mr * q8_d, "q8_a") ||
            !alloc(cc.q8_m, mr * q8_d, "q8_m") || !alloc(cc.q8_h, mr * q8_d, "q8_h") ||
            !alloc(cc.qkv, mr * qkv_ld, "qkv") || !alloc(cc.q_rope, mr * qo_max, "q_rope") ||
            !alloc(cc.attn_o, mr * qo_max, "attn_o") ||
            !alloc(cc.q8_o, static_cast<size_t>(k_max_b) * q8a_row_bytes(qo_max), "q8_o") ||
            !alloc(cc.attn_part, static_cast<size_t>(k_max_b) * nq_max * k_attn_splits * (hp.hd + 2), "attn_part") ||
            !alloc(cc.part_a, mr * D, "part_a") || !alloc(cc.part_f, mr * D, "part_f") ||
            !alloc(cc.gu, mr * 2 * std::max(nff_max, 32), "gu") ||
            !alloc(cc.mlp_h, mr * std::max(nff_max, 32), "mlp_h") ||
            !alloc(cc.q8_f, static_cast<size_t>(k_max_b) * q8a_row_bytes(std::max(nff_max, 32)), "q8_f") ||
            !alloc(cc.logits, static_cast<size_t>(k_max_b) * cc.vocab_n, "logits") ||
            !alloc(cc.w_f16, wf16, "w_f16") || !alloc(cc.a_f16, mr * k_max, "a_f16") ||
            !alloc(cc.a_scale, mr, "a_scale") || !alloc(cc.d_tok_pf, mr, "d_tok_pf") ||
            !alloc(cc.d_tokens, static_cast<size_t>(k_max_b) + 1, "d_tokens") || !alloc(cc.d_pos, 1, "d_pos") ||
            !alloc(cc.d_argmax_id, k_max_b, "d_argmax_id") || !alloc(cc.d_argmax_v, k_max_b, "d_argmax_v") ||
            !alloc(cc.d_final_id, k_max_b, "d_final_id") || !alloc(cc.rlogits, mr * hp.n_expert, "rlogits") ||
            !alloc(cc.sel_e, mr * top_k, "sel_e") || !alloc(cc.sel_w, mr * top_k, "sel_w") ||
            !alloc(cc.tiles, static_cast<size_t>(cc.max_tiles) * (2 + 2 * k_moe_tb), "tiles") ||
            !alloc(cc.tiles_n, 1, "tiles_n") ||
            !alloc(cc.moe_exp_cnt, static_cast<size_t>(cc.exp_n + 1), "moe_exp_cnt") ||
            !alloc(cc.moe_exp_off, static_cast<size_t>(cc.exp_n), "moe_exp_off") ||
            !alloc(cc.moe_grp_tok, mr * top_k, "moe_grp_tok") ||
            !alloc(cc.moe_grp_slot, mr * top_k, "moe_grp_slot") ||
            !alloc(cc.moe_hq, static_cast<size_t>(cc.max_tiles) * k_moe_tb * q8a_row_bytes(hp.n_ff_exp), "moe_hq") ||
            !alloc(cc.moe_y, mr * top_k * D, "moe_y")) {
            return false;
        }
        cudaEvent_t ev = nullptr;
        if (!cuda_ok(cudaMallocHost(&cc.h_tokens, (k_max_b + 1) * sizeof(int32_t)), "h_tokens", err) ||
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
        (void) cudaMemset(cc.d_tokens, 0, (k_max_b + 1) * sizeof(int32_t));

        if (n_cards == 2) {
            // ping-pong send slots of the largest exchange: k_prefill_chunk rows of [D]
            cc.p2p.slot_stride      = static_cast<int64_t>(mr) * D;
            cc.p2p.host_mem         = host_mem;
            const size_t flag_bytes = static_cast<size_t>(k_ar_blocks + 1) * k_flag_stride * sizeof(uint32_t);
            const size_t send_bytes = 2 * static_cast<size_t>(cc.p2p.slot_stride) * sizeof(float);
            if (!alloc(cc.p2p.seq_dev, k_ar_blocks + 1, "p2p seq")) {
                return false;
            }
            if (host_mem) {
                // mapped, portable (both cards), coherent (HIP shim): the peer polls and reads it over PCIe
                const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
                if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.send_buf), send_bytes, fl), "host send", err) ||
                    !cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.flag_loc), flag_bytes, fl), "host flags", err) ||
                    !cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.xbuf), 32 * sizeof(float), fl), "host xbuf",
                             err)) {
                    return false;
                }
                std::memset(cc.p2p.flag_loc, 0, flag_bytes);
                std::memset(cc.p2p.xbuf, 0, 32 * sizeof(float));
                // the device views (UVA: the same addresses on every card)
                void * dv = nullptr;
                if (!cuda_ok(cudaHostGetDevicePointer(&dv, cc.p2p.send_buf, 0), "host send view", err)) {
                    return false;
                }
                if (dv != cc.p2p.send_buf) {
                    err = "glm4moe: mapped host memory without unified addressing is not supported";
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

} // namespace fn::glm4moe
