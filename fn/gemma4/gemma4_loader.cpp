// GGUF loader of the Gemma 4 engine: the target ("gemma4") and the optional MTP assistant ("gemma4-assistant"),
// sharded for TP=2 (heads, shared-MLP rows / columns, experts by ID, vocab rows) or whole on one card.

#include "fn/gemma4/gemma4_types.h"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/borrowed/lora_merge.h"
#include "fn/kernels/experts/grids.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace fn::gemma4 {
namespace {

bool cuda_ok(cudaError_t e, const char * what, std::string & err) {
    if (e == cudaSuccess) {
        return true;
    }
    err = std::string("gemma4: ") + what + ": " + cudaGetErrorString(e);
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
    mutable bool     used = false;
};

// one GGUF (all its shards) mapped and indexed by tensor name
struct gguf_file {
    std::vector<std::string>                           paths;
    std::vector<std::unique_ptr<mapped_shard>>         shards;
    std::vector<std::unique_ptr<std::vector<uint8_t>>> lora_owned;
    std::unordered_map<std::string, tensor_loc>        tmap;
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
                err = "gemma4: cannot open " + p;
                return false;
            }
            void * mem = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, ms->fd, 0);
            if (mem == MAP_FAILED) {
                err = "gemma4: mmap failed on " + p;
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
                    err = "gemma4: tensor " + t.name + " runs past the end of " + p;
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
            err = "gemma4: missing " + key;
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
    t.used             = true;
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
        p.first->used    = true;
        const size_t len = static_cast<size_t>(p.second.second) * rb;
        std::memcpy(buf.data() + d, p.first->base + static_cast<size_t>(p.second.first) * rb, len);
        d += len;
    }
    off = sb.add_staged(std::move(buf));
    return {nullptr, t0.fmt, rows, cols, static_cast<int32_t>(rb)};
}

// the matrix's columns [c0, c0 + n) of every row (row-parallel split), repacked
qmat cols_of(const tensor_loc & t, int32_t c0, int32_t n, slab_builder & sb, size_t & off) {
    t.used             = true;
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

bool supported_fmt(qfmt f) {
    return f != qfmt::unknown;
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
    for (auto & g : c.graph_spec) {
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
    dfree(c.grid_iq3s);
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
    dfree(c.xn_e);
    dfree(c.r_in);
    dfree(c.q8_a);
    dfree(c.q8_m);
    dfree(c.q8_e);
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
    dfree(c.a_x);
    dfree(c.a_eh);
    dfree(c.a_q8);
    dfree(c.a_xn);
    dfree(c.a_q);
    dfree(c.a_qr);
    dfree(c.a_o);
    dfree(c.a_part);
    dfree(c.a_ff);
    dfree(c.a_h);
    dfree(c.a_logits);
    dfree(c.d_tokens);
    dfree(c.d_pos);
    dfree(c.d_hrow);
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
    hfree(c.h_argmax_v);
    hfree(c.h_drafts);
    hfree(c.h_moe_cnt);
    hfree(c.h_moe_off);
}

bool load_weights(const std::string & model_path, const std::string & draft_path, int32_t n_cards,
                  const int32_t * devices, int32_t n_ctx, int32_t swa_slack, hparams & hp, ahparams & ahp,
                  std::vector<card_ctx> & cards, load_result & lr, std::string & err,
                  const std::vector<fnfl_lora_adapter> * lora_adapters) {
    if (n_cards != 1 && n_cards != 2) {
        err = "gemma4: only 1 or 2 cards are supported";
        return false;
    }
    gguf_file tf;
    if (!tf.open(model_path, err)) {
        return false;
    }
    const std::string a = "gemma4.";
    hp.n_layer       = tf.read_i(a + "block_count", -1);
    hp.n_ctx_train   = tf.read_i(a + "context_length", 262144);
    hp.n_embd        = tf.read_i(a + "embedding_length", -1);
    hp.n_head        = tf.read_i(a + "attention.head_count", -1);
    hp.hd_full       = tf.read_i(a + "attention.key_length", 512);
    hp.hd_swa        = tf.read_i(a + "attention.key_length_swa", 256);
    hp.n_rot_full    = tf.read_i(a + "rope.dimension_count", hp.hd_full);
    hp.n_rot_swa     = tf.read_i(a + "rope.dimension_count_swa", hp.hd_swa);
    hp.freq_base     = tf.read_f(a + "rope.freq_base", 1000000.0f);
    hp.freq_base_swa = tf.read_f(a + "rope.freq_base_swa", 10000.0f);
    hp.rms_eps       = tf.read_f(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    hp.n_swa         = tf.read_i(a + "attention.sliding_window", 1024);
    hp.n_expert      = tf.read_i(a + "expert_count", 0);
    hp.n_expert_used = tf.read_i(a + "expert_used_count", 0);
    hp.n_ff_exp      = tf.read_i(a + "expert_feed_forward_length", 0);
    hp.softcap       = tf.read_f(a + "final_logit_softcapping", 0.0f);
    hp.n_kv_shared   = tf.read_i(a + "attention.shared_kv_layers", 0);
    const int32_t ple = tf.read_i(a + "embedding_length_per_layer_input", 0);
    if (hp.n_layer <= 0 || hp.n_layer > k_max_layers || hp.n_embd <= 0 || hp.n_head <= 0) {
        err = "gemma4: missing or out-of-range block_count / embedding_length / head_count";
        return false;
    }
    if (ple > 0) {
        err = "gemma4: per-layer embeddings (embedding_length_per_layer_input > 0, Gemma 4 E2B/E4B) are not supported";
        return false;
    }
    if (hp.n_kv_shared != 0) {
        err = "gemma4: shared-KV target layers (attention.shared_kv_layers > 0) are not supported";
        return false;
    }
    if (!tf.read_layer_ints(a + "attention.head_count_kv", hp.n_layer, hp.n_head_kv, err) ||
        !tf.read_layer_ints(a + "feed_forward_length", hp.n_layer, hp.n_ff, err)) {
        return false;
    }
    {
        std::vector<bool> swa;
        if (!fnfl_gguf_read_bools(tf.paths[0], a + "attention.sliding_window_pattern", swa) ||
            static_cast<int32_t>(swa.size()) != hp.n_layer) {
            err = "gemma4: missing attention.sliding_window_pattern";
            return false;
        }
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            hp.is_swa[il] = swa[il];
        }
    }
    const int32_t D = hp.n_embd;
    if (D % 128 != 0 || D > k_max_embd) {
        err = "gemma4: embedding_length must be a multiple of 128 and at most " + std::to_string(k_max_embd);
        return false;
    }
    if (hp.n_rot_full != hp.hd_full || hp.n_rot_swa != hp.hd_swa ||
        (hp.hd_full != 256 && hp.hd_full != 512) || (hp.hd_swa != 256 && hp.hd_swa != 512)) {
        err = "gemma4: head sizes must be 256 or 512 with full-width RoPE";
        return false;
    }
    if (hp.n_expert > 256 || hp.n_expert_used > k_top_k_max || (hp.n_expert > 0 && hp.n_expert % n_cards != 0) ||
        (hp.n_expert > 0 && (hp.n_expert_used <= 0 || hp.n_ff_exp % 32 != 0))) {
        err = "gemma4: unsupported expert configuration";
        return false;
    }
    if (hp.n_head % n_cards != 0) {
        err = "gemma4: head_count not divisible by the cards";
        return false;
    }
    for (int32_t il = 0; il < hp.n_layer; ++il) {
        if (hp.n_head_kv[il] <= 0 || hp.n_head_kv[il] % n_cards != 0 || hp.n_head % hp.n_head_kv[il] != 0 ||
            hp.n_ff[il] % (32 * n_cards) != 0) {
            err = "gemma4: layer " + std::to_string(il) + ": KV heads or feed_forward_length do not split over " +
                  std::to_string(n_cards) + " card(s)";
            return false;
        }
    }

    std::vector<std::string> lora_merged_names;
    if (lora_adapters != nullptr && !lora_adapters->empty()) {
        timespec lora_ts0{};
        clock_gettime(CLOCK_MONOTONIC, &lora_ts0);
        fnfl_lora_set loras;
        if (!loras.open(*lora_adapters, "gemma4", err)) {
            return false;
        }
        for (const std::string & tname : loras.target_names()) {
            if (tf.tmap.find(tname) == tf.tmap.end()) {
                err = "gemma4: LoRA adapter targets missing tensor '" + tname + "'";
                return false;
            }
        }
        int32_t n_promoted = 0;
        size_t  n_merged   = 0;
        for (auto & kv : tf.tmap) {
            tensor_loc & tl = kv.second;
            if (!loras.has_target(kv.first)) {
                continue;
            }
            const std::string src_type = tl.info.type_name;
            std::string       dst_type = src_type;
            if (fnfl_lora_set::dst_format_requires_imatrix(dst_type)) {
                dst_type = "Q8_0";
                ++n_promoted;
            }
            auto buf = std::make_unique<std::vector<uint8_t>>();
            if (!loras.merge_tensor(kv.first, tl.base, src_type, dst_type, tl.info.ne[0], tl.info.ne[1],
                                    std::max<int64_t>(1, tl.info.ne[2]), *buf, err)) {
                return false;
            }
            tl.base       = buf->data();
            tl.info.bytes = buf->size();
            if (dst_type != src_type) {
                tl.fmt              = qfmt::q8_0;
                tl.info.type_name   = dst_type;
                tl.info.block_elems = 32;
                tl.info.block_bytes = 34;
            }
            tf.lora_owned.push_back(std::move(buf));
            lora_merged_names.push_back(kv.first);
            ++n_merged;
        }
        if (!loras.verify_all_consumed(err)) {
            return false;
        }
        timespec lora_ts1{};
        clock_gettime(CLOCK_MONOTONIC, &lora_ts1);
        const double sec = (lora_ts1.tv_sec - lora_ts0.tv_sec) + (lora_ts1.tv_nsec - lora_ts0.tv_nsec) * 1e-9;
        std::fprintf(stderr, "FNFL gemma4: LoRA merged %zu tensor(s) in %.2f s%s (%s)\n", n_merged, sec,
                     n_promoted > 0 ? " (promoted imatrix-required tensors to Q8_0)" : "", loras.summary().c_str());
        std::fflush(stderr);
    }

    const tensor_loc * t_embd = tf.get("token_embd.weight");
    const tensor_loc * t_out  = tf.get("output.weight");
    const tensor_loc * t_on   = tf.get("output_norm.weight");
    const tensor_loc * t_rf   = tf.get("rope_freqs.weight");
    if (t_embd == nullptr || t_on == nullptr) {
        err = "gemma4: missing token_embd.weight or output_norm.weight";
        return false;
    }
    if (!supported_fmt(t_embd->fmt)) {
        err = "gemma4: unsupported type '" + t_embd->info.type_name + "' of token_embd.weight";
        return false;
    }
    if (t_on->fmt != qfmt::f32 || t_on->info.ne[0] != hp.n_embd) {
        err = "gemma4: output_norm.weight is not F32 [" + std::to_string(hp.n_embd) + "]";
        return false;
    }
    if (t_rf != nullptr && (t_rf->fmt != qfmt::f32 || t_rf->info.ne[0] * 2 != hp.n_rot_full)) {
        err = "gemma4: rope_freqs.weight is not F32 [n_rot / 2]";
        return false;
    }
    if (t_out != nullptr && t_out->fmt != t_embd->fmt) {
        err = "gemma4: an untied output.weight in a format other than token_embd's is not supported";
        return false;
    }
    hp.n_vocab = static_cast<int32_t>(t_embd->info.ne[1]);

    // the assistant
    gguf_file af;
    ahp.present = false;
    if (!draft_path.empty()) {
        if (!af.open(draft_path, err)) {
            return false;
        }
        std::string arch;
        fnfl_gguf_read_string(af.paths[0], "general.architecture", arch);
        if (arch != "gemma4-assistant") {
            err = "gemma4: the draft (-md) is '" + arch + "', not a gemma4-assistant";
            return false;
        }
        const std::string b = "gemma4-assistant.";
        ahp.n_layer       = af.read_i(b + "block_count", -1);
        ahp.n_embd        = af.read_i(b + "embedding_length", -1);
        ahp.n_embd_out    = af.read_i(b + "embedding_length_out", -1);
        ahp.n_head        = af.read_i(b + "attention.head_count", -1);
        ahp.hd_full       = af.read_i(b + "attention.key_length", 512);
        ahp.hd_swa        = af.read_i(b + "attention.key_length_swa", 256);
        ahp.n_rot_full    = af.read_i(b + "rope.dimension_count", ahp.hd_full);
        ahp.n_rot_swa     = af.read_i(b + "rope.dimension_count_swa", ahp.hd_swa);
        ahp.freq_base     = af.read_f(b + "rope.freq_base", hp.freq_base);
        ahp.freq_base_swa = af.read_f(b + "rope.freq_base_swa", hp.freq_base_swa);
        ahp.rms_eps       = af.read_f(b + "attention.layer_norm_rms_epsilon", hp.rms_eps);
        if (ahp.n_layer <= 0 || ahp.n_layer > k_max_layers || ahp.n_embd <= 0 || ahp.n_embd % 128 != 0 ||
            ahp.n_embd > k_max_embd || ahp.n_embd_out != D || ahp.n_head <= 0 || ahp.n_head % n_cards != 0 ||
            ahp.n_rot_full != ahp.hd_full || ahp.n_rot_swa != ahp.hd_swa) {
            err = "gemma4: the assistant's shape does not fit the target";
            return false;
        }
        if (!af.read_layer_ints(b + "attention.head_count_kv", ahp.n_layer, ahp.n_head_kv, err) ||
            !af.read_layer_ints(b + "feed_forward_length", ahp.n_layer, ahp.n_ff, err)) {
            return false;
        }
        std::vector<bool> swa;
        if (!fnfl_gguf_read_bools(af.paths[0], b + "attention.sliding_window_pattern", swa) ||
            static_cast<int32_t>(swa.size()) != ahp.n_layer) {
            err = "gemma4: the assistant has no attention.sliding_window_pattern";
            return false;
        }
        // the target layers whose KV it reads (llama-model.cpp: SWA -> n_layer - 2, global -> n_layer - 1)
        const int32_t src_swa  = hp.n_layer - 2;
        const int32_t src_glob = hp.n_layer - 1;
        if (src_swa < 0 || !hp.is_swa[src_swa] || hp.is_swa[src_glob]) {
            err = "gemma4: the target's last two layers are not SWA then global (assistant KV sharing)";
            return false;
        }
        for (int32_t il = 0; il < ahp.n_layer; ++il) {
            ahp.is_swa[il]   = swa[il];
            const int32_t sl = swa[il] ? src_swa : src_glob;
            if (ahp.hd(il) != hp.hd(sl) || ahp.n_head_kv[il] != hp.n_head_kv[sl] || ahp.n_head % ahp.n_head_kv[il] != 0 ||
                ahp.n_ff[il] % (32 * n_cards) != 0) {
                err = "gemma4: assistant layer " + std::to_string(il) + " does not match target layer " +
                      std::to_string(sl) + "'s KV, or its FFN does not split";
                return false;
            }
        }
        ahp.present = true;
    }

    // P2P access for TP=2; fall back to mapped pinned host memory when GPU P2P is unavailable
    bool host_mem = false;
    if (n_cards == 2) {
        const char * fx = std::getenv("FNFL_G4_HOST_AR");
        if (fx != nullptr && *fx != '\0' && std::strcmp(fx, "0") != 0) {
            host_mem = true;
            std::fprintf(stderr, "FNFL gemma4: all-reduce forced through mapped host memory (FNFL_G4_HOST_AR)\n");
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
                    std::fprintf(stderr, "FNFL gemma4: peer access failed (%s): all-reduce through host memory\n",
                                 cudaGetErrorString(pe));
                    host_mem = true;
                }
                (void) cudaGetLastError();
            }
            if (host_mem) {
                std::fprintf(stderr, "FNFL gemma4: no GPU peer access: all-reduce goes through mapped host memory\n");
            }
        }
    }

    if (n_ctx <= 0) {
        n_ctx = hp.n_ctx_train;
    }
    lr.n_ctx = n_ctx;
    // the SWA ring: the window, plus room for a prefill chunk or the speculation's rollback (FNFL_G4_SWA_SLACK)
    const int32_t swa_cells = std::min(n_ctx, hp.n_swa + std::max({k_prefill_chunk, swa_slack, 2 * k_max_b}));
    lr.swa_cells            = swa_cells;
    lr.file_bytes           = tf.bytes + af.bytes;
    lr.total_params         = tf.params;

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

        // vocab rows of the tied embedding / LM head
        const int32_t vchunk = hp.n_vocab / n_cards;
        cc.vocab_off         = vchunk * c;
        cc.vocab_n           = c == n_cards - 1 ? hp.n_vocab - cc.vocab_off : vchunk;
        size_t o_head        = 0;
        cc.lm_head           = rows_of(t_out != nullptr ? *t_out : *t_embd, cc.vocab_off, cc.vocab_n, sb, o_head);
        // the embedding table is the token_embd's own rows: with an untied output the lookup takes token_embd
        size_t o_embd = o_head;
        qmat   embd   = cc.lm_head;
        if (t_out != nullptr) {
            embd = rows_of(*t_embd, cc.vocab_off, cc.vocab_n, sb, o_embd);
        }
        if (cc.lm_head.cols != D) {
            err = "gemma4: token_embd width differs from embedding_length";
            return false;
        }
        t_on->used = true;
        if (t_rf != nullptr) t_rf->used = true;
        const size_t o_onorm = sb.add_raw(t_on->base, static_cast<size_t>(D) * 4);
        const size_t o_rf    = t_rf != nullptr ? sb.add_raw(t_rf->base, static_cast<size_t>(t_rf->info.ne[0]) * 4) : 0;
        if (t_rf != nullptr && t_rf->info.ne[0] * 2 != hp.n_rot_full) {
            err = "gemma4: rope_freqs.weight does not have n_rot / 2 entries";
            return false;
        }

        if (hp.n_expert > 0) {
            cc.exp_n   = hp.n_expert / n_cards;
            cc.exp_off = cc.exp_n * c;
        }

        // per-layer offsets bound after the upload
        struct loffs {
            size_t attn_norm = 0, q_norm = 0, k_norm = 0, post_attn = 0, wq = 0, wk = 0, wv = 0, wqkv = 0, wo = 0;
            size_t ffn_norm = 0, gate = 0, up = 0, down = 0, post_ffw = 0;
            size_t gate_inp = 0, gate_inp_s = 0, pre2 = 0, post1 = 0, post2 = 0, egate = 0, eup = 0, edown = 0;
            size_t down_s = 0, out_scale = 0;
            bool   has_out_scale = false, has_down_s = false;
        };
        std::vector<loffs> lo(hp.n_layer);
        cc.layers.assign(hp.n_layer, layer_weights{});

        auto need = [&](const gguf_file & f, const std::string & n, const tensor_loc *& t) -> bool {
            t = f.get(n);
            if (t == nullptr) {
                err = "gemma4: missing tensor '" + n + "'";
                return false;
            }
            if (!supported_fmt(t->fmt)) {
                err = "gemma4: unsupported type '" + t->info.type_name + "' of " + n;
                return false;
            }
            return true;
        };
        auto vec = [&](const gguf_file & f, const std::string & n, int64_t len, size_t & off) -> bool {
            const tensor_loc * t = nullptr;
            if (!need(f, n, t)) {
                return false;
            }
            if (t->fmt != qfmt::f32 || t->info.ne[0] != len) {
                err = "gemma4: " + n + " is not F32 [" + std::to_string(len) + "]";
                return false;
            }
            t->used = true;
            off = sb.add_raw(t->base, static_cast<size_t>(len) * 4);
            return true;
        };

        for (int32_t il = 0; il < hp.n_layer; ++il) {
            layer_weights &   lw = cc.layers[il];
            loffs &           o  = lo[il];
            const std::string p  = "blk." + std::to_string(il) + ".";
            const int32_t     hd = hp.hd(il);
            lw.is_swa            = hp.is_swa[il];
            lw.has_kv            = true;
            lw.hd                = hd;
            lw.n_q               = hp.n_head / n_cards;
            lw.n_kv              = hp.n_head_kv[il] / n_cards;
            lw.n_ff              = hp.n_ff[il] / n_cards;

            if (!vec(tf, p + "attn_norm.weight", D, o.attn_norm) || !vec(tf, p + "attn_q_norm.weight", hd, o.q_norm) ||
                !vec(tf, p + "attn_k_norm.weight", hd, o.k_norm) ||
                !vec(tf, p + "post_attention_norm.weight", D, o.post_attn) ||
                !vec(tf, p + "ffn_norm.weight", D, o.ffn_norm) || !vec(tf, p + "post_ffw_norm.weight", D, o.post_ffw)) {
                return false;
            }
            const tensor_loc *t_q = nullptr, *t_k = nullptr, *t_o = nullptr;
            if (!need(tf, p + "attn_q.weight", t_q) || !need(tf, p + "attn_k.weight", t_k) ||
                !need(tf, p + "attn_output.weight", t_o)) {
                return false;
            }
            const tensor_loc * t_v = tf.get(p + "attn_v.weight");
            if (t_v != nullptr && !supported_fmt(t_v->fmt)) {
                err = "gemma4: unsupported type '" + t_v->info.type_name + "' of " + p + "attn_v.weight";
                return false;
            }
            lw.has_v               = t_v != nullptr;
            const int32_t qr = lw.n_q * hd, kr = lw.n_kv * hd;
            if (t_q->info.ne[1] != static_cast<int64_t>(hp.n_head) * hd ||
                t_k->info.ne[1] != static_cast<int64_t>(hp.n_head_kv[il]) * hd ||
                (t_v != nullptr && (t_v->info.ne[1] != t_k->info.ne[1] || t_v->info.ne[0] != D)) ||
                t_q->info.ne[0] != D ||
                t_o->info.ne[0] != static_cast<int64_t>(hp.n_head) * hd || t_o->info.ne[1] != D) {
                err = "gemma4: layer " + std::to_string(il) + ": attention shapes do not match the header";
                return false;
            }
            const bool same = t_q->fmt == t_k->fmt && (t_v == nullptr || t_v->fmt == t_q->fmt);
            if (same) {
                std::vector<std::pair<const tensor_loc *, std::pair<int32_t, int32_t>>> parts = {
                    {t_q, {c * qr, qr}}, {t_k, {c * kr, kr}}};
                if (t_v != nullptr) {
                    parts.push_back({t_v, {c * kr, kr}});
                }
                lw.wqkv       = rows_packed(parts, sb, o.wqkv);
                lw.qkv_merged = true;
            } else {
                lw.wq = rows_of(*t_q, c * qr, qr, sb, o.wq);
                lw.wk = rows_of(*t_k, c * kr, kr, sb, o.wk);
                if (t_v != nullptr) {
                    lw.wv = rows_of(*t_v, c * kr, kr, sb, o.wv);
                }
            }
            if (!splits_ok(t_o->fmt, qr)) {
                err = "gemma4: layer " + std::to_string(il) + ": attn_output's " + qfmt_name(t_o->fmt) +
                      " blocks do not split by heads";
                return false;
            }
            lw.wo = cols_of(*t_o, c * qr, qr, sb, o.wo);

            // shared MLP
            const tensor_loc *t_g = nullptr, *t_u = nullptr, *t_d = nullptr;
            if (!need(tf, p + "ffn_gate.weight", t_g) || !need(tf, p + "ffn_up.weight", t_u) ||
                !need(tf, p + "ffn_down.weight", t_d)) {
                return false;
            }
            if (!splits_ok(t_d->fmt, lw.n_ff)) {
                err = "gemma4: layer " + std::to_string(il) + ": ffn_down's " + qfmt_name(t_d->fmt) + " blocks do not split " +
                      std::to_string(hp.n_ff[il]) + " columns over " + std::to_string(n_cards) +
                      " card(s) (use --fnfl-single-card N)";
                return false;
            }
            lw.ffn_gate = rows_of(*t_g, c * lw.n_ff, lw.n_ff, sb, o.gate);
            lw.ffn_up   = rows_of(*t_u, c * lw.n_ff, lw.n_ff, sb, o.up);
            lw.ffn_down = cols_of(*t_d, c * lw.n_ff, lw.n_ff, sb, o.down);

            const tensor_loc * t_os = tf.get(p + "layer_output_scale.weight");
            if (t_os != nullptr) {
                t_os->used        = true;
                o.out_scale       = sb.add_raw(t_os->base, 4);
                o.has_out_scale   = true;
            }

            // MoE (dense Gemma 4, expert_count 0: the shared MLP only, no router or expert tensors)
            const tensor_loc * t_gi = tf.get(p + "ffn_gate_inp.weight");
            if (t_gi != nullptr && hp.n_expert <= 0) {
                err = "gemma4: layer " + std::to_string(il) + " has a router (ffn_gate_inp) but expert_count is 0";
                return false;
            }
            lw.is_moe = t_gi != nullptr;
            if (lw.is_moe) {
                if (t_gi->fmt != qfmt::f32 || t_gi->info.ne[0] != D || t_gi->info.ne[1] != hp.n_expert) {
                    err = "gemma4: layer " + std::to_string(il) + ": ffn_gate_inp must be F32 [D, n_expert]";
                    return false;
                }
                lw.gate_inp = rows_of(*t_gi, 0, hp.n_expert, sb, o.gate_inp);
                if (!vec(tf, p + "ffn_gate_inp.scale", D, o.gate_inp_s) || !vec(tf, p + "pre_ffw_norm_2.weight", D, o.pre2) ||
                    !vec(tf, p + "post_ffw_norm_1.weight", D, o.post1) || !vec(tf, p + "post_ffw_norm_2.weight", D, o.post2)) {
                    return false;
                }
                if (tf.get(p + "ffn_down_exps.scale") != nullptr) {
                    if (!vec(tf, p + "ffn_down_exps.scale", hp.n_expert, o.down_s)) {
                        return false;
                    }
                    o.has_down_s = true;
                }
                const int32_t      nf   = hp.n_ff_exp;
                const tensor_loc * t_gu = tf.get(p + "ffn_gate_up_exps.weight");
                const tensor_loc * t_ed = nullptr;
                if (!need(tf, p + "ffn_down_exps.weight", t_ed)) {
                    return false;
                }
                if (t_ed->info.ne[0] != nf || t_ed->info.ne[1] != D || t_ed->info.ne[2] != hp.n_expert) {
                    err = "gemma4: layer " + std::to_string(il) + ": ffn_down_exps shape";
                    return false;
                }
                if (t_gu != nullptr) {
                    if (t_gu->info.ne[0] != D || t_gu->info.ne[1] != 2 * nf || t_gu->info.ne[2] != hp.n_expert) {
                        err = "gemma4: layer " + std::to_string(il) + ": ffn_gate_up_exps shape";
                        return false;
                    }
                    const int64_t rb = qfmt_row_bytes(t_gu->fmt, D);
                    qmat m           = rows_of(*t_gu, cc.exp_off * 2 * nf, cc.exp_n * 2 * nf, sb, o.egate);
                    lw.exp_gu.fmt        = t_gu->fmt;
                    lw.exp_gu.cols       = D;
                    lw.exp_gu.n_ff       = nf;
                    lw.exp_gu.row_bytes  = m.row_bytes;
                    lw.exp_gu.exp_stride = static_cast<size_t>(2 * nf) * rb;
                    o.eup                = o.egate + static_cast<size_t>(nf) * rb;
                } else {
                    const tensor_loc *t_eg = nullptr, *t_eu = nullptr;
                    if (!need(tf, p + "ffn_gate_exps.weight", t_eg) || !need(tf, p + "ffn_up_exps.weight", t_eu)) {
                        return false;
                    }
                    if (t_eg->fmt != t_eu->fmt || t_eg->info.ne[0] != D || t_eg->info.ne[1] != nf ||
                        t_eu->info.ne[0] != D || t_eu->info.ne[1] != nf) {
                        err = "gemma4: layer " + std::to_string(il) + ": ffn_gate_exps / ffn_up_exps shapes or formats";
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
                if (lw.exp_gu.fmt == qfmt::f32 || lw.exp_gu.fmt == qfmt::f16 || lw.exp_gu.fmt == qfmt::bf16 ||
                    t_ed->fmt == qfmt::f32 || t_ed->fmt == qfmt::f16 || t_ed->fmt == qfmt::bf16) {
                    err = "gemma4: layer " + std::to_string(il) + ": float routed experts are not supported";
                    return false;
                }
                const qmat dm          = rows_of(*t_ed, cc.exp_off * D, cc.exp_n * D, sb, o.edown);
                lw.exp_down.fmt        = t_ed->fmt;
                lw.exp_down.rows       = D;
                lw.exp_down.cols       = nf;
                lw.exp_down.row_bytes  = dm.row_bytes;
                lw.exp_down.exp_stride = static_cast<size_t>(D) * dm.row_bytes;
            }
            if (!lw.is_moe &&
                (tf.get(p + "ffn_gate_up_exps.weight") != nullptr || tf.get(p + "ffn_gate_exps.weight") != nullptr ||
                 tf.get(p + "ffn_up_exps.weight") != nullptr || tf.get(p + "ffn_down_exps.weight") != nullptr)) {
                err = "gemma4: layer " + std::to_string(il) + " has experts but no router";
                return false;
            }
        }

        // the assistant: replicated projections, Q heads and FFN split like the target's, vocab rows of its head
        struct aoffs {
            size_t attn_norm = 0, q_norm = 0, post_attn = 0, wq = 0, wo = 0, ffn_norm = 0, gate = 0, up = 0, down = 0;
            size_t post_ffw = 0, out_scale = 0;
            bool   has_out_scale = false;
        };
        std::vector<aoffs> ao;
        size_t             o_pre = 0, o_post = 0, o_anorm = 0, o_ahead = 0, o_arf = 0;
        bool               has_arf = false;
        if (ahp.present) {
            assistant_weights & aw = cc.asst;
            aw.present             = true;
            const int32_t     Da   = ahp.n_embd;
            const tensor_loc *t_pre = nullptr, *t_post = nullptr, *t_ae = nullptr;
            if (!need(af, "nextn.pre_projection.weight", t_pre) || !need(af, "nextn.post_projection.weight", t_post) ||
                !need(af, "token_embd.weight", t_ae) || !vec(af, "output_norm.weight", Da, o_anorm)) {
                return false;
            }
            if (t_pre->info.ne[0] != 2 * D || t_pre->info.ne[1] != Da || t_post->info.ne[0] != Da ||
                t_post->info.ne[1] != D || t_ae->info.ne[0] != Da || t_ae->info.ne[1] != hp.n_vocab) {
                err = "gemma4: the assistant's projections or vocabulary do not match the target";
                return false;
            }
            aw.pre_proj  = rows_of(*t_pre, 0, Da, sb, o_pre);
            aw.post_proj = rows_of(*t_post, 0, D, sb, o_post);
            aw.lm_head   = rows_of(*t_ae, cc.vocab_off, cc.vocab_n, sb, o_ahead);
            const tensor_loc * t_arf = af.get("rope_freqs.weight");
            if (t_arf != nullptr) {
                if (t_arf->fmt != qfmt::f32 || t_arf->info.ne[0] * 2 != ahp.n_rot_full) {
                    err = "gemma4: assistant rope_freqs.weight is not F32 [n_rot_full / 2]";
                    return false;
                }
                o_arf   = sb.add_raw(t_arf->base, static_cast<size_t>(t_arf->info.ne[0]) * 4);
                has_arf = true;
            }
            ao.resize(ahp.n_layer);
            aw.layers.assign(ahp.n_layer, alayer_weights{});
            for (int32_t il = 0; il < ahp.n_layer; ++il) {
                alayer_weights &  lw = aw.layers[il];
                aoffs &           o  = ao[il];
                const std::string p  = "blk." + std::to_string(il) + ".";
                const int32_t     hd = ahp.hd(il);
                lw.is_swa            = ahp.is_swa[il];
                lw.hd                = hd;
                lw.n_q               = ahp.n_head / n_cards;
                lw.n_kv              = ahp.n_head_kv[il] / n_cards;
                lw.n_ff              = ahp.n_ff[il] / n_cards;
                lw.kv_src            = lw.is_swa ? hp.n_layer - 2 : hp.n_layer - 1;
                if (!vec(af, p + "attn_norm.weight", Da, o.attn_norm) || !vec(af, p + "attn_q_norm.weight", hd, o.q_norm) ||
                    !vec(af, p + "post_attention_norm.weight", Da, o.post_attn) ||
                    !vec(af, p + "ffn_norm.weight", Da, o.ffn_norm) || !vec(af, p + "post_ffw_norm.weight", Da, o.post_ffw)) {
                    return false;
                }
                const tensor_loc *t_q = nullptr, *t_o = nullptr, *t_g = nullptr, *t_u = nullptr, *t_d = nullptr;
                if (!need(af, p + "attn_q.weight", t_q) || !need(af, p + "attn_output.weight", t_o) ||
                    !need(af, p + "ffn_gate.weight", t_g) || !need(af, p + "ffn_up.weight", t_u) ||
                    !need(af, p + "ffn_down.weight", t_d)) {
                    return false;
                }
                const int32_t qr = lw.n_q * hd;
                if (t_q->info.ne[1] != static_cast<int64_t>(ahp.n_head) * hd || !splits_ok(t_o->fmt, qr) ||
                    !splits_ok(t_d->fmt, lw.n_ff)) {
                    err = "gemma4: assistant layer " + std::to_string(il) + ": shapes do not split over the cards";
                    return false;
                }
                lw.wq       = rows_of(*t_q, c * qr, qr, sb, o.wq);
                lw.wo       = cols_of(*t_o, c * qr, qr, sb, o.wo);
                lw.ffn_gate = rows_of(*t_g, c * lw.n_ff, lw.n_ff, sb, o.gate);
                lw.ffn_up   = rows_of(*t_u, c * lw.n_ff, lw.n_ff, sb, o.up);
                lw.ffn_down = cols_of(*t_d, c * lw.n_ff, lw.n_ff, sb, o.down);
                const tensor_loc * t_os = af.get(p + "layer_output_scale.weight");
                if (t_os != nullptr) {
                    o.out_scale     = sb.add_raw(t_os->base, 4);
                    o.has_out_scale = true;
                }
            }
        }

        if (c == 0 && !lora_merged_names.empty()) {
            for (const std::string & tname : lora_merged_names) {
                if (!tf.tmap[tname].used) {
                    err = "gemma4: LoRA target '" + tname + "' exists in GGUF but is not loaded by this engine";
                    return false;
                }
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
            err = "gemma4: BLAS handle init failed";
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
        cc.output_norm = fptr(o_onorm);
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            layer_weights & lw = cc.layers[il];
            const loffs &   o  = lo[il];
            lw.attn_norm       = fptr(o.attn_norm);
            lw.q_norm          = fptr(o.q_norm);
            lw.k_norm          = fptr(o.k_norm);
            lw.post_attn_norm  = fptr(o.post_attn);
            lw.rope_freqs      = (!lw.is_swa && t_rf != nullptr) ? fptr(o_rf) : nullptr;
            if (lw.qkv_merged) {
                lw.wqkv.data = ptr(o.wqkv);
            } else {
                lw.wq.data = ptr(o.wq);
                lw.wk.data = ptr(o.wk);
                if (lw.has_v) {
                    lw.wv.data = ptr(o.wv);
                }
            }
            lw.wo.data       = ptr(o.wo);
            lw.ffn_norm      = fptr(o.ffn_norm);
            lw.ffn_gate.data = ptr(o.gate);
            lw.ffn_up.data   = ptr(o.up);
            lw.ffn_down.data = ptr(o.down);
            lw.post_ffw_norm = fptr(o.post_ffw);
            lw.out_scale     = o.has_out_scale ? fptr(o.out_scale) : nullptr;
            if (lw.is_moe) {
                lw.gate_inp.data   = ptr(o.gate_inp);
                lw.gate_inp_s      = fptr(o.gate_inp_s);
                lw.pre_ffw_norm_2  = fptr(o.pre2);
                lw.post_ffw_norm_1 = fptr(o.post1);
                lw.post_ffw_norm_2 = fptr(o.post2);
                lw.exp_gu.gate     = ptr(o.egate);
                lw.exp_gu.up       = ptr(o.eup);
                lw.exp_down.data   = ptr(o.edown);
                lw.down_exps_s     = o.has_down_s ? fptr(o.down_s) : nullptr;
            }
            lw.kv_cache = il;
        }
        if (ahp.present) {
            assistant_weights & aw = cc.asst;
            aw.pre_proj.data       = ptr(o_pre);
            aw.post_proj.data      = ptr(o_post);
            aw.output_norm         = fptr(o_anorm);
            aw.lm_head.data        = ptr(o_ahead);
            for (int32_t il = 0; il < ahp.n_layer; ++il) {
                alayer_weights & lw = aw.layers[il];
                const aoffs &    o  = ao[il];
                lw.attn_norm        = fptr(o.attn_norm);
                lw.q_norm           = fptr(o.q_norm);
                lw.post_attn_norm   = fptr(o.post_attn);
                lw.rope_freqs       = (!lw.is_swa && has_arf) ? fptr(o_arf) : nullptr;
                lw.wq.data          = ptr(o.wq);
                lw.wo.data          = ptr(o.wo);
                lw.ffn_norm         = fptr(o.ffn_norm);
                lw.ffn_gate.data    = ptr(o.gate);
                lw.ffn_up.data      = ptr(o.up);
                lw.ffn_down.data    = ptr(o.down);
                lw.post_ffw_norm    = fptr(o.post_ffw);
                lw.out_scale        = o.has_out_scale ? fptr(o.out_scale) : nullptr;
            }
        }

        // the IQ3_S grid
        if (!cuda_ok(cudaMalloc(&cc.grid_iq3s, 512 * sizeof(uint32_t)), "cudaMalloc grid", err) ||
            !cuda_ok(cudaMemcpy(cc.grid_iq3s, fn::experts::iq3s_grid, 512 * sizeof(uint32_t), cudaMemcpyHostToDevice),
                     "upload grid", err)) {
            return false;
        }

        // KV caches (FP16, head-major): SWA layers a ring of swa_cells, global layers n_ctx cells
        cc.k_cache.assign(hp.n_layer, nullptr);
        cc.v_cache.assign(hp.n_layer, nullptr);
        cc.kv_cells.assign(hp.n_layer, 0);
        cc.kv_hd.assign(hp.n_layer, 0);
        cc.kv_nkv.assign(hp.n_layer, 0);
        cc.kv_ring.assign(hp.n_layer, false);
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            const layer_weights & lw    = cc.layers[il];
            const bool            ring  = lw.is_swa && swa_cells < n_ctx;
            const int32_t         cells = ring ? swa_cells : n_ctx;
            const size_t          n     = static_cast<size_t>(cells) * lw.n_kv * lw.hd;
            if (!cuda_ok(cudaMalloc(&cc.k_cache[il], n * 2), "cudaMalloc K cache", err) ||
                !cuda_ok(cudaMalloc(&cc.v_cache[il], n * 2), "cudaMalloc V cache", err)) {
                return false;
            }
            (void) cudaMemset(cc.k_cache[il], 0, n * 2);
            (void) cudaMemset(cc.v_cache[il], 0, n * 2);
            cc.kv_cells[il] = cells;
            cc.kv_hd[il]    = lw.hd;
            cc.kv_nkv[il]   = lw.n_kv;
            cc.kv_ring[il]  = ring;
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
        int32_t      qkv_ld = 0, qo_max = 0, nff_max = 0, hd_max = 0, nq_max = 0;
        size_t       wf16   = 0;
        int32_t      k_max  = D;
        for (const layer_weights & lw : cc.layers) {
            const int32_t rows = (lw.n_q + 2 * lw.n_kv) * lw.hd;
            qkv_ld             = std::max(qkv_ld, rows);
            qo_max             = std::max(qo_max, lw.n_q * lw.hd);
            nff_max            = std::max(nff_max, lw.n_ff);
            hd_max             = std::max(hd_max, lw.hd);
            nq_max             = std::max(nq_max, lw.n_q);
            wf16               = std::max({wf16, static_cast<size_t>(rows) * D, static_cast<size_t>(D) * lw.n_q * lw.hd,
                                           static_cast<size_t>(lw.n_ff) * D});
            k_max              = std::max({k_max, lw.n_q * lw.hd, lw.n_ff});
        }
        for (const alayer_weights & lw : cc.asst.layers) {
            hd_max = std::max(hd_max, lw.hd);
            nq_max = std::max(nq_max, lw.n_q);
        }
        const int32_t top_k     = std::max(hp.n_expert_used, 1);
        const bool    has_moe   = hp.n_expert > 0;
        if (has_moe) {
            qkv_ld  = std::max(qkv_ld, D);
            nff_max = std::max(nff_max, hp.n_ff_exp);
            wf16    = std::max(wf16, 2 * static_cast<size_t>(hp.n_ff_exp) * D);
            k_max   = std::max(k_max, hp.n_ff_exp);
        }
        cc.max_tiles            = has_moe ? static_cast<int32_t>(mr) * top_k / k_moe_tb + cc.exp_n + 1 : 0;
        const size_t  q8_d      = q8a_row_bytes(D);
        const int32_t n_split   = k_attn_splits_glob;
        if (!alloc(cc.x, mr * D, "x") || !alloc(cc.xn_a, mr * D, "xn_a") || !alloc(cc.xn_m, mr * D, "xn_m") ||
            !alloc(cc.r_in, has_moe ? mr * D : 0, "r_in") || !alloc(cc.h_out, mr * D, "h_out") ||
            !alloc(cc.q8_a, mr * q8_d, "q8_a") || !alloc(cc.q8_m, mr * q8_d, "q8_m") ||
            !alloc(cc.q8_e, has_moe ? mr * q8_d : 0, "q8_e") || !alloc(cc.q8_h, mr * q8_d, "q8_h") ||
            !alloc(cc.qkv, mr * qkv_ld, "qkv") || !alloc(cc.q_rope, mr * qo_max, "q_rope") ||
            !alloc(cc.attn_o, mr * qo_max, "attn_o") ||
            !alloc(cc.q8_o, static_cast<size_t>(k_max_b) * q8a_row_bytes(qo_max), "q8_o") ||
            !alloc(cc.attn_part, static_cast<size_t>(k_max_b) * nq_max * n_split * (hd_max + 2), "attn_part") ||
            !alloc(cc.part_a, mr * D, "part_a") || !alloc(cc.part_f, mr * D, "part_f") ||
            !alloc(cc.gu, mr * 2 * nff_max, "gu") || !alloc(cc.mlp_h, mr * nff_max, "mlp_h") ||
            !alloc(cc.q8_f, static_cast<size_t>(k_max_b) * q8a_row_bytes(nff_max), "q8_f") ||
            !alloc(cc.logits, static_cast<size_t>(k_max_b) * cc.vocab_n, "logits") ||
            !alloc(cc.w_f16, wf16, "w_f16") || !alloc(cc.a_f16, mr * k_max, "a_f16") ||
            !alloc(cc.a_scale, mr, "a_scale") || !alloc(cc.d_tok_pf, mr, "d_tok_pf") ||
            !alloc(cc.d_tokens, static_cast<size_t>(k_max_b) + 1, "d_tokens") || !alloc(cc.d_pos, 1, "d_pos") ||
            !alloc(cc.d_hrow, 1, "d_hrow") || !alloc(cc.d_argmax_id, k_max_b, "d_argmax_id") ||
            !alloc(cc.d_argmax_v, k_max_b, "d_argmax_v") || !alloc(cc.d_final_id, k_max_b, "d_final_id")) {
            return false;
        }
        if (has_moe) {
            cudaEvent_t ev = nullptr;
            if (!alloc(cc.rlogits, mr * hp.n_expert, "rlogits") || !alloc(cc.sel_e, mr * top_k, "sel_e") ||
                !alloc(cc.sel_w, mr * top_k, "sel_w") ||
                !alloc(cc.tiles, static_cast<size_t>(cc.max_tiles) * (2 + 2 * k_moe_tb), "tiles") ||
                !alloc(cc.tiles_n, 1, "tiles_n") ||
                !alloc(cc.moe_exp_cnt, static_cast<size_t>(cc.exp_n + 1), "moe_exp_cnt") ||
                !alloc(cc.moe_exp_off, static_cast<size_t>(cc.exp_n), "moe_exp_off") ||
                !alloc(cc.moe_grp_tok, mr * top_k, "moe_grp_tok") ||
                !alloc(cc.moe_grp_slot, mr * top_k, "moe_grp_slot") ||
                !alloc(cc.moe_hq, static_cast<size_t>(cc.max_tiles) * k_moe_tb * q8a_row_bytes(hp.n_ff_exp), "moe_hq") ||
                !alloc(cc.moe_y, mr * top_k * D, "moe_y") ||
                !cuda_ok(cudaMallocHost(&cc.h_moe_cnt, static_cast<size_t>(cc.exp_n + 1) * sizeof(int32_t)), "h_moe_cnt",
                         err) ||
                !cuda_ok(cudaMallocHost(&cc.h_moe_off, static_cast<size_t>(cc.exp_n) * sizeof(int32_t)), "h_moe_off",
                         err) ||
                !cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "ev_route", err)) {
                return false;
            }
            cc.ev_route = ev;
        }
        if (ahp.present) {
            int32_t aq = 0, aff = 0;
            for (const alayer_weights & lw : cc.asst.layers) {
                aq  = std::max(aq, lw.n_q * lw.hd);
                aff = std::max(aff, lw.n_ff);
            }
            const int32_t Da  = ahp.n_embd;
            const size_t  wq8 = std::max({q8a_row_bytes(2 * D), q8a_row_bytes(aq), q8a_row_bytes(aff), q8a_row_bytes(Da)});
            if (!alloc(cc.a_x, Da, "a_x") || !alloc(cc.a_eh, 2 * static_cast<size_t>(D), "a_eh") ||
                !alloc(cc.a_q8, wq8, "a_q8") || !alloc(cc.a_xn, Da, "a_xn") || !alloc(cc.a_q, aq, "a_q") ||
                !alloc(cc.a_qr, aq, "a_qr") || !alloc(cc.a_o, aq, "a_o") ||
                !alloc(cc.a_part, std::max(D, Da), "a_part") || !alloc(cc.a_ff, aff, "a_ff") ||
                !alloc(cc.a_h, D, "a_h") || !alloc(cc.a_logits, cc.vocab_n, "a_logits")) {
                return false;
            }
        }
        if (!cuda_ok(cudaMallocHost(&cc.h_tokens, (k_max_b + 1) * sizeof(int32_t)), "h_tokens", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_meta, 4 * sizeof(int32_t)), "h_meta", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_argmax_id, k_max_b * sizeof(int32_t)), "h_argmax_id", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_argmax_v, k_max_b * sizeof(float)), "h_argmax_v", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_drafts, (k_max_b + 1) * sizeof(int32_t)), "h_drafts", err)) {
            return false;
        }
        (void) cudaMemset(cc.d_hrow, 0, sizeof(int32_t));
        (void) cudaMemset(cc.d_pos, 0, sizeof(int32_t));
        (void) cudaMemset(cc.d_tokens, 0, (k_max_b + 1) * sizeof(int32_t));

        if (n_cards == 2) {
            // ping-pong send slots of the largest exchange: k_prefill_chunk rows of [MLP | MoE] partials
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
                    err = "gemma4: mapped host memory without unified addressing is not supported";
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

} // namespace fn::gemma4
