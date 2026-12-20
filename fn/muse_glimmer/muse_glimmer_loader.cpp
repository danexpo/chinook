// Multi-shard GGUF loader for the Muse Glimmer 1.5 engine (fn/muse_glimmer/).
// Supports TP=2 (two GPUs with P2P or mapped-host all-reduce) and TP=1 (--fnfl-single-card),
// load-time GGUF LoRA merges, packed QKV+Gate weight slabs, IQ grid tables, optional host-RAM
// token_embd, and hybrid FP16-SWA / FP16|Q8_0|FWHT-Q4 Global KV allocation.

#include "fn/muse_glimmer/muse_glimmer_types.h"
#include "fn/borrowed/gguf_meta.h"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/borrowed/lora_merge.h"
#include "fn/kernels/experts/grids.h"
#include "fn/loader/sha256.h"
#include "fn/qwen35/qwen35_host_embd.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace fn::muse_glimmer {
namespace {

bool cuda_ok(cudaError_t e, const char * what, std::string & err) {
    if (e == cudaSuccess) return true;
    err = std::string("muse_glimmer: ") + what + ": " + cudaGetErrorString(e);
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
        if (base != nullptr && base != MAP_FAILED) {
            munmap(const_cast<uint8_t *>(base), size);
        }
        if (fd >= 0) close(fd);
    }
};

struct tensor_loc {
    const uint8_t *  base = nullptr;
    fnfl_gguf_tensor info;
    qfmt             fmt  = qfmt::unknown;
    std::string      dst_type_name;
    mutable bool     used = false;
};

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
            auto ms = std::make_unique<mapped_shard>();
            struct stat st{};
            ms->fd = ::open(p.c_str(), O_RDONLY);
            if (ms->fd < 0 || fstat(ms->fd, &st) != 0) {
                err = "muse_glimmer: cannot open " + p;
                return false;
            }
            void * mem = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, ms->fd, 0);
            if (mem == MAP_FAILED) {
                err = "muse_glimmer: mmap failed on " + p;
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
                if (t.offset > ms->size || t.bytes > ms->size - t.offset) {
                    err = "muse_glimmer: tensor " + t.name + " runs past the end of " + p;
                    return false;
                }
                tmap[t.name] = {ms->base + t.offset, t, f, t.type_name, false};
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
};

constexpr size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

struct copy_op {
    const uint8_t * src   = nullptr;
    size_t          dst   = 0;
    size_t          bytes = 0;
    std::function<bool(uint8_t * out, size_t bytes, std::string & err)> fill;
};

struct slab_builder {
    size_t                            cursor = 0;
    std::vector<copy_op>              ops;
    std::vector<std::vector<uint8_t>> staged;

    size_t add_raw(const uint8_t * src, size_t bytes) {
        const size_t off = align256(cursor);
        cursor           = off + bytes;
        ops.push_back({src, off, bytes, nullptr});
        return off;
    }

    size_t add_staged(std::vector<uint8_t> && buf) {
        const size_t off = align256(cursor);
        const size_t sz  = buf.size();
        cursor           = off + sz;
        staged.push_back(std::move(buf));
        ops.push_back({staged.back().data(), off, sz, nullptr});
        return off;
    }

    size_t add_fill(size_t bytes, std::function<bool(uint8_t *, size_t, std::string &)> fn) {
        const size_t off = align256(cursor);
        cursor           = off + bytes;
        ops.push_back({nullptr, off, bytes, std::move(fn)});
        return off;
    }
};

qmat rows_of(const tensor_loc & t, int32_t r0, int32_t n, slab_builder & sb, size_t & off,
             fnfl_lora_set * loras = nullptr) {
    t.used             = true;
    const int32_t cols = static_cast<int32_t>(t.info.ne[0]);
    const int64_t rb   = qfmt_row_bytes(t.fmt, cols);
    const size_t  len  = static_cast<size_t>(n) * static_cast<size_t>(rb);
    if (loras != nullptr && loras->has_target(t.info.name)) {
        const uint8_t *   src_base = t.base;
        const std::string tname    = t.info.name;
        const std::string stype    = t.info.type_name;
        const std::string dtype    = t.dst_type_name;
        const int64_t     ne0      = t.info.ne[0];
        const int64_t     ne1      = t.info.ne[1];
        off = sb.add_fill(len, [=](uint8_t * out, size_t bytes, std::string & err) {
            return loras->merge_2d_slice(tname, src_base, stype, dtype, ne0, ne1, {{r0, n}}, {{0, cols}}, out, bytes, err);
        });
        loras->mark_consumed(t.info.name);
        return {nullptr, t.fmt, n, cols, static_cast<int32_t>(rb), nullptr};
    }
    off = sb.add_raw(t.base + static_cast<size_t>(r0) * rb, len);
    return {nullptr, t.fmt, n, cols, static_cast<int32_t>(rb), nullptr};
}

qmat rows_packed(const std::vector<std::pair<const tensor_loc *, std::pair<int32_t, int32_t>>> & parts,
                 slab_builder & sb, size_t & off) {
    const tensor_loc & t0   = *parts[0].first;
    const int32_t      cols = static_cast<int32_t>(t0.info.ne[0]);
    const int64_t      rb   = qfmt_row_bytes(t0.fmt, cols);
    int32_t            rows = 0;
    for (const auto & p : parts) rows += p.second.second;
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * rb);
    size_t               d = 0;
    for (const auto & p : parts) {
        p.first->used    = true;
        const size_t len = static_cast<size_t>(p.second.second) * rb;
        std::memcpy(buf.data() + d, p.first->base + static_cast<size_t>(p.second.first) * rb, len);
        d += len;
    }
    off = sb.add_staged(std::move(buf));
    return {nullptr, t0.fmt, rows, cols, static_cast<int32_t>(rb), nullptr};
}

qmat cols_of(const tensor_loc & t, int32_t c0, int32_t n, slab_builder & sb, size_t & off,
             fnfl_lora_set * loras = nullptr) {
    t.used             = true;
    const int32_t cols = static_cast<int32_t>(t.info.ne[0]);
    const int32_t rows = static_cast<int32_t>(t.info.ne[1]);
    if (c0 == 0 && n == cols) {
        return rows_of(t, 0, rows, sb, off, loras);
    }
    const int64_t dst_rb = qfmt_row_bytes(t.fmt, n);
    if (loras != nullptr && loras->has_target(t.info.name)) {
        const uint8_t *   src_base = t.base;
        const std::string tname    = t.info.name;
        const std::string stype    = t.info.type_name;
        const std::string dtype    = t.dst_type_name;
        const int64_t     ne0      = t.info.ne[0];
        const int64_t     ne1      = t.info.ne[1];
        const size_t      bytes    = static_cast<size_t>(rows) * static_cast<size_t>(dst_rb);
        off = sb.add_fill(bytes, [=](uint8_t * out, size_t len, std::string & err) {
            return loras->merge_2d_slice(tname, src_base, stype, dtype, ne0, ne1, {{0, rows}}, {{c0, n}}, out, len, err);
        });
        loras->mark_consumed(t.info.name);
        return {nullptr, t.fmt, rows, n, static_cast<int32_t>(dst_rb), nullptr};
    }
    const int64_t        src_rb = qfmt_row_bytes(t.fmt, cols);
    const size_t         skip   = static_cast<size_t>(qfmt_row_bytes(t.fmt, c0));
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * dst_rb);
    for (int32_t r = 0; r < rows; ++r) {
        std::memcpy(buf.data() + static_cast<size_t>(r) * dst_rb,
                    t.base + static_cast<size_t>(r) * src_rb + skip,
                    static_cast<size_t>(dst_rb));
    }
    off = sb.add_staged(std::move(buf));
    return {nullptr, t.fmt, rows, n, static_cast<int32_t>(dst_rb), nullptr};
}

bool splits_ok(qfmt f, int32_t cols_part) {
    const int32_t be = qfmt_block_elems(f);
    return be > 0 && cols_part > 0 && cols_part % be == 0;
}

void hash_sampled(fn::loader::sha256 & h, const uint8_t * data, size_t size) {
    uint64_t sz = static_cast<uint64_t>(size);
    h.update(&sz, sizeof(sz));
    if (data == nullptr || size == 0) return;
    constexpr size_t kFullMax = 2ull << 20;
    if (size <= kFullMax) {
        h.update(data, size);
        return;
    }
    constexpr size_t  kEdge   = 1ull << 20;
    constexpr size_t  kSlice  = 4096;
    constexpr int32_t kSlices = 64;
    h.update(data, kEdge);
    const size_t mid_lo = kEdge;
    const size_t mid_hi = size - kEdge;
    if (mid_hi > mid_lo + kSlice) {
        const size_t span = mid_hi - mid_lo - kSlice;
        for (int32_t i = 0; i < kSlices; ++i) {
            const size_t off = mid_lo + (span * static_cast<size_t>(i)) / static_cast<size_t>(kSlices - 1);
            h.update(data + off, kSlice);
        }
    }
    h.update(data + (size - kEdge), kEdge);
}

void pack_iq_grids(std::vector<uint8_t> & buf) {
    buf.assign(k_grid_bytes, 0);
    std::memcpy(buf.data() + k_grid_iq2xxs, fn::experts::iq2xxs_grid, 256 * sizeof(uint64_t));
    std::memcpy(buf.data() + k_grid_iq2xs,  fn::experts::iq2xs_grid,  512 * sizeof(uint64_t));
    std::memcpy(buf.data() + k_grid_iq2s,   fn::experts::iq2s_grid,  1024 * sizeof(uint64_t));
    std::memcpy(buf.data() + k_grid_iq3xxs, fn::experts::iq3xxs_grid, 256 * sizeof(uint32_t));
    std::memcpy(buf.data() + k_grid_iq3s,   fn::experts::iq3s_grid,   512 * sizeof(uint32_t));
}

} // namespace

void host_embd_dequant_row(const host_embd_table & tab, int32_t tok, float * dst) {
    if (!tab.enabled || tok < 0 || tok >= tab.n_vocab) {
        std::memset(dst, 0, static_cast<size_t>(tab.n_embd) * sizeof(float));
        return;
    }
    const uint8_t * row = tab.data.data() + static_cast<size_t>(tok) * static_cast<size_t>(tab.row_bytes);
    const auto      qf  = fn::qwen35::qfmt_from_name(qfmt_name(tab.fmt));
    fn::qwen35::host::dequant_row(row, qf, tab.n_embd, dst);
}

void destroy_cards(std::vector<card_ctx> & cards) {
    for (card_ctx & cc : cards) {
        if (cc.device < 0) continue;
        (void) cudaSetDevice(cc.device);
        for (int32_t b = 0; b <= k_max_b; ++b) {
            if (cc.graphs[b] != nullptr) {
                (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(cc.graphs[b]));
                cc.graphs[b] = nullptr;
            }
        }
        if (cc.blas != nullptr) {
            (void) cublasDestroy(static_cast<cublasHandle_t>(cc.blas));
            cc.blas = nullptr;
        }
        if (cc.stream != nullptr) {
            (void) cudaStreamDestroy(static_cast<cudaStream_t>(cc.stream));
            cc.stream = nullptr;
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
        dfree(cc.weight_slab);
        dfree(cc.grids);
        for (uint8_t *& p : cc.k_cache) dfree(p);
        for (uint8_t *& p : cc.v_cache) dfree(p);
        cc.k_cache.clear();
        cc.v_cache.clear();

        dfree(cc.x);
        dfree(cc.xn);
        dfree(cc.q8_a);
        dfree(cc.qkvg);
        dfree(cc.q_prep);
        dfree(cc.attn_o);
        dfree(cc.q8_o);
        dfree(cc.attn_part);
        dfree(cc.part_a);
        dfree(cc.part_f);
        dfree(cc.ffn_g);
        dfree(cc.ffn_u);
        dfree(cc.ffn_h);
        dfree(cc.q8_f);
        dfree(cc.logits);
        dfree(cc.w_f16);
        dfree(cc.a_f16);
        dfree(cc.a_scale);
        dfree(cc.host_in);
        dfree(cc.d_tok_pf);
        dfree(cc.d_tokens);
        dfree(cc.d_pos);
        dfree(cc.d_argmax_id);
        dfree(cc.d_argmax_v);
        dfree(cc.d_final_id);

        hfree(cc.h_tokens);
        hfree(cc.h_meta);
        hfree(cc.h_final_id);
        hfree(cc.h_embd_buf);

        dfree(cc.p2p.seq_dev);
        if (cc.p2p.host_mem) {
            hfree(cc.p2p.send_buf);
            hfree(cc.p2p.flag_loc);
            hfree(cc.p2p.xbuf);
        } else {
            dfree(cc.p2p.send_buf);
            dfree(cc.p2p.flag_loc);
            dfree(cc.p2p.xbuf);
        }
        cc.device = -1;
    }
    cards.clear();
}

bool load_model(const std::string & model_path,
                const std::vector<fnfl_lora_adapter> & lora_adapters,
                const std::vector<int32_t> & devices,
                int32_t n_ctx,
                int32_t prefill_chunk,
                kv_fmt global_kv,
                bool want_host_embd,
                hparams & hp,
                std::vector<card_ctx> & cards,
                host_embd_table & host_embd,
                load_result & lr,
                std::string & err) {
    destroy_cards(cards);
    host_embd = host_embd_table{};
    lr        = load_result{};

    const int32_t n_cards = static_cast<int32_t>(devices.size());
    if (n_cards != 1 && n_cards != 2) {
        err = "muse_glimmer: requires 1 or 2 GPUs, got " + std::to_string(n_cards);
        return false;
    }

    gguf_file tf;
    if (!tf.open(model_path, err)) {
        return false;
    }

    std::string arch;
    if (!fnfl_gguf_read_string(tf.paths[0], "general.architecture", arch) || arch != "muse-glimmer") {
        err = "muse_glimmer: general.architecture is '" + arch + "', expected 'muse-glimmer'";
        return false;
    }

    fnfl_gguf_meta gmeta;
    if (fnfl_gguf_read_meta(tf.paths[0], gmeta, err)) {
        lr.model_name             = gmeta.name;
        lr.format_name            = gmeta.format_name;
        lr.chat_template          = gmeta.chat_template;
        lr.chat_template_tool_use = gmeta.chat_template_tool_use;
    }

    const std::string pfx = "muse-glimmer.";
    hp = hparams{};
    hp.n_layer       = tf.read_i(pfx + "block_count", -1);
    hp.n_embd        = tf.read_i(pfx + "embedding_length", -1);
    hp.n_ff          = tf.read_i(pfx + "feed_forward_length", -1);
    hp.n_head        = tf.read_i(pfx + "attention.head_count", -1);
    hp.n_head_kv     = tf.read_i(pfx + "attention.head_count_kv", -1);
    hp.head_dim      = tf.read_i(pfx + "attention.key_length", 128);
    const int32_t vd = tf.read_i(pfx + "attention.value_length", hp.head_dim);
    hp.n_swa         = tf.read_i(pfx + "attention.sliding_window", 2048);
    hp.n_ctx_train   = tf.read_i(pfx + "context_length", 1048576);
    hp.freq_base     = tf.read_f(pfx + "rope.freq_base", 500000.0f);
    hp.freq_base_swa = tf.read_f(pfx + "rope.freq_base_swa", hp.freq_base);
    hp.rms_eps       = tf.read_f(pfx + "attention.layer_norm_rms_epsilon", 1e-5f);
    hp.logit_scale   = tf.read_f(pfx + "logit_scale", 1.0f);
    hp.softcap       = tf.read_f(pfx + "final_logit_softcapping", 0.0f);

    if (hp.n_layer <= 0 || hp.n_layer > k_max_layers || hp.n_embd <= 0 || hp.n_embd % 32 != 0 ||
        hp.n_embd > k_max_embd || hp.n_ff <= 0 || hp.n_ff % (32 * n_cards) != 0 ||
        hp.n_head <= 0 || hp.n_head % n_cards != 0 || hp.n_head_kv <= 0 ||
        hp.n_head_kv % n_cards != 0 || hp.n_head % hp.n_head_kv != 0 ||
        hp.head_dim != 128 || vd != 128 || hp.n_swa <= 0) {
        err = "muse_glimmer: unsupported hyperparameters (L=" + std::to_string(hp.n_layer) +
              " D=" + std::to_string(hp.n_embd) + " FFN=" + std::to_string(hp.n_ff) +
              " H=" + std::to_string(hp.n_head) + "/" + std::to_string(hp.n_head_kv) +
              " HD=" + std::to_string(hp.head_dim) + "/" + std::to_string(vd) + ")";
        return false;
    }

    // SWA pattern: read bool array, else fallback to upstream load_swa_pattern(ml, 4) ([SWA,SWA,SWA,Global])
    std::vector<bool> swa_pat;
    if (fnfl_gguf_read_bools(tf.paths[0], pfx + "attention.sliding_window_pattern", swa_pat) &&
        static_cast<int32_t>(swa_pat.size()) == hp.n_layer) {
        for (int32_t il = 0; il < hp.n_layer; ++il) hp.is_swa[il] = swa_pat[il];
    } else {
        for (int32_t il = 0; il < hp.n_layer; ++il) hp.is_swa[il] = ((il + 1) % 4) != 0;
    }

    // RoPE pattern: upstream muse-glimmer.cpp sets hparams.rope_pattern = hparams.is_swa_impl (SWA=RoPE, Global=NoPE)
    std::vector<bool> rope_pat;
    if (fnfl_gguf_read_bools(tf.paths[0], pfx + "attention.rope_pattern", rope_pat) &&
        static_cast<int32_t>(rope_pat.size()) == hp.n_layer) {
        for (int32_t il = 0; il < hp.n_layer; ++il) hp.has_rope[il] = rope_pat[il];
    } else {
        for (int32_t il = 0; il < hp.n_layer; ++il) hp.has_rope[il] = hp.is_swa[il];
    }

    const tensor_loc * t_embd = tf.get("token_embd.weight");
    const tensor_loc * t_out  = tf.get("output.weight");
    const tensor_loc * t_on   = tf.get("output_norm.weight");
    if (t_embd == nullptr || t_out == nullptr || t_on == nullptr) {
        err = "muse_glimmer: missing token_embd.weight, output.weight, or output_norm.weight";
        return false;
    }
    if (t_embd->fmt == qfmt::unknown || t_out->fmt == qfmt::unknown || t_on->fmt != qfmt::f32) {
        err = "muse_glimmer: unsupported global tensor format";
        return false;
    }
    if (t_embd->info.ne[0] != hp.n_embd || t_out->info.ne[0] != hp.n_embd || t_on->info.ne[0] != hp.n_embd ||
        t_embd->info.ne[1] != t_out->info.ne[1]) {
        err = "muse_glimmer: global tensor shapes do not match embedding_length / vocab_size";
        return false;
    }
    hp.n_vocab = static_cast<int32_t>(t_embd->info.ne[1]);

    // Optional load-time LoRA adapters
    fnfl_lora_set loras;
    if (!lora_adapters.empty()) {
        if (!loras.open(lora_adapters, arch, err)) {
            return false;
        }
        // Promote quant type to Q8_0 when LoRA target format requires imatrix for re-quantization
        for (auto & kv : tf.tmap) {
            if (loras.has_target(kv.first)) {
                const std::string dst = fnfl_lora_set::dst_format_requires_imatrix(kv.second.info.type_name)
                                            ? std::string("q8_0")
                                            : kv.second.info.type_name;
                const qfmt        df  = qfmt_from_name(dst);
                if (df == qfmt::unknown) {
                    err = "muse_glimmer: LoRA target '" + kv.first + "' has unsupported merge type '" + dst + "'";
                    return false;
                }
                kv.second.dst_type_name = dst;
                kv.second.fmt           = df;
            }
        }
    }

    // Clamp prefill chunk (512..2048, multiple of 256)
    int32_t pchunk = prefill_chunk > 0 ? prefill_chunk : k_def_prefill_chunk;
    pchunk = std::max(256, std::min(k_max_prefill_chunk, (pchunk + 255) & ~255));
    if (n_ctx <= 0) n_ctx = hp.n_ctx_train;
    int32_t swa_slack = 0;
    if (const char * e = std::getenv("FNFL_MG_SWA_SLACK"); e != nullptr && *e != '\0') {
        swa_slack = std::max(0, std::atoi(e));
    }
    const int32_t swa_cells = std::min(n_ctx, hp.n_swa + std::max({pchunk, swa_slack, 2 * k_max_b}));

    lr.n_ctx         = n_ctx;
    lr.swa_cells     = swa_cells;
    lr.prefill_chunk = pchunk;
    lr.global_kv_fmt = global_kv;
    lr.file_bytes    = tf.bytes;
    lr.total_params  = tf.params;
    lr.host_embd     = want_host_embd;

    // P2P setup for TP=2 (with automatic mapped pinned host-RAM fallback)
    bool host_mem = false;
    if (n_cards == 2) {
        const char * fx = std::getenv("FNFL_MG_HOST_AR");
        if (fx != nullptr && *fx != '\0' && std::strcmp(fx, "0") != 0) {
            host_mem = true;
            std::fprintf(stderr, "FNFL muse_glimmer: all-reduce forced through mapped host memory (FNFL_MG_HOST_AR)\n");
        } else {
            int can01 = 0, can10 = 0;
            (void) cudaDeviceCanAccessPeer(&can01, devices[0], devices[1]);
            (void) cudaDeviceCanAccessPeer(&can10, devices[1], devices[0]);
            host_mem = !(can01 && can10);
            for (int c = 0; c < 2 && !host_mem; ++c) {
                if (!cuda_ok(cudaSetDevice(devices[c]), "cudaSetDevice", err)) return false;
                const cudaError_t pe = cudaDeviceEnablePeerAccess(devices[1 - c], 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                    std::fprintf(stderr, "FNFL muse_glimmer: peer access failed (%s): using mapped host memory\n",
                                 cudaGetErrorString(pe));
                    host_mem = true;
                }
                (void) cudaGetLastError();
            }
            if (host_mem) {
                std::fprintf(stderr, "FNFL muse_glimmer: no GPU peer access: all-reduce through mapped host memory\n");
            }
        }
    }

    // Optional host-RAM token_embd table
    if (want_host_embd) {
        const int64_t rb = qfmt_row_bytes(t_embd->fmt, hp.n_embd);
        if (rb <= 0) {
            err = "muse_glimmer: invalid token_embd row bytes";
            return false;
        }
        host_embd.enabled   = true;
        host_embd.fmt       = t_embd->fmt;
        host_embd.n_vocab   = hp.n_vocab;
        host_embd.n_embd    = hp.n_embd;
        host_embd.row_bytes = static_cast<int32_t>(rb);
        const size_t bytes  = static_cast<size_t>(hp.n_vocab) * static_cast<size_t>(rb);
        host_embd.data.resize(bytes);
        if (!lora_adapters.empty() && loras.has_target(t_embd->info.name)) {
            if (!loras.merge_2d_slice(t_embd->info.name, t_embd->base, t_embd->info.type_name, t_embd->dst_type_name,
                                      t_embd->info.ne[0], t_embd->info.ne[1], {{0, hp.n_vocab}}, {{0, hp.n_embd}},
                                      host_embd.data.data(), bytes, err)) {
                return false;
            }
            loras.mark_consumed(t_embd->info.name);
        } else {
            std::memcpy(host_embd.data.data(), t_embd->base, bytes);
        }
        t_embd->used = true;
    }

    std::vector<uint8_t> iq_grid_host;
    pack_iq_grids(iq_grid_host);

    const int32_t D = hp.n_embd;
    cards.resize(n_cards);

    auto cleanup_on_fail = [&]() {
        destroy_cards(cards);
        return false;
    };

    for (int32_t c = 0; c < n_cards; ++c) {
        card_ctx & cc    = cards[c];
        cc.device        = devices[c];
        cc.card_idx      = c;
        cc.n_cards       = n_cards;
        cc.global_kv_fmt = global_kv;
        cc.prefill_chunk = pchunk;

        if (!cuda_ok(cudaSetDevice(cc.device), "cudaSetDevice", err)) return cleanup_on_fail();

        slab_builder sb;
        fnfl_lora_set * lp = lora_adapters.empty() ? nullptr : &loras;

        // Vocab-sharded LM head (and GPU token_embd if not host_embd)
        const int32_t vchunk = hp.n_vocab / n_cards;
        cc.vocab_off         = vchunk * c;
        cc.vocab_n           = (c == n_cards - 1) ? (hp.n_vocab - cc.vocab_off) : vchunk;

        size_t o_head = 0;
        cc.lm_head    = rows_of(*t_out, cc.vocab_off, cc.vocab_n, sb, o_head, lp);

        size_t o_embd = 0;
        if (!want_host_embd) {
            cc.tok_embd = rows_of(*t_embd, cc.vocab_off, cc.vocab_n, sb, o_embd, lp);
        }

        t_on->used           = true;
        const size_t o_onorm = sb.add_raw(t_on->base, static_cast<size_t>(D) * sizeof(float));

        struct loffs {
            size_t attn_norm = 0, q_norm = 0, k_norm = 0, post_attn = 0;
            size_t ffn_norm = 0, post_ffw = 0;
            size_t wqkvg = 0, wq = 0, wk = 0, wv = 0, wgate = 0, wo = 0;
            size_t ffn_gate = 0, ffn_up = 0, ffn_down = 0;
        };
        std::vector<loffs> lo(hp.n_layer);
        cc.layers.assign(hp.n_layer, layer_weights{});

        auto need = [&](const std::string & name, const tensor_loc *& t) -> bool {
            t = tf.get(name);
            if (t == nullptr) {
                err = "muse_glimmer: missing tensor '" + name + "'";
                return false;
            }
            if (t->fmt == qfmt::unknown) {
                err = "muse_glimmer: unsupported format '" + t->info.type_name + "' on " + name;
                return false;
            }
            return true;
        };
        auto vec = [&](const std::string & name, int64_t len, size_t & off) -> bool {
            const tensor_loc * t = nullptr;
            if (!need(name, t)) return false;
            if (t->fmt != qfmt::f32 || t->info.ne[0] != len) {
                err = "muse_glimmer: " + name + " is not F32 [" + std::to_string(len) + "]";
                return false;
            }
            t->used = true;
            off     = sb.add_raw(t->base, static_cast<size_t>(len) * sizeof(float));
            return true;
        };

        for (int32_t il = 0; il < hp.n_layer; ++il) {
            layer_weights &   lw = cc.layers[il];
            loffs &           o  = lo[il];
            const std::string p  = "blk." + std::to_string(il) + ".";

            lw.is_swa   = hp.is_swa[il];
            lw.has_rope = hp.has_rope[il];
            lw.hd       = hp.head_dim;
            lw.n_q      = hp.n_head / n_cards;
            lw.n_kv     = hp.n_head_kv / n_cards;
            lw.n_ff     = hp.n_ff / n_cards;

            if (!vec(p + "attn_norm.weight", D, o.attn_norm) ||
                !vec(p + "attn_q_norm.weight", lw.hd, o.q_norm) ||
                !vec(p + "attn_k_norm.weight", lw.hd, o.k_norm) ||
                !vec(p + "post_attention_norm.weight", D, o.post_attn) ||
                !vec(p + "ffn_norm.weight", D, o.ffn_norm) ||
                !vec(p + "post_ffw_norm.weight", D, o.post_ffw)) {
                return cleanup_on_fail();
            }

            const tensor_loc *t_q = nullptr, *t_k = nullptr, *t_v = nullptr, *t_ag = nullptr, *t_o = nullptr;
            if (!need(p + "attn_q.weight", t_q) || !need(p + "attn_k.weight", t_k) ||
                !need(p + "attn_v.weight", t_v) || !need(p + "attn_gate.weight", t_ag) ||
                !need(p + "attn_output.weight", t_o)) {
                return cleanup_on_fail();
            }
            const int32_t qr = lw.n_q * lw.hd;
            const int32_t kr = lw.n_kv * lw.hd;
            if (t_q->info.ne[0] != D || t_q->info.ne[1] != static_cast<int64_t>(hp.n_head) * lw.hd ||
                t_k->info.ne[0] != D || t_k->info.ne[1] != static_cast<int64_t>(hp.n_head_kv) * lw.hd ||
                t_v->info.ne[0] != D || t_v->info.ne[1] != static_cast<int64_t>(hp.n_head_kv) * lw.hd ||
                t_ag->info.ne[0] != D || t_ag->info.ne[1] != static_cast<int64_t>(hp.n_head) * lw.hd ||
                t_o->info.ne[0] != static_cast<int64_t>(hp.n_head) * lw.hd || t_o->info.ne[1] != D) {
                err = "muse_glimmer: layer " + std::to_string(il) + " attention tensor shape mismatch";
                return cleanup_on_fail();
            }
            const bool any_lora_qkvg = lp != nullptr && (lp->has_target(t_q->info.name) || lp->has_target(t_k->info.name) ||
                                                         lp->has_target(t_v->info.name) || lp->has_target(t_ag->info.name));
            const bool same_qkvg     = !any_lora_qkvg && t_q->fmt == t_k->fmt && t_q->fmt == t_v->fmt && t_q->fmt == t_ag->fmt;
            if (same_qkvg) {
                lw.wqkvg = rows_packed(
                    {{t_q, {c * qr, qr}}, {t_k, {c * kr, kr}}, {t_v, {c * kr, kr}}, {t_ag, {c * qr, qr}}},
                    sb, o.wqkvg);
                lw.qkvg_merged = true;
            } else {
                lw.wq    = rows_of(*t_q, c * qr, qr, sb, o.wq, lp);
                lw.wk    = rows_of(*t_k, c * kr, kr, sb, o.wk, lp);
                lw.wv    = rows_of(*t_v, c * kr, kr, sb, o.wv, lp);
                lw.wgate = rows_of(*t_ag, c * qr, qr, sb, o.wgate, lp);
                lw.qkvg_merged = false;
            }
            if (!splits_ok(t_o->fmt, qr)) {
                err = "muse_glimmer: layer " + std::to_string(il) + " attn_output blocks do not split cleanly";
                return cleanup_on_fail();
            }
            lw.wo = cols_of(*t_o, c * qr, qr, sb, o.wo, lp);

            const tensor_loc *t_fg = nullptr, *t_fu = nullptr, *t_fd = nullptr;
            if (!need(p + "ffn_gate.weight", t_fg) || !need(p + "ffn_up.weight", t_fu) ||
                !need(p + "ffn_down.weight", t_fd)) {
                return cleanup_on_fail();
            }
            if (t_fg->info.ne[0] != D || t_fg->info.ne[1] != hp.n_ff ||
                t_fu->info.ne[0] != D || t_fu->info.ne[1] != hp.n_ff ||
                t_fd->info.ne[0] != hp.n_ff || t_fd->info.ne[1] != D) {
                err = "muse_glimmer: layer " + std::to_string(il) + " FFN tensor shape mismatch";
                return cleanup_on_fail();
            }
            if (!splits_ok(t_fd->fmt, lw.n_ff)) {
                err = "muse_glimmer: layer " + std::to_string(il) + " ffn_down blocks do not split cleanly";
                return cleanup_on_fail();
            }
            lw.ffn_gate = rows_of(*t_fg, c * lw.n_ff, lw.n_ff, sb, o.ffn_gate, lp);
            lw.ffn_up   = rows_of(*t_fu, c * lw.n_ff, lw.n_ff, sb, o.ffn_up, lp);
            lw.ffn_down = cols_of(*t_fd, c * lw.n_ff, lw.n_ff, sb, o.ffn_down, lp);
        }

        // Upload weight slab
        cc.weight_bytes = align256(sb.cursor);
        if (!cuda_ok(cudaMalloc(&cc.weight_slab, cc.weight_bytes), "cudaMalloc weight_slab", err)) {
            return cleanup_on_fail();
        }
        if (!cuda_ok(cudaStreamCreateWithFlags(reinterpret_cast<cudaStream_t *>(&cc.stream), cudaStreamNonBlocking),
                     "cudaStreamCreate", err)) {
            return cleanup_on_fail();
        }
        if (cublasCreate(reinterpret_cast<cublasHandle_t *>(&cc.blas)) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(static_cast<cublasHandle_t>(cc.blas), static_cast<cudaStream_t>(cc.stream)) !=
                CUBLAS_STATUS_SUCCESS) {
            err = "muse_glimmer: BLAS handle init failed";
            return cleanup_on_fail();
        }
#ifdef FNFL_PASCAL
        (void) cublasSetMathMode(static_cast<cublasHandle_t>(cc.blas), CUBLAS_DEFAULT_MATH);
#else
        (void) cublasSetMathMode(static_cast<cublasHandle_t>(cc.blas), CUBLAS_TENSOR_OP_MATH);
#endif
        const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
        std::vector<uint8_t> fill_tmp;
        for (const auto & op : sb.ops) {
            const uint8_t * src_ptr = op.src;
            if (op.fill) {
                fill_tmp.resize(op.bytes);
                if (!op.fill(fill_tmp.data(), op.bytes, err)) return cleanup_on_fail();
                src_ptr = fill_tmp.data();
                if (!cuda_ok(cudaMemcpy(cc.weight_slab + op.dst, src_ptr, op.bytes, cudaMemcpyHostToDevice),
                             "upload lora weight", err)) {
                    return cleanup_on_fail();
                }
            } else {
                if (!cuda_ok(cudaMemcpyAsync(cc.weight_slab + op.dst, src_ptr, op.bytes, cudaMemcpyHostToDevice, st),
                             "upload weight", err)) {
                    return cleanup_on_fail();
                }
            }
        }
        if (!cuda_ok(cudaStreamSynchronize(st), "upload sync", err)) return cleanup_on_fail();
        sb.staged.clear();

        // Upload IQ grid tables
        if (!cuda_ok(cudaMalloc(&cc.grids, k_grid_bytes), "cudaMalloc iq grids", err) ||
            !cuda_ok(cudaMemcpy(cc.grids, iq_grid_host.data(), k_grid_bytes, cudaMemcpyHostToDevice),
                     "upload iq grids", err)) {
            return cleanup_on_fail();
        }

        auto ptr  = [&](size_t off) -> const uint8_t * { return cc.weight_slab + off; };
        auto fptr = [&](size_t off) -> const float * { return reinterpret_cast<const float *>(cc.weight_slab + off); };
        auto bind = [&](qmat & m, size_t off) {
            m.data = ptr(off);
            m.aux  = cc.grids;
        };

        bind(cc.lm_head, o_head);
        if (!want_host_embd) bind(cc.tok_embd, o_embd);
        cc.output_norm = fptr(o_onorm);

        for (int32_t il = 0; il < hp.n_layer; ++il) {
            layer_weights & lw = cc.layers[il];
            const loffs &   o  = lo[il];
            lw.attn_norm       = fptr(o.attn_norm);
            lw.q_norm          = fptr(o.q_norm);
            lw.k_norm          = fptr(o.k_norm);
            lw.post_attn_norm  = fptr(o.post_attn);
            lw.ffn_norm        = fptr(o.ffn_norm);
            lw.post_ffw_norm   = fptr(o.post_ffw);
            if (lw.qkvg_merged) {
                bind(lw.wqkvg, o.wqkvg);
            } else {
                bind(lw.wq, o.wq);
                bind(lw.wk, o.wk);
                bind(lw.wv, o.wv);
                bind(lw.wgate, o.wgate);
            }
            bind(lw.wo, o.wo);
            bind(lw.ffn_gate, o.ffn_gate);
            bind(lw.ffn_up, o.ffn_up);
            bind(lw.ffn_down, o.ffn_down);
        }

        // Hybrid KV cache allocation: SWA layers always FP16 rings, Global layers use global_kv
        cc.k_cache.assign(hp.n_layer, nullptr);
        cc.v_cache.assign(hp.n_layer, nullptr);
        cc.kv_cells.assign(hp.n_layer, 0);
        cc.kv_row_b.assign(hp.n_layer, 0);
        cc.kv_ring.assign(hp.n_layer, false);
        cc.kv_bytes = 0;
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            const layer_weights & lw    = cc.layers[il];
            const bool            ring  = lw.is_swa && swa_cells < n_ctx;
            const int32_t         cells = ring ? swa_cells : n_ctx;
            const kv_fmt          lfmt  = lw.is_swa ? kv_fmt::f16 : global_kv;
            const int32_t         rb    = kv_row_bytes(lfmt, lw.hd);
            const size_t          bytes = static_cast<size_t>(lw.n_kv) * static_cast<size_t>(cells) * static_cast<size_t>(rb);
            if (!cuda_ok(cudaMalloc(&cc.k_cache[il], bytes), "cudaMalloc K cache", err) ||
                !cuda_ok(cudaMalloc(&cc.v_cache[il], bytes), "cudaMalloc V cache", err)) {
                return cleanup_on_fail();
            }
            (void) cudaMemset(cc.k_cache[il], 0, bytes);
            (void) cudaMemset(cc.v_cache[il], 0, bytes);
            cc.kv_cells[il] = cells;
            cc.kv_row_b[il] = rb;
            cc.kv_ring[il]  = ring;
            cc.kv_bytes += 2 * bytes;
        }

        // Scratch & work buffers
        auto alloc = [&](auto *& p, size_t count, const char * name) -> bool {
            if (count == 0) {
                p = nullptr;
                return true;
            }
            return cuda_ok(cudaMalloc(&p, count * sizeof(*p)), name, err);
        };
        const size_t  mr      = static_cast<size_t>(pchunk);
        const int32_t n_q_c   = hp.n_head / n_cards;
        const int32_t n_kv_c  = hp.n_head_kv / n_cards;
        const int32_t n_ff_c  = hp.n_ff / n_cards;
        const int32_t hd      = hp.head_dim;
        const int32_t qo_c    = n_q_c * hd;
        const int32_t qkvg_ld = (2 * n_q_c + 2 * n_kv_c) * hd;
        const size_t  wf16    = std::max({static_cast<size_t>(qkvg_ld) * D,
                                          static_cast<size_t>(D) * qo_c,
                                          static_cast<size_t>(n_ff_c) * D,
                                          static_cast<size_t>(D) * n_ff_c});
        const int32_t k_max   = std::max({D, qo_c, n_ff_c});

        if (!alloc(cc.x, mr * D, "x") ||
            !alloc(cc.xn, mr * D, "xn") ||
            !alloc(cc.q8_a, mr * q8a_row_bytes(D), "q8_a") ||
            !alloc(cc.qkvg, mr * qkvg_ld, "qkvg") ||
            !alloc(cc.q_prep, mr * qo_c, "q_prep") ||
            !alloc(cc.attn_o, mr * qo_c, "attn_o") ||
            !alloc(cc.q8_o, static_cast<size_t>(k_max_b) * q8a_row_bytes(qo_c), "q8_o") ||
            !alloc(cc.attn_part, static_cast<size_t>(k_max_b) * n_q_c * k_attn_splits_glob * (hd + k_attn_part_pad), "attn_part") ||
            !alloc(cc.part_a, mr * D, "part_a") ||
            !alloc(cc.part_f, mr * D, "part_f") ||
            !alloc(cc.ffn_g, mr * n_ff_c, "ffn_g") ||
            !alloc(cc.ffn_u, mr * n_ff_c, "ffn_u") ||
            !alloc(cc.ffn_h, mr * n_ff_c, "ffn_h") ||
            !alloc(cc.q8_f, static_cast<size_t>(k_max_b) * q8a_row_bytes(n_ff_c), "q8_f") ||
            !alloc(cc.logits, static_cast<size_t>(k_max_b) * cc.vocab_n, "logits") ||
            !alloc(cc.w_f16, wf16, "w_f16") ||
            !alloc(cc.a_f16, mr * k_max, "a_f16") ||
            !alloc(cc.a_scale, mr, "a_scale") ||
            !alloc(cc.host_in, mr * D, "host_in") ||
            !alloc(cc.d_tok_pf, mr, "d_tok_pf") ||
            !alloc(cc.d_tokens, static_cast<size_t>(k_max_b) + 1, "d_tokens") ||
            !alloc(cc.d_pos, 1, "d_pos") ||
            !alloc(cc.d_argmax_id, k_max_b, "d_argmax_id") ||
            !alloc(cc.d_argmax_v, k_max_b, "d_argmax_v") ||
            !alloc(cc.d_final_id, k_max_b, "d_final_id")) {
            return cleanup_on_fail();
        }
        if (!cuda_ok(cudaMallocHost(&cc.h_tokens, (k_max_b + 1) * sizeof(int32_t)), "h_tokens", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_meta, 4 * sizeof(int32_t)), "h_meta", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_final_id, k_max_b * sizeof(int32_t)), "h_final_id", err) ||
            !cuda_ok(cudaMallocHost(&cc.h_embd_buf, mr * D * sizeof(float)), "h_embd_buf", err)) {
            return cleanup_on_fail();
        }
        (void) cudaMemset(cc.d_pos, 0, sizeof(int32_t));
        (void) cudaMemset(cc.d_tokens, 0, (k_max_b + 1) * sizeof(int32_t));

        // TP=2 P2P buffers (xbuf: 2 ping-pong slots x 32 floats = 64 floats for 16-row argmax)
        if (n_cards == 2) {
            cc.p2p.slot_stride      = static_cast<int64_t>(mr) * D;
            cc.p2p.host_mem         = host_mem;
            const size_t flag_bytes = static_cast<size_t>(k_ar_blocks + 1) * k_flag_stride * sizeof(uint32_t);
            const size_t send_bytes = 2 * static_cast<size_t>(cc.p2p.slot_stride) * sizeof(float);
            const size_t xbuf_bytes = 64 * sizeof(float);
            if (!alloc(cc.p2p.seq_dev, k_ar_blocks + 1, "p2p seq")) return cleanup_on_fail();
            if (host_mem) {
                const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
                if (!cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.send_buf), send_bytes, fl), "host send", err) ||
                    !cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.flag_loc), flag_bytes, fl), "host flags", err) ||
                    !cuda_ok(cudaHostAlloc(reinterpret_cast<void **>(&cc.p2p.xbuf), xbuf_bytes, fl), "host xbuf", err)) {
                    return cleanup_on_fail();
                }
                std::memset(cc.p2p.flag_loc, 0, flag_bytes);
                std::memset(cc.p2p.xbuf, 0, xbuf_bytes);
                void * dv = nullptr;
                if (!cuda_ok(cudaHostGetDevicePointer(&dv, cc.p2p.send_buf, 0), "host send view", err) ||
                    dv != cc.p2p.send_buf) {
                    err = "muse_glimmer: mapped host memory without unified addressing is not supported";
                    return cleanup_on_fail();
                }
            } else {
                if (!alloc(cc.p2p.send_buf, 2 * static_cast<size_t>(cc.p2p.slot_stride), "p2p send") ||
                    !alloc(cc.p2p.xbuf, 64, "p2p xbuf")) {
                    return cleanup_on_fail();
                }
#ifdef FNFL_HIP
                if (!cuda_ok(hipExtMallocWithFlags(reinterpret_cast<void **>(&cc.p2p.flag_loc), flag_bytes,
                                                   hipDeviceMallocUncached),
                             "hipExtMallocWithFlags p2p flags", err)) {
                    return cleanup_on_fail();
                }
#else
                if (!cuda_ok(cudaMalloc(&cc.p2p.flag_loc, flag_bytes), "cudaMalloc p2p flags", err)) {
                    return cleanup_on_fail();
                }
#endif
                (void) cudaMemset(cc.p2p.flag_loc, 0, flag_bytes);
                (void) cudaMemset(cc.p2p.xbuf, 0, xbuf_bytes);
            }
            (void) cudaMemset(cc.p2p.seq_dev, 0, (k_ar_blocks + 1) * sizeof(uint32_t));
        }

        if (!cuda_ok(cudaDeviceSynchronize(), "card init sync", err)) return cleanup_on_fail();
    }

    if (!lora_adapters.empty() && !loras.verify_all_consumed(err)) {
        return cleanup_on_fail();
    }

    if (n_cards == 2) {
        cards[0].p2p.peer_buf  = cards[1].p2p.send_buf;
        cards[0].p2p.flag_rem  = cards[1].p2p.flag_loc;
        cards[0].p2p.peer_xbuf = cards[1].p2p.xbuf;
        cards[1].p2p.peer_buf  = cards[0].p2p.send_buf;
        cards[1].p2p.flag_rem  = cards[0].p2p.flag_loc;
        cards[1].p2p.peer_xbuf = cards[0].p2p.xbuf;
    }

    // Choose draft card by highest free VRAM (spares display card if present; balances headless pairs)
    size_t best_free = 0;
    lr.draft_card    = 0;
    for (int32_t c = 0; c < n_cards; ++c) {
        size_t f = 0, t = 0;
        if (cudaSetDevice(cards[c].device) == cudaSuccess && cudaMemGetInfo(&f, &t) == cudaSuccess) {
            if (f > best_free) {
                best_free     = f;
                lr.draft_card = c;
            }
        }
    }

    // Compute FSB1 v2 model+layout fingerprint
    {
        fn::loader::sha256 h;
        const char * tag = "chinook-muse-glimmer-fp-v2";
        h.update(tag, std::strlen(tag) + 1);
        const int32_t cfg_i[] = {
            hp.n_layer, hp.n_embd, hp.n_ff, hp.n_head, hp.n_head_kv, hp.head_dim,
            hp.n_swa, hp.n_vocab, n_cards, static_cast<int32_t>(global_kv), swa_cells, n_ctx,
        };
        h.update(cfg_i, sizeof(cfg_i));
        for (const auto & ms : tf.shards) hash_sampled(h, ms->base, ms->size);
        for (const auto & a : lora_adapters) {
            h.update(a.path.data(), a.path.size());
            h.update(&a.scale, sizeof(a.scale));
            struct stat lst{};
            const int lfd = ::open(a.path.c_str(), O_RDONLY);
            if (lfd >= 0 && fstat(lfd, &lst) == 0 && lst.st_size > 0) {
                void * lm = mmap(nullptr, static_cast<size_t>(lst.st_size), PROT_READ, MAP_PRIVATE, lfd, 0);
                if (lm != MAP_FAILED) {
                    hash_sampled(h, static_cast<const uint8_t *>(lm), static_cast<size_t>(lst.st_size));
                    munmap(lm, static_cast<size_t>(lst.st_size));
                }
            }
            if (lfd >= 0) close(lfd);
        }
        const fn::loader::digest dig = h.finish();
        std::memcpy(lr.model_fp, dig.data(), 32);
    }

    std::fprintf(stderr,
                 "FNFL muse_glimmer: loaded %dL D=%d FFN=%d H=%d/%d HD=%d (%d SWA-%d + %d Global %s) "
                 "TP=%d weight=%.2f GiB/card kv=%.2f GiB/card ctx=%d swa_cells=%d host_embd=%d draft_card=%d\n",
                 hp.n_layer, hp.n_embd, hp.n_ff, hp.n_head, hp.n_head_kv, hp.head_dim,
                 hp.n_swa_layers(), hp.n_swa, hp.n_global_layers(), kv_fmt_name(global_kv),
                 n_cards,
                 static_cast<double>(cards[0].weight_bytes) / (1024.0 * 1024.0 * 1024.0),
                 static_cast<double>(cards[0].kv_bytes) / (1024.0 * 1024.0 * 1024.0),
                 n_ctx, swa_cells, want_host_embd ? 1 : 0, lr.draft_card);
    return true;
}

} // namespace fn::muse_glimmer
