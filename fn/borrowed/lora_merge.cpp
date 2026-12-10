#include "fn/borrowed/lora_merge.h"

#include "ggml.h"
#include "gguf.h"

#include <fcntl.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace {

struct gguf_deleter {
    void operator()(gguf_context * ctx) const { gguf_free(ctx); }
};
using gguf_ptr = std::unique_ptr<gguf_context, gguf_deleter>;

struct ggml_ctx_deleter {
    void operator()(ggml_context * ctx) const { ggml_free(ctx); }
};
using ggml_ctx_ptr = std::unique_ptr<ggml_context, ggml_ctx_deleter>;

struct mapped_adapter {
    std::string     path;
    float           user_scale = 1.0f;
    float           alpha      = 0.0f;
    int             fd         = -1;
    const uint8_t * base       = nullptr;
    size_t          size       = 0;

    mapped_adapter() = default;
    mapped_adapter(const mapped_adapter &)             = delete;
    mapped_adapter & operator=(const mapped_adapter &) = delete;

    ~mapped_adapter() {
        if (base != nullptr && base != MAP_FAILED) {
            munmap(const_cast<uint8_t *>(base), size);
        }
        if (fd >= 0) {
            close(fd);
        }
    }
};

struct tensor_view {
    const uint8_t * data   = nullptr;
    ggml_type       type   = GGML_TYPE_COUNT;
    int64_t         ne[4]  = {1, 1, 1, 1};
    size_t          bytes  = 0;
};

struct lora_entry {
    size_t      adapter_idx = 0;
    float       eff_scale   = 1.0f;
    bool        is_tok_embd = false;
    int64_t     rank        = 0;
    tensor_view a;
    tensor_view b;
    // Optional row slice of lora_b (used when splitting a merged target like attn_qkv_gate.weight along ne[1])
    int64_t     b_row_off   = 0;
    int64_t     b_rows      = 0; // effective output rows (b.ne[1] when unsplit)
};

struct target_slot {
    std::vector<lora_entry> entries;
    bool                    consumed = false;
};

bool ends_with(const std::string & s, const char * suffix) {
    const size_t sl = std::strlen(suffix);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suffix) == 0;
}

bool is_token_embd_name(const std::string & name) {
    return name == "token_embd.weight" || ends_with(name, ".token_embd.weight");
}

ggml_type parse_ggml_type(const std::string & name) {
    if (name.empty()) {
        return GGML_TYPE_COUNT;
    }
    for (int t = 0; t < static_cast<int>(GGML_TYPE_COUNT); ++t) {
        const auto gt = static_cast<ggml_type>(t);
        const char * tn = ggml_type_name(gt);
        if (tn != nullptr && strcasecmp(tn, name.c_str()) == 0) {
            return gt;
        }
    }
    return GGML_TYPE_COUNT;
}

bool is_float_lora_type(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

std::string kv_string(const gguf_context * ctx, const char * key) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
        return {};
    }
    return gguf_get_val_str(ctx, id);
}

bool kv_float(const gguf_context * ctx, const char * key, float & out) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        return false;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_FLOAT32: out = gguf_get_val_f32(ctx, id); return true;
        case GGUF_TYPE_FLOAT64: out = static_cast<float>(gguf_get_val_f64(ctx, id)); return true;
        case GGUF_TYPE_INT32:   out = static_cast<float>(gguf_get_val_i32(ctx, id)); return true;
        case GGUF_TYPE_UINT32:  out = static_cast<float>(gguf_get_val_u32(ctx, id)); return true;
        case GGUF_TYPE_INT64:   out = static_cast<float>(gguf_get_val_i64(ctx, id)); return true;
        case GGUF_TYPE_UINT64:  out = static_cast<float>(gguf_get_val_u64(ctx, id)); return true;
        default:                return false;
    }
}

void dequant_to_f32(ggml_type type, const uint8_t * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(type);
    tr->to_float(src, dst, n);
}

// Quantize nrows of n_per_row F32 elements into dst (dst_type already validated and initialized).
bool quant_from_f32(ggml_type dst_type, const float * src, uint8_t * dst, int64_t nrows, int64_t n_per_row) {
    const size_t want = static_cast<size_t>(nrows) * ggml_row_size(dst_type, n_per_row);
    const size_t got  = ggml_quantize_chunk(dst_type, src, dst, 0, nrows, n_per_row, nullptr);
    return got == want;
}

bool check_src_dst_types(const std::string & src_type_name,
                         const std::string & dst_type_name,
                         ggml_type &         src_type,
                         ggml_type &         dst_type,
                         std::string &       err) {
    src_type = parse_ggml_type(src_type_name);
    dst_type = parse_ggml_type(dst_type_name);
    if (src_type == GGML_TYPE_COUNT) {
        err = "LoRA merge: unknown source tensor type '" + src_type_name + "'";
        return false;
    }
    if (dst_type == GGML_TYPE_COUNT) {
        err = "LoRA merge: unknown destination tensor type '" + dst_type_name + "'";
        return false;
    }
    const ggml_type_traits * str = ggml_get_type_traits(src_type);
    const ggml_type_traits * dtr = ggml_get_type_traits(dst_type);
    if (str == nullptr || str->blck_size <= 0 || (src_type != GGML_TYPE_F32 && str->to_float == nullptr)) {
        err = "LoRA merge: source tensor type '" + src_type_name + "' cannot be dequantized to F32";
        return false;
    }
    if (dtr == nullptr || dtr->blck_size <= 0) {
        err = "LoRA merge: destination tensor type '" + dst_type_name + "' has invalid block geometry";
        return false;
    }
    if (ggml_quantize_requires_imatrix(dst_type)) {
        err = "LoRA merge: destination tensor type '" + dst_type_name + "' requires an importance matrix to requantize";
        return false;
    }
    // Check dst_type is handled by ggml_quantize_chunk
    switch (dst_type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return true;
        default:
            err = "LoRA merge: destination tensor type '" + dst_type_name + "' is not supported for load-time requantization";
            return false;
    }
}

int32_t resolve_threads(int32_t req, int64_t work_items) {
    if (work_items <= 1) {
        return 1;
    }
    int32_t n = req > 0 ? req : static_cast<int32_t>(std::clamp<unsigned>(std::thread::hardware_concurrency(), 1u, 32u));
    return static_cast<int32_t>(std::min<int64_t>(n, work_items));
}

bool validate_entries_shape(const std::string &             tensor_name,
                            const std::vector<lora_entry> & entries,
                            int64_t                         ne0,
                            int64_t                         ne1,
                            int64_t                         ne2,
                            std::string &                   err) {
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
        err = "LoRA merge: invalid base tensor shape for '" + tensor_name + "'";
        return false;
    }
    const bool tok_embd = is_token_embd_name(tensor_name);
    for (const lora_entry & e : entries) {
        if (tok_embd) {
            if (ne2 != 1 || e.a.ne[2] != 1 || e.b.ne[2] != 1) {
                err = "LoRA merge: token_embd tensor '" + tensor_name + "' must be 2D";
                return false;
            }
            if (e.b.ne[1] != ne0 || e.a.ne[1] != ne1 || e.a.ne[0] != e.b.ne[0]) {
                err = "LoRA merge: shape mismatch on '" + tensor_name + "': base [" + std::to_string(ne0) + ", " +
                      std::to_string(ne1) + "], lora_a [" + std::to_string(e.a.ne[0]) + ", " +
                      std::to_string(e.a.ne[1]) + "], lora_b [" + std::to_string(e.b.ne[0]) + ", " +
                      std::to_string(e.b.ne[1]) + "]";
                return false;
            }
        } else {
            if (e.a.ne[0] != ne0 || e.b_rows != ne1 || e.a.ne[2] != ne2 || e.b.ne[2] != ne2 ||
                e.a.ne[1] != e.b.ne[0]) {
                err = "LoRA merge: shape mismatch on '" + tensor_name + "': base [" + std::to_string(ne0) + ", " +
                      std::to_string(ne1) + ", " + std::to_string(ne2) + "], lora_a [" + std::to_string(e.a.ne[0]) +
                      ", " + std::to_string(e.a.ne[1]) + ", " + std::to_string(e.a.ne[2]) + "], lora_b [" +
                      std::to_string(e.b.ne[0]) + ", " + std::to_string(e.b_rows) + ", " + std::to_string(e.b.ne[2]) +
                      "]";
                return false;
            }
        }
    }
    return true;
}

// Decode a 2D slice of an adapter's A and B matrices to F32 for fast vectorized inner loops.
struct decoded_ab {
    float              eff_scale   = 1.0f;
    bool               is_tok_embd = false;
    int64_t            rank        = 0;
    int64_t            in_dim      = 0; // ne0
    int64_t            out_dim     = 0; // ne1
    std::vector<float> a_f32;           // standard: [rank, in_dim]; tok_embd: [out_dim, rank]
    std::vector<float> b_f32;           // standard: [out_dim, rank]; tok_embd: [in_dim, rank]
};

void decode_entry_2d(const lora_entry & e, int64_t slice_idx, decoded_ab & out) {
    out.eff_scale   = e.eff_scale;
    out.is_tok_embd = e.is_tok_embd;
    out.rank        = e.rank;
    const size_t a_elem_sz = ggml_type_size(e.a.type);
    const size_t b_elem_sz = ggml_type_size(e.b.type);
    if (e.is_tok_embd) {
        // lora_a: [r, n_vocab], lora_b: [r, n_embd]
        out.in_dim  = e.b.ne[1];
        out.out_dim = e.a.ne[1];
        const int64_t a_nel = e.rank * out.out_dim;
        const int64_t b_nel = e.rank * out.in_dim;
        out.a_f32.resize(static_cast<size_t>(a_nel));
        out.b_f32.resize(static_cast<size_t>(b_nel));
        dequant_to_f32(e.a.type, e.a.data, out.a_f32.data(), a_nel);
        dequant_to_f32(e.b.type, e.b.data, out.b_f32.data(), b_nel);
    } else {
        // lora_a: [in, r, ne2], lora_b: [r, full_out, ne2]
        out.in_dim  = e.a.ne[0];
        out.out_dim = e.b_rows;
        const int64_t a_slice_elems = e.a.ne[0] * e.a.ne[1];
        const int64_t b_slice_elems = e.b.ne[0] * e.b.ne[1];
        const uint8_t * a_src = e.a.data + static_cast<size_t>(slice_idx) * static_cast<size_t>(a_slice_elems) * a_elem_sz;
        const uint8_t * b_src = e.b.data + (static_cast<size_t>(slice_idx) * static_cast<size_t>(b_slice_elems) +
                                            static_cast<size_t>(e.b_row_off) * static_cast<size_t>(e.rank)) * b_elem_sz;
        out.a_f32.resize(static_cast<size_t>(a_slice_elems));
        out.b_f32.resize(static_cast<size_t>(e.rank * e.b_rows));
        dequant_to_f32(e.a.type, a_src, out.a_f32.data(), a_slice_elems);
        dequant_to_f32(e.b.type, b_src, out.b_f32.data(), e.rank * e.b_rows);
    }
}

// Add delta for row `r`, columns `[c0, c0 + cn)` into F32 buffer `row_buf[0 .. cn)`.
inline void add_lora_row_segment(const std::vector<decoded_ab> & dabs,
                                 int64_t                         r,
                                 int64_t                         c0,
                                 int64_t                         cn,
                                 float *                         row_buf) {
    for (const decoded_ab & d : dabs) {
        const float   sc = d.eff_scale;
        const int64_t R  = d.rank;
        if (!d.is_tok_embd) {
            // Standard: delta[r, c] = sum_{k=0..R-1} (sc * B[r, k]) * A[k, c]
            // Inner loop over c is contiguous linear FMA for easy AVX2 vectorization.
            const float * b_row = d.b_f32.data() + r * R;
            const float * a_mat = d.a_f32.data();
            const int64_t ld_a  = d.in_dim;
            for (int64_t k = 0; k < R; ++k) {
                const float   bk   = sc * b_row[k];
                const float * a_rk = a_mat + k * ld_a + c0;
                for (int64_t j = 0; j < cn; ++j) {
                    row_buf[j] += bk * a_rk[j];
                }
            }
        } else {
            // token_embd.weight: delta[tok=r, embd=c] = sum_{k=0..R-1} (sc * A[r, k]) * B[c, k]
            const float * a_row = d.a_f32.data() + r * R;
            const float * b_mat = d.b_f32.data();
            for (int64_t j = 0; j < cn; ++j) {
                const float * b_col = b_mat + (c0 + j) * R;
                float         acc   = 0.0f;
                for (int64_t k = 0; k < R; ++k) {
                    acc += a_row[k] * b_col[k];
                }
                row_buf[j] += sc * acc;
            }
        }
    }
}

} // namespace

struct fnfl_lora_set::impl {
    std::vector<std::unique_ptr<mapped_adapter>> adapters;
    std::unordered_map<std::string, target_slot> targets;
};

fnfl_lora_set::fnfl_lora_set() : p_(std::make_unique<impl>()) {}
fnfl_lora_set::~fnfl_lora_set() = default;
fnfl_lora_set::fnfl_lora_set(fnfl_lora_set &&) noexcept = default;
fnfl_lora_set & fnfl_lora_set::operator=(fnfl_lora_set &&) noexcept = default;

bool fnfl_lora_set::empty() const {
    return p_->adapters.empty();
}

size_t fnfl_lora_set::n_adapters() const {
    return p_->adapters.size();
}

size_t fnfl_lora_set::n_targets() const {
    return p_->targets.size();
}

bool fnfl_lora_set::has_target(const std::string & tensor_name) const {
    return p_->targets.find(tensor_name) != p_->targets.end();
}

std::vector<std::string> fnfl_lora_set::target_names() const {
    std::vector<std::string> names;
    names.reserve(p_->targets.size());
    for (const auto & kv : p_->targets) {
        names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());
    return names;
}

std::string fnfl_lora_set::summary() const {
    if (p_->adapters.empty()) {
        return "none";
    }
    std::string out = std::to_string(p_->adapters.size()) + " adapter(s) (" + std::to_string(p_->targets.size()) +
                      " target tensors): ";
    for (size_t i = 0; i < p_->adapters.size(); ++i) {
        const auto & a = *p_->adapters[i];
        char         buf[96];
        std::snprintf(buf, sizeof(buf), " (scale=%.3g, alpha=%.3g)", a.user_scale, a.alpha);
        if (i > 0) {
            out += ", ";
        }
        out += a.path + buf;
    }
    return out;
}

bool fnfl_lora_set::open(const std::vector<fnfl_lora_adapter> & adapters,
                         const std::string &                    expected_arch,
                         std::string &                          err) {
    p_->adapters.clear();
    p_->targets.clear();
    if (adapters.empty()) {
        return true;
    }

    for (size_t ai = 0; ai < adapters.size(); ++ai) {
        const fnfl_lora_adapter & spec = adapters[ai];
        if (spec.path.empty()) {
            err = "LoRA adapter path is empty";
            return false;
        }
        if (!std::isfinite(spec.scale)) {
            err = "LoRA: non-finite scale for '" + spec.path + "'";
            return false;
        }

        ggml_context *   meta   = nullptr;
        gguf_init_params params = {};
        params.no_alloc         = true;
        params.ctx              = &meta;
        gguf_ptr     ctx(gguf_init_from_file(spec.path.c_str(), params));
        ggml_ctx_ptr meta_owner(meta);
        if (!ctx || meta == nullptr) {
            err = "LoRA: failed to open GGUF adapter '" + spec.path + "'";
            return false;
        }

        const std::string general_type = kv_string(ctx.get(), "general.type");
        if (general_type != "adapter") {
            err = "LoRA: '" + spec.path + "' has general.type='" + general_type + "', expected 'adapter'";
            return false;
        }
        const std::string adapter_type = kv_string(ctx.get(), "adapter.type");
        if (adapter_type != "lora") {
            err = "LoRA: '" + spec.path + "' has adapter.type='" + adapter_type + "', expected 'lora'";
            return false;
        }
        const std::string arch = kv_string(ctx.get(), "general.architecture");
        if (!expected_arch.empty() && arch != expected_arch) {
            err = "LoRA: architecture mismatch for '" + spec.path + "': adapter is '" + arch + "', base model is '" +
                  expected_arch + "'";
            return false;
        }
        if (gguf_find_key(ctx.get(), "adapter.alora.invocation_tokens") >= 0) {
            err = "LoRA: '" + spec.path + "' is an aLoRA (adapter.alora.invocation_tokens), which cannot be merged at load time";
            return false;
        }

        float alpha = 0.0f;
        if (kv_float(ctx.get(), "adapter.lora.alpha", alpha) && !std::isfinite(alpha)) {
            err = "LoRA: '" + spec.path + "' has non-finite adapter.lora.alpha";
            return false;
        }

        auto ma        = std::make_unique<mapped_adapter>();
        ma->path       = spec.path;
        ma->user_scale = spec.scale;
        ma->alpha      = alpha;
        struct stat st {};
        ma->fd = ::open(spec.path.c_str(), O_RDONLY);
        if (ma->fd < 0 || fstat(ma->fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            err = "LoRA: cannot open/stat regular file '" + spec.path + "'";
            return false;
        }
        void * mem = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, ma->fd, 0);
        if (mem == MAP_FAILED) {
            err = "LoRA: mmap failed on '" + spec.path + "'";
            return false;
        }
        ma->base = static_cast<const uint8_t *>(mem);
        ma->size = static_cast<size_t>(st.st_size);

        const size_t  data_off  = gguf_get_data_offset(ctx.get());
        const int64_t n_tensors = gguf_get_n_tensors(ctx.get());
        if (n_tensors <= 0) {
            err = "LoRA: adapter '" + spec.path + "' contains no tensors";
            return false;
        }

        struct raw_pair {
            bool        has_a = false;
            bool        has_b = false;
            tensor_view a;
            tensor_view b;
        };
        std::map<std::string, raw_pair> pairs;

        for (int64_t i = 0; i < n_tensors; ++i) {
            const char *        cname = gguf_get_tensor_name(ctx.get(), i);
            const ggml_tensor * t     = ggml_get_tensor(meta, cname);
            if (cname == nullptr || t == nullptr) {
                err = "LoRA: corrupt tensor entry in '" + spec.path + "'";
                return false;
            }
            const std::string tname(cname);
            const bool        is_a = ends_with(tname, ".lora_a");
            const bool        is_b = ends_with(tname, ".lora_b");
            if (!is_a && !is_b) {
                err = "LoRA: unsupported tensor '" + tname + "' in '" + spec.path +
                      "' (expected .lora_a or .lora_b suffix)";
                return false;
            }
            if (!is_float_lora_type(t->type)) {
                err = "LoRA: tensor '" + tname + "' in '" + spec.path + "' has unsupported type '" +
                      ggml_type_name(t->type) + "' (expected F32, F16, or BF16)";
                return false;
            }
            if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] != 1) {
                err = "LoRA: tensor '" + tname + "' in '" + spec.path + "' has unsupported or non-positive shape";
                return false;
            }

            const size_t rel_off = gguf_get_tensor_offset(ctx.get(), i);
            const size_t bytes   = gguf_get_tensor_size(ctx.get(), i);
            if (data_off > ma->size || rel_off > ma->size - data_off || bytes > ma->size - data_off - rel_off) {
                err = "LoRA: tensor '" + tname + "' runs past the end of '" + spec.path + "'";
                return false;
            }
            const size_t off = data_off + rel_off;

            tensor_view tv;
            tv.data  = ma->base + off;
            tv.type  = t->type;
            tv.bytes = bytes;
            for (int d = 0; d < 4; ++d) {
                tv.ne[d] = t->ne[d];
            }

            const std::string base_name = tname.substr(0, tname.size() - 7); // strip ".lora_a" / ".lora_b"
            if (base_name.empty()) {
                err = "LoRA: empty base tensor name for '" + tname + "' in '" + spec.path + "'";
                return false;
            }
            raw_pair &        rp        = pairs[base_name];
            if (is_a) {
                if (rp.has_a) {
                    err = "LoRA: duplicate tensor '" + tname + "' in '" + spec.path + "'";
                    return false;
                }
                rp.has_a = true;
                rp.a     = tv;
            } else {
                if (rp.has_b) {
                    err = "LoRA: duplicate tensor '" + tname + "' in '" + spec.path + "'";
                    return false;
                }
                rp.has_b = true;
                rp.b     = tv;
            }
        }

        for (const auto & kv : pairs) {
            const std::string & base_name = kv.first;
            const raw_pair &    rp        = kv.second;
            if (!rp.has_a || !rp.has_b) {
                err = "LoRA: target '" + base_name + "' in '" + spec.path + "' is missing " +
                      (!rp.has_a ? "lora_a" : "lora_b");
                return false;
            }
            const bool tok_embd = is_token_embd_name(base_name);
            int64_t    rank     = 0;
            if (tok_embd) {
                if (rp.a.ne[0] != rp.b.ne[0] || rp.a.ne[0] <= 0 || rp.a.ne[2] != 1 || rp.b.ne[2] != 1) {
                    err = "LoRA: invalid token_embd pair shapes for '" + base_name + "' in '" + spec.path + "'";
                    return false;
                }
                rank = rp.a.ne[0];
            } else {
                if (rp.a.ne[1] != rp.b.ne[0] || rp.b.ne[0] <= 0 || rp.a.ne[2] != rp.b.ne[2]) {
                    err = "LoRA: mismatched lora_a/lora_b rank or 3rd dim for '" + base_name + "' in '" + spec.path +
                          "' (lora_a [" + std::to_string(rp.a.ne[0]) + ", " + std::to_string(rp.a.ne[1]) + ", " +
                          std::to_string(rp.a.ne[2]) + "], lora_b [" + std::to_string(rp.b.ne[0]) + ", " +
                          std::to_string(rp.b.ne[1]) + ", " + std::to_string(rp.b.ne[2]) + "])";
                    return false;
                }
                rank = rp.b.ne[0];
            }

            lora_entry ent;
            ent.adapter_idx = ai;
            ent.eff_scale   = alpha != 0.0f ? (spec.scale * alpha / static_cast<float>(rank)) : spec.scale;
            ent.is_tok_embd = tok_embd;
            ent.rank        = rank;
            ent.a           = rp.a;
            ent.b           = rp.b;
            ent.b_row_off   = 0;
            ent.b_rows      = rp.b.ne[1];

            p_->targets[base_name].entries.push_back(ent);
        }

        p_->adapters.push_back(std::move(ma));
    }
    return true;
}

bool fnfl_lora_set::split_target_rows(const std::string & merged_name,
                                      const std::string & name_a,
                                      int64_t             rows_a,
                                      const std::string & name_b,
                                      int64_t             rows_b,
                                      std::string &       err) {
    auto it = p_->targets.find(merged_name);
    if (it == p_->targets.end()) {
        return true;
    }
    if (rows_a <= 0 || rows_b <= 0 || rows_a > std::numeric_limits<int64_t>::max() - rows_b) {
        err = "LoRA: invalid split sizes for '" + merged_name + "'";
        return false;
    }
    const int64_t want_rows = rows_a + rows_b;
    for (const lora_entry & e : it->second.entries) {
        if (e.is_tok_embd || e.b.ne[2] != 1 || e.b_rows != want_rows) {
            err = "LoRA: merged target '" + merged_name + "' has " + std::to_string(e.b_rows) +
                  " output rows, expected " + std::to_string(want_rows) + " for split into '" + name_a + "' + '" +
                  name_b + "'";
            return false;
        }
    }
    std::vector<lora_entry> src_entries = std::move(it->second.entries);
    p_->targets.erase(it);

    for (const lora_entry & e : src_entries) {
        lora_entry ea = e;
        ea.b_row_off  = e.b_row_off;
        ea.b_rows     = rows_a;

        lora_entry eb = e;
        eb.b_row_off  = e.b_row_off + rows_a;
        eb.b_rows     = rows_b;

        p_->targets[name_a].entries.push_back(ea);
        p_->targets[name_b].entries.push_back(eb);
    }
    return true;
}

bool fnfl_lora_set::validate_tensor(const std::string & tensor_name,
                                    const std::string & src_type_name,
                                    const std::string & dst_type_name,
                                    int64_t             ne0,
                                    int64_t             ne1,
                                    int64_t             ne2,
                                    std::string &       err) const {
    auto it = p_->targets.find(tensor_name);
    if (it == p_->targets.end()) {
        return true;
    }
    ggml_type src_type = GGML_TYPE_COUNT;
    ggml_type dst_type = GGML_TYPE_COUNT;
    if (!check_src_dst_types(src_type_name, dst_type_name, src_type, dst_type, err)) {
        err = tensor_name + ": " + err;
        return false;
    }
    const int64_t sblk = ggml_blck_size(src_type);
    const int64_t dblk = ggml_blck_size(dst_type);
    if (ne0 % sblk != 0 || ne0 % dblk != 0) {
        err = "LoRA merge: '" + tensor_name + "' row width " + std::to_string(ne0) +
              " is not a multiple of block size (" + std::to_string(sblk) + "/" + std::to_string(dblk) + ")";
        return false;
    }
    return validate_entries_shape(tensor_name, it->second.entries, ne0, ne1, ne2, err);
}

void fnfl_lora_set::mark_consumed(const std::string & tensor_name) {
    auto it = p_->targets.find(tensor_name);
    if (it != p_->targets.end()) {
        it->second.consumed = true;
    }
}

bool fnfl_lora_set::verify_all_consumed(std::string & err) const {
    std::vector<std::string> unmapped;
    for (const auto & kv : p_->targets) {
        if (!kv.second.consumed) {
            unmapped.push_back(kv.first);
        }
    }
    if (unmapped.empty()) {
        return true;
    }
    std::sort(unmapped.begin(), unmapped.end());
    err = "LoRA adapter targets " + std::to_string(unmapped.size()) + " unmapped or unsupported tensor(s): ";
    const size_t show = std::min<size_t>(unmapped.size(), 8);
    for (size_t i = 0; i < show; ++i) {
        if (i > 0) {
            err += ", ";
        }
        err += unmapped[i];
    }
    if (unmapped.size() > show) {
        err += " (and " + std::to_string(unmapped.size() - show) + " more)";
    }
    return false;
}

bool fnfl_lora_set::dst_format_requires_imatrix(const std::string & dst_type_name) {
    const ggml_type t = parse_ggml_type(dst_type_name);
    return t != GGML_TYPE_COUNT && ggml_quantize_requires_imatrix(t);
}

bool fnfl_lora_set::format_supported_for_merge(const std::string & src_type_name,
                                               const std::string & dst_type_name,
                                               std::string &       err) {
    ggml_type s = GGML_TYPE_COUNT;
    ggml_type d = GGML_TYPE_COUNT;
    return check_src_dst_types(src_type_name, dst_type_name, s, d, err);
}

bool fnfl_lora_set::merge_tensor(const std::string &    tensor_name,
                                 const uint8_t *        src_data,
                                 const std::string &    src_type_name,
                                 const std::string &    dst_type_name,
                                 int64_t                ne0,
                                 int64_t                ne1,
                                 int64_t                ne2,
                                 std::vector<uint8_t> & dst_out,
                                 std::string &          err,
                                 int32_t                n_threads) {
    auto it = p_->targets.find(tensor_name);
    if (it == p_->targets.end()) {
        err = "LoRA merge: internal error: '" + tensor_name + "' is not in adapter target map";
        return false;
    }
    if (src_data == nullptr) {
        err = "LoRA merge: null source buffer for '" + tensor_name + "'";
        return false;
    }
    ggml_type src_type = GGML_TYPE_COUNT;
    ggml_type dst_type = GGML_TYPE_COUNT;
    if (!check_src_dst_types(src_type_name, dst_type_name, src_type, dst_type, err)) {
        err = tensor_name + ": " + err;
        return false;
    }
    const int64_t sblk = ggml_blck_size(src_type);
    const int64_t dblk = ggml_blck_size(dst_type);
    if (ne0 % sblk != 0 || ne0 % dblk != 0) {
        err = "LoRA merge: '" + tensor_name + "' row width " + std::to_string(ne0) +
              " is not a multiple of block size (" + std::to_string(sblk) + "/" + std::to_string(dblk) + ")";
        return false;
    }
    const std::vector<lora_entry> & entries = it->second.entries;
    if (!validate_entries_shape(tensor_name, entries, ne0, ne1, ne2, err)) {
        return false;
    }

    const size_t src_row_bytes = ggml_row_size(src_type, ne0);
    const size_t dst_row_bytes = ggml_row_size(dst_type, ne0);
    if (static_cast<uint64_t>(ne1) > std::numeric_limits<size_t>::max() / static_cast<uint64_t>(ne2)) {
        err = "LoRA merge: row count overflow on '" + tensor_name + "'";
        return false;
    }
    const size_t total_rows = static_cast<size_t>(ne1) * static_cast<size_t>(ne2);
    if (dst_row_bytes > 0 && total_rows > std::numeric_limits<size_t>::max() / dst_row_bytes) {
        err = "LoRA merge: output byte size overflow on '" + tensor_name + "'";
        return false;
    }
    dst_out.resize(total_rows * dst_row_bytes);

    // Initialize ggml quantization lookup tables once before worker threads run.
    ggml_quantize_init(dst_type);

    std::atomic<bool> ok{true};

    if (ne2 == 1) {
        std::vector<decoded_ab> dabs(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            decode_entry_2d(entries[i], 0, dabs[i]);
        }
        const int64_t chunk_rows = 32;
        const int64_t n_chunks   = (ne1 + chunk_rows - 1) / chunk_rows;
        const int32_t nt         = resolve_threads(n_threads, n_chunks);
        std::atomic<int64_t> next_chunk{0};

        auto worker = [&]() {
            std::vector<float> buf(static_cast<size_t>(chunk_rows) * static_cast<size_t>(ne0));
            for (int64_t ci; ok.load(std::memory_order_relaxed) && (ci = next_chunk.fetch_add(1)) < n_chunks;) {
                const int64_t r0 = ci * chunk_rows;
                const int64_t rn = std::min(chunk_rows, ne1 - r0);
                for (int64_t dr = 0; dr < rn; ++dr) {
                    const int64_t r    = r0 + dr;
                    float *       rbuf = buf.data() + static_cast<size_t>(dr) * static_cast<size_t>(ne0);
                    dequant_to_f32(src_type, src_data + static_cast<size_t>(r) * src_row_bytes, rbuf, ne0);
                    add_lora_row_segment(dabs, r, 0, ne0, rbuf);
                }
                if (!quant_from_f32(dst_type, buf.data(), dst_out.data() + static_cast<size_t>(r0) * dst_row_bytes, rn,
                                    ne0)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nt > 1 ? nt - 1 : 0));
        for (int32_t t = 1; t < nt; ++t) {
            threads.emplace_back(worker);
        }
        worker();
        for (auto & th : threads) {
            th.join();
        }
    } else {
        // 3D tensor (e.g. MoE experts [ne0, ne1, ne2]): parallelize across experts so each thread decodes
        // one expert's small A/B slice at a time.
        const int32_t        nt = resolve_threads(n_threads, ne2);
        std::atomic<int64_t> next_e{0};
        const size_t         src_mat_bytes = static_cast<size_t>(ne1) * src_row_bytes;
        const size_t         dst_mat_bytes = static_cast<size_t>(ne1) * dst_row_bytes;

        auto worker = [&]() {
            const int64_t           chunk_rows = 32;
            std::vector<float>      buf(static_cast<size_t>(chunk_rows) * static_cast<size_t>(ne0));
            std::vector<decoded_ab> dabs(entries.size());
            for (int64_t e; ok.load(std::memory_order_relaxed) && (e = next_e.fetch_add(1)) < ne2;) {
                for (size_t i = 0; i < entries.size(); ++i) {
                    decode_entry_2d(entries[i], e, dabs[i]);
                }
                const uint8_t * s_mat = src_data + static_cast<size_t>(e) * src_mat_bytes;
                uint8_t *       d_mat = dst_out.data() + static_cast<size_t>(e) * dst_mat_bytes;
                for (int64_t r0 = 0; r0 < ne1; r0 += chunk_rows) {
                    const int64_t rn = std::min(chunk_rows, ne1 - r0);
                    for (int64_t dr = 0; dr < rn; ++dr) {
                        const int64_t r    = r0 + dr;
                        float *       rbuf = buf.data() + static_cast<size_t>(dr) * static_cast<size_t>(ne0);
                        dequant_to_f32(src_type, s_mat + static_cast<size_t>(r) * src_row_bytes, rbuf, ne0);
                        add_lora_row_segment(dabs, r, 0, ne0, rbuf);
                    }
                    if (!quant_from_f32(dst_type, buf.data(), d_mat + static_cast<size_t>(r0) * dst_row_bytes, rn,
                                        ne0)) {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nt > 1 ? nt - 1 : 0));
        for (int32_t t = 1; t < nt; ++t) {
            threads.emplace_back(worker);
        }
        worker();
        for (auto & th : threads) {
            th.join();
        }
    }

    if (!ok.load()) {
        err = "LoRA merge: requantization failed for '" + tensor_name + "' (" + dst_type_name + ")";
        return false;
    }
    it->second.consumed = true;
    return true;
}

bool fnfl_lora_set::merge_2d_slice(const std::string &                              tensor_name,
                                   const uint8_t *                                  src_base,
                                   const std::string &                              src_type_name,
                                   const std::string &                              dst_type_name,
                                   int64_t                                          full_ne0,
                                   int64_t                                          full_ne1,
                                   const std::vector<std::pair<int32_t, int32_t>> & row_ranges,
                                   const std::vector<std::pair<int32_t, int32_t>> & col_ranges,
                                   uint8_t *                                        dst_out,
                                   size_t                                           dst_bytes,
                                   std::string &                                    err,
                                   int32_t                                          n_threads) {
    auto it = p_->targets.find(tensor_name);
    if (it == p_->targets.end()) {
        err = "LoRA merge: internal error: '" + tensor_name + "' is not in adapter target map";
        return false;
    }
    if (src_base == nullptr || dst_out == nullptr) {
        err = "LoRA merge: null buffer for slice of '" + tensor_name + "'";
        return false;
    }
    ggml_type src_type = GGML_TYPE_COUNT;
    ggml_type dst_type = GGML_TYPE_COUNT;
    if (!check_src_dst_types(src_type_name, dst_type_name, src_type, dst_type, err)) {
        err = tensor_name + ": " + err;
        return false;
    }
    const std::vector<lora_entry> & entries = it->second.entries;
    if (!validate_entries_shape(tensor_name, entries, full_ne0, full_ne1, 1, err)) {
        return false;
    }

    const int64_t sblk = ggml_blck_size(src_type);
    const int64_t dblk = ggml_blck_size(dst_type);
    if (full_ne0 % sblk != 0) {
        err = "LoRA merge: '" + tensor_name + "' width " + std::to_string(full_ne0) +
              " is not a multiple of source block size " + std::to_string(sblk);
        return false;
    }

    // Flatten row indices and validate ranges
    std::vector<int32_t> rows;
    for (auto [r0, rn] : row_ranges) {
        if (r0 < 0 || rn < 0 || static_cast<int64_t>(r0) + rn > full_ne1) {
            err = "LoRA merge: row range out of bounds on '" + tensor_name + "'";
            return false;
        }
        rows.reserve(rows.size() + static_cast<size_t>(rn));
        for (int32_t i = 0; i < rn; ++i) {
            rows.push_back(r0 + i);
        }
    }
    if (rows.empty()) {
        err = "LoRA merge: empty row slice on '" + tensor_name + "'";
        return false;
    }
    int64_t dst_cols = 0;
    for (auto [c0, cn] : col_ranges) {
        if (c0 < 0 || cn <= 0 || static_cast<int64_t>(c0) + cn > full_ne0 ||
            c0 % sblk != 0 || cn % sblk != 0 || cn % dblk != 0) {
            err = "LoRA merge: column range [" + std::to_string(c0) + ", +" + std::to_string(cn) +
                  ") invalid or unaligned on '" + tensor_name + "'";
            return false;
        }
        dst_cols += cn;
    }
    if (dst_cols <= 0) {
        err = "LoRA merge: empty column slice on '" + tensor_name + "'";
        return false;
    }
    const size_t src_row_bytes = ggml_row_size(src_type, full_ne0);
    const size_t dst_row_bytes = ggml_row_size(dst_type, dst_cols);
    if (dst_row_bytes > 0 && rows.size() > std::numeric_limits<size_t>::max() / dst_row_bytes) {
        err = "LoRA merge: output slice byte size overflow on '" + tensor_name + "'";
        return false;
    }
    const size_t need_bytes = rows.size() * dst_row_bytes;
    if (dst_bytes < need_bytes) {
        err = "LoRA merge: destination buffer too small for '" + tensor_name + "' (" + std::to_string(dst_bytes) +
              " < " + std::to_string(need_bytes) + ")";
        return false;
    }

    ggml_quantize_init(dst_type);

    std::vector<decoded_ab> dabs(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        decode_entry_2d(entries[i], 0, dabs[i]);
    }

    const int64_t        n_rows     = static_cast<int64_t>(rows.size());
    const int64_t        chunk_rows = 32;
    const int64_t        n_chunks   = (n_rows + chunk_rows - 1) / chunk_rows;
    const int32_t        nt         = resolve_threads(n_threads, n_chunks);
    std::atomic<int64_t> next_chunk{0};
    std::atomic<bool>    ok{true};

    auto worker = [&]() {
        std::vector<float> buf(static_cast<size_t>(dst_cols));
        for (int64_t ci; ok.load(std::memory_order_relaxed) && (ci = next_chunk.fetch_add(1)) < n_chunks;) {
            const int64_t di0 = ci * chunk_rows;
            const int64_t din = std::min(chunk_rows, n_rows - di0);
            for (int64_t k = 0; k < din; ++k) {
                const int64_t   di   = di0 + k;
                const int64_t   r    = rows[static_cast<size_t>(di)];
                const uint8_t * srow = src_base + static_cast<size_t>(r) * src_row_bytes;
                uint8_t *       drow = dst_out + static_cast<size_t>(di) * dst_row_bytes;
                int64_t         col_off = 0;
                for (auto [c0, cn] : col_ranges) {
                    const size_t s_off = ggml_row_size(src_type, c0);
                    float *      seg   = buf.data() + col_off;
                    dequant_to_f32(src_type, srow + s_off, seg, cn);
                    add_lora_row_segment(dabs, r, c0, cn, seg);
                    col_off += cn;
                }
                if (!quant_from_f32(dst_type, buf.data(), drow, 1, dst_cols)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(nt > 1 ? nt - 1 : 0));
    for (int32_t t = 1; t < nt; ++t) {
        threads.emplace_back(worker);
    }
    worker();
    for (auto & th : threads) {
        th.join();
    }

    if (!ok.load()) {
        err = "LoRA merge: slice requantization failed for '" + tensor_name + "' (" + dst_type_name + ")";
        return false;
    }
    it->second.consumed = true;
    return true;
}
