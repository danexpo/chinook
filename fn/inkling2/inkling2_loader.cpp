// GGUF loader of the Inkling 2 engine: "inkling2" and "inkling2_loop", in both tensor / key spellings (the upstream
// llama.cpp names, e.g. attn_res_query / attn_rel_bias / attn_k_conv / activation.situ_beta, and the older converter's
// attn_res_score / attn_rel_proj (transposed) / shortconv_k / mlp_gate_softcap), split gate / up or fused gate_up
// experts. Sharded for TP=2 (heads, attn_output columns, experts by ID, vocab rows) or whole on one card; the experts
// that do not fit a card's memory go to mapped pinned host memory (read by the kernels over the bus).

#include "fn/inkling2/inkling2_kernels.cuh"
#include "fn/inkling2/inkling2_types.h"
#include "fn/borrowed/gguf_tensors.h"
#include "fn/borrowed/lora_merge.h"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <functional>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace fn::inkling2 {
namespace {

constexpr size_t k_mib = 1024ull * 1024ull;

bool cuda_ok(cudaError_t e, const char * what, std::string & err) {
    if (e == cudaSuccess) {
        return true;
    }
    err = std::string("inkling2: ") + what + ": " + cudaGetErrorString(e);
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
    const uint8_t *    base = nullptr;
    fnfl_gguf_tensor   info;
    qfmt               fmt   = qfmt::unknown;
    const tensor_loc * scale = nullptr; // "<name>.scale" of a "<name>.weight" (llama.cpp's matmul weight scale)
    mutable bool       used  = false;
};

int64_t tensor_nel(const tensor_loc & t) {
    int64_t n = 1;
    for (int d = 0; d < 4; ++d) {
        n *= std::max<int64_t>(1, t.info.ne[d]);
    }
    return n;
}

// the ggml_type id (ggml.h enum ggml_type) of a ggml_type_name spelling, either case; -1: not listed. Error messages
// only: the loader itself goes by qfmt_from_name
int32_t ggml_type_id(const std::string & name) {
    struct entry {
        const char * n;
        int32_t      id;
    };
    static const entry k[] = {
        {"f32", 0},      {"f16", 1},      {"q4_0", 2},      {"q4_1", 3},     {"q5_0", 6},     {"q5_1", 7},
        {"q8_0", 8},     {"q8_1", 9},     {"q2_k", 10},     {"q3_k", 11},    {"q4_k", 12},    {"q5_k", 13},
        {"q6_k", 14},    {"q8_k", 15},    {"iq2_xxs", 16},  {"iq2_xs", 17},  {"iq3_xxs", 18}, {"iq1_s", 19},
        {"iq4_nl", 20},  {"iq3_s", 21},   {"iq2_s", 22},    {"iq4_xs", 23},  {"i8", 24},      {"i16", 25},
        {"i32", 26},     {"i64", 27},     {"f64", 28},      {"iq1_m", 29},   {"bf16", 30},    {"tq1_0", 34},
        {"tq2_0", 35},   {"mxfp4", 39},   {"nvfp4", 40},    {"q1_0", 41},    {"q2_0", 42},    {"iq1_xs", 64},
        {"iq1_xxs", 65}, {"iq1_xxxs", 66},
    };
    std::string l = name;
    for (char & ch : l) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    for (const entry & e : k) {
        if (l == e.n) {
            return e.id;
        }
    }
    return -1;
}

// "ne=[2048, 768, 128]": the dims up to the last one above 1 (at least ne[0])
std::string ne_str(const int64_t * ne) {
    int nd = 1;
    for (int d = 1; d < 4; ++d) {
        if (ne[d] != 1) {
            nd = d + 1;
        }
    }
    std::string s = "ne=[";
    for (int d = 0; d < nd; ++d) {
        s += (d > 0 ? ", " : "") + std::to_string(ne[d]);
    }
    return s + "]";
}

// "blk.20.ffn_down_exps.weight: ggml type 6 / Q5_0, ne=[2048, 768, 128]"
std::string tensor_desc(const tensor_loc & t) {
    std::string up = t.info.type_name;
    for (char & ch : up) {
        if (ch >= 'a' && ch <= 'z') {
            ch = static_cast<char>(ch - 'a' + 'A');
        }
    }
    const int32_t id = ggml_type_id(t.info.type_name);
    return t.info.name + ": ggml type " + (id >= 0 ? std::to_string(id) : std::string("?")) + " / " + up + ", " +
           ne_str(t.info.ne);
}

struct gguf_file {
    std::vector<std::string>                           paths;
    std::vector<std::unique_ptr<mapped_shard>>         shards;
    std::vector<std::unique_ptr<std::vector<uint8_t>>> lora_owned;
    std::unordered_map<std::string, tensor_loc>        tmap;
    uint64_t                                    params = 0;
    uint64_t                                    bytes  = 0;
    std::string                                 arch;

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
                err = "inkling2: cannot open " + p;
                return false;
            }
            void * mem = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, ms->fd, 0);
            if (mem == MAP_FAILED) {
                err = "inkling2: mmap failed on " + p;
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
                    err = "inkling2: tensor " + t.name + " runs past the end of " + p;
                    return false;
                }
                tmap[t.name] = {ms->base + t.offset, t, f};
            }
            shards.push_back(std::move(ms));
        }
        // the weight scales (".input_scale" only steers ggml's activation quantization: the products are the same)
        static const std::string k_w = ".weight";
        for (auto & kv : tmap) {
            const std::string & n = kv.first;
            if (n.size() > k_w.size() && n.compare(n.size() - k_w.size(), k_w.size(), k_w) == 0) {
                kv.second.scale = get(n.substr(0, n.size() - k_w.size()) + ".scale");
            }
        }
        return fnfl_gguf_read_string(paths[0], "general.architecture", arch) || (err = "inkling2: no architecture", false);
    }

    const tensor_loc * get(const std::string & name) const {
        auto it = tmap.find(name);
        return it == tmap.end() ? nullptr : &it->second;
    }

    // the first of the spellings present
    const tensor_loc * get_any(std::initializer_list<const char *> names) const {
        for (const char * n : names) {
            if (const tensor_loc * t = get(n)) {
                return t;
            }
        }
        return nullptr;
    }

    const tensor_loc * blk(int32_t il, std::initializer_list<const char *> names, const char * suffix = "weight") const {
        for (const char * n : names) {
            if (const tensor_loc * t = get("blk." + std::to_string(il) + "." + n + "." + suffix)) {
                return t;
            }
        }
        return nullptr;
    }

    bool has(const std::string & key) const { return fnfl_gguf_has_key(paths[0], arch + "." + key); }

    // a number under any of the spellings (float or integer typed)
    bool num(std::initializer_list<const char *> keys, double & out) const {
        for (const char * k : keys) {
            const std::string key = arch + "." + k;
            if (!fnfl_gguf_has_key(paths[0], key)) {
                continue;
            }
            if (fnfl_gguf_read_float(paths[0], key, out)) {
                return true;
            }
            const int64_t v = fnfl_gguf_read_int(paths[0], key);
            if (v >= 0) {
                out = static_cast<double>(v);
                return true;
            }
        }
        return false;
    }

    int32_t ni(std::initializer_list<const char *> keys, int32_t def) const {
        double v = 0.0;
        return num(keys, v) ? static_cast<int32_t>(v) : def;
    }

    float nf(std::initializer_list<const char *> keys, float def) const {
        double v = 0.0;
        return num(keys, v) ? static_cast<float>(v) : def;
    }

    bool flag(std::initializer_list<const char *> keys, bool def) const {
        for (const char * k : keys) {
            std::vector<bool> v;
            if (fnfl_gguf_read_bools(paths[0], arch + "." + k, v) && !v.empty()) {
                return v[0];
            }
        }
        return def;
    }

    // a per-layer key: an array of n, or one scalar for every layer
    bool layer_ints(const char * key, int32_t n, int32_t * out, std::string & err) const {
        std::vector<int64_t> v;
        if (fnfl_gguf_read_ints(paths[0], arch + "." + key, v) && static_cast<int32_t>(v.size()) == n) {
            for (int32_t i = 0; i < n; ++i) {
                out[i] = static_cast<int32_t>(v[static_cast<size_t>(i)]);
            }
            return true;
        }
        const int64_t s = fnfl_gguf_read_int(paths[0], arch + "." + key);
        if (s < 0) {
            err = std::string("inkling2: missing ") + key;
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

// a card's (non-expert) weights planned as copies into one slab; pointers bound after the allocation
struct slab_builder {
    size_t                                         cursor = 0;
    std::vector<copy_op>                           ops;
    std::vector<std::unique_ptr<std::vector<uint8_t>>> staged;
    std::vector<std::function<void(uint8_t *)>>    binds;

    size_t add_raw(const uint8_t * src, size_t bytes) {
        const size_t off = align256(cursor);
        cursor           = off + bytes;
        ops.push_back({src, off, bytes});
        return off;
    }

    size_t add_staged(std::vector<uint8_t> && buf) {
        staged.push_back(std::make_unique<std::vector<uint8_t>>(std::move(buf)));
        return add_raw(staged.back()->data(), staged.back()->size());
    }

    void bind_f(const float *& p, size_t off) {
        binds.push_back([&p, off](uint8_t * base) { p = reinterpret_cast<const float *>(base + off); });
    }

    void bind_q(qmat & m, size_t off) {
        binds.push_back([&m, off](uint8_t * base) { m.data = base + off; });
    }
};

float half_bits_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    float          v;
    if (e == 0) {
        v = std::ldexp(static_cast<float>(m), -24);
    } else if (e == 31) {
        v = m ? NAN : INFINITY;
    } else {
        v = std::ldexp(static_cast<float>(m | 1024u), static_cast<int>(e) - 25);
    }
    return s ? -v : v;
}

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

// elements [e0, e0 + n) of a float-typed tensor as F32
bool f32_elems(const tensor_loc & t, int64_t e0, int64_t n, std::vector<float> & out) {
    t.used = true;
    out.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const int64_t e = e0 + i;
        switch (t.fmt) {
            case qfmt::f32: std::memcpy(&out[static_cast<size_t>(i)], t.base + 4 * e, 4); break;
            case qfmt::f16: {
                uint16_t h;
                std::memcpy(&h, t.base + 2 * e, 2);
                out[static_cast<size_t>(i)] = half_bits_to_f32(h);
                break;
            }
            case qfmt::bf16: {
                uint16_t h;
                std::memcpy(&h, t.base + 2 * e, 2);
                out[static_cast<size_t>(i)] = bf16_bits_to_f32(h);
                break;
            }
            default: return false;
        }
    }
    return true;
}

// a float vector slice bound to p
bool add_vec(slab_builder & sb, const tensor_loc * t, int64_t e0, int64_t n, const float *& p, std::string & err,
             const char * what) {
    if (t == nullptr) {
        err = std::string("inkling2: missing tensor ") + what;
        return false;
    }
    if (t->fmt == qfmt::f32) {
        t->used = true;
        sb.bind_f(p, sb.add_raw(t->base + 4 * e0, static_cast<size_t>(n) * 4));
        return true;
    }
    std::vector<float> v;
    if (!f32_elems(*t, e0, n, v)) {
        err = std::string("inkling2: tensor ") + what + " is not F32 / F16 / BF16 or too short (" + tensor_desc(*t) +
              ", needs elements [" + std::to_string(e0) + ", " + std::to_string(e0 + n) + "))";
        return false;
    }
    std::vector<uint8_t> buf(v.size() * 4);
    std::memcpy(buf.data(), v.data(), buf.size());
    sb.bind_f(p, sb.add_staged(std::move(buf)));
    return true;
}

// shortconv weight [n_ch, L]: PR #32187 GGUFs (shortconv_*) folded the +1 residual and 1/sqrt(k) output scale into
// the stored taps; unfold back to canonical convention when legacy_conv is set.
bool add_conv_vec(slab_builder & sb, const tensor_loc * t, int64_t ch0, int64_t n_ch, int32_t L, bool dynamic,
                  bool legacy_conv, const float *& p, std::string & err, const char * what) {
    if (!legacy_conv) {
        return add_vec(sb, t, ch0 * L, n_ch * L, p, err, what);
    }
    if (t == nullptr) {
        err = std::string("inkling2: missing tensor ") + what;
        return false;
    }
    std::vector<float> v;
    if (!f32_elems(*t, ch0 * L, n_ch * L, v)) {
        err = std::string("inkling2: tensor ") + what + " is not F32 / F16 / BF16 or too short (" + tensor_desc(*t) +
              ")";
        return false;
    }
    const float inv_sc = std::sqrt(static_cast<float>((dynamic ? 2 : 1) * L + 1));
    for (int64_t ch = 0; ch < n_ch; ++ch) {
        float * row = v.data() + ch * L;
        for (int32_t j = 0; j < L; ++j) {
            row[j] *= inv_sc;
        }
        row[L - 1] -= 1.0f;
    }
    std::vector<uint8_t> buf(v.size() * 4);
    std::memcpy(buf.data(), v.data(), buf.size());
    sb.bind_f(p, sb.add_staged(std::move(buf)));
    return true;
}

// a dense weight's .scale (ggml_mul_mat_ext: scalar or one a row of the whole tensor): rows [r0, r0 + n) bound to m
bool bind_dense_scale(slab_builder & sb, const tensor_loc * t, int32_t r0, int32_t n, qmat & m, std::string & err,
                      const char * what) {
    const tensor_loc * sc = t->scale;
    if (sc == nullptr) {
        if (t->fmt == qfmt::nvfp4) {
            err = std::string("inkling2: NVFP4 tensor ") + what + " has no .scale tensor (" + tensor_desc(*t) + ")";
            return false;
        }
        return true;
    }
    const int64_t rows = t->info.ne[1] * std::max<int64_t>(1, t->info.ne[2]);
    const int64_t nel  = tensor_nel(*sc);
    if (sc->fmt != qfmt::f32 || (nel != 1 && nel != rows)) {
        err = std::string("inkling2: the .scale of ") + what + " is not F32 scalar or one a row (" +
              tensor_desc(*sc) + ", the weight has " + std::to_string(rows) + " rows)";
        return false;
    }
    if (nel == 1) {
        m.scale_n = 1;
        sb.bind_f(m.scale, sb.add_raw(sc->base, 4));
    } else {
        m.scale_n = n;
        sb.bind_f(m.scale, sb.add_raw(sc->base + 4 * static_cast<size_t>(r0), 4 * static_cast<size_t>(n)));
    }
    return true;
}

bool fmt_ok(const tensor_loc * t) {
    return t != nullptr && t->fmt != qfmt::unknown && qfmt_block_elems(t->fmt) > 0 &&
           (t->info.ne[0] % std::max(32, qfmt_block_elems(t->fmt))) == 0;
}

// why fmt_ok(t) is false: "missing tensor X", "unsupported X (<desc>)" or a row length its blocks do not divide
std::string fmt_problem(const tensor_loc * t, const char * what) {
    if (t == nullptr) {
        return std::string("missing tensor ") + what;
    }
    const int32_t be = t->fmt == qfmt::unknown ? 0 : qfmt_block_elems(t->fmt);
    if (be <= 0) {
        return std::string("unsupported ") + what + " (" + tensor_desc(*t) + "): inkling2 has no decoder for this type";
    }
    return std::string("tensor ") + what + " (" + tensor_desc(*t) + "): row length " + std::to_string(t->info.ne[0]) +
           " is not a multiple of " + std::to_string(std::max(32, be));
}

// rows [r0, r0 + n) of a matrix (ne[0] = cols)
bool add_rows(slab_builder & sb, const tensor_loc * t, int32_t r0, int32_t n, qmat & m, std::string & err,
              const char * what, bool with_scale = true) {
    if (!fmt_ok(t)) {
        err = "inkling2: " + fmt_problem(t, what);
        return false;
    }
    const int32_t cols = static_cast<int32_t>(t->info.ne[0]);
    const int64_t rb   = qfmt_row_bytes(t->fmt, cols);
    if (r0 + n > t->info.ne[1] * t->info.ne[2]) {
        err = std::string("inkling2: tensor ") + what + " has fewer rows than the model needs (" + tensor_desc(*t) +
              ", needs rows [" + std::to_string(r0) + ", " + std::to_string(r0 + n) + "))";
        return false;
    }
    t->used = true;
    m      = {nullptr, t->fmt, n, cols, rb};
    sb.bind_q(m, sb.add_raw(t->base + static_cast<size_t>(r0) * static_cast<size_t>(rb), static_cast<size_t>(n) * rb));
    return !with_scale || bind_dense_scale(sb, t, r0, n, m, err, what);
}

// rows [r0, r0 + n) scaled by `scale` (for legacy PR #32187 shortconv_{k,v}_dyn pre-multiplied by 1/sqrt(2*L+1))
bool add_scaled_rows(slab_builder & sb, const tensor_loc * t, int32_t r0, int32_t n, float scale, qmat & m,
                     std::string & err, const char * what) {
    if (scale == 1.0f) {
        return add_rows(sb, t, r0, n, m, err, what);
    }
    if (t == nullptr) {
        err = std::string("inkling2: missing tensor ") + what;
        return false;
    }
    const int32_t cols = static_cast<int32_t>(t->info.ne[0]);
    if (r0 + n > t->info.ne[1] * t->info.ne[2]) {
        err = std::string("inkling2: tensor ") + what + " has fewer rows than the model needs (" + tensor_desc(*t) +
              ", needs rows [" + std::to_string(r0) + ", " + std::to_string(r0 + n) + "))";
        return false;
    }
    std::vector<float> v;
    if (!f32_elems(*t, static_cast<int64_t>(r0) * cols, static_cast<int64_t>(n) * cols, v)) {
        err = std::string("inkling2: legacy tensor ") + what + " is not F32 / F16 / BF16 (" + tensor_desc(*t) + ")";
        return false;
    }
    for (float & x : v) {
        x *= scale;
    }
    std::vector<uint8_t> buf(v.size() * 4);
    std::memcpy(buf.data(), v.data(), buf.size());
    m = {nullptr, qfmt::f32, n, cols, static_cast<int64_t>(cols) * 4};
    sb.bind_q(m, sb.add_staged(std::move(buf)));
    return true;
}

// columns [c0, c0 + n) of every row (row-parallel split), repacked
bool add_cols(slab_builder & sb, const tensor_loc * t, int32_t c0, int32_t n, qmat & m, std::string & err,
              const char * what) {
    if (!fmt_ok(t)) {
        err = "inkling2: " + fmt_problem(t, what);
        return false;
    }
    const int32_t cols = static_cast<int32_t>(t->info.ne[0]);
    const int32_t rows = static_cast<int32_t>(t->info.ne[1]);
    if (c0 == 0 && n == cols) {
        return add_rows(sb, t, 0, rows, m, err, what);
    }
    const int32_t be = std::max(32, qfmt_block_elems(t->fmt));
    if (c0 % be != 0 || n % be != 0) {
        err = std::string("inkling2: tensor ") + what + " cannot be split at its blocks (" + tensor_desc(*t) +
              ", columns [" + std::to_string(c0) + ", " + std::to_string(c0 + n) + "))";
        return false;
    }
    t->used = true;
    const int64_t        src_rb = qfmt_row_bytes(t->fmt, cols);
    const int64_t        dst_rb = qfmt_row_bytes(t->fmt, n);
    const size_t         skip   = static_cast<size_t>(qfmt_row_bytes(t->fmt, c0));
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * static_cast<size_t>(dst_rb));
    for (int32_t r = 0; r < rows; ++r) {
        std::memcpy(buf.data() + static_cast<size_t>(r) * dst_rb, t->base + static_cast<size_t>(r) * src_rb + skip,
                    static_cast<size_t>(dst_rb));
    }
    m = {nullptr, t->fmt, rows, n, dst_rb};
    sb.bind_q(m, sb.add_staged(std::move(buf)));
    // row-parallel: each card's partial sums times the row's scale, (a + b) s = a s + b s
    return bind_dense_scale(sb, t, 0, rows, m, err, what);
}

// one expert tensor's plan on a card: experts [e0, e0 + en) of [cols, rows, E]
struct exp_plan {
    const tensor_loc * t      = nullptr;
    exp_mat *          dst    = nullptr;
    int64_t            ebytes = 0; // one expert
    int32_t            layer  = 0;
};

template <class T> bool dalloc(card_ctx & c, T *& p, size_t n, const char * what, std::string & err) {
    void * q = nullptr;
    if (n == 0) {
        p = nullptr;
        return true;
    }
    if (!cuda_ok(cudaMalloc(&q, n * sizeof(T)), what, err)) {
        return false;
    }
    c.dev_allocs.push_back(q);
    p = static_cast<T *>(q);
    return true;
}

// a host-placed expert tensor: its layer, its weights and the mapped (device-visible) address of its first expert
struct host_place {
    int32_t   layer = 0;
    exp_mat * m     = nullptr;
    uint8_t * base  = nullptr;
};

// the card's LRU expert cache over its host-placed tensors (exp_cache in inkling2_types.h): a slot holds one (layer,
// expert)'s host tensors, each at a 256-byte aligned offset (at least the alignment the experts have in their own
// blocks). Too little memory for one slot, or a failed allocation: the cache stays off (the exact mapped path)
bool build_exp_cache(card_ctx & cc, int32_t n_layer, size_t cache_bytes, const std::vector<host_place> & hp,
                     std::string & err) {
    exp_cache & xc = cc.xcache;
    xc             = exp_cache{};
    xc.layers.assign(static_cast<size_t>(n_layer), exp_cache_layer{});
    const int32_t n = cc.exp_n;
    int64_t       slot_bytes = 0;
    size_t        n_tabs     = 0;
    for (int32_t il = 0; il < n_layer; ++il) {
        exp_cache_layer & xl  = xc.layers[static_cast<size_t>(il)];
        int64_t           off = 0;
        for (const host_place & h : hp) {
            if (h.layer != il) {
                continue;
            }
            exp_cache_tensor t;
            t.dtab     = const_cast<uint64_t *>(h.m->ptr);
            t.host     = h.m->host;
            t.ebytes   = h.m->ebytes;
            t.slot_off = off;
            t.mapped.resize(static_cast<size_t>(n));
            for (int32_t e = 0; e < n; ++e) {
                t.mapped[static_cast<size_t>(e)] =
                    reinterpret_cast<uint64_t>(h.base + static_cast<size_t>(h.m->ebytes) * static_cast<size_t>(e));
            }
            off += (h.m->ebytes + 255) / 256 * 256;
            xl.t.push_back(std::move(t));
            ++n_tabs;
        }
        if (!xl.t.empty()) {
            xl.slot_of.assign(static_cast<size_t>(n), -1);
        }
        slot_bytes = std::max(slot_bytes, off);
    }
    if (slot_bytes <= 0 || n <= 0) {
        xc = exp_cache{};
        return true;
    }
    const int64_t n_slots = static_cast<int64_t>(cache_bytes) / slot_bytes;
    if (n_slots < 1) {
        std::fprintf(stderr, "FNFL inkling2: card %d expert cache off: %.1f MiB is less than one slot (%.1f MiB)\n",
                     cc.card_idx, static_cast<double>(cache_bytes) / k_mib, static_cast<double>(slot_bytes) / k_mib);
        xc = exp_cache{};
        return true;
    }
    void * slots = nullptr;
    if (cudaMalloc(&slots, static_cast<size_t>(n_slots) * static_cast<size_t>(slot_bytes)) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "FNFL inkling2: card %d expert cache off: the slots do not fit (%.1f MiB)\n", cc.card_idx,
                     static_cast<double>(n_slots * slot_bytes) / k_mib);
        xc = exp_cache{};
        return true;
    }
    cc.dev_allocs.push_back(slots);
    void *       h      = nullptr;
    const size_t tab_n  = n_tabs * static_cast<size_t>(n);
    const size_t h_size = tab_n * sizeof(uint64_t) + static_cast<size_t>(k_max_b) * k_top_k_max * sizeof(int32_t);
    if (!cuda_ok(cudaHostAlloc(&h, h_size, cudaHostAllocPortable), "pinned expert cache tables", err)) {
        return false;
    }
    cc.host_allocs.push_back(h);
    auto * tabs = static_cast<uint64_t *>(h);
    xc.h_sel    = reinterpret_cast<int32_t *>(tabs + tab_n);
    size_t ti   = 0;
    for (exp_cache_layer & xl : xc.layers) {
        for (exp_cache_tensor & t : xl.t) {
            t.htab = tabs + ti * static_cast<size_t>(n);
            std::copy(t.mapped.begin(), t.mapped.end(), t.htab);
            ++ti;
        }
    }
    xc.n_slots    = static_cast<int32_t>(n_slots);
    xc.slot_bytes = slot_bytes;
    xc.slots      = static_cast<uint8_t *>(slots);
    const size_t ns = static_cast<size_t>(n_slots);
    xc.prev.resize(ns);
    xc.next.resize(ns);
    xc.key_layer.assign(ns, -1);
    xc.key_e.assign(ns, -1);
    xc.stamp.assign(ns, 0);
    for (int32_t s = 0; s < xc.n_slots; ++s) {
        xc.prev[static_cast<size_t>(s)] = s - 1;
        xc.next[static_cast<size_t>(s)] = s + 1 < xc.n_slots ? s + 1 : -1;
    }
    xc.head = 0;
    xc.tail = xc.n_slots - 1;
    xc.seen.assign(static_cast<size_t>(n), 0);
    return true;
}

} // namespace

void free_card(card_ctx & c) {
    (void) cudaSetDevice(c.device);
    if (c.stream != nullptr) {
        (void) cudaStreamSynchronize(static_cast<cudaStream_t>(c.stream));
    }
    for (auto & g : c.graph_target) {
        if (g != nullptr) {
            (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g));
            g = nullptr;
        }
    }
    if (c.blas != nullptr) {
        cublasDestroy(static_cast<cublasHandle_t>(c.blas));
        c.blas = nullptr;
    }
    if (c.ev_done != nullptr) {
        (void) cudaEventDestroy(static_cast<cudaEvent_t>(c.ev_done));
        c.ev_done = nullptr;
    }
    if (c.stream != nullptr) {
        (void) cudaStreamDestroy(static_cast<cudaStream_t>(c.stream));
        c.stream = nullptr;
    }
    for (void * p : c.dev_allocs) {
        (void) cudaFree(p);
    }
    c.dev_allocs.clear();
    for (void * p : c.host_allocs) {
        (void) cudaFreeHost(p);
    }
    c.host_allocs.clear();
    c.xcache = exp_cache{};
    c.k_cache.clear();
    c.v_cache.clear();
    c.layers.clear();
}

bool load_weights(const std::string & model_path, int32_t n_cards, const int32_t * devices, const load_options & opt,
                  hparams & hp, std::vector<card_ctx> & cards, load_result & lr, std::string & err) {
    gguf_file gf;
    if (!gf.open(model_path, err)) {
        return false;
    }
    hp      = hparams{};
    hp.arch = gf.arch;
    if (hp.arch != "inkling2" && hp.arch != "inkling2_loop") {
        err = "inkling2: unsupported architecture " + hp.arch;
        return false;
    }
    hp.loop        = hp.arch == "inkling2_loop";
    hp.n_layer     = gf.ni({"block_count"}, 0);
    hp.n_embd      = gf.ni({"embedding_length"}, 0);
    hp.n_ctx_train = gf.ni({"context_length"}, 0);
    hp.hd          = gf.ni({"attention.key_length"}, 128);
    hp.n_expert    = gf.ni({"expert_count"}, 0);
    hp.n_expert_used = gf.ni({"expert_used_count"}, 0);
    hp.n_ff_exp    = gf.ni({"expert_feed_forward_length"}, 0);
    hp.rms_eps     = gf.nf({"attention.layer_norm_rms_epsilon"}, 1e-6f);
    hp.qk_clip     = gf.nf({"attention.qk_clip", "qk_clip_threshold"}, 0.0f);
    hp.rel_clip    = gf.nf({"attention.relative_clip", "rel_clip_threshold"}, 0.0f);
    hp.n_rel       = gf.ni({"attention.relative_length", "d_rel"}, 0);
    hp.rel_extent  = gf.ni({"attention.relative_extent", "rel_extent"}, 0);
    hp.n_swa       = gf.ni({"attention.sliding_window"}, 0);
    hp.log_floor   = gf.nf({"attention.log_scale_floor", "log_scaling_n_floor"}, 0.0f);
    hp.log_alpha   = gf.nf({"attention.log_scale_alpha", "log_scaling_alpha"}, 0.0f);
    hp.n_conv      = gf.ni({"shortconv.l_cache", "shortconv_kernel"}, 0);
    hp.block_size  = gf.ni({"attn_res.block_size"}, 0);
    hp.situ_beta   = gf.nf({"activation.situ_beta", "mlp_gate_softcap"}, 0.0f);
    hp.situ_lb     = gf.nf({"activation.situ_linear_beta", "mlp_up_softcap"}, 0.0f);
    hp.w_scale     = gf.nf({"expert_weights_scale"}, 0.0f);
    hp.softcap     = gf.nf({"final_logit_softcapping"}, 0.0f);
    hp.value_norm  = gf.flag({"value_norm"}, true);
    hp.norm_values = gf.flag({"attn_res_normalize_values"}, true);
    hp.n_vocab     = gf.ni({"vocab_size"}, 0);
    hp.n_vocab_out = gf.ni({"vocab_size_unpadded", "unpadded_vocab_size"}, hp.n_vocab);
    const int32_t rel_extent_swa = gf.ni({"rel_extent_swa"}, hp.n_swa);

    const tensor_loc * t_embd = gf.get_any({"token_embd.weight"});
    if (hp.n_vocab <= 0 && t_embd != nullptr) {
        hp.n_vocab = static_cast<int32_t>(t_embd->info.ne[1]);
    }
    if (hp.n_layer <= 0 || hp.n_layer > k_max_layers || hp.n_embd <= 0 || hp.n_embd > k_max_embd ||
        hp.n_embd % 128 != 0 || hp.n_expert <= 0 || hp.n_expert > 1024 || hp.n_expert_used <= 0 ||
        hp.n_expert_used > k_top_k_max || hp.n_ff_exp <= 0 || hp.n_rel <= 0 || hp.n_rel > k_max_rel ||
        hp.rel_extent <= 0 || hp.n_swa <= 0 || hp.n_conv < 2 || hp.n_conv > k_max_conv || hp.block_size <= 0 ||
        hp.qk_clip <= 0.0f || hp.rel_clip <= 0.0f || hp.situ_beta <= 0.0f || hp.log_floor <= 0.0f ||
        (hp.hd != 64 && hp.hd != 128) || hp.n_vocab <= 0 || hp.n_vocab_out <= 0 ||
        hp.n_vocab_out > hp.n_vocab) {
        err = "inkling2: invalid or unsupported dimensions";
        return false;
    }
    if (!gf.layer_ints("attention.head_count", hp.n_layer, hp.n_head, err) ||
        !gf.layer_ints("attention.head_count_kv", hp.n_layer, hp.n_head_kv, err)) {
        return false;
    }
    {
        std::vector<bool> pat;
        if (!fnfl_gguf_read_bools(gf.paths[0], hp.arch + ".attention.sliding_window_pattern", pat) ||
            static_cast<int32_t>(pat.size()) != hp.n_layer) {
            err = "inkling2: missing or bad attention.sliding_window_pattern";
            return false;
        }
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            hp.is_swa[il] = pat[static_cast<size_t>(il)];
        }
    }
    for (int32_t il = 0; il < hp.n_layer; ++il) {
        if (hp.n_head_kv[il] <= 0 || hp.n_head[il] % hp.n_head_kv[il] != 0 || hp.n_head_kv[il] != hp.n_head_kv[0] ||
            hp.n_head[il] != hp.n_head[0] || hp.n_head_kv[il] % n_cards != 0) {
            err = "inkling2: the head counts must be uniform and split over the cards";
            return false;
        }
    }
    if (hp.loop) {
        hp.loop_start = gf.ni({"loop.start"}, 0);
        hp.loop_end   = gf.ni({"loop.end"}, 0);
        hp.loop_count = gf.ni({"loop.count"}, 0);
        hp.gate_rank  = gf.ni({"loop.gate_rank"}, 0);
        if (gf.flag({"loop.varying"}, false)) {
            err = "inkling2: varying loops are not supported";
            return false;
        }
        if (hp.loop_count < 2 || hp.gate_rank <= 0 || hp.gate_rank % 32 != 0 || hp.loop_start <= 0 ||
            hp.loop_start >= hp.loop_end || hp.loop_end > hp.n_layer || hp.loop_start % hp.block_size != 0 ||
            hp.loop_end % hp.block_size != 0 || hp.n_slot() > 4 * k_max_layers) {
            err = "inkling2: invalid loop core";
            return false;
        }
    }

    std::vector<std::string> lora_merged_names;
    if (opt.lora_adapters != nullptr && !opt.lora_adapters->empty()) {
        timespec lora_ts0{};
        clock_gettime(CLOCK_MONOTONIC, &lora_ts0);
        fnfl_lora_set loras;
        if (!loras.open(*opt.lora_adapters, hp.arch, err)) {
            return false;
        }
        for (const std::string & tname : loras.target_names()) {
            if (gf.tmap.find(tname) == gf.tmap.end()) {
                err = "inkling2: LoRA adapter targets missing tensor '" + tname + "'";
                return false;
            }
        }
        int32_t n_promoted = 0;
        size_t  n_merged   = 0;
        for (auto & kv : gf.tmap) {
            tensor_loc & tl = kv.second;
            if (!loras.has_target(kv.first)) {
                continue;
            }
            if (tl.scale != nullptr) {
                err = "inkling2: LoRA target '" + kv.first +
                      "' has an external weight scale tensor (.scale), which is not supported for load-time merge";
                return false;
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
            gf.lora_owned.push_back(std::move(buf));
            lora_merged_names.push_back(kv.first);
            ++n_merged;
        }
        if (!loras.verify_all_consumed(err)) {
            return false;
        }
        timespec lora_ts1{};
        clock_gettime(CLOCK_MONOTONIC, &lora_ts1);
        const double sec = (lora_ts1.tv_sec - lora_ts0.tv_sec) + (lora_ts1.tv_nsec - lora_ts0.tv_nsec) * 1e-9;
        std::fprintf(stderr, "FNFL inkling2: LoRA merged %zu tensor(s) in %.2f s%s (%s)\n", n_merged, sec,
                     n_promoted > 0 ? " (promoted imatrix-required tensors to Q8_0)" : "", loras.summary().c_str());
        std::fflush(stderr);
    }

    const int32_t D     = hp.n_embd;
    const int32_t hd    = hp.hd;
    const int32_t nq_c  = hp.n_head[0] / n_cards;
    const int32_t nkv_c = hp.n_head_kv[0] / n_cards;
    const int32_t L     = hp.n_conv;
    const int32_t E     = hp.n_expert;
    const int32_t top_k = hp.n_expert_used;
    const int32_t n_ff  = hp.n_ff_exp;
    const int32_t mr    = k_prefill_chunk;
    const int32_t n_slot = hp.n_slot();
    const int32_t rank  = hp.gate_rank;
    if (E % n_cards != 0 || (E / n_cards) > 1024 || n_ff % 32 != 0) {
        err = "inkling2: the experts do not split over the cards";
        return false;
    }

    // block pushes in the visit order (the engine's schedule allocates one buffer each)
    int32_t n_push = 0;
    {
        auto pushes = [&](int32_t a, int32_t b) {
            for (int32_t ip = a; ip < b; ++ip) {
                n_push += ip % hp.block_size == 0 ? 1 : 0;
            }
        };
        if (hp.loop) {
            pushes(0, hp.loop_start);
            for (int32_t p = 0; p < hp.loop_count; ++p) {
                pushes(hp.loop_start, hp.loop_end);
            }
            pushes(hp.loop_end, hp.n_layer);
        } else {
            pushes(0, hp.n_layer);
        }
    }
    if (n_push + 1 > k_max_states) {
        err = "inkling2: too many residual blocks";
        return false;
    }

    int32_t extent_max = 0;
    cards.assign(static_cast<size_t>(n_cards), card_ctx{});
    lr.total_params = gf.params;
    lr.file_bytes   = gf.bytes;

    std::vector<uint8_t> grids_host(k_grid_bytes);
    if (!kern::build_grids(grids_host.data())) {
        err = "inkling2: the IQ1_S grid table is corrupt";
        return false;
    }

    // PR #32187 GGUFs name shortconv weights shortconv_* and pre-fold residual + 1/sqrt(k) scale into them.
    const bool  legacy_conv = gf.blk(0, {"attn_k_conv"}) == nullptr && gf.blk(0, {"shortconv_k"}) != nullptr;
    const float dyn_scale   = legacy_conv ? std::sqrt(static_cast<float>(2 * L + 1)) : 1.0f;

    // ---- plan each card ----
    std::vector<slab_builder>          sbs(static_cast<size_t>(n_cards));
    std::vector<std::vector<exp_plan>> eplans(static_cast<size_t>(n_cards));
    for (int32_t c = 0; c < n_cards; ++c) {
        card_ctx &     cc = cards[static_cast<size_t>(c)];
        slab_builder & sb = sbs[static_cast<size_t>(c)];
        cc.device   = devices[c];
        cc.card_idx = c;
        cc.n_cards  = n_cards;
        cc.layers.assign(static_cast<size_t>(hp.n_layer), layer_weights{});
        cc.exp_n   = E / n_cards;
        cc.exp_off = c * cc.exp_n;
        // vocab rows: split at a multiple of 256
        const int32_t half = n_cards == 2 ? ((hp.n_vocab / 2 + 255) / 256) * 256 : hp.n_vocab;
        cc.vocab_off       = c == 0 ? 0 : half;
        cc.vocab_n         = c == 0 ? std::min(half, hp.n_vocab) : hp.n_vocab - half;

        // token_embd is a lookup (ggml_get_rows: no weight scale)
        if (!add_rows(sb, t_embd, cc.vocab_off, cc.vocab_n, cc.tok_embd, err, "token_embd", false) ||
            !add_rows(sb, gf.get_any({"output.weight"}), cc.vocab_off, cc.vocab_n, cc.lm_head, err, "output") ||
            !add_vec(sb, gf.get_any({"token_embd_norm.weight"}), 0, D, cc.tok_norm, err, "token_embd_norm") ||
            !add_vec(sb, gf.get_any({"output_norm.weight"}), 0, D, cc.output_norm, err, "output_norm") ||
            !add_vec(sb, gf.get_any({"output_res_query.weight", "output_res_score.weight"}), 0, D, cc.output_res_q,
                     err, "output_res_query")) {
            return false;
        }
        if (cc.tok_embd.cols != D || cc.lm_head.cols != D) {
            err = "inkling2: token_embd / output width differs from the embedding";
            return false;
        }

        const int32_t h0 = c * nq_c, kv0 = c * nkv_c;
        for (int32_t il = 0; il < hp.n_layer; ++il) {
            layer_weights & lw = cc.layers[static_cast<size_t>(il)];
            lw.is_swa          = hp.is_swa[il];
            lw.n_q             = nq_c;
            lw.n_kv            = nkv_c;
            const std::string w = "layer " + std::to_string(il);
            auto T = [&](std::initializer_list<const char *> n, const char * sfx = "weight") { return gf.blk(il, n, sfx); };
            // a helper's error without the layer (a missing tensor, say) gets "layer N: " after "inkling2: "
            auto layer_fail = [&]() {
                static const std::string k_pre = "inkling2: ";
                if (err.compare(0, k_pre.size(), k_pre) == 0 && err.compare(k_pre.size(), w.size() + 1, w + ":") != 0) {
                    err.insert(k_pre.size(), w + ": ");
                }
                return false;
            };

            if (lw.is_swa) {
                if (!add_vec(sb, T({"attn_norm"}), 0, D, lw.attn_norm, err, "attn_norm")) {
                    return layer_fail();
                }
            } else {
                if (!add_vec(sb, T({"attn_q_inp_norm", "attn_q_in_norm"}), 0, D, lw.q_in_norm, err, "attn_q_inp_norm") ||
                    !add_vec(sb, T({"attn_k_inp_norm", "attn_k_in_norm"}), 0, D, lw.k_in_norm, err, "attn_k_inp_norm") ||
                    !add_vec(sb, T({"attn_v_inp_norm", "attn_v_in_norm"}), 0, D, lw.v_in_norm, err, "attn_v_inp_norm") ||
                    !add_scaled_rows(sb, T({"attn_k_conv_proj", "shortconv_k_dyn"}), kv0 * L, nkv_c * L, dyn_scale,
                                     lw.k_dyn, err, "attn_k_conv_proj") ||
                    !add_scaled_rows(sb, T({"attn_v_conv_proj", "shortconv_v_dyn"}), kv0 * L, nkv_c * L, dyn_scale,
                                     lw.v_dyn, err, "attn_v_conv_proj")) {
                    return layer_fail();
                }
            }
            if (!add_rows(sb, T({"attn_q"}), h0 * hd, nq_c * hd, lw.wq, err, "attn_q") ||
                !add_rows(sb, T({"attn_k"}), kv0 * hd, nkv_c * hd, lw.wk, err, "attn_k") ||
                !add_rows(sb, T({"attn_v"}), kv0 * hd, nkv_c * hd, lw.wv, err, "attn_v") ||
                !add_rows(sb, T({"attn_gate"}), h0 * hd, nq_c * hd, lw.wgate, err, "attn_gate") ||
                !add_rows(sb, T({"attn_rel", "attn_r"}), h0 * hp.n_rel, nq_c * hp.n_rel, lw.wrel, err, "attn_rel") ||
                !add_rows(sb, T({"attn_sink_proj"}), h0, nq_c, lw.wsink, err, "attn_sink_proj") ||
                !add_cols(sb, T({"attn_output"}), h0 * hd, nq_c * hd, lw.wo, err, "attn_output") ||
                !add_vec(sb, T({"attn_q_clip"}), static_cast<int64_t>(h0) * hd, nq_c * hd, lw.q_clip, err,
                         "attn_q_clip") ||
                !add_vec(sb, T({"attn_rel_clip", "attn_r_clip"}), static_cast<int64_t>(h0) * hp.n_rel,
                         nq_c * hp.n_rel, lw.rel_clip, err, "attn_rel_clip") ||
                !add_conv_vec(sb, T({"attn_k_conv", "shortconv_k"}), static_cast<int64_t>(kv0) * hd, nkv_c * hd, L,
                              !lw.is_swa, legacy_conv, lw.k_conv, err, "attn_k_conv") ||
                !add_conv_vec(sb, T({"attn_v_conv", "shortconv_v"}), static_cast<int64_t>(kv0) * hd, nkv_c * hd, L,
                              !lw.is_swa, legacy_conv, lw.v_conv, err, "attn_v_conv") ||
                !add_conv_vec(sb, T({"attn_post_conv", "shortconv_attn"}), 0, D, L, false, legacy_conv, lw.post_conv,
                              err, "attn_post_conv") ||
                !add_conv_vec(sb, T({"ffn_post_conv", "shortconv_mlp"}), 0, D, L, false, legacy_conv, lw.ffn_conv, err,
                              "ffn_post_conv") ||
                !add_vec(sb, T({"ffn_res_query", "ffn_res_score"}), 0, D, lw.ffn_res_q, err, "ffn_res_query") ||
                !add_vec(sb, T({"ffn_norm"}), 0, D, lw.ffn_norm, err, "ffn_norm") ||
                !add_rows(sb, T({"ffn_gate_inp"}), 0, E, lw.gate_inp, err, "ffn_gate_inp")) {
                return layer_fail();
            }
            if (lw.wq.cols != D || lw.wo.rows != D || lw.wsink.cols != D || lw.gate_inp.cols != D) {
                err = "inkling2: " + w + ": attention / router shapes differ from the model's";
                return layer_fail();
            }
            if (const tensor_loc * pb = T({"exp_probs_b"}, "bias")) {
                if (!add_vec(sb, pb, 0, E, lw.exp_probs_b, err, "exp_probs_b")) {
                    return layer_fail();
                }
            }
            if (il > 0) {
                const tensor_loc * rq = T({"attn_res_query", "attn_res_score"});
                lw.attn_res_nq        = lw.is_swa ? 1 : 3;
                if (rq == nullptr || rq->info.ne[0] * rq->info.ne[1] < static_cast<int64_t>(D) * lw.attn_res_nq) {
                    err = "inkling2: " + w + ": missing or short attn_res_query";
                    return layer_fail();
                }
                if (!add_vec(sb, rq, 0, static_cast<int64_t>(D) * lw.attn_res_nq, lw.attn_res_q, err,
                             "attn_res_query")) {
                    return layer_fail();
                }
            }
            // the relative-bias table [(extent + 1) * n_rel], row d at d * n_rel, the padded row extent zero
            {
                const tensor_loc * rb = T({"attn_rel_bias"});
                bool               tr = false;
                if (rb == nullptr) {
                    rb = T({"attn_rel_proj"});
                    tr = true;
                }
                if (rb == nullptr) {
                    err = "inkling2: " + w + ": missing attn_rel_bias";
                    return layer_fail();
                }
                // detect the layout by shape: [n_rel, extent] (upstream) or [extent, n_rel] (transposed)
                if (rb->info.ne[0] == hp.n_rel && rb->info.ne[1] != hp.n_rel) {
                    tr = false;
                } else if (rb->info.ne[1] == hp.n_rel) {
                    tr = true;
                }
                const int32_t ext = static_cast<int32_t>(tr ? rb->info.ne[0] : rb->info.ne[1]);
                const int32_t want = lw.is_swa ? (hp.loop ? hp.n_swa : rel_extent_swa) : hp.rel_extent;
                if (ext <= 0 || ext != want) {
                    err = "inkling2: " + w + ": attn_rel_bias extent " + std::to_string(ext) + " != " +
                          std::to_string(want);
                    return layer_fail();
                }
                std::vector<float> src;
                if (!f32_elems(*rb, 0, static_cast<int64_t>(ext) * hp.n_rel, src)) {
                    err = "inkling2: " + w + ": attn_rel_bias is not F32 / F16 / BF16 (" + tensor_desc(*rb) + ")";
                    return layer_fail();
                }
                std::vector<uint8_t> buf(static_cast<size_t>(ext + 1) * hp.n_rel * 4, 0);
                float *              dst = reinterpret_cast<float *>(buf.data());
                for (int32_t d = 0; d < ext; ++d) {
                    for (int32_t r = 0; r < hp.n_rel; ++r) {
                        dst[d * hp.n_rel + r] = tr ? src[static_cast<size_t>(r) * ext + d]
                                                   : src[static_cast<size_t>(d) * hp.n_rel + r];
                    }
                }
                lw.extent  = ext;
                extent_max = std::max(extent_max, ext);
                sb.bind_f(lw.rel_table, sb.add_staged(std::move(buf)));
            }
            // experts
            const tensor_loc * gu = T({"ffn_gate_up_exps"});
            const tensor_loc * ge = T({"ffn_gate_exps"});
            const tensor_loc * ue = T({"ffn_up_exps"});
            const tensor_loc * de = T({"ffn_down_exps"});
            auto plan_exp = [&](const tensor_loc * t, exp_mat & m, int32_t rows, int32_t cols, const char * what) {
                if (!fmt_ok(t)) {
                    err = "inkling2: " + w + ": " + fmt_problem(t, what);
                    return layer_fail();
                }
                if (t->info.ne[0] != cols || t->info.ne[1] != rows || t->info.ne[2] != E) {
                    err = "inkling2: " + w + ": " + what + " has the wrong shape (" + tensor_desc(*t) +
                          "), expected ne=[" + std::to_string(cols) + ", " + std::to_string(rows) + ", " +
                          std::to_string(E) + "]";
                    return layer_fail();
                }
                t->used     = true;
                m.fmt       = t->fmt;
                m.rows      = rows;
                m.cols      = cols;
                m.row_bytes = qfmt_row_bytes(t->fmt, cols);
                m.ebytes    = static_cast<int64_t>(rows) * m.row_bytes;
                m.e0        = cc.exp_off;
                eplans[static_cast<size_t>(c)].push_back({t, &m, m.ebytes, il});
                // the .scale (ggml_mul_mat_id_ext): scalar, one an expert, or one an output row and expert; kept as
                // [E][scale_rows] on the card and on the host (the CPU path)
                const tensor_loc * sc = t->scale;
                if (sc == nullptr) {
                    if (t->fmt == qfmt::nvfp4) {
                        err = "inkling2: " + w + ": NVFP4 " + what + " has no .scale tensor (" + tensor_desc(*t) + ")";
                        return layer_fail();
                    }
                    return true;
                }
                const int64_t nel = tensor_nel(*sc);
                int32_t       srows = 0;
                if (sc->fmt == qfmt::f32 && nel == 1) {
                    srows = 1;
                } else if (sc->fmt == qfmt::f32 && nel == E && sc->info.ne[0] == E) {
                    srows = 1;
                } else if (sc->fmt == qfmt::f32 && sc->info.ne[0] == rows && sc->info.ne[1] == E && nel == int64_t(rows) * E) {
                    srows = rows;
                } else {
                    err = "inkling2: " + w + ": the .scale of " + what + " is not F32 scalar, per expert or per row (" +
                          tensor_desc(*sc) + ")";
                    return layer_fail();
                }
                std::vector<float> hs(static_cast<size_t>(E) * srows);
                if (nel == 1) {
                    float v;
                    std::memcpy(&v, sc->base, 4);
                    std::fill(hs.begin(), hs.end(), v);
                } else {
                    std::memcpy(hs.data(), sc->base, hs.size() * 4);
                }
                std::vector<uint8_t> buf(hs.size() * 4);
                std::memcpy(buf.data(), hs.data(), buf.size());
                m.scale_rows = srows;
                sb.bind_f(m.scale, sb.add_staged(std::move(buf)));
                cc.host_scales.push_back(std::move(hs));
                m.scale_h = cc.host_scales.back().data();
                return true;
            };
            if (gu != nullptr) {
                lw.gu_fused = true;
                if (!plan_exp(gu, lw.gate, 2 * n_ff, D, "ffn_gate_up_exps")) {
                    return layer_fail();
                }
                lw.gate.rows = n_ff;
            } else {
                if (!plan_exp(ge, lw.gate, n_ff, D, "ffn_gate_exps") || !plan_exp(ue, lw.up, n_ff, D, "ffn_up_exps")) {
                    return layer_fail();
                }
            }
            if (!plan_exp(de, lw.down, D, n_ff, "ffn_down_exps")) {
                return layer_fail();
            }
            // loop controllers
            if (hp.loop && il >= hp.loop_start && il < hp.loop_end) {
                lw.has_ctrl = true;
                if (!add_vec(sb, T({"loop_msg_query"}), 0, static_cast<int64_t>(D) * k_ctrl, lw.msg_query, err,
                             "loop_msg_query")) {
                    return layer_fail();
                }
                static const char * names[k_ctrl] = {"q", "k", "v", "ffn"};
                for (int32_t j = 0; j < k_ctrl; ++j) {
                    const std::string dn = std::string("loop_") + names[j] + "_ctrl_down";
                    const std::string gn = std::string("loop_") + names[j] + "_ctrl_gain";
                    const std::string fn = std::string("loop_") + names[j] + "_ctrl_forget";
                    if (!add_rows(sb, T({dn.c_str()}), 0, rank, lw.ctrl[j].down, err, "loop ctrl_down") ||
                        !add_rows(sb, T({gn.c_str()}), 0, D, lw.ctrl[j].gain, err, "loop ctrl_gain") ||
                        !add_rows(sb, T({fn.c_str()}), 0, D, lw.ctrl[j].forget, err, "loop ctrl_forget")) {
                        return layer_fail();
                    }
                    if (lw.ctrl[j].down.cols != 2 * D || lw.ctrl[j].gain.cols != rank ||
                        lw.ctrl[j].forget.cols != rank) {
                        err = "inkling2: " + w + ": loop controller shapes";
                        return layer_fail();
                    }
                }
            }
        }
    }

    // ---- memory plan: activations, caches, then the experts (device first, the rest in pinned host memory) ----
    const int64_t conv_ch    = 2LL * nkv_c * hd + 2LL * D;
    const int32_t part_split = std::max(k_attn_splits_glob, k_attn_splits_pf);
    const int64_t part_f =
        std::max(kern::attn_part_floats(k_max_b, nq_c, hd, k_attn_splits_glob), kern::attn_part_floats(mr, nq_c, hd, k_attn_splits_pf));
    (void) part_split;
    const int32_t max_tiles = std::max(mr * top_k / k_moe_tb + E / n_cards, k_max_b * top_k);
    size_t        w_f16_elems = 0;
    int32_t       max_k       = 2 * D;
    for (const auto & lw : cards[0].layers) {
        for (const qmat * m : {&lw.wq, &lw.wk, &lw.wv, &lw.wgate, &lw.wrel, &lw.wsink, &lw.wo, &lw.k_dyn, &lw.v_dyn,
                               &lw.gate_inp, &lw.ctrl[0].down, &lw.ctrl[0].gain}) {
            w_f16_elems = std::max(w_f16_elems, static_cast<size_t>(m->rows) * static_cast<size_t>(m->cols));
            max_k       = std::max(max_k, m->cols);
        }
    }
    const int64_t mD   = static_cast<int64_t>(mr) * D;
    int64_t       actf = 0; // floats
    actf += mD * (8 + n_push + 4 + 3 + 3 + 2 + 2);           // x ffn_in prelude bank_out h_out part conv_out fnorm, blk,
                                                            // msg, mixo, ninp, g2, cgain cforget
    actf += static_cast<int64_t>(mr) * std::max(rank, 1);    // cdown
    actf += static_cast<int64_t>(mr) * nq_c * hd * 3;        // q gte attn_o
    actf += static_cast<int64_t>(mr) * nq_c * (hp.n_rel + 1); // r snk
    actf += static_cast<int64_t>(mr) * nkv_c * hd * 4;       // k_pre v_pre k_post v_post
    actf += static_cast<int64_t>(mr) * nkv_c * L * 2;        // kd vd
    actf += static_cast<int64_t>(mr) * nq_c * (extent_max + 1); // bias
    actf += part_f;
    actf += static_cast<int64_t>(mr) * E + 2LL * mr * top_k; // rlogits sel
    actf += static_cast<int64_t>(mr) * top_k * (2LL * n_ff + D); // moe_h h2 y
    actf += static_cast<int64_t>(k_max_b) * cards[0].vocab_n;  // logits
    const size_t act_bytes = static_cast<size_t>(actf) * 4 + w_f16_elems * 2 + static_cast<size_t>(mr) * max_k * 2 +
                             static_cast<size_t>(max_tiles) * (2 + k_moe_tb) * 4 + 64 * k_mib /* blas, misc */;
    const size_t conv_bytes = static_cast<size_t>(n_slot) * conv_ch * (L - 1) * 4 *
                              (1 + static_cast<size_t>(std::max(0, opt.n_ckpt))) +
                              static_cast<size_t>(n_slot) * k_max_b * conv_ch * 4;
    // KV bytes a token per card (full slots) and the SWA rings
    int32_t n_full_slots = 0, n_swa_slots = 0;
    for (int32_t s = 0; s < n_slot; ++s) {
        (hp.is_swa[hp.slot_phys(s)] ? n_swa_slots : n_full_slots) += 1;
    }
    const size_t kv_tok = 2ull * nkv_c * hd * 2;
    lr.swa_cells        = hp.n_swa + mr;

    size_t min_free = SIZE_MAX;
    std::vector<size_t> free_c(static_cast<size_t>(n_cards), 0);
    std::vector<size_t> expert_bytes(static_cast<size_t>(n_cards), 0);
    for (int32_t c = 0; c < n_cards; ++c) {
        size_t fr = 0, tot = 0;
        if (!cuda_ok(cudaSetDevice(devices[c]), "cudaSetDevice", err) ||
            !cuda_ok(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo", err)) {
            return false;
        }
        if (opt.device_cap_mib > 0) {
            const size_t used = tot - fr;
            const size_t cap  = static_cast<size_t>(opt.device_cap_mib) * k_mib;
            fr                = cap > used ? std::min(fr, cap - used) : 0;
        }
        const int32_t reserve_c = opt.reserve_mib + (c == 0 ? std::max(0, opt.draft_reserve_mib) : 0);
        const size_t  fixed     = sbs[static_cast<size_t>(c)].cursor + act_bytes + conv_bytes + k_grid_bytes +
                                  static_cast<size_t>(reserve_c) * k_mib +
                                  static_cast<size_t>(n_swa_slots) * lr.swa_cells * kv_tok;
        free_c[static_cast<size_t>(c)] = fr > fixed ? fr - fixed : 0;
        min_free = std::min(min_free, free_c[static_cast<size_t>(c)]);
        for (const auto & ep : eplans[static_cast<size_t>(c)]) {
            expert_bytes[static_cast<size_t>(c)] += static_cast<size_t>(ep.ebytes) * (E / n_cards);
        }
    }
    const int32_t train    = hp.n_ctx_train > 0 ? hp.n_ctx_train : 131072;
    int32_t       n_ctx    = opt.n_ctx;
    const size_t  full_tok = static_cast<size_t>(std::max(1, n_full_slots)) * kv_tok;
    if (n_ctx <= 0) {
        bool   experts_fit = !opt.experts_host;
        size_t room_min    = SIZE_MAX;
        for (int32_t c = 0; c < n_cards; ++c) {
            const size_t fc = free_c[static_cast<size_t>(c)];
            const size_t ec = expert_bytes[static_cast<size_t>(c)];
            if (ec + 4096ull * full_tok > fc) {
                experts_fit = false;
                break;
            }
            room_min = std::min(room_min, (fc - ec) / full_tok);
        }
        if (experts_fit) {
            n_ctx = static_cast<int32_t>(std::min<size_t>({room_min, static_cast<size_t>(train), 262144}));
        } else {
            n_ctx = std::min(train, 32768);
        }
        n_ctx = std::max(4096, (n_ctx / 256) * 256);
    }
    n_ctx = std::max(n_ctx, 256);
    if (static_cast<size_t>(n_ctx) * full_tok > min_free) {
        err = "inkling2: the context (" + std::to_string(n_ctx) + ") does not fit the cards' memory";
        return false;
    }
    lr.n_ctx = n_ctx;
    const size_t        kv_full = static_cast<size_t>(n_ctx) * full_tok;
    std::vector<size_t> avail_c(static_cast<size_t>(n_cards), 0);
    std::vector<size_t> exp_budget_c(static_cast<size_t>(n_cards), 0);
    std::vector<size_t> cache_bytes_c(static_cast<size_t>(n_cards), 0);
    bool                any_overflow = false;
    for (int32_t c = 0; c < n_cards; ++c) {
        const size_t ci  = static_cast<size_t>(c);
        avail_c[ci]      = free_c[ci] - kv_full;
        exp_budget_c[ci] = opt.experts_host ? 0 : avail_c[ci];
        if (expert_bytes[ci] > exp_budget_c[ci]) {
            any_overflow = true;
        }
    }
    // the CPU host-expert path: on, off, or auto (on when some card's experts overflow its budget); it places each
    // layer's experts whole (all on the card or all in host memory), the mapped path tensor by tensor
    const bool cpu_exp = opt.cpu_experts > 0 || (opt.cpu_experts < 0 && any_overflow);
    // the LRU device cache of host experts (mapped path only): sized per card so a card that fits stays 100% resident
    // and small spills do not evict a full 2 GiB of static VRAM layers. Auto: k_exp_cache_auto_mib, capped at half the
    // expert budget and at least 256 MiB / the card's overflow; an explicit size: at most the whole budget.
    for (int32_t c = 0; c < n_cards; ++c) {
        const size_t ci       = static_cast<size_t>(c);
        const size_t overflow = expert_bytes[ci] > exp_budget_c[ci] ? expert_bytes[ci] - exp_budget_c[ci] : 0;
        if (!cpu_exp && opt.exp_cache_mib != 0 && overflow > 0) {
            const bool   autosz = opt.exp_cache_mib < 0;
            const size_t want   = static_cast<size_t>(autosz ? k_exp_cache_auto_mib : opt.exp_cache_mib) * k_mib;
            if (opt.experts_host) {
                cache_bytes_c[ci] = autosz ? 0 : std::min(want, avail_c[ci]); // the all-host test mode: only an explicit size
            } else if (autosz) {
                const size_t cap = std::max<size_t>(256ull * k_mib, overflow);
                cache_bytes_c[ci] = std::min({want, exp_budget_c[ci] / 2, cap});
                exp_budget_c[ci] -= cache_bytes_c[ci];
            } else {
                cache_bytes_c[ci] = std::min(want, exp_budget_c[ci]);
                exp_budget_c[ci] -= cache_bytes_c[ci];
            }
        }
    }

    if (!lora_merged_names.empty()) {
        for (const std::string & tname : lora_merged_names) {
            if (!gf.tmap[tname].used) {
                err = "inkling2: LoRA target '" + tname + "' exists in GGUF but is not loaded by this engine";
                return false;
            }
        }
    }

    // ---- allocate and upload each card ----
    for (int32_t c = 0; c < n_cards; ++c) {
        card_ctx &     cc = cards[static_cast<size_t>(c)];
        slab_builder & sb = sbs[static_cast<size_t>(c)];
        if (!cuda_ok(cudaSetDevice(cc.device), "cudaSetDevice", err)) {
            return false;
        }
        if (!cuda_ok(cudaStreamCreateWithFlags(reinterpret_cast<cudaStream_t *>(&cc.stream), cudaStreamNonBlocking),
                     "cudaStreamCreate", err) ||
            !cuda_ok(cudaEventCreateWithFlags(reinterpret_cast<cudaEvent_t *>(&cc.ev_done), cudaEventDisableTiming),
                     "cudaEventCreate", err)) {
            return false;
        }
        if (cublasCreate(reinterpret_cast<cublasHandle_t *>(&cc.blas)) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(static_cast<cublasHandle_t>(cc.blas), static_cast<cudaStream_t>(cc.stream)) !=
                CUBLAS_STATUS_SUCCESS) {
            err = "inkling2: cublas init failed";
            return false;
        }
#ifdef FNFL_PASCAL
        (void) cublasSetMathMode(static_cast<cublasHandle_t>(cc.blas), CUBLAS_DEFAULT_MATH);
#else
        (void) cublasSetMathMode(static_cast<cublasHandle_t>(cc.blas), CUBLAS_TENSOR_OP_MATH);
#endif
        const cudaStream_t st = static_cast<cudaStream_t>(cc.stream);
        uint8_t *          slab = nullptr;
        if (!dalloc(cc, slab, sb.cursor, "weights", err)) {
            return false;
        }
        for (const auto & op : sb.ops) {
            if (!cuda_ok(cudaMemcpyAsync(slab + op.dst, op.src, op.bytes, cudaMemcpyHostToDevice, st), "upload", err)) {
                return false;
            }
        }
        if (!cuda_ok(cudaStreamSynchronize(st), "upload", err)) {
            return false;
        }
        for (auto & b : sb.binds) {
            b(slab);
        }
        cc.weight_bytes = sb.cursor;
        sb.staged.clear();

        if (!dalloc(cc, cc.grids, k_grid_bytes, "grids", err) ||
            !cuda_ok(cudaMemcpy(cc.grids, grids_host.data(), k_grid_bytes, cudaMemcpyHostToDevice), "grids", err)) {
            return false;
        }

        // experts: each tensor's experts of this card in one device or one pinned host block
        cc.cpu_experts = cpu_exp;
        size_t      used  = 0;
        const auto & plans = eplans[static_cast<size_t>(c)];
        std::vector<host_place> hplaces; // the host-placed tensors (the expert cache's tables)
        auto place = [&](const exp_plan & ep, bool on_dev) {
            const size_t    bytes = static_cast<size_t>(ep.ebytes) * cc.exp_n;
            const uint8_t * src   = ep.t->base + static_cast<size_t>(ep.ebytes) * cc.exp_off;
            uint8_t *       base  = nullptr; // the kernels' address
            if (on_dev) {
                if (!dalloc(cc, base, bytes, "experts", err) ||
                    !cuda_ok(cudaMemcpy(base, src, bytes, cudaMemcpyHostToDevice), "upload experts", err)) {
                    return false;
                }
                cc.weight_bytes += bytes;
            } else {
                void * h = nullptr;
                if (!cuda_ok(cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable),
                             "pinned host experts", err)) {
                    return false;
                }
                cc.host_allocs.push_back(h);
                std::memcpy(h, src, bytes);
                void * dptr = nullptr;
                if (!cuda_ok(cudaHostGetDevicePointer(&dptr, h, 0), "host expert pointer", err)) {
                    return false;
                }
                base             = static_cast<uint8_t *>(dptr);
                ep.dst->host     = static_cast<const uint8_t *>(h);
                hplaces.push_back({ep.layer, ep.dst, base});
                cc.host_expert_bytes += bytes;
                cc.experts_host += 1;
            }
            ep.dst->ebytes = ep.ebytes;
            ep.dst->e0     = cc.exp_off;
            std::vector<uint64_t> tab(static_cast<size_t>(E), 0);
            for (int32_t e = 0; e < cc.exp_n; ++e) {
                tab[static_cast<size_t>(cc.exp_off + e)] =
                    reinterpret_cast<uint64_t>(base + static_cast<size_t>(ep.ebytes) * e);
            }
            uint64_t * dtab = nullptr;
            if (!dalloc(cc, dtab, tab.size(), "expert table", err) ||
                !cuda_ok(cudaMemcpy(dtab, tab.data(), tab.size() * 8, cudaMemcpyHostToDevice), "expert table", err)) {
                return false;
            }
            ep.dst->ptr = dtab;
            return true;
        };
        const size_t exp_budget  = exp_budget_c[static_cast<size_t>(c)];
        const size_t cache_bytes = cache_bytes_c[static_cast<size_t>(c)];
        for (size_t i = 0; i < plans.size();) {
            size_t j      = i + 1;
            size_t lbytes = static_cast<size_t>(plans[i].ebytes) * cc.exp_n;
            if (cpu_exp) {
                while (j < plans.size() && plans[j].layer == plans[i].layer) {
                    lbytes += static_cast<size_t>(plans[j].ebytes) * cc.exp_n;
                    ++j;
                }
            }
            const bool on_dev = used + lbytes <= exp_budget;
            if (on_dev) {
                used += lbytes;
            }
            for (size_t k = i; k < j; ++k) {
                if (!place(plans[k], on_dev)) {
                    return false;
                }
            }
            if (cpu_exp && !on_dev) {
                cc.layers[static_cast<size_t>(plans[i].layer)].exp_host = true;
                cc.layers_host += 1;
            }
            i = j;
        }
        if (cache_bytes > 0 && !hplaces.empty() && !build_exp_cache(cc, hp.n_layer, cache_bytes, hplaces, err)) {
            return false;
        }

        // caches
        const int32_t kc = nkv_c;
        cc.k_cache.assign(static_cast<size_t>(n_slot), nullptr);
        cc.v_cache.assign(static_cast<size_t>(n_slot), nullptr);
        cc.kv_cells.assign(static_cast<size_t>(n_slot), n_ctx);
        cc.kv_ring.assign(static_cast<size_t>(n_slot), false);
        for (int32_t s = 0; s < n_slot; ++s) {
            const bool    swa   = hp.is_swa[hp.slot_phys(s)];
            const int32_t cells = swa ? std::min(n_ctx, lr.swa_cells) : n_ctx;
            cc.kv_cells[static_cast<size_t>(s)] = cells;
            cc.kv_ring[static_cast<size_t>(s)]  = swa && cells < n_ctx;
            const size_t n = static_cast<size_t>(kc) * cells * hd;
            if (!dalloc(cc, cc.k_cache[static_cast<size_t>(s)], n, "k cache", err) ||
                !dalloc(cc, cc.v_cache[static_cast<size_t>(s)], n, "v cache", err)) {
                return false;
            }
        }
        cc.conv_ch = static_cast<int32_t>(conv_ch);
        cc.n_ckpt  = std::max(0, opt.n_ckpt);
        const size_t conv_n = static_cast<size_t>(n_slot) * conv_ch * (L - 1);
        if (!dalloc(cc, cc.conv_all, conv_n, "conv state", err) ||
            !dalloc(cc, cc.conv_ext, static_cast<size_t>(n_slot) * k_max_b * conv_ch, "conv ext", err) ||
            !dalloc(cc, cc.conv_ckpt, conv_n * cc.n_ckpt, "conv checkpoints", err)) {
            return false;
        }
        (void) cudaMemset(cc.conv_all, 0, conv_n * 4);

        // activations
        cc.n_blk     = n_push;
        cc.bias_ld   = extent_max + 1;
        cc.max_tiles = max_tiles;
        cc.attn_part_floats = part_f;
        cc.w_f16_elems      = w_f16_elems;
        const size_t qn = static_cast<size_t>(mr) * nq_c * hd, kn = static_cast<size_t>(mr) * nkv_c * hd;
        const size_t md = static_cast<size_t>(mD);
        bool ok = dalloc(cc, cc.x, md, "x", err) && dalloc(cc, cc.ffn_in, md, "ffn_in", err) &&
                  dalloc(cc, cc.blk, md * std::max(1, n_push), "blocks", err) &&
                  dalloc(cc, cc.prelude, md, "prelude", err) && dalloc(cc, cc.bank_out, md, "bank_out", err) &&
                  dalloc(cc, cc.msg, md * 4, "msg", err) && dalloc(cc, cc.mixo, md * 3, "mixo", err) &&
                  dalloc(cc, cc.ninp, md * 3, "ninp", err) && dalloc(cc, cc.g2, md * 2, "g2", err) &&
                  dalloc(cc, cc.cdown, static_cast<size_t>(mr) * std::max(rank, 1), "cdown", err) &&
                  dalloc(cc, cc.cgain, md, "cgain", err) && dalloc(cc, cc.cforget, md, "cforget", err) &&
                  dalloc(cc, cc.q, qn, "q", err) && dalloc(cc, cc.gte, qn, "gate", err) &&
                  dalloc(cc, cc.attn_o, qn, "attn_o", err) &&
                  dalloc(cc, cc.r, static_cast<size_t>(mr) * nq_c * hp.n_rel, "r", err) &&
                  dalloc(cc, cc.snk, static_cast<size_t>(mr) * nq_c, "sinks", err) &&
                  dalloc(cc, cc.k_pre, kn, "k_pre", err) && dalloc(cc, cc.v_pre, kn, "v_pre", err) &&
                  dalloc(cc, cc.k_post, kn, "k_post", err) && dalloc(cc, cc.v_post, kn, "v_post", err) &&
                  dalloc(cc, cc.kd, static_cast<size_t>(mr) * nkv_c * L, "kd", err) &&
                  dalloc(cc, cc.vd, static_cast<size_t>(mr) * nkv_c * L, "vd", err) &&
                  dalloc(cc, cc.bias, static_cast<size_t>(mr) * nq_c * cc.bias_ld, "bias", err) &&
                  dalloc(cc, cc.attn_part, static_cast<size_t>(part_f), "attn part", err) &&
                  dalloc(cc, cc.part, md, "part", err) && dalloc(cc, cc.conv_out, md, "conv_out", err) &&
                  dalloc(cc, cc.fnorm, md, "fnorm", err) &&
                  dalloc(cc, cc.rlogits, static_cast<size_t>(mr) * E, "router logits", err) &&
                  dalloc(cc, cc.sel_e, static_cast<size_t>(mr) * top_k, "sel_e", err) &&
                  dalloc(cc, cc.sel_w, static_cast<size_t>(mr) * top_k, "sel_w", err) &&
                  dalloc(cc, cc.tiles, static_cast<size_t>(max_tiles) * (2 + k_moe_tb), "tiles", err) &&
                  dalloc(cc, cc.tiles_n, 4, "tiles_n", err) &&
                  dalloc(cc, cc.moe_h, static_cast<size_t>(mr) * top_k * n_ff * 2, "moe_h", err) &&
                  dalloc(cc, cc.moe_y, static_cast<size_t>(mr) * top_k * D, "moe_y", err) &&
                  dalloc(cc, cc.h_out, md, "h_out", err) &&
                  dalloc(cc, cc.logits, static_cast<size_t>(k_max_b) * cc.vocab_n, "logits", err) &&
                  dalloc(cc, cc.w_f16, w_f16_elems, "w_f16", err) &&
                  dalloc(cc, cc.a_f16, static_cast<size_t>(mr) * max_k, "a_f16", err) &&
                  dalloc(cc, cc.a_scale, static_cast<size_t>(mr), "a_scale", err) &&
                  dalloc(cc, cc.d_tok_pf, static_cast<size_t>(mr), "prefill tokens", err) &&
                  dalloc(cc, cc.d_tokens, static_cast<size_t>(k_max_b), "tokens", err) &&
                  dalloc(cc, cc.d_meta, 4, "meta", err) && dalloc(cc, cc.d_argmax_id, k_max_b, "argmax", err) &&
                  dalloc(cc, cc.d_argmax_v, k_max_b, "argmax v", err) &&
                  dalloc(cc, cc.d_final_id, k_max_b, "final ids", err);
        if (!ok) {
            return false;
        }
        (void) cudaMemset(cc.d_meta, 0, 16);
        (void) cudaMemset(cc.blk, 0, md * std::max(1, n_push) * 4);
        void * hp_ = nullptr;
        if (!cuda_ok(cudaHostAlloc(&hp_, 64 * sizeof(int32_t), cudaHostAllocDefault), "pinned staging", err)) {
            return false;
        }
        cc.host_allocs.push_back(hp_);
        cc.h_tokens    = static_cast<int32_t *>(hp_);
        cc.h_meta      = cc.h_tokens + 16;
        cc.h_argmax_id = cc.h_tokens + 32;
    }

    // ---- P2P (two cards; fall back to mapped pinned host memory when GPU P2P is unavailable) ----
    if (n_cards == 2) {
        bool host_mem = false;
        const char * fx = std::getenv("FNFL_INK_HOST_AR");
        if (fx != nullptr && *fx != '\0' && std::strcmp(fx, "0") != 0) {
            host_mem = true;
            std::fprintf(stderr, "FNFL inkling2: all-reduce forced through mapped host memory (FNFL_INK_HOST_AR)\n");
        } else {
            int can01 = 0, can10 = 0;
            (void) cudaDeviceCanAccessPeer(&can01, devices[0], devices[1]);
            (void) cudaDeviceCanAccessPeer(&can10, devices[1], devices[0]);
            host_mem = !(can01 && can10);
            for (int32_t c = 0; c < 2 && !host_mem; ++c) {
                (void) cudaSetDevice(devices[c]);
                const cudaError_t pe = cudaDeviceEnablePeerAccess(devices[1 - c], 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                    std::fprintf(stderr, "FNFL inkling2: peer access failed (%s): all-reduce through host memory\n",
                                 cudaGetErrorString(pe));
                    host_mem = true;
                }
                (void) cudaGetLastError();
            }
            if (host_mem) {
                std::fprintf(stderr, "FNFL inkling2: no GPU peer access: all-reduce goes through mapped host memory\n");
            }
        }
        for (int32_t c = 0; c < 2; ++c) {
            card_ctx & cc = cards[static_cast<size_t>(c)];
            (void) cudaSetDevice(cc.device);
            cc.p2p.slot_stride      = mD;
            cc.p2p.host_mem         = host_mem;
            const size_t flag_bytes = static_cast<size_t>(k_ar_blocks + 1) * k_flag_stride * sizeof(uint32_t);
            const size_t send_bytes = 2 * static_cast<size_t>(mD) * sizeof(float);
            const size_t xbuf_bytes = 4 * k_max_b * sizeof(float);
            if (!dalloc(cc, cc.p2p.seq_dev, k_ar_blocks + 1, "p2p seq", err)) {
                return false;
            }
            if (host_mem) {
                const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
                void * sb = nullptr, * fg = nullptr, * xb = nullptr;
                if (!cuda_ok(cudaHostAlloc(&sb, send_bytes, fl), "host p2p send", err) ||
                    !cuda_ok(cudaHostAlloc(&fg, flag_bytes, fl), "host p2p flags", err) ||
                    !cuda_ok(cudaHostAlloc(&xb, xbuf_bytes, fl), "host p2p xbuf", err)) {
                    if (sb != nullptr) (void) cudaFreeHost(sb);
                    if (fg != nullptr) (void) cudaFreeHost(fg);
                    if (xb != nullptr) (void) cudaFreeHost(xb);
                    return false;
                }
                cc.host_allocs.push_back(sb);
                cc.host_allocs.push_back(fg);
                cc.host_allocs.push_back(xb);
                cc.p2p.send_buf = static_cast<float *>(sb);
                cc.p2p.flag_loc = static_cast<uint32_t *>(fg);
                cc.p2p.xbuf     = static_cast<float *>(xb);
                std::memset(fg, 0, flag_bytes);
                std::memset(xb, 0, xbuf_bytes);
                void * dv = nullptr;
                if (!cuda_ok(cudaHostGetDevicePointer(&dv, sb, 0), "host p2p send view", err)) {
                    return false;
                }
                if (dv != sb) {
                    err = "inkling2: mapped host memory without unified addressing is not supported";
                    return false;
                }
            } else {
                if (!dalloc(cc, cc.p2p.send_buf, 2 * static_cast<size_t>(mD), "p2p send", err) ||
                    !dalloc(cc, cc.p2p.xbuf, 4 * k_max_b, "p2p xbuf", err)) {
                    return false;
                }
                void * fl = nullptr;
#ifdef FNFL_HIP
                if (!cuda_ok(hipExtMallocWithFlags(&fl, flag_bytes, hipDeviceMallocUncached), "p2p flags", err)) {
                    return false;
                }
#else
                if (!cuda_ok(cudaMalloc(&fl, flag_bytes), "p2p flags", err)) {
                    return false;
                }
#endif
                cc.dev_allocs.push_back(fl);
                cc.p2p.flag_loc = static_cast<uint32_t *>(fl);
                (void) cudaMemset(cc.p2p.flag_loc, 0, flag_bytes);
                (void) cudaMemset(cc.p2p.xbuf, 0, xbuf_bytes);
            }
            (void) cudaMemset(cc.p2p.seq_dev, 0, (k_ar_blocks + 1) * sizeof(uint32_t));
            (void) cudaDeviceSynchronize();
        }
        cards[0].p2p.peer_buf  = cards[1].p2p.send_buf;
        cards[0].p2p.flag_rem  = cards[1].p2p.flag_loc;
        cards[0].p2p.peer_xbuf = cards[1].p2p.xbuf;
        cards[1].p2p.peer_buf  = cards[0].p2p.send_buf;
        cards[1].p2p.flag_rem  = cards[0].p2p.flag_loc;
        cards[1].p2p.peer_xbuf = cards[0].p2p.xbuf;
    }
    return true;
}

} // namespace fn::inkling2
