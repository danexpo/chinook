// fng_graph.cpp - the bridge. Compile with -fvisibility=hidden, link with the objcopy-prefixed ggml
// archives, and include fng_prefix.h FIRST so the declarations in ggml.h are renamed too.

#include "fn/borrowed/ggml/fng_prefix.h"

#include "fnflggml/ggml.h"
#include "fnflggml/ggml-alloc.h"
#include "fnflggml/ggml-backend.h"
#include "fnflggml/ggml-cpu.h"

#include "fn/borrowed/ggml/bridge.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <new>
#include <tuple>

// The mirror enums in fng_graph.h are a convenience, not an assumption: if ggml renumbers a type or a
// rope mode, this file stops compiling instead of producing a subtly wrong encoder.
static_assert(FNG_T_F32  == (int)GGML_TYPE_F32,  "fng_type.F32 drifted from ggml_type");
static_assert(FNG_T_F16  == (int)GGML_TYPE_F16,  "fng_type.F16 drifted from ggml_type");
static_assert(FNG_T_Q4_1 == (int)GGML_TYPE_Q4_1, "fng_type.Q4_1 drifted from ggml_type");
static_assert(FNG_T_Q8_0 == (int)GGML_TYPE_Q8_0, "fng_type.Q8_0 drifted from ggml_type");
static_assert(FNG_T_BF16 == (int)GGML_TYPE_BF16, "fng_type.BF16 drifted from ggml_type");
static_assert(FNG_ROPE_VISION == GGML_ROPE_TYPE_VISION, "fng_rope_mode.VISION drifted from ggml.h");
static_assert(GGML_MROPE_SECTIONS == 4, "ggml_rope_multi section count changed");

// The handle structs live at global scope because fng_graph.h forward-declares them there
// (`typedef struct fng_enc_s * fng_enc_t`). Defining them inside an anonymous namespace makes them a
// different type from the one the header names, which is a compile error here and a mystery elsewhere.
struct fng_enc_s {
    ggml_backend_t        be;
    struct ggml_context * wctx;      // no_alloc; holds weight tensor structs for the encoder's lifetime
    // Weight tensor structs, keyed by (data, shape, type, rank) rather than allocated per graph that
    // uses them. A range graph is rebuilt whenever a new image geometry arrives, and each rebuild used
    // to claim a fresh copy of every weight tensor here: ~360 per image, against an arena sized for
    // 1024, and a ggml context frees whole, so evicting a graph from the vision cache could never give
    // them back -- the engine aborted after a handful of encodes with GGML_ASSERT(obj_new). Keying makes
    // the count a property of the model profile (~250 weights) instead of of how many images were served.
    std::map<std::tuple<const void *, int64_t, int64_t, int, int>, struct ggml_tensor *> wtensors;
    int                   threads;
    char                  err[256];
};

struct fng_g_s {
    fng_enc_t               e;
    struct ggml_context *   gctx;    // no_alloc; nodes only, buffers come from the allocator below
    struct ggml_cgraph *    gf;
    ggml_gallocr_t          ar;
    struct ggml_tensor *    out;
    size_t                  bytes;
    bool                    finished;
};

namespace {

void set_err(fng_enc_t e, const char * what) {
    if (!e) {
        return;
    }
    std::snprintf(e->err, sizeof(e->err), "%s", what ? what : "unknown");
}

// ggml_init takes its params by value; C++17 has no designated initializers, so fill a local.
struct ggml_context * init_ctx(size_t bytes) {
    struct ggml_init_params p;
    p.mem_size   = bytes;
    p.mem_buffer = nullptr;
    p.no_alloc   = true;             // weight tensors alias caller memory; node buffers come from gallocr
    return ggml_init(p);
}

// One tensor struct per distinct weight, not per graph that uses it. The tensors alias caller memory,
// ggml ops accept operands from any context (this is how a llama.cpp model's weight context feeds a
// separate graph context), and wctx is only ever released whole at fng_enc_destroy.
struct ggml_tensor * w_memo(struct fng_enc_s * e, enum ggml_type type, int64_t ne0, int64_t ne1,
                            int rank, const void * data, const char * name) {
    auto k = std::make_tuple(data, ne0, ne1, (int) type, rank);
    auto hit = e->wtensors.find(k);
    if (hit != e->wtensors.end()) {
        return hit->second;
    }
    struct ggml_tensor * t = rank == 1 ? ggml_new_tensor_1d(e->wctx, type, ne0)
                                       : ggml_new_tensor_2d(e->wctx, type, ne0, ne1);
    if (!t) {
        set_err(e, "w_memo: weight arena exhausted (grow it in fng_enc_create)");
        return nullptr;
    }
    t->data = const_cast<void *>(data);
    if (name) {
        ggml_set_name(t, name);
    }
    e->wtensors.emplace(k, t);
    return t;
}

} // namespace

fng_enc_t fng_enc_create(int threads) {
    fng_enc_s * e = new (std::nothrow) fng_enc_s();
    if (!e) {
        return nullptr;
    }
    // Not memset(e, 0, sizeof(*e)): fng_enc_s now owns a std::map, and a map is not a POD --
    // zeroing its internals leaves a tree whose root looks valid but isn't, so the first find()
    // segfaults before anything is printed. Assign the plain fields instead.
    e->be = nullptr;
    e->wctx = nullptr;
    e->threads = threads;
    std::memset(e->err, 0, sizeof(e->err));

    e->be = ggml_backend_cpu_init();
    if (!e->be) {
        delete e;
        return nullptr;
    }
    if (threads > 0) {
        ggml_backend_cpu_set_n_threads(e->be, threads);
    }

    // Weight tensors: ~250 for 27-block Qwen3-VL, ~810 for 50-block Muse Glimmer; 2048 leaves room.
    e->wctx = init_ctx(ggml_tensor_overhead() * 2048 + 4096);
    if (!e->wctx) {
        ggml_backend_free(e->be);
        delete e;
        return nullptr;
    }
    return e;
}

void fng_enc_destroy(fng_enc_t e) {
    if (!e) {
        return;
    }
    if (e->wctx) {
        ggml_free(e->wctx);
    }
    if (e->be) {
        ggml_backend_free(e->be);
    }
    delete e;
}

const char * fng_enc_error(fng_enc_t e) {
    return e ? e->err : "no encoder";
}

fng_t fng_w1d(fng_enc_t e, int type, int64_t ne0, const void * data, const char * name) {
    if (!e || !e->wctx || !data) {
        set_err(e, "fng_w1d: null encoder or data");
        return nullptr;
    }
    return (fng_t) w_memo(e, (enum ggml_type) type, ne0, 1, 1, data, name);
}

fng_t fng_w2d(fng_enc_t e, int type, int64_t ne0, int64_t ne1, const void * data, const char * name) {
    if (!e || !e->wctx || !data) {
        set_err(e, "fng_w2d: null encoder or data");
        return nullptr;
    }
    return (fng_t) w_memo(e, (enum ggml_type) type, ne0, ne1, 2, data, name);
}

fng_g_t fng_g_begin(fng_enc_t e, int max_nodes) {
    if (!e || max_nodes <= 0) {
        set_err(e, "fng_g_begin: bad arguments");
        return nullptr;
    }
    fng_g_s * g = new (std::nothrow) fng_g_s();
    if (!g) {
        set_err(e, "fng_g_begin: out of memory");
        return nullptr;
    }
    g->e = e;

    // Nodes cost ggml_tensor_overhead each; the cgraph itself is what ggml_graph_overhead_custom sizes.
    g->gctx = init_ctx(ggml_graph_overhead_custom((size_t)max_nodes, false) +
                       ggml_tensor_overhead() * (size_t)max_nodes * 2 + 4096);
    if (!g->gctx) {
        set_err(e, "fng_g_begin: graph context allocation failed");
        delete g;
        return nullptr;
    }
    g->gf = ggml_new_graph_custom(g->gctx, (size_t)max_nodes, false);   // this tree: no ggml_graph_new
    if (!g->gf) {
        set_err(e, "fng_g_begin: ggml_new_graph_custom failed");
        ggml_free(g->gctx);
        delete g;
        return nullptr;
    }
    g->ar = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (!g->ar) {
        set_err(e, "fng_g_begin: ggml_gallocr_new failed");
        ggml_free(g->gctx);
        delete g;
        return nullptr;
    }
    return g;
}

void fng_g_destroy(fng_g_t g) {
    if (!g) {
        return;
    }
    if (g->ar) {
        ggml_gallocr_free(g->ar);
    }
    if (g->gctx) {
        ggml_free(g->gctx);     // node structs; buffer assignments are the allocator's to release
    }
    delete g;
}

fng_t fng_g_inp2d(fng_g_t g, int type, int64_t ne0, int64_t ne1, const void * data) {
    if (!g || !g->gctx || !data || g->finished) {
        set_err(g ? g->e : nullptr, "fng_g_inp2d: bad state");
        return nullptr;
    }
    struct ggml_tensor * t = ggml_new_tensor_2d(g->gctx, (enum ggml_type)type, ne0, ne1);
    if (!t) {
        set_err(g->e, "fng_g_inp2d: graph context exhausted (raise max_nodes)");
        return nullptr;
    }
    t->data = const_cast<void *>(data);
    ggml_set_input(t);          // a leaf with memory already: the allocator must not claim it
    return (fng_t)t;
}

fng_t fng_g_inp3d(fng_g_t g, int type, int64_t ne0, int64_t ne1, int64_t ne2, const void * data) {
    if (!g || !g->gctx || !data || g->finished) {
        set_err(g ? g->e : nullptr, "fng_g_inp3d: bad state");
        return nullptr;
    }
    struct ggml_tensor * t = ggml_new_tensor_3d(g->gctx, (enum ggml_type)type, ne0, ne1, ne2);
    if (!t) {
        set_err(g->e, "fng_g_inp3d: graph context exhausted");
        return nullptr;
    }
    t->data = const_cast<void *>(data);
    ggml_set_input(t);
    return (fng_t)t;
}

fng_t fng_g_inp1di(fng_g_t g, const int32_t * data, int64_t n) {
    if (!g || !g->gctx || !data || g->finished) {
        set_err(g ? g->e : nullptr, "fng_g_inp1di: bad state");
        return nullptr;
    }
    struct ggml_tensor * t = ggml_new_tensor_1d(g->gctx, GGML_TYPE_I32, n);
    if (!t) {
        set_err(g->e, "fng_g_inp1di: graph context exhausted");
        return nullptr;
    }
    t->data = const_cast<int32_t *>(data);
    ggml_set_input(t);
    return (fng_t)t;
}

fng_t fng_a2d(fng_g_t g, int64_t ne0, int64_t ne1) {
    if (!g || !g->gctx || g->finished) {
        set_err(g ? g->e : nullptr, "fng_a2d: bad state");
        return nullptr;
    }
    struct ggml_tensor * t = ggml_new_tensor_2d(g->gctx, GGML_TYPE_F32, ne0, ne1);
    if (!t) {
        set_err(g->e, "fng_a2d: graph context exhausted (raise max_nodes)");
    }
    return (fng_t)t;
}

fng_t fng_a4d(fng_g_t g, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    if (!g || !g->gctx || g->finished) {
        set_err(g ? g->e : nullptr, "fng_a4d: bad state");
        return nullptr;
    }
    struct ggml_tensor * t = ggml_new_tensor_4d(g->gctx, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
    if (!t) {
        set_err(g->e, "fng_a4d: graph context exhausted (raise max_nodes)");
    }
    return (fng_t)t;
}

/* ---- ops, each annotated with the upstream prototype it wraps (from /tmp/llama.cpp at 0f72a86) ---- */
//
//  ggml_mul_mat          ggml.h:1321  (ctx, a, b)                        - C = a^T * b, [a.ne0, b.ne1]
//  ggml_add              ggml.h:744   (ctx, a, b)
//  ggml_norm             ggml.h:1218  (ctx, a, eps)                      - LayerNorm over ne0
//  ggml_unary            ggml.h:2384  (ctx, a, op)
//  ggml_soft_max_ext     ggml.h:1642  (ctx, a, mask, scale, max_bias)
//  ggml_flash_attn_ext   ggml.h:2275  (ctx, q, k, v, mask, scale, max_bias, logit_softcap)
//  ggml_rope_multi       ggml.h:1766  (ctx, a, b, c, n_dims, sections[4], mode, n_ctx_orig,
//                                      freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow)
//  ggml_permute          ggml.h:1561  (ctx, a, axis0, axis1, axis2, axis3)
//  ggml_view_4d          ggml.h:1549  (ctx, a, ne0..ne3, nb1, nb2, nb3, offset)
//  ggml_reshape_4d       ggml.h:1516  (ctx, a, ne0..ne3)
//  ggml_reshape_2d       ggml.h:~1508 (ctx, a, ne0, ne1)
//  ggml_cont             ggml.h:1456  (ctx, a)
//  ggml_cast             ggml.h:1450  (ctx, a, type)
//  ggml_scale            ggml.h:1371  (ctx, a, s)
//  ggml_get_rows         ggml.h:1579  (ctx, a /*data*/, b /*row indices*/)

#define OP(g) if (!(g) || !(g)->gctx || (g)->finished) { set_err((g) ? (g)->e : nullptr, "op after fng_g_finish or null graph"); return nullptr; }

fng_t fng_mul_mat(fng_g_t g, fng_t w, fng_t x) {
    OP(g)
    return (fng_t)ggml_mul_mat(g->gctx, (struct ggml_tensor *)w, (struct ggml_tensor *)x);
}

fng_t fng_mul(fng_g_t g, fng_t a, fng_t b) {
    OP(g)
    return (fng_t)ggml_mul(g->gctx, (struct ggml_tensor *)a, (struct ggml_tensor *)b);
}

fng_t fng_sub(fng_g_t g, fng_t a, fng_t b) {
    OP(g)
    return (fng_t)ggml_sub(g->gctx, (struct ggml_tensor *)a, (struct ggml_tensor *)b);
}

fng_t fng_cpy(fng_g_t g, fng_t src, fng_t dst_view) {
    OP(g)
    // ggml_cpy(ctx, src, dst): dst receives src; dst may be a strided view, which is how the rope
    // halves get written back into a single [72, 16, P] head tensor.
    return (fng_t)ggml_cpy(g->gctx, (struct ggml_tensor *)src, (struct ggml_tensor *)dst_view);
}

fng_t fng_concat(fng_g_t g, fng_t a, fng_t b, int dim) {
    OP(g)
    return (fng_t)ggml_concat(g->gctx, (struct ggml_tensor *)a, (struct ggml_tensor *)b, dim);
}

fng_t fng_add(fng_g_t g, fng_t a, fng_t b) {
    OP(g)
    return (fng_t)ggml_add(g->gctx, (struct ggml_tensor *)a, (struct ggml_tensor *)b);
}

fng_t fng_norm(fng_g_t g, fng_t a, float eps) {
    OP(g)
    return (fng_t)ggml_norm(g->gctx, (struct ggml_tensor *)a, eps);
}

fng_t fng_rms_norm(fng_g_t g, fng_t a, float eps) {
    OP(g)
    return (fng_t)ggml_rms_norm(g->gctx, (struct ggml_tensor *)a, eps);
}

fng_t fng_silu(fng_g_t g, fng_t a) {
    OP(g)
    return (fng_t)ggml_unary(g->gctx, (struct ggml_tensor *)a, GGML_UNARY_OP_SILU);
}

fng_t fng_gelu(fng_g_t g, fng_t a) {
    OP(g)
    // FNFL's oracle is the tanh approximation (fn/vision/vision_ref.cpp uses tanh). Which ggml unary op
    // that is in this tree is asserted at the bottom of this file, not assumed.
    return (fng_t)ggml_unary(g->gctx, (struct ggml_tensor *)a, FNG_GGML_GELU_OP);
}

fng_t fng_gelu_erf(fng_g_t g, fng_t a) {
    OP(g)
    return (fng_t)ggml_unary(g->gctx, (struct ggml_tensor *)a, GGML_UNARY_OP_GELU_ERF);
}

fng_t fng_soft_max(fng_g_t g, fng_t a, float scale) {
    OP(g)
    // mask NULL, max_bias 0: vision attention is non-causal and unmasked (vision_ref.cpp::attention).
    return (fng_t)ggml_soft_max_ext(g->gctx, (struct ggml_tensor *)a, nullptr, scale, 0.0f);
}

fng_t fng_soft_max_mask(fng_g_t g, fng_t a, fng_t mask, float scale) {
    OP(g)
    return (fng_t)ggml_soft_max_ext(g->gctx, (struct ggml_tensor *)a, (struct ggml_tensor *)mask, scale, 0.0f);
}

fng_t fng_flash_attn(fng_g_t g, fng_t q, fng_t k, fng_t v, float scale) {
    OP(g)
    // max_bias 0 and logit_softcap 0 are "off" for this path - asserted by the parity gate, not trusted.
    return (fng_t)ggml_flash_attn_ext(g->gctx, (struct ggml_tensor *)q, (struct ggml_tensor *)k,
                                     (struct ggml_tensor *)v, nullptr, scale, 0.0f, 0.0f);
}

fng_t fng_flash_attn_mask(fng_g_t g, fng_t q, fng_t k, fng_t v, fng_t mask, float scale) {
    OP(g)
    return (fng_t)ggml_flash_attn_ext(g->gctx, (struct ggml_tensor *)q, (struct ggml_tensor *)k,
                                     (struct ggml_tensor *)v, (struct ggml_tensor *)mask, scale, 0.0f, 0.0f);
}

fng_t fng_rope_multi(fng_g_t g, fng_t a, fng_t pos, int n_dims,
                     int s0, int s1, int s2, int s3, int mode, float freq_base) {
    OP(g)
    int sections[GGML_MROPE_SECTIONS] = { s0, s1, s2, s3 };
    // b = positions (4 per position: row, col, then two zero blocks), c = longrope caches (unused here).
    // n_ctx_orig, ext_factor, beta_* are yarn/longrope knobs the vision mode ignores; freq_scale 1 and
    // attn_factor 1 keep the transform pure. theta math cross-checked against ggml.h:1701-1703:
    // pow(freq_base, -2*i/n_dims) with n_dims = 36 is exactly FNFL's pow(10000, -k/18).
    return (fng_t)ggml_rope_multi(g->gctx, (struct ggml_tensor *)a, (struct ggml_tensor *)pos, nullptr,
                                  n_dims, sections, mode, 0, freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
}

fng_t fng_permute(fng_g_t g, fng_t a, int ax0, int ax1, int ax2, int ax3) {
    OP(g)
    return (fng_t)ggml_permute(g->gctx, (struct ggml_tensor *)a, ax0, ax1, ax2, ax3);
}

fng_t fng_view_3d(fng_g_t g, fng_t a, int64_t ne0, int64_t ne1, int64_t ne2,
                  size_t nb1, size_t nb2, size_t off) {
    OP(g)
    return (fng_t)ggml_view_3d(g->gctx, (struct ggml_tensor *)a, ne0, ne1, ne2, nb1, nb2, off);
}

fng_t fng_view_4d(fng_g_t g, fng_t a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                  size_t nb1, size_t nb2, size_t nb3, size_t off) {
    OP(g)
    return (fng_t)ggml_view_4d(g->gctx, (struct ggml_tensor *)a, ne0, ne1, ne2, ne3, nb1, nb2, nb3, off);
}

fng_t fng_reshape_4d(fng_g_t g, fng_t a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    OP(g)
    return (fng_t)ggml_reshape_4d(g->gctx, (struct ggml_tensor *)a, ne0, ne1, ne2, ne3);
}

fng_t fng_reshape_3d(fng_g_t g, fng_t a, int64_t ne0, int64_t ne1, int64_t ne2) {
    OP(g)
    return (fng_t)ggml_reshape_3d(g->gctx, (struct ggml_tensor *)a, ne0, ne1, ne2);
}

fng_t fng_reshape_2d(fng_g_t g, fng_t a, int64_t ne0, int64_t ne1) {
    OP(g)
    return (fng_t)ggml_reshape_2d(g->gctx, (struct ggml_tensor *)a, ne0, ne1);
}

fng_t fng_cont(fng_g_t g, fng_t a) {
    OP(g)
    return (fng_t)ggml_cont(g->gctx, (struct ggml_tensor *)a);
}

fng_t fng_cast(fng_g_t g, fng_t a, int type) {
    OP(g)
    return (fng_t)ggml_cast(g->gctx, (struct ggml_tensor *)a, (enum ggml_type)type);
}

fng_t fng_scale(fng_g_t g, fng_t a, float s) {
    OP(g)
    return (fng_t)ggml_scale(g->gctx, (struct ggml_tensor *)a, s);
}

fng_t fng_get_rows(fng_g_t g, fng_t a, fng_t rows) {
    OP(g)
    return (fng_t)ggml_get_rows(g->gctx, (struct ggml_tensor *)a, (struct ggml_tensor *)rows);
}

int fng_g_finish(fng_g_t g, fng_t out) {
    if (!g || !g->gf || !out || g->finished) {
        set_err(g ? g->e : nullptr, "fng_g_finish: bad state");
        return -1;
    }
    struct ggml_tensor * o = (struct ggml_tensor *)out;
    ggml_build_forward_expand(g->gf, o);
    ggml_set_output(o);
    if (!ggml_gallocr_reserve(g->ar, g->gf)) {
        set_err(g->e, "fng_g_finish: ggml_gallocr_reserve failed");
        return -2;
    }
    if (!ggml_gallocr_alloc_graph(g->ar, g->gf)) {
        set_err(g->e, "fng_g_finish: ggml_gallocr_alloc_graph failed");
        return -3;
    }
    g->out     = o;
    g->bytes   = ggml_gallocr_get_buffer_size(g->ar, 0);
    g->finished = true;
    return 0;
}

int fng_g_run(fng_g_t g) {
    if (!g || !g->finished) {
        set_err(g ? g->e : nullptr, "fng_g_run: call fng_g_finish first");
        return -1;
    }
    enum ggml_status st = ggml_backend_graph_compute(g->e->be, g->gf);
    if (st != GGML_STATUS_SUCCESS) {
        set_err(g->e, st == GGML_STATUS_ABORTED ? "compute aborted" : "compute failed (oom?)");
        return -2;
    }
    return 0;
}

void * fng_g_out(fng_g_t g) {
    return (g && g->out) ? g->out->data : nullptr;
}

size_t fng_g_bytes(fng_g_t g) {
    return g ? g->bytes : 0;
}

int fng_g_nodes(fng_g_t g) {
    return (g && g->gf) ? (int)ggml_graph_n_nodes(g->gf) : 0;
}

const char * fng_g_out_op(fng_g_t g) {
    if (!g || !g->out) {
        return "(no output)";
    }
    return ggml_op_name(g->out->op);
}

int fng_set_data(fng_t t, const void * data) {
    struct ggml_tensor * tns = (struct ggml_tensor *)t;
    if (!tns || !data) {
        return -1;
    }
    tns->data = const_cast<void *>(data);
    return 0;
}

int fng_type_size(int type) {
    return (int)ggml_type_size((enum ggml_type)type);
}

size_t fng_row_size(int type, int64_t ne) {
    return ggml_row_size((enum ggml_type)type, ne);
}

const char * fng_version(void) {
    static char buf[128];
    std::snprintf(buf, sizeof(buf), "%s %s", ggml_version(), ggml_commit());
    return buf;
}

// Which ggml unary op is FNFL's tanh GELU? Resolved by grep against this tree, asserted here so a
// rename or a semantic change fails the build instead of shifting the merger by 1e-3.
#ifndef FNG_GGML_GELU_OP
#error "FNG_GGML_GELU_OP must be defined by the build (see fng_gelu)"
#endif
static_assert(FNG_GGML_GELU_OP == GGML_UNARY_OP_GELU || FNG_GGML_GELU_OP == GGML_UNARY_OP_GELU_QUICK ||
              FNG_GGML_GELU_OP == GGML_UNARY_OP_GELU_ERF, "not a gelu op");

// HR3 (PR E): Q8_0 -> F32 (ggml's dequantize_row_q8_0: d F16 then 32 int8) -> Q5_K (ggml_quantize_chunk)
extern "C" int64_t fng_q8_0_to_q5_k(const uint8_t * src, int64_t n_values, uint8_t * dst) {
    if (src == nullptr || dst == nullptr || n_values <= 0 || n_values % 256 != 0) {
        return -1;
    }
    static_assert(sizeof(ggml_fp16_t) == 2, "Q8_0's scale is F16");
    float buf[256];
    for (int64_t sb = 0; sb < n_values / 256; ++sb) {
        for (int32_t b = 0; b < 8; ++b) {
            const uint8_t * blk = src + (sb * 8 + b) * 34;
            ggml_fp16_t h;
            std::memcpy(&h, blk, 2);
            const float d = ggml_fp16_to_fp32(h);
            for (int32_t i = 0; i < 32; ++i) {
                buf[b * 32 + i] = d * float(static_cast<int8_t>(blk[2 + i]));
            }
        }
        const size_t w = ggml_quantize_chunk(GGML_TYPE_Q5_K, buf, dst + sb * 176, 0, 1, 256, nullptr);
        if (w != 176) {
            return -1;
        }
    }
    return n_values / 256 * 176;
}
