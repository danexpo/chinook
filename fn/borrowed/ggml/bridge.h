#ifndef FNFL_FNG_GRAPH_H
#define FNFL_FNG_GRAPH_H

// Bridge between FNFL and an imported, symbol-hidden copy of upstream ggml (pinned 1.1.1 @ 0f72a86).
//
// This is the ONLY fork header allowed to know ggml exists. Everything below is extern "C" with an
// opaque handle so no ggml type leaks into fn/: fn/vision never includes <ggml.h>, and a ggml version
// bump means rebuilding this file and re-running the gates, not auditing the encoder for API drift.
//
// Two objects:
//   fng_enc  - a backend + a persistent host-pointer weight arena. One per encoder, lives as long as it does.
//   fng_g    - one graph and one allocation plan for one image geometry. Cache these per patch count:
//              building a 27-block graph and reserving its buffer is not something you want per encode.
//
// Threading is the backend's problem: set it once at create. There is deliberately no second pool here -
// a BLAS-backed port needs OPENBLAS_NUM_THREADS and OMP_NUM_THREADS capped *and* CPU affinity or the same
// binary measures 5.9 s or 46 s; ggml has one pool, so --threads plus a cpuset is enough.
//
// Failure model: allocation/argument failures return NULL (or -1) and set a message readable through
// fng_enc_error(). Nothing here calls exit/abort, because this runs inside a server that must keep
// answering other slots.

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

typedef struct fng_enc_s * fng_enc_t;
typedef struct fng_g_s   * fng_g_t;
typedef struct fng_t_s   * fng_t;      // opaque ggml_tensor*

// Must match ggml.h enum ggml_type (F32=0, F16=1, BF16=30). Asserted against the real header in
// fng_graph.cpp; wrong here is a compile error, not a wrong number.
enum fng_type {
    FNG_T_F32  = 0,
    FNG_T_F16  = 1,
    FNG_T_Q4_1 = 3,
    FNG_T_Q8_0 = 8,
    FNG_T_BF16 = 30
};

// rope modes, mirroring GGML_ROPE_TYPE_{NORMAL,VISION}.
enum fng_rope_mode {
    FNG_ROPE_NORMAL = 0,
    FNG_ROPE_VISION = 24
};

/* ---- lifecycle ------------------------------------------------------- */

// threads <= 0 leaves the backend default. Returns NULL on failure; reason via fng_enc_error().
fng_enc_t fng_enc_create(int threads);
void      fng_enc_destroy(fng_enc_t e);
const char * fng_enc_error(fng_enc_t e);

/* ---- weights: wrap memory FNFL owns, never copy it ------------------- */

// data must outlive the encoder. nn = row length (ne0) x rows (ne1), matching ggml_mul_mat's contract:
// a weight that multiplies an [in, rows] activation is built with ne0 = in.
// Calling these again with the same (data, shape, type, rank) returns the SAME tensor: weight tensors
// are built once per encoder, not once per graph, because the arena they live in is only freed whole.
fng_t fng_w1d(fng_enc_t e, int type, int64_t ne0, const void * data, const char * name);
fng_t fng_w2d(fng_enc_t e, int type, int64_t ne0, int64_t ne1, const void * data, const char * name);

/* ---- graph build ---------------------------------------------------- */

// max_nodes bounds the cgraph; exceeding it is a hard error, not silent truncation.
fng_g_t fng_g_begin(fng_enc_t e, int max_nodes);
void    fng_g_destroy(fng_g_t g);

// inputs: memory the caller owns for the duration of one run.
fng_t fng_g_inp2d (fng_g_t g, int type, int64_t ne0, int64_t ne1, const void * data);
fng_t fng_g_inp3d (fng_g_t g, int type, int64_t ne0, int64_t ne1, int64_t ne2, const void * data);
fng_t fng_g_inp1di(fng_g_t g, const int32_t * data, int64_t n);   // rope positions: 4 values per position
fng_t fng_a2d     (fng_g_t g, int64_t ne0, int64_t ne1);          // F32 activation, no caller memory
fng_t fng_a4d     (fng_g_t g, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);

// ops (thin wrappers; the signatures are commented in fng_graph.cpp with file:line from ggml.h).
fng_t fng_mul_mat   (fng_g_t g, fng_t w, fng_t x);                // C = w^T * x, [w.ne0, x.ne1]
fng_t fng_mul       (fng_g_t g, fng_t a, fng_t b);                // elementwise, broadcasts ne[1]==1
fng_t fng_sub       (fng_g_t g, fng_t a, fng_t b);
fng_t fng_cpy       (fng_g_t g, fng_t src, fng_t dst_view);       // writes src into a strided view
// Join two tensors along `dim`. Prefer this over cpy-into-a-leaf: ggml_build_forward_expand walks src
// edges from the output and stops at leaves, so a leaf that is only ever written by ggml_cpy orphans
// every op that produced the values - they are never added to the graph and never execute.
fng_t fng_concat    (fng_g_t g, fng_t a, fng_t b, int dim);
fng_t fng_add       (fng_g_t g, fng_t a, fng_t b);
fng_t fng_norm      (fng_g_t g, fng_t a, float eps);              // LayerNorm (mean+var+scale+shift)
fng_t fng_rms_norm  (fng_g_t g, fng_t a, float eps);              // RMSNorm (Pixtral ViT)
fng_t fng_silu      (fng_g_t g, fng_t a);                         // SiLU activation (Pixtral SwiGLU)
fng_t fng_gelu      (fng_g_t g, fng_t a);                         // tanh GELU; asserts the op is exact
fng_t fng_gelu_erf  (fng_g_t g, fng_t a);                         // exact erf GELU (Muse Glimmer ViT / MLP)
fng_t fng_soft_max  (fng_g_t g, fng_t a, float scale);
fng_t fng_soft_max_mask(fng_g_t g, fng_t a, fng_t mask, float scale);
fng_t fng_flash_attn(fng_g_t g, fng_t q, fng_t k, fng_t v, float scale);
fng_t fng_flash_attn_mask(fng_g_t g, fng_t q, fng_t k, fng_t v, fng_t mask, float scale);
fng_t fng_rope_multi(fng_g_t g, fng_t a, fng_t pos, int n_dims,
                     int s0, int s1, int s2, int s3, int mode, float freq_base);
fng_t fng_permute   (fng_g_t g, fng_t a, int ax0, int ax1, int ax2, int ax3);
fng_t fng_view_3d   (fng_g_t g, fng_t a, int64_t ne0, int64_t ne1, int64_t ne2,
                     size_t nb1, size_t nb2, size_t off);
fng_t fng_view_4d   (fng_g_t g, fng_t a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                     size_t nb1, size_t nb2, size_t nb3, size_t off);
fng_t fng_reshape_4d(fng_g_t g, fng_t a, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3);
fng_t fng_reshape_3d(fng_g_t g, fng_t a, int64_t ne0, int64_t ne1, int64_t ne2);
fng_t fng_reshape_2d(fng_g_t g, fng_t a, int64_t ne0, int64_t ne1);
fng_t fng_cont      (fng_g_t g, fng_t a);
fng_t fng_cast      (fng_g_t g, fng_t a, int type);
fng_t fng_scale     (fng_g_t g, fng_t a, float s);
fng_t fng_get_rows  (fng_g_t g, fng_t a, fng_t rows);

// Finish: marks `out` as the graph output, reserves the buffer and assigns node buffers.
// After this the graph is frozen; further fng_* op calls are a bug.
int   fng_g_finish(fng_g_t g, fng_t out);

/* ---- execute -------------------------------------------------------- */

int    fng_g_run   (fng_g_t g);              // 0 on success
void * fng_g_out   (fng_g_t g);              // F32 result, valid until the next run or destroy
size_t fng_g_bytes (fng_g_t g);              // activation bytes the plan reserved
int    fng_g_nodes (fng_g_t g);
// The op name of the graph's output node. When a build silently stops early, this says where: a whole
// encoder must end in the merger's last add, and anything earlier means the graph is not what the
// caller thinks it is. Cheaper than reasoning about node counts.
const char * fng_g_out_op (fng_g_t g);

// Re-point a cached graph's input tensor at new caller memory. Graphs are cached per image geometry, but
// the rows / position / rope tables change with every image, so a reused graph must be rewired before
// each run. Legal only before fng_g_run (the plan is frozen after fng_g_finish, but data pointers are
// ours to change); wrong use shows up as stale pixels, which parity catches.
int   fng_set_data(fng_t t, const void * data);

/* ---- introspection (used by the gates, not by the engine) ----------- */

int    fng_type_size(int type);              // bytes per element, for the host-side weight census
size_t fng_row_size (int type, int64_t ne);  // bytes in one row of `ne` elements (block quants included)
const char * fng_version(void);              // "1.1.1 <commit>", so a log line can prove what ran

// HR3 (PR E, headroom lever): n_values (a multiple of 256) Q8_0 values at src (34-byte blocks) requantized to Q5_K at
// dst (176-byte super-blocks) by upstream ggml's reference quantizer (ggml_quantize_chunk, no importance matrix):
// lossy, for the MTP draft's routed experts only. Returns the bytes written, or -1
int64_t fng_q8_0_to_q5_k(const uint8_t * src, int64_t n_values, uint8_t * dst);

#if defined(__cplusplus)
}
#endif

#endif // FNFL_FNG_GRAPH_H
