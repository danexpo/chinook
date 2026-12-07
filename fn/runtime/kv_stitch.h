#pragma once

// PoC Stream F: order-independent pre-RoPE KV chunk stitching and the CacheBlend divergence scorer.
//
// A repo-brain cartridge stores each file's (or the system prompt's) KV as a standalone chunk prefilled at positions
// 0 .. n_tok - 1, with its keys kept *before* RoPE (K_raw [n_tok][n_kv][head_dim]) next to V ([n_tok][n_kv][head_dim]).
// A prompt that wants files C, A, B after a system prompt stitches the chunks into one contiguous KV cache in any
// order: stitch_apply_rope rotates every chunk's K_raw at its destination's absolute positions (exact NeoX RoPE over
// the first n_rot dims, the rest copied, optionally YaRN-scaled or DCA-mapped through fn/kv/rope_scaling.cuh) and
// copies V, so the stitched K equals what a direct prefill would have written at those positions, whatever order and
// offsets the chunks land at. One launch per 64 chunks; the descriptors travel as kernel arguments (no device
// allocation, no host-to-device copy to race a later call).
//
// Stitched chunks never attended to each other, so their deeper-layer KV is approximate. CacheBlend's fix: recompute
// one cheap layer with the full context, compare it per token with the chunks' cached activations, and fully
// recompute only the top p% most divergent tokens. score_stitch_divergence does the comparison (squared L2 or cosine
// distance per token, fp32 accumulation in a fixed order: score_stitch_divergence_ref replays it bitwise on the CPU)
// and a one-block radix select picks exactly the k highest scores (ties to the lower index), returned in ascending
// token order.
//
// Rotation precision: the angle is pos * theta with theta the fp32 table rope_theta() gives (the model's own inverse
// frequencies); hi = pos * theta and lo = fma(pos, theta, -hi) carry it exactly, and sin/cos(hi + lo) are evaluated by
// angle addition with sincos(lo), so a 1M-position rotation keeps fp32 accuracy rather than losing up to
// ulp(pos * theta) / 2 radians (0.03 at 1M) to the product's rounding.
//
// Host header (no CUDA types): streams pass as void * (a cudaStream_t / hipStream_t), device pointers as void *.

#include "fn/kv/rope_scaling.cuh"

#include <cstdint>
#include <string>
#include <vector>

namespace fn::runtime {

enum class stitch_dtype : int32_t { f16 = 0, f32 = 1 };

struct stitch_geom {
    int32_t          n_kv      = 2;
    int32_t          head_dim  = 256;
    int32_t          n_rot     = 64;      // NeoX pairs (p, p + n_rot / 2), p < n_rot / 2; dims >= n_rot copied
    float            freq_base = 1.0e7f;
    fn::kv::rope_cfg rope;                // none, yarn or dca (Dynamic NTK refuses: its base depends on the
                                          // sequence length, which a cartridge chunk does not know)
    stitch_dtype     dtype     = stitch_dtype::f16;
};

struct stitch_chunk {
    const void * k_raw   = nullptr;  // device [n_tok][n_kv][head_dim], pre-RoPE
    const void * v       = nullptr;  // device [n_tok][n_kv][head_dim]; nullptr: K only
    int32_t      n_tok   = 0;
    int32_t      dst_pos = 0;        // first destination row, and its absolute position
};

constexpr int32_t stitch_max_chunks_per_launch = 64;
constexpr int32_t stitch_max_rot               = 256;

class kv_stitcher {
public:
    // finalize the rope config, build the fp32 theta table. Refuses head_dim or n_rot not a multiple of 4, n_rot over
    // head_dim or stitch_max_rot, Dynamic NTK.
    bool init(const stitch_geom & g, std::string & err);

    // write every chunk into k_dst / v_dst ([cap][n_kv][head_dim], device, the geometry's dtype) at rows
    // [dst_pos, dst_pos + n_tok), rotated at absolute positions pos_base + row (pos_base: the position of row 0, for a
    // cache window that does not start at 0). Refuses a chunk outside cap, two chunks whose destinations overlap,
    // misaligned pointers, positions past 2^24. Asynchronous on stream.
    bool apply(const std::vector<stitch_chunk> & chunks, void * k_dst, void * v_dst, int64_t cap, void * stream,
               std::string & err, int32_t pos_base = 0) const;

    const stitch_geom &        geom() const { return g_; }
    const std::vector<float> & theta() const { return theta_; }  // [n_rot / 2]: the kernel's inverse frequencies
    float                      mscale() const { return mscale_; }
    // the absolute position a key at pos is rotated at (DCA folds it into its chunk)
    int32_t rot_pos(int32_t pos) const;

private:
    stitch_geom        g_;
    std::vector<float> theta_;
    float              mscale_ = 1.0f;
};

// ---- CacheBlend divergence ----

enum class diverge_metric : int32_t { l2 = 0, cosine = 1 };

// tokens to recompute for a fraction: ceil(frac * n_tok), clamped to [0, n_tok]
int32_t stitch_topk_count(int32_t n_tok, float frac);

// scores[t] = |cached[t] - fresh[t]|^2 (l2) or 1 - cos(cached[t], fresh[t]) (cosine), for t < n_tok, rows of dim
// elements (dtype); then sel[0 .. k) = the k highest-scoring token indices in ascending order (ties: lower index).
// scores: device float [n_tok]; sel: device int32 [k]. n_tok <= 2^24. Asynchronous on stream.
bool score_stitch_divergence(const void * cached, const void * fresh, stitch_dtype dtype, int32_t n_tok, int32_t dim,
                             diverge_metric metric, int32_t k, float * scores, int32_t * sel, void * stream,
                             std::string & err);

// the CPU replay of the kernel's arithmetic, bitwise (the same fma order and reduction tree), and the reference
// selection (a stable sort by score key, independent of the radix select). Host inputs.
void score_stitch_divergence_ref(const void * cached, const void * fresh, stitch_dtype dtype, int32_t n_tok,
                                 int32_t dim, diverge_metric metric, std::vector<float> & scores);
void select_topk_ref(const std::vector<float> & scores, int32_t k, std::vector<int32_t> & sel);

}  // namespace fn::runtime
