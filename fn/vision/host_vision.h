#pragma once

// M2 spike: the whole 27-block Qwen3-VL projector as ONE upstream-ggml CPU graph, fed by the F32 weights
// convert_weights already produces. Nothing here knows CUDA, slots, or the two-card split: it takes a
// prepared image and returns [P/4][2560] F32, the same contract as ref::encoder and encoder::encode.
//
// Semantics are FNFL's oracle's, deliberately, in the two places where an upstream port would drift:
//   - rope: pairs (i, i+36) with theta = pos * pow(10000, -i/18), pairs 0-17 keyed on the grid row and
//     18-35 on the column (vision_ref.cpp:130-137). mtmd instead calls ggml_rope_multi with
//     n_dims = d_head/2, whose pair pairing is (i, i+18) - the same frequencies over a different pairing.
//     So the default path computes cos/sin on the host from the oracle's own formula (the table FNFL's
//     CUDA kernel builds and asserts at kernels.cu:472) and applies it with mul/sub/add. --ggml-rope
//     runs upstream's version as a measurement, not as an assumption.
//   - patch order: columns arrive in merge-group order (grid_of: g = p/4, s = p%4), which is what the
//     position table and the 2x2 merger concat both depend on.

#include "fn/vision/host_encode.h"   // enc_weights, convert_weights
#include "fn/vision/image.h"         // prepared
#include "fn/borrowed/ggml/bridge.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace fn::vision::host {

// per-image host tables, in the exact layouts the graph wants (channel fastest per patch; pair fastest
// per patch for the rope tables). Filled from the oracle's formulas, not from ggml.
struct vit_tables {
    std::vector<float> pos;    // [P][1152] -> ggml (1152, P)
    std::vector<float> cosb;   // [P][36]   -> ggml (36, 1, P)
    std::vector<float> sinb;   // [P][36]   -> ggml (36, 1, P)
};

// what one cached graph computes
enum vit_stage {
    VIT_EMBED  = 0,   // patch embed + bias + positions                       -> (1152, P)
    VIT_QKV    = 1,   // ... + block 0's pre-attn LayerNorm and qkv            -> (3456, P)
    VIT_ATTN   = 2,   // ... + block 0's rope, attention, o-proj, residual     -> (1152, P)
    VIT_BLOCK1 = 3,   // ... + block 0 complete (adds FFN)                     -> (1152, P)
    VIT_BLOCKS = 4,   // ... + all 27 blocks, before post_ln                   -> (1152, P)
    VIT_FULL   = 5,   // ... + post_ln, merge, mm0/gelu/mm2                    -> (2560, P/4)
    VIT_RANGE  = 6,   // residual in, blocks [first, last) out                 -> (1152, P)
    VIT_MERGE  = 7    // residual in, post_ln + merge + mm0/gelu/mm2           -> (2560, P/4)
};

struct vit_graph {
    fng_g_t g = nullptr;
    fng_t   in_rows = nullptr;   // (768, P)  the prepared patch rows
    fng_t   in_pos  = nullptr;   // (1152, P) resized position table
    fng_t   in_cos  = nullptr;   // (36, 1, P)
    fng_t   in_sin  = nullptr;   // (36, 1, P)
    fng_t   in_res  = nullptr;   // (1152, P) VIT_RANGE / VIT_MERGE: the residual a previous chunk ended on
    int32_t gw = 0, gh = 0;
    int     stage = VIT_FULL;
    int     rope_mode = 0;   // 0 = oracle-exact host table; 1 = no rope at all (measures its cost)
    size_t  nodes = 0, bytes = 0;
};

// bilinear position resize (aligned corners, clamped) + rope cos/sin, both mirroring the oracle and
// M1's host port: grid_of(p) decodes merge-group order, then sx = gx*(48-1)/(gw-1) etc.
bool build_tables(const enc_weights & w, const prepared & img, vit_tables & t, std::string & err);

// Build one graph for this geometry and stage. rope_mode 0 applies rotary from cos/sin computed on the
// host with the oracle's own formula; rope_mode 1 skips rotary entirely, which measures what rope costs
// and catches any accidental dependence on it.
//
// Upstream's ggml_rope_multi is deliberately NOT an arm here: it takes one position per patch plus
// mrope sections, our oracle needs two axes (row for pairs 0-17, column for 18-35), and guessing how
// GGML_ROPE_TYPE_VISION splits them would put an unverified API semantic inside the thing being
// measured. What ggml's vision rope does is a separate harness question (design doc 9.3).
vit_graph vit_build(fng_enc_t e, const enc_weights & w, double eps, int32_t gw, int32_t gh,
                    int stage, int rope_mode, std::string & err);
void      vit_free(vit_graph & vg);

// Rewire the cached graph's inputs and run it. *out points at the graph's own F32 buffer and stays
// valid until the graph is freed or run again.
bool vit_run(vit_graph & vg, prepared & img, const vit_tables & t, const float ** out, std::string & err);

// A graph for one block range, residual in and residual out. This is the shape the engine's step machine
// needs: it hands out ranges out of a per-step budget, and the cross-chunk state is the residual - the same
// state the device encoder carries in encoder::residual() and hands to the next card with
// begin_from_residual. first/last are [first, last) within [0, blocks); first == -2 selects the merger alone
// (residual in, [P/4][2560] out). The patch embedding is not here: it reads pixels, not a residual, so it
// stays vit_build's VIT_EMBED stage.
vit_graph vit_build_range(fng_enc_t e, const enc_weights & w, double eps, int32_t gw, int32_t gh,
                          int32_t first, int32_t last, std::string & err);

// Like vit_run, but the residual input is a caller buffer rather than the image's patch rows.
bool vit_run_range(vit_graph & vg, const float * res, const vit_tables & t, const float ** out, std::string & err);

// The projector on the host's CPU, driven exactly the way vision_service drives enc_[2]: embed, then block
// ranges, then merge. A graph is cached per (geometry, range); the residual between calls lives in res_, so
// a chunk's cost is one graph run and nothing else. Chunks are cut at chunk_ blocks so a step's budget
// bounds the time the encoder holds the thread, which is the whole point of slicing in the first place.
class encoder_host final {
  public:
    encoder_host() = default;
    ~encoder_host() { reset(); }
    encoder_host(const encoder_host &) = delete;
    encoder_host & operator=(const encoder_host &) = delete;

    // cpus (--fnfl-vision-host-cpus N): 0 leaves placement alone. See host_affinity.h for what N does and for
    // the two reasons it is a measured knob rather than a guarantee.
    bool init(const enc_weights & w, double eps, int32_t threads, int32_t cpus, std::string & err);
    void reset();

    // What --fnfl-vision-host-cpus asked for, in one line, for the load banner. Empty when it asked for nothing.
    const std::string & affinity_note() const { return aff_note_; }
    // What it actually did, once an encode ran: the mask the encoding thread read back from /proc while confined.
    // Empty until the first encode that applied one.
    const std::string & affinity_observed() const { return aff_seen_; }
    void                observe_affinity(const std::string & seen) {
        if (aff_seen_.empty() && !seen.empty()) {
            aff_seen_ = seen;
        }
    }
    int32_t                cpus_requested() const { return cpus_; }
    const std::vector<int> & cpu_places() const { return cpu_places_; }

    bool embed(const prepared & img, std::string & err);              // patch rows -> residual_
    bool run_blocks(int32_t first, int32_t last, std::string & err);  // residual -> residual, in chunks
    bool merge(float * out, std::string & err);                       // residual -> [P/4][2560]

    int32_t image_token_rows() const { return gw_ * gh_ / 4; }        // rows merge produced, if any
    int32_t threads() const { return threads_; }
    size_t  graph_bytes() const { return graph_bytes_; }              // what cached graphs reserve
    int32_t graphs() const { return int32_t(cache_.size()); }

  private:
    struct key {
        int32_t gw = 0, gh = 0, first = 0, last = 0;
        bool operator==(const key & o) const {
            return gw == o.gw && gh == o.gh && first == o.first && last == o.last;
        }
    };
    vit_graph * cached(const key & k, std::string & err);   // builds on a miss, evicting the oldest past the cap

    fng_enc_t             enc_ = nullptr;
    const enc_weights * fw_ = nullptr;
    double                eps_ = 1e-6;
    int32_t               threads_ = 8;
    std::string           aff_note_;      // what --fnfl-vision-host-cpus asked for, for the banner
    std::string           aff_seen_;      // the encoding thread's mask, read back while confined
    int32_t               cpus_ = 0;      // --fnfl-vision-host-cpus N, kept for the scope that applies it
    std::vector<int>      cpu_places_;    // the CPU numbers behind that note
    int32_t               gw_ = 0, gh_ = 0;
    int32_t               chunk_ = 9;     // blocks per graph: three of them cover the encoder
    size_t                graph_bytes_ = 0;
    std::vector<float>    res_;           // (1152, P): the carried residual
    vit_tables            tab_;
    std::vector<std::pair<key, vit_graph>> cache_;
};

}  // namespace fn::vision::host
