#pragma once

// Host-CPU Muse Glimmer 1.5 ViT-G/14 vision encoder (0 MiB VRAM) + LRU embedding cache.
// Pure C++ host interface (zero CUDA/HIP or ggml headers; complies with fn/tools/check-includes.py).
//
// Reads mmproj-Muse-Glimmer-1.5-30B-*.gguf (clip.vision.projector_type == "muse-glimmer-1.5" or "muse-glimmer")
// keeping Q4_1 / Q8_0 / BF16 / F32 weights compact in host RAM, and executes the 50-layer ViT with:
//   - temporal patch conv sum (v.patch_embd.weight + v.patch_embd.weight.1) for images
//   - bilinear-interpolated learned position embeddings
//   - sparse 32x32 window grouping (every 4th + last layer global)
//   - exact 1-indexed 2D NORM RoPE (theta = 10000)
//   - exact erf GELU, 2x2 pixel-shuffle downsample, and 3-layer 6144->4096->4096->6656 MLP
//   - fn::runtime::vision_embedding_cache LRU cache for instant repeat hits

#include "fn/vision/image.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::vision::muse {

// Muse Glimmer 1.5 special vision token IDs (verified from Muse-Glimmer-1.5-30B GGUF)
constexpr int32_t     k_patch_token_id = 200092; // <|patch|>
constexpr const char * k_image_start    = "<|image_start|>";
constexpr const char * k_image_end      = "<|image_end|>";

struct prepared_image {
    size2              src;             // decoded W x H
    size2              size;            // resized W x H (multiples of 28)
    int32_t            gw = 0, gh = 0;  // patch grid (W/14, H/14)
    int32_t            nx = 0, ny = 0;  // merged token grid (gw/2, gh/2)
    std::vector<float> patches;         // [gw * gh][3 * 14 * 14 = 588] F32 normalized patches
    uint64_t           digest     = 0;  // encoded bytes + resized geometry hash
    uint64_t           patch_hash = 0;  // normalized patch floats hash (collision guard)
};

// Bounded JPEG/PNG decode, aspect-ratio-preserving resize (align 28, max_tokens <= 1024), normalize, cut 14x14 patches.
status prepare_image(const uint8_t * data, size_t n, const limits & lim, int32_t max_tokens,
                     prepared_image & out);

class host_encoder {
public:
    host_encoder();
    ~host_encoder();
    host_encoder(const host_encoder &)             = delete;
    host_encoder & operator=(const host_encoder &) = delete;

    bool load(const std::string & mmproj_path, int32_t threads, int32_t cpus, int32_t cache_mb, std::string & err);
    bool ready() const;
    int32_t max_tokens() const;
    int32_t proj_dim() const;

    // Encode a prepared image into [nx * ny, proj_dim] F32 embeddings (with host-RAM LRU cache lookup/insert).
    bool encode(const prepared_image & img, std::shared_ptr<const std::vector<float>> & out, std::string & err);

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace fn::vision::muse
