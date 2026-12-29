// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Endless Entropy / Chinook contributors
#pragma once

// Host-CPU Pixtral / Mistral 5 Nano ViT vision encoder (0 MiB VRAM) + LRU embedding cache.
// Pure C++ host interface (zero CUDA/HIP or ggml headers; complies with fn/tools/check-includes.py).
//
// Reads Pixtral mmproj GGUFs (clip.projector_type == "pixtral"), such as NemoChonk-Nano-95B's
// 30-layer ViT (D=2048, FFN=6144, 16H, 14x14 patches, 2x2 spatial patch merger, 3072-d MLP + [IMG_BREAK]),
// keeping BF16 / F16 / F32 / Q8_0 / Q4_1 weights in host RAM and executing via fn/borrowed/ggml/bridge.h.

#include "fn/vision/image.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::vision::pixtral {

// Mistral / Tekken vision token IDs (verified from NemoChonk-Nano-95B GGUF tokenizer)
constexpr int32_t      k_img_token_id     = 10;          // [IMG]
constexpr const char * k_image_start      = "";          // no start wrapper tag in Tekken Pixtral format
constexpr const char * k_image_end        = "[IMG_END]"; // token 13
constexpr int32_t      k_default_max_toks = 1024;        // default merged-token cap (0 = full preproc_image_size)

struct prepared_image {
    size2              src;              // decoded W x H
    size2              size;             // resized W x H (multiples of patch_size * merge_size)
    int32_t            patch_size = 14;
    int32_t            merge_size = 2;
    int32_t            gw = 0, gh = 0;   // patch grid (W / patch_size, H / patch_size)
    int32_t            nx = 0, ny = 0;   // merged token grid (gw / merge_size, gh / merge_size)
    int32_t            n_tokens = 0;     // output embedding rows: ny * nx + (has_img_break ? ny - 1 : 0)
    std::vector<float> patches;          // [gw * gh][3 * patch_size * patch_size] F32 normalized patches
    uint64_t           digest     = 0;   // encoded bytes + resized geometry hash
    uint64_t           patch_hash = 0;   // normalized patch floats hash (collision guard)
};

class host_encoder {
public:
    host_encoder();
    ~host_encoder();
    host_encoder(const host_encoder &)             = delete;
    host_encoder & operator=(const host_encoder &) = delete;

    bool load(const std::string & mmproj_path, int32_t threads, int32_t cpus, int32_t cache_mb, std::string & err);
    bool ready() const;

    int32_t proj_dim() const;
    int32_t patch_size() const;
    int32_t merge_size() const;
    int32_t preproc_image_size() const;
    bool    has_img_break() const;

    // Decode JPEG/PNG, resize with OpenCV bicubic preserving aspect ratio, normalize with mmproj mean/std, cut patches.
    status prepare_image(const uint8_t * data, size_t n, const limits & lim, prepared_image & out) const;

    // Encode a prepared image into [n_tokens, proj_dim] F32 embeddings (with host-RAM LRU cache lookup/insert).
    bool encode(const prepared_image & img, std::shared_ptr<const std::vector<float>> & out, std::string & err);

    // Deterministic host-CPU self-test verifying resize/cap, 2D RoPE, 2x2 spatial unfold, and [IMG_BREAK] splice.
    static bool self_test(std::string & err);

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

} // namespace fn::vision::pixtral
