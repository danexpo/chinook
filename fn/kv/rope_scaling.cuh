#pragma once

// Unified RoPE context scaling for the KV substrate: YaRN, Dynamic NTK and Dual-Chunk Attention (DCA) position mapping.
// Host and device: the functions are __host__ __device__ under nvcc / hipcc and plain inline in a host-only C++ file,
// so an engine's .cpp can hold a rope_cfg and its kernels can evaluate it. The FP64 reference is fn/kv/kv_fwht_ref.cpp.
//
// All modes act on NeoX-style rotary pairs (pair, pair + n_rot / 2) over the first n_rot dims, pair = 0 .. n_rot/2 - 1,
// with the base inverse frequency theta_p = freq_base ^ (-2 p / n_rot). factor == 1 (or mode none) returns exactly
// that expression, so a scaled kernel run at factor 1 is bit-identical to standard NeoX RoPE.
//
//   yarn: the Hugging Face / llama.cpp convention. Correction dims low = floor(cd(beta_fast)),
//         high = ceil(cd(beta_slow)) with cd(b) = n_rot ln(orig_ctx / (2 pi b)) / (2 ln freq_base), clamped to
//         [0, n_rot - 1]; ramp(p) = clamp((p - low) / (high - low), 0, 1); theta'_p = theta_p / s * ramp + theta_p *
//         (1 - ramp). Attention temperature mscale = 0.1 ln(s) + 1 multiplies cos and sin (so the rotary part of q.k
//         scales by mscale^2, as in both references).
//   ntk:  Dynamic NTK (Hugging Face "dynamic"): for a token at position pos with L = pos + 1 > orig_ctx, base' =
//         freq_base * (s L / orig_ctx - (s - 1)) ^ (n_rot / (n_rot - 2)); positions inside orig_ctx are unchanged.
//         Each token is rotated with the base of its own length (cached keys keep theirs, as in the reference).
//   dca:  Dual-Chunk Attention (Qwen2.5-1M / vLLM convention): chunk length Lc = dca_chunk - dca_local. A key at k is
//         rotated at k mod Lc. A query at q is rotated three ways and the one used depends on the key's chunk:
//           same chunk (intra):          q mod Lc                   -> relative distance q - k exactly
//           previous chunk (successive): min(q mod Lc + Lc, chunk)   -> q - k exactly until clamped at chunk
//           older chunks (inter):        chunk                       -> chunk - (k mod Lc), in (local, chunk]
//         so every relative distance the model sees stays within the pretrained chunk.

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_runtime.h>
#define FN_KV_HD __host__ __device__ __forceinline__
#else
#define FN_KV_HD inline
#endif

namespace fn::kv {

enum rope_mode : int32_t {
    rope_none = 0,
    rope_yarn = 1,
    rope_ntk  = 2,
    rope_dca  = 3,
};

struct rope_cfg {
    int32_t mode      = rope_none;
    float   factor    = 1.0f;   // s: context extension factor (yarn, ntk)
    int32_t orig_ctx  = 0;      // pretrained context: YaRN correction dims, Dynamic NTK threshold
    float   beta_fast = 32.0f;  // YaRN
    float   beta_slow = 1.0f;   // YaRN
    float   mscale    = 1.0f;   // YaRN attention temperature on cos/sin (rope_cfg_finalize)
    float   yarn_low  = 0.0f;   // YaRN ramp start (pair index, rope_cfg_finalize)
    float   yarn_high = 0.0f;   // YaRN ramp end
    int32_t dca_chunk = 0;      // DCA chunk_size
    int32_t dca_local = 0;      // DCA local_size
};

// true when the config changes nothing (the engine keeps its original kernels)
inline bool rope_is_identity(const rope_cfg & c) {
    return c.mode == rope_none || ((c.mode == rope_yarn || c.mode == rope_ntk) && c.factor == 1.0f);
}

// Fills the derived fields (mscale, YaRN correction dims). Host only.
inline void rope_cfg_finalize(rope_cfg & c, float freq_base, int32_t n_rot) {
    c.mscale    = 1.0f;
    c.yarn_low  = 0.0f;
    c.yarn_high = 0.0f;
    if (c.mode == rope_yarn && c.factor > 1.0f && c.orig_ctx > 0 && n_rot > 0) {
        const double kPi = 3.14159265358979323846;
        auto cd = [&](double b) {
            return static_cast<double>(n_rot) * std::log(static_cast<double>(c.orig_ctx) / (b * 2.0 * kPi)) /
                   (2.0 * std::log(static_cast<double>(freq_base)));
        };
        double lo = std::floor(cd(c.beta_fast));
        double hi = std::ceil(cd(c.beta_slow));
        if (lo < 0.0) lo = 0.0;
        if (hi > n_rot - 1) hi = n_rot - 1;
        if (lo == hi) hi += 0.001;
        c.yarn_low  = static_cast<float>(lo);
        c.yarn_high = static_cast<float>(hi);
        c.mscale    = static_cast<float>(0.1 * std::log(static_cast<double>(c.factor)) + 1.0);
    }
}

// Base inverse frequency, written exactly as the unscaled kernels write it
FN_KV_HD float rope_base_theta(float freq_base, int32_t pair, int32_t n_rot) {
    return powf(freq_base, -2.0f * static_cast<float>(pair) / static_cast<float>(n_rot));
}

// Inverse frequency of rotary pair `pair` for a token at position pos (pos only matters for ntk)
FN_KV_HD float rope_theta(const rope_cfg & c, float freq_base, int32_t pair, int32_t n_rot, int32_t pos) {
    if (c.mode == rope_yarn && c.factor > 1.0f) {
        const float theta = rope_base_theta(freq_base, pair, n_rot);
        float r = (static_cast<float>(pair) - c.yarn_low) / (c.yarn_high - c.yarn_low);
        r = r < 0.0f ? 0.0f : (r > 1.0f ? 1.0f : r);
        return (theta / c.factor) * r + theta * (1.0f - r);
    }
    if (c.mode == rope_ntk && c.factor > 1.0f && c.orig_ctx > 0 && pos + 1 > c.orig_ctx) {
        const float len   = static_cast<float>(pos + 1);
        const float alpha = c.factor * len / static_cast<float>(c.orig_ctx) - (c.factor - 1.0f);
        const float base  = freq_base * powf(alpha, static_cast<float>(n_rot) / static_cast<float>(n_rot - 2));
        return powf(base, -2.0f * static_cast<float>(pair) / static_cast<float>(n_rot));
    }
    return rope_base_theta(freq_base, pair, n_rot);
}

// cos/sin multiplier (YaRN attention temperature; 1 otherwise)
FN_KV_HD float rope_mscale(const rope_cfg & c) {
    return (c.mode == rope_yarn && c.factor > 1.0f) ? c.mscale : 1.0f;
}

// ---- Dual-Chunk Attention index mapping ----

FN_KV_HD int32_t dca_len(const rope_cfg & c) {
    return c.dca_chunk - c.dca_local;
}

// position a key at absolute position k is rotated at
FN_KV_HD int32_t dca_k_pos(const rope_cfg & c, int32_t k) {
    return k % dca_len(c);
}

// 0 = same chunk (intra), 1 = previous chunk (successive), 2 = older (inter), for query q and key k <= q
FN_KV_HD int32_t dca_class(const rope_cfg & c, int32_t q, int32_t k) {
    const int32_t lc = dca_len(c);
    const int32_t dq = q / lc - k / lc;
    return dq < 2 ? dq : 2;
}

// position a query at absolute position q is rotated at, for key class cls
FN_KV_HD int32_t dca_q_pos(const rope_cfg & c, int32_t q, int32_t cls) {
    const int32_t lc = dca_len(c);
    const int32_t qi = q % lc;
    if (cls == 0) return qi;
    if (cls == 1) return qi + lc < c.dca_chunk ? qi + lc : c.dca_chunk;
    return c.dca_chunk;
}

// effective relative distance the model sees between query q and key k <= q
FN_KV_HD int32_t dca_rel(const rope_cfg & c, int32_t q, int32_t k) {
    return dca_q_pos(c, q, dca_class(c, q, k)) - dca_k_pos(c, k);
}

} // namespace fn::kv
