// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Endless Entropy / Chinook contributors
// IQ2/IQ3/IQ4_XS/Q2_K..Q6_K LatentMoE GPU kernels for Mistral 5 Nano (CUDA sm_70 + ROCm HIP Wave32).
#pragma once

#include "nemochonk_types.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace fn::nemochonk {

// Read-only GPU copies of the 6 GGUF IQ/IQ4_NL lookup tables from fn/kernels/experts/grids.h (~17 KiB/card).
struct NemochonkIqGrids {
    const uint64_t * iq2xxs        = nullptr; // [256]
    const uint64_t * iq2xs         = nullptr; // [512]
    const uint64_t * iq2s          = nullptr; // [1024]
    const uint32_t * iq3xxs        = nullptr; // [256]
    const uint32_t * iq3s          = nullptr; // [512]
    const int8_t   * kvalues_iq4nl = nullptr; // [16]
};

// Allocate and upload the IQ lookup tables on the current device (appends device pointer to allocs).
bool upload_iq_grids(NemochonkIqGrids & out, std::vector<void *> & allocs);

// B=1 decode: latent[D_lat] -> soft_relu_sqr -> qh_out[top_k, F_loc/32] (BlockQ8_1).
// When exp_ptrs != nullptr, expert e's up weights live at exp_ptrs[e] + 0; otherwise contiguous w_up[e * up_bytes].
void launch_iq_moe_up(
        ExpertFmt up_fmt,
        const uint8_t * w_up,
        const float * latent_in,
        const int32_t * exp_ids,
        BlockQ8_1 * qh_out,
        const NemochonkIqGrids & grids,
        int top_k, int D_lat, int F_loc, float relu_clamp,
        cudaStream_t stream,
        const uint8_t * const * exp_ptrs = nullptr);

// B=1 decode: qh_in[top_k, F_loc/32] -> partials[top_k, D_lat] -> deterministic top_k reduce into out[D_lat].
// When exp_ptrs != nullptr, expert e's down weights live at exp_ptrs[e] + dn_byte_off; otherwise w_dn[e * dn_bytes].
void launch_iq_moe_down_accum(
        ExpertFmt dn_fmt,
        const uint8_t * w_dn,
        const BlockQ8_1 * qh_in,
        const int32_t * exp_ids,
        const float * exp_w,
        float * partials,
        float * out,
        const NemochonkIqGrids & grids,
        int top_k, int D_lat, int F_loc, size_t dn_byte_off,
        cudaStream_t stream,
        const uint8_t * const * exp_ptrs = nullptr);

// B=4 MTP verify4: expert-grouped IQ/K-quant LatentMoE (bit-exact vs 4x B=1 decode!).
void launch_iq_grouped_moe_verify4(
        ExpertFmt up_fmt, ExpertFmt dn_fmt,
        const uint8_t * w_up, const uint8_t * w_dn,
        const float * latent4,
        const int32_t * exp_offsets, const int32_t * sorted_tok, const int32_t * sorted_slot,
        const float * sorted_w,
        BlockQ8_1 * qx4, BlockQ8_1 * qh_sorted, float * partials4, float * out4,
        const NemochonkIqGrids & grids,
        int top_k, int n_expert, int D_lat, int F_loc, size_t dn_byte_off, float relu_clamp,
        cudaStream_t stream,
        const uint8_t * const * exp_ptrs = nullptr);

// Batched prefill (B <= pf_max_b): expert-grouped register-tiled IQ/K-quant LatentMoE (bit-exact vs B=1!).
void launch_iq_grouped_moe_prefill(
        ExpertFmt up_fmt, ExpertFmt dn_fmt,
        const uint8_t * w_up, const uint8_t * w_dn,
        const float * latent_batch,
        const int32_t * exp_offsets, const int32_t * sorted_tok, const int32_t * sorted_slot,
        const float * sorted_w,
        const int32_t * active_exps,
        BlockQ8_1 * qx_batch, BlockQ8_1 * qh_sorted, float * partials_batch, float * out_batch,
        const NemochonkIqGrids & grids,
        int B, int top_k, int n_expert, int D_lat, int F_loc, size_t dn_byte_off, float relu_clamp,
        cudaStream_t stream,
        const uint8_t * const * exp_ptrs = nullptr);

} // namespace fn::nemochonk
