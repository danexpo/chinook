#pragma once

// Load-time GGUF v3 LoRA adapter parser and weight merger (CPU only).
// Sits in fn/borrowed/ so ggml.h/gguf.h stay behind the hub-header boundary; no ggml/llama types appear here.
//
// Supports multiple stacked --lora / --lora-scaled adapters with standard GGUF LoRA conventions:
//   - metadata: general.type = "adapter", adapter.type = "lora", general.architecture = <arch>,
//     optional adapter.lora.alpha (float; 0 or absent means scale = user_scale, else user_scale * alpha / rank)
//   - tensors:  <base>.lora_a and <base>.lora_b (F32, F16, or BF16)
//   - 2D / 3D weights [in, out, n_exp]: lora_a [in, r, n_exp], lora_b [r, out, n_exp],
//     W'[e, row, col] = W[e, row, col] + sum_i eff_scale_i * sum_k B_i[e, row, k] * A_i[e, k, col]
//   - token_embd.weight [n_embd, n_vocab]: lora_a [r, n_vocab], lora_b [r, n_embd],
//     W'[tok, embd] = W[tok, embd] + sum_i eff_scale_i * sum_k B_i[embd, k] * A_i[tok, k]

#include "fn/fnfl.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

class fnfl_lora_set {
public:
    fnfl_lora_set();
    ~fnfl_lora_set();
    fnfl_lora_set(const fnfl_lora_set &)             = delete;
    fnfl_lora_set & operator=(const fnfl_lora_set &) = delete;
    fnfl_lora_set(fnfl_lora_set &&) noexcept;
    fnfl_lora_set & operator=(fnfl_lora_set &&) noexcept;

    // Parse, validate, and mmap all adapters against expected_arch. Empty adapters list is a no-op returning true.
    bool open(const std::vector<fnfl_lora_adapter> & adapters, const std::string & expected_arch, std::string & err);

    bool                     empty() const;
    size_t                   n_adapters() const;
    size_t                   n_targets() const;
    bool                     has_target(const std::string & tensor_name) const;
    std::vector<std::string> target_names() const;

    // Human-readable startup summary of loaded adapters and target counts.
    std::string summary() const;

    // Split a merged GGUF target tensor (e.g. blk.0.attn_qkv_gate.weight) along ne[1] rows into two targets
    // (name_a gets rows [0, rows_a), name_b gets rows [rows_a, rows_a + rows_b)) sharing the same lora_a.
    // No-op returning true if merged_name is not targeted by any adapter.
    bool split_target_rows(const std::string & merged_name,
                           const std::string & name_a,
                           int64_t             rows_a,
                           const std::string & name_b,
                           int64_t             rows_b,
                           std::string &       err);

    // Eagerly check that all adapters targeting tensor_name match base shape [ne0, ne1, ne2] and that src/dst
    // formats are merge-supported. Does not mark tensor_name consumed.
    bool validate_tensor(const std::string & tensor_name,
                         const std::string & src_type_name,
                         const std::string & dst_type_name,
                         int64_t             ne0,
                         int64_t             ne1,
                         int64_t             ne2,
                         std::string &       err) const;

    // Mark tensor_name consumed (automatically called by merge_tensor / merge_2d_slice on success).
    void mark_consumed(const std::string & tensor_name);

    // Fail loud with offending tensor names if any adapter target was never merged/consumed.
    bool verify_all_consumed(std::string & err) const;

    // Full tensor merge: dequantize src_data (src_type_name) -> F32, add all adapters for tensor_name,
    // requantize into dst_out (dst_type_name). Supports 2D (ne2 == 1), 3D (ne2 > 1), and token_embd.weight.
    bool merge_tensor(const std::string &    tensor_name,
                      const uint8_t *        src_data,
                      const std::string &    src_type_name,
                      const std::string &    dst_type_name,
                      int64_t                ne0,
                      int64_t                ne1,
                      int64_t                ne2,
                      std::vector<uint8_t> & dst_out,
                      std::string &          err,
                      int32_t                n_threads = 0);

    // 2D slice merge into caller-provided buffer dst_out (size dst_bytes): merges only the selected row_ranges
    // [(r0, rn), ...] and block-aligned col_ranges [(c0, cn), ...] of a 2D base tensor [full_ne0, full_ne1].
    // Bitwise identical to merging the full tensor and then slicing along block-aligned rows and columns.
    bool merge_2d_slice(const std::string &                              tensor_name,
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
                        int32_t                                          n_threads = 0);

    // Format helpers (case-insensitive ggml type names, e.g. "q5_K" or "Q5_K").
    static bool dst_format_requires_imatrix(const std::string & dst_type_name);
    static bool format_supported_for_merge(const std::string & src_type_name,
                                           const std::string & dst_type_name,
                                           std::string &       err);

private:
    struct impl;
    std::unique_ptr<impl> p_;
};
