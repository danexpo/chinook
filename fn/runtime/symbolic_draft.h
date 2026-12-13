#pragma once

// Bit-exact W<=7 CPU Symbolic Refactor Drafter (Phase 1).
// Pure standard C++17: zero ggml/llama/CUDA/HIP headers.
//
// Reads ONLY:
//   1. Prompt tokens (indexed once when a prompt finishes prefill) to extract source code blocks.
//   2. Committed output tokens of the current assistant turn (synced incrementally).
//
// Infers high-precision mechanical transforms strictly from committed output prefix vs prompt source:
//   - symbol_rename: consistent 1-to-1 identifier replacement
//   - field_rename: member access (.old / ->old / self.old / this->old) or declared field rename
//   - sig_add / sig_reorder: function parameter addition or reorder + call-site rewrite
//
// Strict anti-false-positive gating:
//   - Minimum line-context alignment score before triggering
//   - Zero tolerance for control-flow or semantic/multi-line unexplained edits
//   - Automatic per-turn disengagement after 2 consecutive misses (accepted == 0)
//     or rolling acceptance < 25% over the last 3 symbolic rounds

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fn::runtime {

struct symbolic_tokenizer {
    // Convert one token ID to its UTF-8 piece (special=false).
    std::function<std::string(int32_t)> token_to_piece;
    // Tokenize UTF-8 text into token IDs (add_special=false, parse_special=false).
    std::function<std::vector<int32_t>(const std::string &)> encode;

    bool valid() const { return static_cast<bool>(token_to_piece) && static_cast<bool>(encode); }
};

enum class symbolic_lang : int32_t {
    unknown = 0,
    python,
    cpp,
    typescript,
    go,
};

enum class symbolic_rule_kind : int32_t {
    none = 0,
    symbol_rename,
    field_rename,
    sig_reorder,
    sig_add,
};

const char * symbolic_rule_name(symbolic_rule_kind k);

struct symbolic_stats {
    int64_t rounds = 0;
    int64_t proposals = 0;
    int64_t accepted = 0;
    int64_t disengagements = 0;
    int64_t bpe_fallbacks = 0;
    bool disengaged = false;
    std::string disengage_reason;
    std::string rule_kind;
};

struct symbolic_func_header {
    std::string name;
    std::vector<std::string> params_raw;
    std::vector<std::string> param_names;
    std::string ret_type;
    std::string prefix; // text before '('
    std::string suffix; // text after matching ')'
    size_t open_idx = 0;
    size_t close_idx = 0;
};

struct symbolic_source_block {
    symbolic_lang lang = symbolic_lang::unknown;
    std::vector<std::string> lines;
    std::unordered_set<std::string> declared_funcs;
    std::unordered_set<std::string> declared_fields;
    std::unordered_map<std::string, int32_t> ident_counts;
    std::unordered_map<size_t, symbolic_func_header> func_headers;
    struct func_range {
        size_t start_line = 0;
        size_t end_line = 0;
        symbolic_func_header hdr;
    };
    std::vector<func_range> func_blocks;
};

class symbolic_drafter {
  public:
    symbolic_drafter() = default;

    void set_tokenizer(symbolic_tokenizer tok);
    void set_enabled(bool on) { enabled_ = on; }
    bool enabled() const { return enabled_ && tok_.valid(); }

    // Clear all prompt and turn state.
    void reset();

    // Index source code blocks from the prompt tokens [0 .. prompt_len) and reset turn state.
    void on_prompt_ready(const std::vector<int32_t> & prompt_tokens);

    // Direct text indexing helper (primarily for unit tests).
    void on_prompt_text_ready(const std::string & prompt_text);

    // Notify that the ledger was cut/rewound to total_tokens (keeps prompt index if >= prompt_len).
    void on_truncate(size_t total_tokens);

    // Propose up to max_draft token IDs given the slot's full ledger token vector (prompt + committed output).
    // Returns number of proposed tokens written to out (0..max_draft).
    int32_t propose(const std::vector<int32_t> & ledger_tokens, int32_t max_draft, int32_t * out);

    // Propose directly from committed output tokens (after on_prompt_text_ready; convenient for tests).
    int32_t propose_from_output(const std::vector<int32_t> & committed_output, int32_t max_draft, int32_t * out);

    // Record verification outcome of a symbolic round (updates stats and anti-FP disengagement guard).
    void observe_round(int32_t proposed, int32_t accepted);

    const symbolic_stats & stats() const { return stats_; }
    size_t num_indexed_blocks() const { return blocks_.size(); }
    bool disengaged() const { return stats_.disengaged; }

  private:
    struct sig_add_rule {
        int32_t insert_pos = -1; // 0 = prepend, -1 = append
        std::string param_decl;
        std::string param_name;
        bool has_default = false;
        bool has_call_arg = false;
        std::string call_arg_expr;
    };

    struct refactor_state {
        bool triggered = false;
        symbolic_rule_kind rule_kind = symbolic_rule_kind::none;
        std::unordered_map<std::string, std::string> rename_map;        // whole-word symbol/declared-field rename
        std::unordered_map<std::string, std::string> member_rename_map; // strict .field / ->field only rename
        std::unordered_map<std::string, std::vector<int32_t>> reorder_rules;
        std::unordered_map<std::string, sig_add_rule> sig_add_rules;
        bool propagate_wrappers = false;
        std::string propagate_seed_fn;
        std::unordered_set<std::string> wrapper_fns;
        bool permanent_mismatch = false;
        int32_t aligned_lines = 0;
        int32_t exact_anchor_lines = 0;
        int32_t compared_lines = 0;
        int32_t unexplained_edits = 0;
        int32_t control_flow_edits = 0;
        size_t orig_cursor = 0;
        std::string abstained_reason;
    };

    std::string decode_token_cached(int32_t id);
    std::string decode_slice(const int32_t * ids, size_t n);
    void index_prompt_text(const std::string & prompt_text);
    void reset_turn_state();
    void reset_incremental_scan();
    void disengage(const std::string & reason);

    refactor_state infer_state(const symbolic_source_block & blk,
                               const std::vector<std::string> & completed_lines) const;
    std::string project_window(const symbolic_source_block & blk,
                               const refactor_state & st,
                               bool include_closing_fence,
                               size_t max_lines) const;
    int32_t propose_impl(const int32_t * out_toks, size_t n_out_toks, int32_t max_draft, int32_t * out);

    symbolic_tokenizer tok_;
    bool enabled_ = false;
    std::unordered_map<int32_t, std::string> piece_cache_;

    size_t prompt_len_ = 0;
    std::vector<symbolic_source_block> blocks_;

    // Incremental output tracking for current turn (O(1) amortized line & fence scan per token)
    size_t synced_out_toks_ = 0;
    std::string committed_text_;
    size_t parsed_line_pos_ = 0;
    size_t fence_count_ = 0;
    bool has_fence_ = false;
    bool fence_open_ = false;
    size_t active_code_start_ = 0;
    std::vector<std::string> completed_lines_;

    // Cached alignment state keyed by (code_start_pos, completed_line_count)
    size_t cached_code_start_ = static_cast<size_t>(-1);
    size_t cached_completed_count_ = static_cast<size_t>(-1);
    int32_t cached_block_idx_ = -1;
    std::vector<uint8_t> dead_blocks_;
    refactor_state cached_state_;

    // Anti-FP runtime feedback state
    int32_t consecutive_misses_ = 0;
    int32_t recent_prop_[3] = {0, 0, 0};
    int32_t recent_acc_[3] = {0, 0, 0};
    int32_t recent_count_ = 0;
    int32_t recent_pos_ = 0;

    symbolic_stats stats_;
};

} // namespace fn::runtime
