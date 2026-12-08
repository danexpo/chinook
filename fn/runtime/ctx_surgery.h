#pragma once

// PoC Stream E: non-destructive context surgery. Host-side bookkeeping only (no device memory, no model): the runtime
// uploads the mask and acts on the plans.
//
// 1. span_registry: the logical spans of a context (a system prompt, a user turn, a tool's output, ...) over its cells
//    (cell c holds token position c). Evicting a span does not move anything: the cells after it keep their positions,
//    so no rotary position and no KV entry is recomputed or invalidated. Instead the QSA blocks (4 cells) the evicted
//    spans cover whole are set in a tombstone bitmask, which fn::qsa::select_args::tombstone_bits takes: the selection
//    then never picks an evicted block and attention never reads one.
//      - A cell is dead when at least one evicted span covers it and no live span (pinned or not) does; a cell no span
//        covers is live. A block is tombstoned when all 4 of its cells are dead and it lies inside the context. So a
//        span's partial boundary blocks stay live until their other cells die too (two adjacent evicted spans that
//        share a block tombstone it together), and an evicted span never harms a live neighbour or an overlapping live
//        span.
//      - A pinned span refuses eviction (pin_span(id, false) first).
//      - Eviction is reversible (restore_span) until a page holding one of the span's tombstoned blocks has been
//        reclaimed (mark_reclaimed): the KV is only hidden, not freed, until then.
//      - reclaimable_pages(page_cells) lists the logical pages (page p: cells p * page_cells .. + page_cells - 1, a
//        multiple of 4, inside the context) whose blocks are all tombstoned: kv_pool may unmap their physical pages at
//        once. The selection never picks their blocks, so nothing reads them after the unmap.
//    Cost: two 16-bit coverage counts a cell (4 bytes a cell: 4 MiB at 1M cells) and the mask (1 bit a block);
//    register, evict and restore are O(span cells), truncate O(cells cut).
//
// 2. head_locality_tracker: an online classifier of each (layer, head)'s attention locality from the attention mass it
//    puts on three position buckets: sink (pos < sink_len), recent (pos >= cur_pos - recent_win) and distant (the
//    rest). Per head an EMA of each bucket's share (bias-corrected: the running mean while 1 / samples > alpha); after warmup samples a head is streaming when its distant share is
//    below stream_enter and retrieval when above it, with hysteresis: a streaming head turns retrieval only above
//    stream_exit (> stream_enter), a retrieval head turns streaming only below stream_enter, and either flip needs
//    confirm consecutive samples past the threshold (so a head does not flap on a noisy sample). plan() emits a
//    kv_budget_plan: every head's class and the KV bytes saved if the streaming heads keep only sink_len + recent_win
//    cells.
//
// Not thread-safe: one owner per context.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::runtime {

constexpr int32_t ctx_block_cells = 4; // fn::qsa::ratio: cells a QSA block

struct ctx_span {
    int32_t id = -1;
    std::string label;
    int32_t start_tok = 0; // first cell
    int32_t end_tok = 0;   // one past the last cell
    bool pinned = false;
    bool evicted = false;
};

struct ctx_surgery_stats {
    int64_t context_tokens = 0;    // cells in the context (length())
    int64_t live_tokens = 0;       // cells attention can still see (outside tombstoned blocks)
    int64_t evicted_tokens = 0;    // dead cells (in evicted spans and no live one)
    int64_t boundary_tokens = 0;   // dead cells that sit in live blocks (partial boundary blocks): still read
    int64_t tombstoned_blocks = 0; // blocks set in the mask
    int64_t reclaimable_pages = 0; // pages all tombstoned, not yet reclaimed (reclaimable_pages() only)
    int64_t reclaimed_pages = 0;   // pages marked reclaimed
    int32_t spans = 0, evicted_spans = 0, pinned_spans = 0;
};

struct ctx_reclaim_plan {
    int32_t page_cells = 0;
    std::vector<int32_t> pages; // logical pages whose blocks are all tombstoned, ascending (not yet reclaimed)
    ctx_surgery_stats stats;
};

class span_registry {
  public:
    // capacity: the most cells the context may hold (a multiple of 4, at most 1 << 24)
    explicit span_registry(int32_t capacity = 262144);

    int32_t capacity() const { return capacity_; }
    int32_t length() const { return length_; }
    // the context grows to n cells (a no-op when n <= length); cells no span covers are live
    bool extend(int32_t n);

    // a new live span over cells [start_tok, end_tok) (extends the context to end_tok); -1 when the range is empty or
    // outside 0 .. capacity
    int32_t register_span(int32_t start_tok, int32_t end_tok, bool pinned = false, const std::string & label = "");
    bool pin_span(int32_t id, bool pinned);
    // false (nothing changed) for an unknown or pinned span; true for an evicted one (already done)
    bool evict_span(int32_t id);
    // undo an eviction; false when one of the span's tombstoned blocks is in a reclaimed page (its KV is gone)
    bool restore_span(int32_t id);
    const ctx_span * span(int32_t id) const;
    const std::vector<ctx_span> & spans() const { return spans_; }

    bool block_dead(int32_t b) const { return (tomb_[size_t(b) >> 5] >> (b & 31)) & 1u; }
    bool block_lost(int32_t b) const { return b >= 0 && size_t(b >> 5) < lost_.size() && ((lost_[size_t(b) >> 5] >> (b & 31)) & 1u) != 0; }
    // true when length() % 4 != 0 lands inside a block whose KV page was already reclaimed (tail cells need recompute)
    bool tail_lost() const { return (length_ % ctx_block_cells) != 0 && block_lost(length_ / ctx_block_cells); }
    bool cell_dead(int32_t c) const { return dead_cov_[size_t(c)] > 0 && live_cov_[size_t(c)] == 0; }
    // the mask for fn::qsa::select_args::tombstone_bits: fn::qsa::tomb_words(capacity) words, block b at bit b
    const std::vector<uint32_t> & tombstone_words() const { return tomb_; }
    // the mask's words changed since the last call: [lo, hi) (lo == hi: none); clears the record. The runtime
    // uploads just those words.
    void take_dirty(int32_t & lo, int32_t & hi);

    // pages of page_cells cells (a multiple of 4) wholly inside the context whose blocks are all tombstoned and that
    // are not reclaimed yet; empty with page_cells 0 in the plan for a bad page_cells
    ctx_reclaim_plan reclaimable_pages(int32_t page_cells) const;
    // the runtime unmapped these pages (of the same page_cells every call; false and nothing changed otherwise or for
    // a page that is not all tombstoned)
    bool mark_reclaimed(int32_t page_cells, const std::vector<int32_t> & pages);
    bool page_reclaimed(int32_t page) const;

    // keep cells [0, new_len): spans past it are dropped, spans across it are cut, the blocks past it are live again;
    // reclaimed pages holding a cell at or past new_len leave the reclaimed set and are returned in remap (the
    // runtime maps them again before the context grows back into them)
    void truncate(int32_t new_len, std::vector<int32_t> * remap = nullptr);
    void reset();

    ctx_surgery_stats stats() const;

  private:
    void cover(int32_t start, int32_t end, int32_t d_live, int32_t d_dead);
    void refresh_blocks(int32_t start, int32_t end); // recompute the mask over the blocks cells [start, end) touch
    bool page_all_dead(int32_t page, int32_t page_cells) const;

    int32_t capacity_ = 0;
    int32_t length_ = 0;
    std::vector<ctx_span> spans_; // spans_[id]; a dropped span keeps its slot with an empty range
    std::vector<uint16_t> live_cov_, dead_cov_;
    std::vector<uint32_t> tomb_;
    std::vector<uint32_t> lost_; // blocks whose KV page was reclaimed (cannot be revived even after a straddling truncate)
    int32_t dirty_lo_ = 0, dirty_hi_ = 0;
    int32_t reclaim_page_cells_ = 0;
    std::vector<uint8_t> reclaimed_; // a byte a page of reclaim_page_cells_
};

// ---- per-head attention locality ----

enum class head_class : uint8_t { unknown = 0, streaming = 1, retrieval = 2 };
const char * head_class_name(head_class c);

struct head_locality_config {
    int32_t n_layers = 0;
    int32_t n_heads = 0;
    int32_t sink_len = 64;
    int32_t recent_win = 2048;
    float ema_alpha = 0.05f;     // weight of a new sample
    int32_t warmup = 32;         // samples before a head is classified
    float stream_enter = 0.03f;  // distant share below it: streaming
    float stream_exit = 0.08f;   // a streaming head turns retrieval only above it
    int32_t confirm = 12;        // consecutive samples past the threshold before a flip
};

struct head_state {
    float ema_sink = 0.0f, ema_recent = 0.0f, ema_distant = 0.0f;
    int32_t samples = 0;
    int32_t pending = 0; // consecutive samples that argue for the other class
    int32_t flips = 0;   // class changes after the first classification
    head_class cls = head_class::unknown;
};

struct kv_budget_plan {
    int32_t n_layers = 0, n_heads = 0;
    int64_t context_tokens = 0;
    int64_t keep_tokens = 0; // a streaming head's cells: min(context, sink_len + recent_win)
    int32_t streaming = 0, retrieval = 0, unknown = 0;
    std::vector<head_class> cls; // [layer * n_heads + head]
    std::vector<float> distant;  // the EMA distant share, same order
    int64_t full_bytes = 0;      // every head at the full context
    int64_t planned_bytes = 0;   // streaming heads at keep_tokens
    int64_t saved_bytes = 0;
    double saved_fraction = 0.0;
    int64_t flips = 0; // total class changes so far (hysteresis check)
};

class head_locality_tracker {
  public:
    explicit head_locality_tracker(const head_locality_config & cfg);

    const head_locality_config & config() const { return cfg_; }
    // one step's attention masses of a head (any non-negative scale; normalized here)
    void observe(int32_t layer, int32_t head, float sink, float recent, float distant);
    // the same from one query's attention probabilities p[i] at key positions pos[i], the query at cur_pos
    void observe_attention(int32_t layer, int32_t head, const float * p, const int32_t * pos, int32_t n,
                           int32_t cur_pos);
    // the bucket of a key position for a query at cur_pos: 0 sink, 1 recent, 2 distant
    int32_t bucket(int32_t pos, int32_t cur_pos) const;

    const head_state & state(int32_t layer, int32_t head) const { return heads_[size_t(layer * cfg_.n_heads + head)]; }
    head_class classify(int32_t layer, int32_t head) const { return state(layer, head).cls; }
    // bytes_per_token_head: the KV bytes one head of one layer holds a cell (K and V)
    kv_budget_plan plan(int64_t context_tokens, int64_t bytes_per_token_head) const;
    void reset();

  private:
    head_locality_config cfg_;
    std::vector<head_state> heads_;
};

} // namespace fn::runtime
