#pragma once

// Stream C PoC: a zero-VRAM drafter over the whole conversation. An online suffix automaton (SAM) of the committed
// token ids lives in host RAM; a speculative step asks it for the continuation of the longest suffix of the current
// context that occurred before, and drafts the tokens that followed its most recent earlier occurrence. No device
// memory, no model: the proposal is a few host lookups, so it can run beside (or instead of) a draft model and scales
// to a 1M-token window.
//
// Layout (compact flat arrays, no per-node allocation): per state its longest length, suffix link, most recent end
// position that has a continuation, and its edge block (offset, degree); the edges of a state are one contiguous
// block of 64-bit entries (token << 32 | target) kept sorted by token in a slab of power-of-two blocks (a grown block's
// old space is reused through per-size free lists). A lookup scans one cache line for a degree <= 8 and binary-searches
// a larger block, so matching a tail costs O(tail) lookups. At 1M tokens of code-like text the index holds ~1.4-1.7M
// states and ~2.3M edges (the benchmark reports the measured bytes).
//
// Recency: lastpos[v] is the most recent end position e of v's strings with e + 1 < size(): the continuation exists.
// Appending the token at position i sets it to i - 1 along the suffix-link chain of the previous prefix (the states
// whose end positions include i - 1); the walk stops after walk_cap states (default 64), so a short, very frequent
// suffix may answer with an older occurrence than the latest - never an invalid one. The longest match is always
// exact.
//
// Window: capacity tokens (at most 2M). Appending past it rebuilds the automaton over the newest capacity / 2 tokens
// (amortised O(1) a token). truncate() rebuilds over the kept prefix (O(kept)): append committed tokens only, not
// drafts, so a rejected draft never needs a truncate.
//
// Not thread-safe: one owner appends and proposes (const proposals may run concurrently with each other).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fn::runtime {

class suffix_draft {
  public:
    static constexpr size_t k_max_capacity = size_t(1) << 21;

    explicit suffix_draft(size_t capacity = size_t(1) << 20, int32_t walk_cap = 64);

    void reset();
    void append(const int32_t * tokens, size_t n);
    void append(int32_t token) { append(&token, 1); }
    // keep the first new_len tokens of the window (rebuilds; no-op when new_len >= size())
    void truncate(size_t new_len);

    size_t size() const { return text_.size(); }          // tokens in the window
    size_t capacity() const { return capacity_; }
    uint64_t dropped() const { return dropped_; }          // tokens rolled out of the window so far
    const int32_t * tokens() const { return text_.data(); }

    // up to max_d tokens (into out) that followed the most recent earlier occurrence of the longest suffix of
    // tail[0 .. tail_len) found in the window with at least one token after it; match_len is that suffix's length
    // (0, and 0 returned, when not even the last token occurred with a continuation)
    int32_t propose(const int32_t * tail, int32_t tail_len, int32_t max_d, int32_t * out, int32_t & match_len) const;
    // the same with the tail the window's own end (the context the drafter indexed): O(1), the match unbounded
    int32_t propose_self(int32_t max_d, int32_t * out, int32_t & match_len) const;

    struct stats_t {
        size_t states = 0, edges = 0, edge_slots = 0;
        size_t bytes = 0;          // host bytes in use (the arrays' sizes: what is resident)
        size_t reserved = 0;       // host bytes reserved (capacities; untouched reservation is not resident)
        uint64_t rebuilds = 0;     // window rolls and truncates
        uint64_t walk_capped = 0;  // appends whose recency walk stopped at walk_cap
        uint64_t walk_steps = 0;   // recency walk states visited, all appends
    };
    stats_t stats() const;

  private:
    uint32_t find(uint32_t v, uint32_t token) const; // 0: none (the root is never a target)
    void set_edge(uint32_t v, uint32_t token, uint32_t target); // insert or retarget
    uint32_t alloc_block(uint32_t cap);
    void free_block(uint32_t off, uint32_t cap);
    uint32_t new_state(int32_t len, int32_t link, int32_t lastpos);
    void extend(int32_t token);
    void rebuild(size_t from, size_t to); // the window becomes text_[from, to)

    size_t capacity_;
    int32_t walk_cap_;
    uint64_t dropped_ = 0, rebuilds_ = 0, walk_capped_ = 0, walk_steps_ = 0;
    std::vector<int32_t> text_;
    std::vector<int32_t> len_, link_, lastpos_;
    std::vector<uint32_t> eoff_, edeg_;           // per state: its edge block's offset and degree
    std::vector<uint64_t> pool_;                  // the edge slab: (uint64_t(token) << 32) | target
    std::vector<uint32_t> free_[22];              // freed blocks per size class (capacity 1 << k)
    size_t edges_ = 0;
    uint32_t last_ = 0;
};

} // namespace fn::runtime
