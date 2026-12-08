#include "fn/runtime/ctx_surgery.h"

#include <algorithm>
#include <cmath>

namespace fn::runtime {

namespace {

constexpr int32_t max_capacity = 1 << 24;

int32_t popcount32(uint32_t v) {
    int32_t n = 0;
    while (v != 0) {
        v &= v - 1;
        ++n;
    }
    return n;
}

} // namespace

// ---- span_registry ----

span_registry::span_registry(int32_t capacity) {
    if (capacity < ctx_block_cells || capacity > max_capacity || capacity % ctx_block_cells != 0) {
        capacity = 262144;
    }
    capacity_ = capacity;
    live_cov_.assign(size_t(capacity_), 0);
    dead_cov_.assign(size_t(capacity_), 0);
    tomb_.assign(size_t((capacity_ / ctx_block_cells + 31) / 32), 0u);
    lost_.assign(tomb_.size(), 0u);
}

bool span_registry::extend(int32_t n) {
    if (n < 0 || n > capacity_) {
        return false;
    }
    length_ = std::max(length_, n);
    return true;
}

void span_registry::cover(int32_t start, int32_t end, int32_t d_live, int32_t d_dead) {
    for (int32_t c = start; c < end; ++c) {
        live_cov_[size_t(c)] = uint16_t(int32_t(live_cov_[size_t(c)]) + d_live);
        dead_cov_[size_t(c)] = uint16_t(int32_t(dead_cov_[size_t(c)]) + d_dead);
    }
}

void span_registry::refresh_blocks(int32_t start, int32_t end) {
    if (end <= start) {
        return;
    }
    const int32_t b0 = start / ctx_block_cells;
    const int32_t b1 = std::min((end + ctx_block_cells - 1) / ctx_block_cells, length_ / ctx_block_cells);
    for (int32_t b = b0; b < b1; ++b) {
        bool dead = true;
        for (int32_t c = b * ctx_block_cells; c < (b + 1) * ctx_block_cells && dead; ++c) {
            dead = cell_dead(c);
        }
        uint32_t & w = tomb_[size_t(b) >> 5];
        const uint32_t bit = 1u << (b & 31);
        const uint32_t nw = dead ? (w | bit) : (w & ~bit);
        if (nw != w) {
            w = nw;
            const int32_t wi = b >> 5;
            if (dirty_lo_ == dirty_hi_) {
                dirty_lo_ = wi;
                dirty_hi_ = wi + 1;
            } else {
                dirty_lo_ = std::min(dirty_lo_, wi);
                dirty_hi_ = std::max(dirty_hi_, wi + 1);
            }
        }
    }
}

int32_t span_registry::register_span(int32_t start_tok, int32_t end_tok, bool pinned, const std::string & label) {
    if (start_tok < 0 || end_tok <= start_tok || end_tok > capacity_) {
        return -1;
    }
    for (int32_t c = start_tok; c < end_tok; ++c) {
        if (live_cov_[size_t(c)] == UINT16_MAX) {
            return -1; // too many spans over one cell
        }
    }
    // a live span over dead cells revives their blocks: refused when one of those was reclaimed/lost
    if (reclaim_page_cells_ > 0) {
        const int32_t b0 = start_tok / ctx_block_cells;
        const int32_t b1 = (end_tok + ctx_block_cells - 1) / ctx_block_cells;
        for (int32_t b = b0; b < b1 && b * ctx_block_cells < length_; ++b) {
            if (block_lost(b) || (block_dead(b) && page_reclaimed(b * ctx_block_cells / reclaim_page_cells_))) {
                return -1;
            }
        }
    }
    extend(end_tok);
    ctx_span s;
    s.id = int32_t(spans_.size());
    s.label = label;
    s.start_tok = start_tok;
    s.end_tok = end_tok;
    s.pinned = pinned;
    spans_.push_back(s);
    cover(start_tok, end_tok, +1, 0);
    refresh_blocks(start_tok, end_tok);
    return s.id;
}

const ctx_span * span_registry::span(int32_t id) const {
    return id >= 0 && id < int32_t(spans_.size()) ? &spans_[size_t(id)] : nullptr;
}

bool span_registry::pin_span(int32_t id, bool pinned) {
    if (span(id) == nullptr) {
        return false;
    }
    spans_[size_t(id)].pinned = pinned;
    return true;
}

bool span_registry::evict_span(int32_t id) {
    if (span(id) == nullptr) {
        return false;
    }
    ctx_span & s = spans_[size_t(id)];
    if (s.pinned) {
        return false;
    }
    if (s.evicted) {
        return true;
    }
    for (int32_t c = s.start_tok; c < s.end_tok; ++c) {
        if (dead_cov_[size_t(c)] == UINT16_MAX) {
            return false;
        }
    }
    cover(s.start_tok, s.end_tok, -1, +1);
    s.evicted = true;
    refresh_blocks(s.start_tok, s.end_tok);
    return true;
}

bool span_registry::restore_span(int32_t id) {
    if (span(id) == nullptr) {
        return false;
    }
    ctx_span & s = spans_[size_t(id)];
    if (!s.evicted) {
        return true;
    }
    if (reclaim_page_cells_ > 0 && s.end_tok > s.start_tok) {
        // the blocks this restore revives (dead now, live after) must not sit in a reclaimed page
        cover(s.start_tok, s.end_tok, +1, -1);
        bool ok = true;
        const int32_t b0 = s.start_tok / ctx_block_cells;
        const int32_t b1 = std::min((s.end_tok + ctx_block_cells - 1) / ctx_block_cells,
                                    (length_ + ctx_block_cells - 1) / ctx_block_cells);
        for (int32_t b = b0; b < b1 && ok; ++b) {
            if (block_lost(b)) {
                ok = false;
                break;
            }
            if (!block_dead(b)) {
                continue;
            }
            bool dead = true;
            const int32_t c_end = std::min((b + 1) * ctx_block_cells, length_);
            for (int32_t c = b * ctx_block_cells; c < c_end && dead; ++c) {
                dead = cell_dead(c);
            }
            ok = dead || !page_reclaimed(b * ctx_block_cells / reclaim_page_cells_);
        }
        cover(s.start_tok, s.end_tok, -1, +1);
        if (!ok) {
            return false;
        }
    }
    cover(s.start_tok, s.end_tok, +1, -1);
    s.evicted = false;
    refresh_blocks(s.start_tok, s.end_tok);
    return true;
}

void span_registry::take_dirty(int32_t & lo, int32_t & hi) {
    lo = dirty_lo_;
    hi = dirty_hi_;
    dirty_lo_ = dirty_hi_ = 0;
}

bool span_registry::page_all_dead(int32_t page, int32_t page_cells) const {
    const int32_t b0 = page * (page_cells / ctx_block_cells);
    const int32_t b1 = b0 + page_cells / ctx_block_cells;
    int32_t b = b0;
    while (b < b1) {
        if ((b & 31) == 0 && b + 32 <= b1) {
            if (tomb_[size_t(b) >> 5] != 0xffffffffu) {
                return false;
            }
            b += 32;
        } else {
            if (!block_dead(b)) {
                return false;
            }
            ++b;
        }
    }
    return true;
}

bool span_registry::page_reclaimed(int32_t page) const {
    return page >= 0 && page < int32_t(reclaimed_.size()) && reclaimed_[size_t(page)] != 0;
}

ctx_reclaim_plan span_registry::reclaimable_pages(int32_t page_cells) const {
    ctx_reclaim_plan p;
    if (page_cells <= 0 || page_cells % ctx_block_cells != 0 || page_cells > capacity_) {
        return p;
    }
    p.page_cells = page_cells;
    const bool same = reclaim_page_cells_ == page_cells;
    const int32_t n_pages = length_ / page_cells; // whole pages inside the context
    for (int32_t pg = 0; pg < n_pages; ++pg) {
        if (page_all_dead(pg, page_cells) && !(same && page_reclaimed(pg))) {
            p.pages.push_back(pg);
        }
    }
    p.stats = stats();
    p.stats.reclaimable_pages = int64_t(p.pages.size());
    return p;
}

bool span_registry::mark_reclaimed(int32_t page_cells, const std::vector<int32_t> & pages) {
    if (page_cells <= 0 || page_cells % ctx_block_cells != 0 || page_cells > capacity_ ||
        (reclaim_page_cells_ != 0 && reclaim_page_cells_ != page_cells)) {
        return false;
    }
    for (const int32_t pg : pages) {
        if (pg < 0 || int64_t(pg + 1) * page_cells > length_ || !page_all_dead(pg, page_cells)) {
            return false;
        }
    }
    if (reclaim_page_cells_ == 0) {
        reclaim_page_cells_ = page_cells;
        reclaimed_.assign(size_t((capacity_ + page_cells - 1) / page_cells), 0);
    }
    for (const int32_t pg : pages) {
        reclaimed_[size_t(pg)] = 1;
        const int32_t b0 = pg * (page_cells / ctx_block_cells);
        const int32_t b1 = b0 + page_cells / ctx_block_cells;
        for (int32_t b = b0; b < b1; ++b) {
            lost_[size_t(b) >> 5] |= 1u << (b & 31);
        }
    }
    return true;
}

void span_registry::truncate(int32_t new_len, std::vector<int32_t> * remap) {
    if (remap != nullptr) {
        remap->clear();
    }
    new_len = std::max(new_len, 0);
    if (new_len >= length_) {
        return;
    }
    for (ctx_span & s : spans_) {
        if (s.end_tok <= new_len || s.end_tok <= s.start_tok) {
            continue;
        }
        const int32_t cut0 = std::max(s.start_tok, new_len);
        cover(cut0, s.end_tok, s.evicted ? 0 : -1, s.evicted ? -1 : 0);
        if (s.start_tok >= new_len) {
            s.start_tok = s.end_tok = new_len; // dropped: an empty range
        } else {
            s.end_tok = new_len;
        }
    }
    const int32_t old_len = length_;
    length_ = new_len;
    // blocks not wholly inside the context are live
    const int32_t keep_blocks = new_len / ctx_block_cells;
    const int32_t old_blocks = old_len / ctx_block_cells;
    for (int32_t b = keep_blocks; b < old_blocks; ++b) {
        if (block_dead(b)) {
            tomb_[size_t(b) >> 5] &= ~(1u << (b & 31));
            const int32_t wi = b >> 5;
            if (dirty_lo_ == dirty_hi_) {
                dirty_lo_ = wi;
                dirty_hi_ = wi + 1;
            } else {
                dirty_lo_ = std::min(dirty_lo_, wi);
                dirty_hi_ = std::max(dirty_hi_, wi + 1);
            }
        }
    }
    // blocks wholly at or past new_len will be overwritten on future growth, so clear their lost bits;
    // blocks with any cell < new_len keep their lost bit so a straddling truncate can never revive unmapped KV.
    const int32_t clear_lost_from = (new_len + ctx_block_cells - 1) / ctx_block_cells;
    for (int32_t b = clear_lost_from; b < old_blocks; ++b) {
        lost_[size_t(b) >> 5] &= ~(1u << (b & 31));
    }
    if (reclaim_page_cells_ > 0) {
        for (int32_t pg = new_len / reclaim_page_cells_; pg < int32_t(reclaimed_.size()); ++pg) {
            if (reclaimed_[size_t(pg)] != 0) {
                reclaimed_[size_t(pg)] = 0;
                if (remap != nullptr) {
                    remap->push_back(pg);
                }
            }
        }
    }
}

void span_registry::reset() {
    spans_.clear();
    std::fill(live_cov_.begin(), live_cov_.end(), uint16_t(0));
    std::fill(dead_cov_.begin(), dead_cov_.end(), uint16_t(0));
    std::fill(tomb_.begin(), tomb_.end(), 0u);
    std::fill(lost_.begin(), lost_.end(), 0u);
    dirty_lo_ = 0;
    dirty_hi_ = int32_t(tomb_.size());
    length_ = 0;
    reclaim_page_cells_ = 0;
    reclaimed_.clear();
}

ctx_surgery_stats span_registry::stats() const {
    ctx_surgery_stats st;
    st.context_tokens = length_;
    for (const uint32_t w : tomb_) {
        st.tombstoned_blocks += popcount32(w);
    }
    for (int32_t c = 0; c < length_; ++c) {
        st.evicted_tokens += cell_dead(c) ? 1 : 0;
    }
    st.live_tokens = length_ - st.tombstoned_blocks * ctx_block_cells;
    st.boundary_tokens = st.evicted_tokens - st.tombstoned_blocks * ctx_block_cells;
    for (const ctx_span & s : spans_) {
        if (s.end_tok <= s.start_tok) {
            continue;
        }
        ++st.spans;
        st.evicted_spans += s.evicted ? 1 : 0;
        st.pinned_spans += s.pinned ? 1 : 0;
    }
    for (const uint8_t r : reclaimed_) {
        st.reclaimed_pages += r;
    }
    return st;
}

// ---- head_locality_tracker ----

const char * head_class_name(head_class c) {
    switch (c) {
        case head_class::streaming:
            return "streaming";
        case head_class::retrieval:
            return "retrieval";
        default:
            return "unknown";
    }
}

head_locality_tracker::head_locality_tracker(const head_locality_config & cfg) : cfg_(cfg) {
    cfg_.n_layers = std::max(cfg_.n_layers, 0);
    cfg_.n_heads = std::max(cfg_.n_heads, 0);
    cfg_.stream_exit = std::max(cfg_.stream_exit, cfg_.stream_enter);
    cfg_.confirm = std::max(cfg_.confirm, 1);
    heads_.assign(size_t(cfg_.n_layers) * size_t(cfg_.n_heads), head_state{});
}

void head_locality_tracker::reset() {
    std::fill(heads_.begin(), heads_.end(), head_state{});
}

int32_t head_locality_tracker::bucket(int32_t pos, int32_t cur_pos) const {
    if (pos < cfg_.sink_len) {
        return 0;
    }
    if (pos >= cur_pos - cfg_.recent_win) {
        return 1;
    }
    return 2;
}

void head_locality_tracker::observe(int32_t layer, int32_t head, float sink, float recent, float distant) {
    if (layer < 0 || layer >= cfg_.n_layers || head < 0 || head >= cfg_.n_heads) {
        return;
    }
    const float tot = sink + recent + distant;
    if (!(tot > 0.0f) || !std::isfinite(tot) || sink < 0.0f || recent < 0.0f || distant < 0.0f) {
        return;
    }
    head_state & h = heads_[size_t(layer * cfg_.n_heads + head)];
    const float xs = sink / tot, xr = recent / tot, xd = distant / tot;
    // bias-corrected: the running mean until 1 / n falls below alpha, so one odd first sample does not set the class
    ++h.samples;
    const float a = std::max(cfg_.ema_alpha, 1.0f / float(h.samples));
    h.ema_sink += a * (xs - h.ema_sink);
    h.ema_recent += a * (xr - h.ema_recent);
    h.ema_distant += a * (xd - h.ema_distant);
    if (h.samples < cfg_.warmup) {
        return;
    }
    if (h.cls == head_class::unknown) {
        // first call: between the thresholds counts as retrieval (keep the KV when unsure)
        h.cls = h.ema_distant < cfg_.stream_enter ? head_class::streaming : head_class::retrieval;
        h.pending = 0;
        return;
    }
    const bool flip = h.cls == head_class::streaming ? h.ema_distant > cfg_.stream_exit
                                                     : h.ema_distant < cfg_.stream_enter;
    if (!flip) {
        h.pending = 0;
        return;
    }
    if (++h.pending >= cfg_.confirm) {
        h.cls = h.cls == head_class::streaming ? head_class::retrieval : head_class::streaming;
        h.pending = 0;
        ++h.flips;
    }
}

void head_locality_tracker::observe_attention(int32_t layer, int32_t head, const float * p, const int32_t * pos,
                                              int32_t n, int32_t cur_pos) {
    if (p == nullptr || pos == nullptr || n <= 0) {
        return;
    }
    float m[3] = {0.0f, 0.0f, 0.0f};
    for (int32_t i = 0; i < n; ++i) {
        m[bucket(pos[i], cur_pos)] += p[i];
    }
    observe(layer, head, m[0], m[1], m[2]);
}

kv_budget_plan head_locality_tracker::plan(int64_t context_tokens, int64_t bytes_per_token_head) const {
    kv_budget_plan p;
    p.n_layers = cfg_.n_layers;
    p.n_heads = cfg_.n_heads;
    p.context_tokens = context_tokens;
    p.keep_tokens = std::min<int64_t>(context_tokens, int64_t(cfg_.sink_len) + cfg_.recent_win);
    p.cls.reserve(heads_.size());
    p.distant.reserve(heads_.size());
    for (const head_state & h : heads_) {
        p.cls.push_back(h.cls);
        p.distant.push_back(h.ema_distant);
        p.flips += h.flips;
        const int64_t full = context_tokens * bytes_per_token_head;
        p.full_bytes += full;
        if (h.cls == head_class::streaming) {
            ++p.streaming;
            p.planned_bytes += p.keep_tokens * bytes_per_token_head;
        } else {
            h.cls == head_class::retrieval ? ++p.retrieval : ++p.unknown;
            p.planned_bytes += full;
        }
    }
    p.saved_bytes = p.full_bytes - p.planned_bytes;
    p.saved_fraction = p.full_bytes > 0 ? double(p.saved_bytes) / double(p.full_bytes) : 0.0;
    return p;
}

} // namespace fn::runtime
