#include "fn/runtime/suffix_draft.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace fn::runtime {

namespace {

uint32_t ceil_pow2(uint32_t x) {
    uint32_t c = 1;
    while (c < x) {
        c <<= 1;
    }
    return c;
}

int32_t log2_of(uint32_t pow2) {
    int32_t k = 0;
    while ((uint32_t(1) << k) < pow2) {
        ++k;
    }
    return k;
}

constexpr uint32_t k_linear = 8; // a block of up to 8 edges (one cache line) is scanned, a larger one bisected

} // namespace

suffix_draft::suffix_draft(size_t capacity, int32_t walk_cap) :
    capacity_(std::min(std::max<size_t>(capacity, 2), k_max_capacity)),
    walk_cap_(std::max(walk_cap, 1)) {
    // reserved, not touched: the untouched tail of a reservation is not resident
    text_.reserve(capacity_);
    const size_t max_states = 2 * capacity_ + 2;
    len_.reserve(max_states);
    link_.reserve(max_states);
    lastpos_.reserve(max_states);
    eoff_.reserve(max_states);
    edeg_.reserve(max_states);
    pool_.reserve(3 * capacity_); // ~2.3 edges a token on code-like text; more grows the slab
    reset();
}

void suffix_draft::reset() {
    text_.clear();
    len_.clear();
    link_.clear();
    lastpos_.clear();
    eoff_.clear();
    edeg_.clear();
    pool_.clear();
    for (std::vector<uint32_t> & f : free_) {
        f.clear();
    }
    edges_ = 0;
    new_state(0, -1, -1); // the root
    last_ = 0;
}

uint32_t suffix_draft::new_state(int32_t len, int32_t link, int32_t lastpos) {
    len_.push_back(len);
    link_.push_back(link);
    lastpos_.push_back(lastpos);
    eoff_.push_back(0);
    edeg_.push_back(0);
    return static_cast<uint32_t>(len_.size() - 1);
}

uint32_t suffix_draft::alloc_block(uint32_t cap) {
    std::vector<uint32_t> & f = free_[log2_of(cap)];
    if (!f.empty()) {
        const uint32_t off = f.back();
        f.pop_back();
        return off;
    }
    const uint32_t off = static_cast<uint32_t>(pool_.size());
    pool_.resize(pool_.size() + cap);
    return off;
}

void suffix_draft::free_block(uint32_t off, uint32_t cap) {
    free_[log2_of(cap)].push_back(off);
}

uint32_t suffix_draft::find(uint32_t v, uint32_t token) const {
    const uint32_t deg = edeg_[v];
    if (deg == 0) {
        return 0;
    }
    const uint64_t * e = pool_.data() + eoff_[v];
    if (deg <= k_linear) {
        for (uint32_t i = 0; i < deg; ++i) {
            const uint32_t t = uint32_t(e[i] >> 32);
            if (t == token) {
                return uint32_t(e[i]);
            }
            if (t > token) {
                return 0;
            }
        }
        return 0;
    }
    uint32_t lo = 0, hi = deg;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (uint32_t(e[mid] >> 32) < token) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < deg && uint32_t(e[lo] >> 32) == token ? uint32_t(e[lo]) : 0;
}

void suffix_draft::set_edge(uint32_t v, uint32_t token, uint32_t target) {
    const uint32_t deg = edeg_[v];
    const uint64_t entry = (uint64_t(token) << 32) | target;
    uint32_t off = eoff_[v];
    uint32_t pos = 0;
    {
        const uint64_t * e = pool_.data() + off;
        uint32_t lo = 0, hi = deg;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (uint32_t(e[mid] >> 32) < token) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        pos = lo;
        if (pos < deg && uint32_t(e[pos] >> 32) == token) {
            pool_[off + pos] = entry; // retarget (a clone's redirect)
            return;
        }
    }
    const uint32_t cap = deg == 0 ? 0 : ceil_pow2(deg);
    if (deg == cap) {
        const uint32_t ncap = cap == 0 ? 1 : 2 * cap;
        const uint32_t noff = alloc_block(ncap); // may move pool_
        uint64_t * d = pool_.data() + noff;
        const uint64_t * s = pool_.data() + off;
        if (pos > 0) {
            std::memcpy(d, s, size_t(pos) * sizeof(uint64_t));
        }
        d[pos] = entry;
        if (deg > pos) {
            std::memcpy(d + pos + 1, s + pos, size_t(deg - pos) * sizeof(uint64_t));
        }
        if (cap > 0) {
            free_block(off, cap);
        }
        eoff_[v] = noff;
    } else {
        uint64_t * e = pool_.data() + off;
        std::memmove(e + pos + 1, e + pos, size_t(deg - pos) * sizeof(uint64_t));
        e[pos] = entry;
    }
    edeg_[v] = deg + 1;
    ++edges_;
}

void suffix_draft::extend(int32_t token_in) {
    const uint32_t c = uint32_t(token_in);
    const int32_t i = static_cast<int32_t>(text_.size()) - 1; // the new token's position (already in text_)
    // recency first: the states whose end positions include i - 1 now have a continuation there (a clone made below
    // copies its original's, so it must already be current)
    if (i > 0) {
        int32_t v = static_cast<int32_t>(last_);
        int32_t k = 0;
        while (v > 0 && k < walk_cap_) {
            lastpos_[size_t(v)] = i - 1;
            v = link_[size_t(v)];
            ++k;
        }
        walk_steps_ += uint64_t(k);
        walk_capped_ += v > 0 ? 1 : 0;
    }
    const uint32_t cur = new_state(len_[last_] + 1, 0, -1);
    int32_t p = static_cast<int32_t>(last_);
    while (p != -1 && find(uint32_t(p), c) == 0) {
        set_edge(uint32_t(p), c, cur);
        p = link_[size_t(p)];
    }
    if (p != -1) {
        const uint32_t q = find(uint32_t(p), c);
        if (len_[size_t(p)] + 1 == len_[q]) {
            link_[cur] = static_cast<int32_t>(q);
        } else {
            const uint32_t clone = new_state(len_[size_t(p)] + 1, link_[q], lastpos_[q]);
            const uint32_t deg = edeg_[q];
            if (deg > 0) {
                const uint32_t off = alloc_block(ceil_pow2(deg));
                std::memcpy(pool_.data() + off, pool_.data() + eoff_[q], size_t(deg) * sizeof(uint64_t));
                eoff_[clone] = off;
                edeg_[clone] = deg;
                edges_ += deg;
            }
            while (p != -1 && find(uint32_t(p), c) == q) {
                set_edge(uint32_t(p), c, clone);
                p = link_[size_t(p)];
            }
            link_[q] = static_cast<int32_t>(clone);
            link_[cur] = static_cast<int32_t>(clone);
        }
    }
    last_ = cur;
}

void suffix_draft::rebuild(size_t from, size_t to) {
    const std::vector<int32_t> keep(text_.begin() + std::ptrdiff_t(from), text_.begin() + std::ptrdiff_t(to));
    reset(); // text_ keeps its reservation
    for (const int32_t t : keep) {
        text_.push_back(t);
        extend(t);
    }
    ++rebuilds_;
}

void suffix_draft::append(const int32_t * tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (text_.size() >= capacity_) {
            const size_t keep = capacity_ / 2;
            dropped_ += text_.size() - keep;
            rebuild(text_.size() - keep, text_.size());
        }
        text_.push_back(tokens[i]);
        extend(tokens[i]);
    }
}

void suffix_draft::truncate(size_t new_len) {
    if (new_len >= text_.size()) {
        return;
    }
    if (new_len == 0) {
        reset();
        ++rebuilds_;
        return;
    }
    rebuild(0, new_len);
}

int32_t suffix_draft::propose(const int32_t * tail, int32_t tail_len, int32_t max_d, int32_t * out,
                              int32_t & match_len) const {
    match_len = 0;
    if (tail == nullptr || tail_len <= 0 || max_d <= 0 || text_.size() < 2) {
        return 0;
    }
    uint32_t v = 0;
    int32_t l = 0;
    for (int32_t i = 0; i < tail_len; ++i) {
        const uint32_t c = uint32_t(tail[i]);
        uint32_t t = find(v, c);
        while (t == 0 && v != 0) {
            v = uint32_t(link_[v]);
            l = len_[v];
            t = find(v, c);
        }
        if (t != 0) {
            v = t;
            ++l;
        } else {
            v = 0;
            l = 0;
        }
    }
    // the longest matched suffix whose class has an occurrence followed by a token
    while (v != 0 && lastpos_[v] < 0) {
        v = uint32_t(link_[v]);
        l = std::min(l, len_[v]);
    }
    if (v == 0 || l == 0) {
        return 0;
    }
    const int64_t e = lastpos_[v];
    const int64_t avail = int64_t(text_.size()) - 1 - e;
    const int32_t n = static_cast<int32_t>(std::min<int64_t>(max_d, avail));
    for (int32_t j = 0; j < n; ++j) {
        out[j] = text_[size_t(e + 1 + j)];
    }
    match_len = l;
    return n;
}

int32_t suffix_draft::propose_self(int32_t max_d, int32_t * out, int32_t & match_len) const {
    match_len = 0;
    if (max_d <= 0 || text_.size() < 2) {
        return 0;
    }
    uint32_t v = last_;
    while (v != 0 && lastpos_[v] < 0) {
        v = uint32_t(link_[v]);
    }
    if (v == 0) {
        return 0;
    }
    const int64_t e = lastpos_[v];
    const int64_t avail = int64_t(text_.size()) - 1 - e;
    const int32_t n = static_cast<int32_t>(std::min<int64_t>(max_d, avail));
    for (int32_t j = 0; j < n; ++j) {
        out[j] = text_[size_t(e + 1 + j)];
    }
    match_len = len_[v];
    return n;
}

suffix_draft::stats_t suffix_draft::stats() const {
    stats_t s;
    s.states = len_.size();
    s.edges = edges_;
    s.edge_slots = pool_.size();
    s.bytes = text_.size() * sizeof(int32_t) + s.states * 5 * sizeof(int32_t) + pool_.size() * sizeof(uint64_t);
    s.reserved = text_.capacity() * sizeof(int32_t) +
                 (len_.capacity() + link_.capacity() + lastpos_.capacity()) * sizeof(int32_t) +
                 (eoff_.capacity() + edeg_.capacity()) * sizeof(uint32_t) + pool_.capacity() * sizeof(uint64_t);
    for (const std::vector<uint32_t> & f : free_) {
        s.bytes += f.size() * sizeof(uint32_t);
        s.reserved += f.capacity() * sizeof(uint32_t);
    }
    s.rebuilds = rebuilds_;
    s.walk_capped = walk_capped_;
    s.walk_steps = walk_steps_;
    return s;
}

} // namespace fn::runtime
