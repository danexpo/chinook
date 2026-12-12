#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fn::runtime {

// One index per slot. Index only windows with a following token, never speculative rows.
// Call reset() when replacing history. Appending committed tokens needs no notification.
class ngram_lookup {
    static constexpr int32_t buckets = 65536;
    static constexpr int32_t linear_limit = 8192;
    std::vector<int32_t> head_, prev_;
    int32_t width_ = 0;

    // Hash at most six tokens even for large user-supplied widths. Verify the entire match below.
    static uint32_t bucket(const int32_t * prefix, int32_t tail, int32_t last) {
        uint32_t h = 2166136261u;
        for (int32_t j = std::max(0, tail - 5); j < tail; ++j) {
            h = (h ^ uint32_t(prefix[j])) * 16777619u;
        }
        h = (h ^ uint32_t(last)) * 16777619u;
        return (h ^ (h >> 16)) & (buckets - 1);
    }

public:
    void reset() {
        width_ = 0;
        prev_.clear();
    }

    // Core history includes the pending token. Standalone engines pass it separately
    // and can only copy continuations from the committed history.
    int32_t propose(const std::vector<int32_t> & tokens, int32_t width, int32_t limit, int32_t * out,
                    const int32_t * pending = nullptr, int32_t * context = nullptr) {
        if (context) *context = 0;
        const int32_t len = static_cast<int32_t>(tokens.size());
        if (width < 1 || limit < 1 || len <= width) return 0;
        const int32_t tail = width - 1;
        const int32_t key = len - tail - (pending ? 0 : 1);
        const int32_t last = pending ? *pending : tokens.back();
        const int32_t windows = len - width;
        const bool indexed = windows >= linear_limit;
        int32_t i = windows - 1;
        if (indexed) {
            if (width_ != width || int32_t(prev_.size()) > windows) {
                reset();
                width_ = width;
                head_.assign(buckets, -1);
                prev_.reserve(size_t(windows) + 1024); // initial prompt and space for decode
            }
            for (int32_t j = int32_t(prev_.size()); j < windows; ++j) {
                auto & first = head_[bucket(tokens.data() + j, tail, tokens[j + tail])];
                prev_.push_back(first);
                first = j;
            }
            i = head_[bucket(tokens.data() + key, tail, last)];
        }
        for (; i >= 0; i = indexed ? prev_[i] : i - 1) {
            if (tokens[i + tail] != last ||
                std::memcmp(tokens.data() + i, tokens.data() + key, size_t(tail) * sizeof(int32_t)) != 0) {
                continue;
            }
            if (context) {
                while (*context < 32 && *context < i &&
                       tokens[i - 1 - *context] == tokens[key - 1 - *context]) {
                    ++*context;
                }
            }
            const int32_t n = std::min(limit, len - i - width);
            std::copy_n(tokens.data() + i + width, n, out);
            return n;
        }
        return 0;
    }
};

} // namespace fn::runtime
