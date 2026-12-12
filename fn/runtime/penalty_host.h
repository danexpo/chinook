#pragma once

// Host-side repeat / frequency / presence penalties matching fn::samp (samp_ref.cpp) and llama.cpp's penalty chain.
// Used by standalone engines (qwen35, qwen35moe, gemma4, glm4moe, bailingmoe3, inkling2) so every Chinook engine
// supports the same per-request and launch penalty parameters.

#include "fn/fnfl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::runtime {

inline bool host_penalties_active(const fnfl_sampling & s) {
    return s.penalty_last_n != 0 &&
           !(s.penalty_repeat == 1.0f && s.penalty_freq == 0.0f && s.penalty_present == 0.0f);
}

inline bool host_penalties_check(const fnfl_sampling & s, std::string & err) {
    if (!std::isfinite(s.penalty_repeat) || s.penalty_repeat <= 0.0f || !std::isfinite(1.0f / s.penalty_repeat)) {
        err = "sampling: penalty_repeat must be finite and greater than 0";
        return false;
    }
    if (!std::isfinite(s.penalty_freq) || !std::isfinite(s.penalty_present)) {
        err = "sampling: penalty_freq and penalty_present must be finite";
        return false;
    }
    if (s.penalty_last_n < -1) {
        err = "sampling: penalty_last_n must be -1, 0, or positive";
        return false;
    }
    return true;
}

// One window per standalone slot. Only committed history persists between verify rows.
// reset() starts a new prompt, including after a rewind or a cached prefix restore.
class host_penalty_window {
    std::vector<int32_t> counts_, positions_, active_;
    size_t committed_ = 0;
    int32_t width_ = 0;

    void change(int32_t id, int32_t delta) {
        if (id < 0 || size_t(id) >= counts_.size()) return;
        int32_t & n = counts_[id];
        if (n == 0) {
            positions_[id] = static_cast<int32_t>(active_.size());
            active_.push_back(id);
        }
        n += delta;
        if (n == 0) {
            const int32_t at = positions_[id];
            active_[at] = active_.back();
            positions_[active_[at]] = at;
            active_.pop_back();
        }
    }

public:
    void reset() {
        for (int32_t id : active_) counts_[id] = 0;
        active_.clear();
        committed_ = 0;
    }

    void apply(float * logits, int32_t vocab, const fnfl_sampling & s, const std::vector<int32_t> & history,
               const int32_t * extra = nullptr, int32_t n_extra = 0) {
        if (!host_penalties_active(s) || !logits || vocab <= 0) return;
        if (width_ != s.penalty_last_n || counts_.size() != size_t(vocab) || committed_ > history.size()) {
            reset();
            counts_.resize(vocab);
            positions_.resize(vocab);
            width_ = s.penalty_last_n;
        }
        const size_t cap = width_ < 0 ? SIZE_MAX : size_t(width_);
        if (committed_ == 0 && history.size() > cap) {
            for (size_t i = history.size() - cap; i < history.size(); ++i) change(history[i], 1);
            committed_ = history.size();
        }
        for (; committed_ < history.size(); ++committed_) {
            if (committed_ >= cap) change(history[committed_ - cap], -1);
            change(history[committed_], 1);
        }

        // Speculative rows can displace both prompt tokens and earlier drafts in a short window.
        const auto token = [&](size_t i) { return i < committed_ ? history[i] : extra[i - committed_]; };
        const size_t end = committed_ + (extra && n_extra > 0 ? size_t(n_extra) : 0);
        for (size_t i = committed_; i < end; ++i) {
            if (i >= cap) change(token(i - cap), -1);
            change(token(i), 1);
        }
        for (int32_t id : active_) {
            float & l = logits[id];
            l = l <= 0.0f ? l * s.penalty_repeat : l / s.penalty_repeat;
            l -= static_cast<float>(counts_[id]) * s.penalty_freq + s.penalty_present;
        }
        for (size_t i = end; i > committed_; ) {
            --i;
            change(token(i), -1);
            if (i >= cap) change(token(i - cap), 1);
        }
    }
};

} // namespace fn::runtime
