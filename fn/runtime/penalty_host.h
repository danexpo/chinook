#pragma once

// Host-side repeat / frequency / presence penalties matching fn::samp (samp_ref.cpp) and llama.cpp's penalty chain.
// Used by standalone engines (qwen35, qwen35moe, gemma4, glm4moe, bailingmoe3, inkling2) so every Chinook engine
// supports the same per-request and launch penalty parameters.

#include "fn/fnfl.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>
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

inline void host_apply_penalties(float * logits, int32_t V, const fnfl_sampling & s,
                                 const std::vector<int32_t> & history,
                                 const int32_t * extra = nullptr, int32_t n_extra = 0) {
    if (!host_penalties_active(s) || logits == nullptr || V <= 0) {
        return;
    }
    const int64_t nh = static_cast<int64_t>(history.size());
    const int64_t ne = extra != nullptr && n_extra > 0 ? static_cast<int64_t>(n_extra) : 0;
    const int64_t total = nh + ne;
    const int64_t cap = s.penalty_last_n < 0 ? total : std::min<int64_t>(total, static_cast<int64_t>(s.penalty_last_n));
    if (cap <= 0) {
        return;
    }
    const int64_t start = total - cap;
    std::unordered_map<int32_t, int32_t> counts;
    counts.reserve(static_cast<size_t>(std::min<int64_t>(cap, 4096)));
    for (int64_t pos = start; pos < total; ++pos) {
        const int32_t tk = pos < nh ? history[static_cast<size_t>(pos)] : extra[pos - nh];
        if (tk >= 0 && tk < V) {
            counts[tk] += 1;
        }
    }
    for (const auto & kv : counts) {
        float & l = logits[kv.first];
        l = l <= 0.0f ? l * s.penalty_repeat : l / s.penalty_repeat;
        l -= static_cast<float>(kv.second) * s.penalty_freq + s.penalty_present;
    }
}

} // namespace fn::runtime
