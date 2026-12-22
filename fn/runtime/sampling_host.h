#pragma once

#include "fn/runtime/penalty_host.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace fn::runtime {

// Sorts a candidate list best first only as far as it is read. A full-vocabulary filter (top_k 0) usually keeps a few
// hundred of ~200,000 candidates, so sorting all of them for every verified row dominated the step.
template <class T, class Better>
class lazy_sorted {
    std::vector<T> & v_;
    Better better_;
    size_t sorted_ = 0;

public:
    lazy_sorted(std::vector<T> & v, Better better) : v_(v), better_(better) {}

    // v[0 .. n) are final after this
    void ensure(size_t n) {
        n = std::min(n, v_.size());
        while (sorted_ < n) {
            const size_t next = std::min(v_.size(), std::max<size_t>(256, sorted_ * 4));
            if (next < v_.size()) {
                std::nth_element(v_.begin() + sorted_, v_.begin() + next, v_.end(), better_);
            }
            std::sort(v_.begin() + sorted_, v_.begin() + next, better_);
            sorted_ = next;
        }
    }
};

// exp(-x) below half an ulp of 1: added to a sum that already holds the peak's weight 1, such a term changes nothing
inline constexpr float k_negligible_logit_gap = 37.0f;

// Standalone engines share the candidate order and filters of fn::samp::ref_distribution.
// Keep only top-k candidates on the common path and reuse the scratch across rows.
class host_sampler {
    struct candidate {
        int32_t id;
        float logit;
        double weight;
    };
    std::vector<candidate> kept_;
    host_penalty_window window_;

    static bool better(const candidate & a, const candidate & b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    }

public:
    void reset() { window_.reset(); }

    int32_t sample(float * logits, int32_t vocab, const fnfl_sampling & s, std::mt19937_64 & rng,
                   const std::vector<int32_t> & history, const int32_t * extra = nullptr, int32_t n_extra = 0) {
        window_.apply(logits, vocab, s, history, extra, n_extra);
        if (s.temperature <= 0 || s.top_k == 1 || s.top_p <= 0) {
            int32_t best = -1;
            for (int32_t i = 0; i < vocab; ++i) {
                if (std::isfinite(logits[i]) && (best < 0 || logits[i] > logits[best])) best = i;
            }
            return best;
        }
        const int32_t k = s.top_k > 0 ? std::min(vocab, s.top_k) : vocab;
        kept_.clear();
        kept_.reserve(k);
        for (int32_t i = 0; i < vocab; ++i) {
            const float l = logits[i];
            if (!std::isfinite(l)) continue;
            if (int32_t(kept_.size()) == k) {
                if (l <= kept_.front().logit) continue; // earlier IDs win ties
                std::pop_heap(kept_.begin(), kept_.end(), better);
                kept_.pop_back();
            }
            kept_.push_back({i, l, 0.0});
            if (k < vocab) std::push_heap(kept_.begin(), kept_.end(), better);
        }
        if (kept_.empty()) return -1;
        lazy_sorted order(kept_, better);
        if (k < vocab) {
            std::sort_heap(kept_.begin(), kept_.end(), better);
        } else {
            order.ensure(1);
        }
        if (kept_.size() == 1) return kept_.front().id;

        const float peak = kept_.front().logit;
        if (s.top_p < 1) {
            double mass = 0;
            for (auto & c : kept_) {
                c.weight = peak - c.logit > k_negligible_logit_gap ? 0.0 : std::exp(double(c.logit) - peak);
                mass += c.weight;
            }
            const double cutoff = s.top_p * mass;
            double sum = 0;
            size_t n = 0;
            do {
                if (k == vocab) order.ensure(n + 1);
                sum += kept_[n++].weight;
            } while (n < kept_.size() && sum < cutoff);
            kept_.resize(n);
        } else if (k == vocab) {
            if (s.min_p > 0) {
                const float threshold = peak + std::log(s.min_p);
                kept_.erase(std::remove_if(kept_.begin() + 1, kept_.end(),
                                           [&](const candidate & c) { return c.logit < threshold; }),
                            kept_.end());
            }
            std::sort(kept_.begin(), kept_.end(), better);
        }
        if (s.min_p > 0) {
            const float threshold = peak + std::log(s.min_p);
            while (kept_.size() > 1 && kept_.back().logit < threshold) kept_.pop_back();
        }
        double mass = 0;
        const float scaled_peak = peak / s.temperature;
        for (auto & c : kept_) {
            c.weight = std::exp(double(c.logit / s.temperature) - scaled_peak);
            mass += c.weight;
        }
        double draw = std::uniform_real_distribution<double>(0, mass)(rng);
        for (const auto & c : kept_) {
            draw -= c.weight;
            if (draw <= 0) return c.id;
        }
        return kept_.back().id;
    }
};

} // namespace fn::runtime
