#include "fn/runtime/ngram_lookup.h"
#include "fn/runtime/sampling_host.h"

#include <cstdio>
#include <cstdlib>

namespace {

void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

void sampling() {
    fn::runtime::host_sampler sampler;
    fnfl_sampling s;
    std::mt19937_64 rng(73);
    float logits[] = {-10, 0, 1, -11};
    s.top_k = 2;
    s.min_p = 0;
    s.top_p = 0;
    for (int i = 0; i < 100; ++i) {
        check(sampler.sample(logits, 4, s, rng, {}) == 2, "top_p zero keeps only the best token");
    }

    // At T=1 the first candidate has mass 0.731, so p=0.8 keeps both.
    // After filtering, T=0.5 gives the second candidate mass 1/(1+exp(2)).
    s.temperature = 0.5f;
    s.top_p = 0.8f;
    s.min_p = 0.3f;
    int second = 0;
    for (int i = 0; i < 20000; ++i) {
        int id = sampler.sample(logits, 4, s, rng, {});
        check(id == 1 || id == 2, "top-k membership");
        second += id == 1;
    }
    check(std::abs(second / 20000.0 - 1 / (1 + std::exp(2.0))) < 0.01, "filter before temperature");

    s.top_k = 0;
    s.top_p = 1;
    s.min_p = 0.4f;
    s.temperature = 2;
    for (int i = 0; i < 100; ++i) {
        check(sampler.sample(logits, 4, s, rng, {}) == 2, "min-p before temperature");
    }
    std::vector<float> flat(512, 1);
    s.min_p = 0;
    int beyond = 0;
    for (int i = 0; i < 100; ++i) beyond += sampler.sample(flat.data(), 512, s, rng, {}) >= 256;
    check(beyond > 0, "unrestricted top-k must cover the full vocabulary");
    logits[1] = 1;
    s.temperature = 0;
    check(sampler.sample(logits, 4, s, rng, {}) == 1, "greedy tie prefers lower ID");
    s.penalty_present = 1;
    check(sampler.sample(logits, 4, s, rng, {1}) == 2, "penalties precede greedy selection");
    sampler.reset();
    check(sampler.sample(logits, 4, s, rng, {2}) == 1, "replacement prompt of equal length");
}

// the filter order before lazy_sorted: every finite candidate sorted, then top-p, min-p and temperature
int full_sort_sample(const std::vector<float> & logits, const fnfl_sampling & s, std::mt19937_64 & rng) {
    struct cand { int32_t id; float logit; double w; };
    std::vector<cand> v;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(logits[i])) v.push_back({int32_t(i), logits[i], 0});
    }
    std::sort(v.begin(), v.end(), [](const cand & a, const cand & b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    const float peak = v[0].logit;
    if (s.top_p < 1) {
        double mass = 0, sum = 0;
        for (auto & c : v) mass += c.w = std::exp(double(c.logit) - peak);
        size_t n = 0;
        do sum += v[n++].w; while (n < v.size() && sum < s.top_p * mass);
        v.resize(n);
    }
    while (s.min_p > 0 && v.size() > 1 && v.back().logit < peak + std::log(s.min_p)) v.pop_back();
    double mass = 0;
    for (auto & c : v) mass += c.w = std::exp(double(c.logit / s.temperature) - peak / s.temperature);
    double draw = std::uniform_real_distribution<double>(0, mass)(rng);
    for (const auto & c : v) {
        if ((draw -= c.w) <= 0) return c.id;
    }
    return v.back().id;
}

// top_k 0 picks the token a full sort picks, on peaked, wide, flat and tied rows of a real vocabulary's size
void full_vocab() {
    std::mt19937_64 gen(11);
    fn::runtime::host_sampler sampler;
    const float spread[] = {12.0f, 3.0f, 0.6f, 0.0f};
    for (float sd : spread) {
        std::vector<float> row(202048);
        std::normal_distribution<float> nd(0, 1);
        for (auto & l : row) l = std::round(nd(gen) * sd * 64) / 64; // coarse: many exact ties
        row[17] = -INFINITY;
        for (float top_p : {0.5f, 0.95f, 1.0f}) {
            for (float min_p : {0.0f, 0.05f}) {
                fnfl_sampling s;
                s.top_k = 0;
                s.top_p = top_p;
                s.min_p = min_p;
                s.temperature = 0.9f;
                std::mt19937_64 a(5), b(5);
                for (int i = 0; i < 3; ++i) {
                    std::vector<float> copy = row;
                    check(sampler.sample(copy.data(), int32_t(copy.size()), s, a, {}) == full_sort_sample(row, s, b),
                          "top_k 0 matches a full sort");
                }
            }
        }
    }
}

void penalties() {
    fn::runtime::host_penalty_window window;
    fnfl_sampling s;
    s.penalty_repeat = 1.25f;
    s.penalty_freq = 0.25f;
    s.penalty_present = 0.5f;
    std::mt19937 rng(4);
    for (int cap : {-1, 0, 1, 3, 64}) {
        s.penalty_last_n = cap;
        std::vector<int32_t> tokens(90, 4);
        for (int step = 0; step < 100; ++step) {
            tokens.push_back(int(rng() % 18) - 1);
            const int32_t draft[] = {4, 5, 5, -1, 16, 2};
            for (int n : {1, 3, 6, 0}) {
                float logits[16];
                for (int i = 0; i < 16; ++i) logits[i] = float(i - 8);
                window.apply(logits, 16, s, tokens, draft, n);
                auto all = tokens;
                all.insert(all.end(), draft, draft + n);
                auto start = cap < 0 ? all.begin() : all.end() - cap;
                for (int i = 0; i < 16; ++i) {
                    const auto count = std::count(start, all.end(), i);
                    float ref = float(i - 8);
                    if (count) {
                        ref = ref <= 0 ? ref * s.penalty_repeat : ref / s.penalty_repeat;
                        ref -= float(count) * s.penalty_freq + s.penalty_present;
                    }
                    check(logits[i] == ref, "penalty counts with speculative rollback");
                }
            }
        }
    }
}

void lookup() {
    fn::runtime::ngram_lookup index;
    std::mt19937 rng(9);
    for (int len : {20, 8190, 20000}) {
        for (int width : {1, 6, 11}) {
            std::vector<int32_t> tokens(len);
            for (auto & t : tokens) t = rng() % 256;
            index.reset();
            for (int step = 0; step < 100; ++step) {
                // Include repeated sequences, misses and overlapping matches.
                tokens.push_back(step < 50 ? tokens[step % len] : step < 80 ? int(rng() % 256) : 1);
                const int32_t next = step < 50 ? tokens[(step + 1) % len] : 1;
                for (bool separate : {false, true}) {
                    int32_t out[8], ctx;
                    const int n = index.propose(tokens, width, 8, out, separate ? &next : nullptr, &ctx);
                    auto key = tokens;
                    if (separate) key.push_back(next);
                    int expected = 0, agreement = 0;
                    for (int i = int(tokens.size()) - width - 1; i >= 0; --i) {
                        if (!std::equal(key.end() - width, key.end(), tokens.begin() + i)) continue;
                        expected = std::min(8, int(tokens.size()) - i - width);
                        check(n == expected && std::equal(out, out + n, tokens.begin() + i + width), "latest match");
                        while (agreement < 32 && agreement < i &&
                               tokens[i - agreement - 1] == key[key.size() - width - agreement - 1]) ++agreement;
                        break;
                    }
                    check(n == expected && ctx == agreement, "lookup length and preceding context");
                }
            }
        }
    }
}

} // namespace

int main() {
    sampling();
    full_vocab();
    penalties();
    lookup();
    std::puts("host decode tests passed");
}
