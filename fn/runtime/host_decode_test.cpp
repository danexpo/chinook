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
    penalties();
    lookup();
    std::puts("host decode tests passed");
}
