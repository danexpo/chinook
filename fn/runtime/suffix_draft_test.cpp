// fnfl-suffix-draft-test (Stream C PoC): the host suffix automaton drafter (fn/runtime/suffix_draft.h).
//   1. Correctness against brute force: the longest suffix match with a continuation, and its most recent
//      occurrence, on small random texts; the rolling window and truncate equal a fresh build of the same tokens.
//   2. A 1M-token synthetic codebase (Zipf identifiers, functions re-emitted with small edits, verbatim blocks copied
//      from anywhere in the history): build time, resident RAM, query latency, streaming draft acceptance, brute-force
//      exactness on the full index, and planted needles recalled from 1K to ~1M tokens back.
// Exit 0 when every check passes. CPU only.

#include "fn/runtime/suffix_draft.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using fn::runtime::suffix_draft;

static int n_pass = 0, n_fail = 0;
static void expect(bool ok, const char * what) {
    if (ok) {
        ++n_pass;
    } else {
        ++n_fail;
        printf("fnfl-suffix-draft-test: FAIL: %s\n", what);
    }
}

struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    uint32_t below(uint32_t n) { return uint32_t((next() >> 11) % n); }
    double unit() { return double(next() >> 11) / double(uint64_t(1) << 53); }
};

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the brute-force answer: the longest suffix of q found ending at e <= n - 2 (a token follows), the most recent on ties
static void brute(const int32_t * t, int64_t n, const int32_t * q, int32_t m, int32_t & best, int64_t & best_e) {
    best = 0;
    best_e = -1;
    for (int64_t e = 0; e + 1 < n; ++e) {
        int32_t k = 0;
        while (k < m && e - k >= 0 && t[e - k] == q[m - 1 - k]) {
            ++k;
        }
        if (k > 0 && k >= best) {
            best = k;
            best_e = e;
        }
    }
}

static bool same_prefix(const int32_t * a, const int32_t * b, int32_t n) {
    return std::memcmp(a, b, size_t(n) * sizeof(int32_t)) == 0;
}

// ---- 1. correctness ----

static void unit_tests() {
    {
        suffix_draft d(64);
        const int32_t s[] = {1, 2, 3, 1, 2}; // a b c a b
        d.append(s, 5);
        int32_t out[8], ml = 0;
        const int32_t n = d.propose_self(4, out, ml);
        expect(n == 3 && ml == 2 && out[0] == 3 && out[1] == 1 && out[2] == 2, "abcab: self proposes c a b after ab");
        const int32_t q[] = {9, 1};
        const int32_t n2 = d.propose(q, 2, 4, out, ml);
        expect(n2 == 1 && ml == 1 && out[0] == 2, "tail x a: the most recent a (position 3) continues with its one b");
        const int32_t q3[] = {7, 8};
        expect(d.propose(q3, 2, 4, out, ml) == 0 && ml == 0, "an unseen tail proposes nothing");
        const int32_t q4[] = {2};
        expect(d.propose(q4, 1, 2, out, ml) == 2 && ml == 1 && out[0] == 3 && out[1] == 1,
               "tail b: b's only continued occurrence is at 1 (the end one has no next token)");
    }
    // brute force on random small-alphabet texts, exact recency (an unbounded recency walk)
    for (int32_t trial = 0; trial < 6; ++trial) {
        rng r(1000 + uint64_t(trial));
        const int32_t sigma = trial < 3 ? 3 : 40;
        std::vector<int32_t> t(4000);
        for (int32_t & x : t) {
            x = int32_t(r.below(uint32_t(sigma)));
        }
        suffix_draft exact(8192, 1 << 30);
        suffix_draft capped(8192, 8);
        exact.append(t.data(), t.size());
        capped.append(t.data(), t.size());
        int32_t ok_len = 0, ok_recent = 0, ok_capped_len = 0, ok_capped_valid = 0, qn = 300;
        for (int32_t k = 0; k < qn; ++k) {
            int32_t q[24];
            const int32_t m = 1 + int32_t(r.below(24));
            const int64_t at = int64_t(r.below(uint32_t(t.size() - m)));
            for (int32_t j = 0; j < m; ++j) {
                q[j] = r.below(5) == 0 ? int32_t(r.below(uint32_t(sigma))) : t[size_t(at + j)];
            }
            int32_t best = 0;
            int64_t be = -1;
            brute(t.data(), int64_t(t.size()), q, m, best, be);
            int32_t out[8], ml = -1;
            const int32_t n = exact.propose(q, m, 8, out, ml);
            const int32_t want_n = best > 0 ? int32_t(std::min<int64_t>(8, int64_t(t.size()) - 1 - be)) : 0;
            ok_len += ml == best && n == want_n ? 1 : 0;
            ok_recent += n == want_n && (n == 0 || same_prefix(out, t.data() + be + 1, n)) ? 1 : 0;
            int32_t ml2 = -1;
            const int32_t n2 = capped.propose(q, m, 8, out, ml2);
            ok_capped_len += ml2 == best ? 1 : 0;
            // a capped recency walk may pick an older occurrence: still one of the same match length
            bool valid = n2 == 0 ? best == 0 : false;
            if (n2 > 0) {
                for (int64_t e = 0; e + 1 < int64_t(t.size()) && !valid; ++e) {
                    int32_t kk = 0;
                    while (kk < m && e - kk >= 0 && t[size_t(e - kk)] == q[m - 1 - kk]) {
                        ++kk;
                    }
                    valid = kk >= ml2 && same_prefix(out, t.data() + e + 1, n2);
                }
            }
            ok_capped_valid += valid ? 1 : 0;
        }
        char b[160];
        snprintf(b, sizeof b, "brute force sigma %d: longest match exact (%d / %d)", sigma, ok_len, qn);
        expect(ok_len == qn, b);
        snprintf(b, sizeof b, "brute force sigma %d: most recent occurrence's continuation (%d / %d)", sigma, ok_recent, qn);
        expect(ok_recent == qn, b);
        snprintf(b, sizeof b, "brute force sigma %d: walk cap 8 still exact in length (%d / %d)", sigma, ok_capped_len, qn);
        expect(ok_capped_len == qn, b);
        snprintf(b, sizeof b, "brute force sigma %d: walk cap 8 continuation is a real occurrence's (%d / %d)", sigma,
                 ok_capped_valid, qn);
        expect(ok_capped_valid == qn, b);
        // propose_self == propose with the whole window as the tail (bounded at 24 for brute force)
        int32_t o1[8], o2[8], m1 = 0, m2 = 0;
        const int32_t n1 = exact.propose_self(8, o1, m1);
        int32_t b2 = 0;
        int64_t e2 = -1;
        brute(t.data(), int64_t(t.size()), t.data() + t.size() - 4000, 4000, b2, e2);
        const int32_t n2 = exact.propose(t.data() + t.size() - 4000, 4000, 8, o2, m2);
        expect(m1 == b2 && m2 == b2 && n1 == n2 && same_prefix(o1, o2, n1) && same_prefix(o1, t.data() + e2 + 1, n1),
               "propose_self: the longest repeated suffix, most recent occurrence");
    }
    // the rolling window and truncate equal a fresh build of the same tokens
    {
        rng r(77);
        std::vector<int32_t> t(20000);
        for (int32_t & x : t) {
            x = int32_t(r.below(6));
        }
        suffix_draft roll(4096, 1 << 30);
        roll.append(t.data(), t.size());
        const size_t w = roll.size();
        expect(roll.dropped() + w == t.size() && w <= 4096 && w >= 2048, "roll: the window keeps the newest tokens");
        expect(same_prefix(roll.tokens(), t.data() + t.size() - w, int32_t(w)), "roll: the window's tokens");
        suffix_draft fresh(4096, 1 << 30);
        fresh.append(t.data() + t.size() - w, w);
        bool eq = true;
        for (int32_t k = 0; k < 500 && eq; ++k) {
            int32_t q[16];
            for (int32_t& x : q) {
                x = int32_t(r.below(6));
            }
            int32_t a[8], b[8], ma = 0, mb = 0;
            const int32_t na = roll.propose(q, 16, 8, a, ma), nb = fresh.propose(q, 16, 8, b, mb);
            eq = na == nb && ma == mb && same_prefix(a, b, na);
        }
        expect(eq, "roll: proposals equal a fresh build of the window");
        suffix_draft tr(8192, 1 << 30);
        tr.append(t.data(), 6000);
        tr.truncate(3500);
        suffix_draft pre(8192, 1 << 30);
        pre.append(t.data(), 3500);
        eq = tr.size() == 3500;
        for (int32_t k = 0; k < 500 && eq; ++k) {
            int32_t q[16];
            for (int32_t& x : q) {
                x = int32_t(r.below(6));
            }
            int32_t a[8], b[8], ma = 0, mb = 0;
            const int32_t na = tr.propose(q, 16, 8, a, ma), nb = pre.propose(q, 16, 8, b, mb);
            eq = na == nb && ma == mb && same_prefix(a, b, na);
        }
        expect(eq, "truncate: proposals equal a fresh build of the kept prefix");
        tr.truncate(0);
        int32_t o[4], m = 0;
        expect(tr.size() == 0 && tr.propose_self(4, o, m) == 0, "truncate 0: empty");
    }
}

// ---- 2. the 1M-token synthetic codebase ----

struct zipf {
    std::vector<double> cdf;
    zipf(int32_t n, double s) : cdf(size_t(n)) {
        double z = 0;
        for (int32_t i = 0; i < n; ++i) {
            z += 1.0 / std::pow(double(i + 1), s);
            cdf[size_t(i)] = z;
        }
        for (double & c : cdf) {
            c /= z;
        }
    }
    int32_t draw(rng & r) const {
        return int32_t(std::lower_bound(cdf.begin(), cdf.end(), r.unit()) - cdf.begin());
    }
};

static int64_t status_kib(const char * key) {
    FILE * f = fopen("/proc/self/status", "r");
    if (f == nullptr) {
        return -1;
    }
    char line[256];
    int64_t v = -1;
    const size_t kl = strlen(key);
    while (fgets(line, sizeof line, f) != nullptr) {
        if (strncmp(line, key, kl) == 0) {
            v = strtoll(line + kl, nullptr, 10);
            break;
        }
    }
    fclose(f);
    return v;
}

static void reset_peak_rss() {
    FILE * f = fopen("/proc/self/clear_refs", "w");
    if (f != nullptr) {
        fputs("5", f);
        fclose(f);
    }
}

static std::vector<int32_t> make_codebase(size_t n, int32_t vocab, rng & r) {
    const zipf z(vocab, 1.07);
    std::vector<int32_t> t;
    t.reserve(n + 4096);
    std::vector<std::pair<size_t, size_t>> funcs; // [start, len) of each emitted function
    while (t.size() < n) {
        const double u = r.unit();
        if (u < 0.45 || funcs.empty()) {
            // a new function: Zipf identifiers and keywords
            const size_t len = 40 + r.below(360);
            const size_t at = t.size();
            for (size_t j = 0; j < len; ++j) {
                t.push_back(z.draw(r));
            }
            funcs.push_back({at, len});
        } else if (u < 0.90) {
            // an earlier function re-emitted with renamed identifiers (2% of tokens edited)
            const auto f = funcs[r.below(uint32_t(funcs.size()))];
            const size_t at = t.size();
            for (size_t j = 0; j < f.second; ++j) {
                t.push_back(r.below(50) == 0 ? z.draw(r) : t[f.first + j]);
            }
            funcs.push_back({at, f.second});
        } else {
            // a verbatim block from anywhere in the history (a copied file region)
            const size_t len = 500 + r.below(1500);
            const size_t from = r.below(uint32_t(std::max<size_t>(t.size() - std::min(t.size(), len), 1)));
            for (size_t j = 0; j < len && from + j < t.size(); ++j) {
                t.push_back(t[from + j]);
            }
        }
    }
    t.resize(n);
    return t;
}

static void bench() {
    const size_t n = 1000000;
    const int32_t vocab = 50000;
    rng r(20261207);
    std::vector<int32_t> text = make_codebase(n, vocab, r);
    // needles: unique token runs (ids past the vocabulary) planted from 1K to ~1M tokens before the end
    const int64_t dist[] = {1000, 10000, 100000, 250000, 500000, 750000, 999000};
    const int32_t needle_len = 24, needle_q = 12;
    std::vector<std::vector<int32_t>> needles;
    for (size_t k = 0; k < sizeof dist / sizeof dist[0]; ++k) {
        std::vector<int32_t> nd(static_cast<size_t>(needle_len));
        for (int32_t j = 0; j < needle_len; ++j) {
            nd[size_t(j)] = vocab + int32_t(k) * 1000 + j;
        }
        std::copy(nd.begin(), nd.end(), text.begin() + std::ptrdiff_t(int64_t(n) - dist[k]));
        needles.push_back(nd);
    }

    // build: resident RAM from the peak-RSS reset
    reset_peak_rss();
    const int64_t rss0 = status_kib("VmRSS:");
    double t0 = now_us();
    suffix_draft d(size_t(1) << 20);
    d.append(text.data(), text.size());
    const double build_ms = (now_us() - t0) / 1000.0;
    const int64_t hwm = status_kib("VmHWM:");
    const suffix_draft::stats_t st = d.stats();
    printf("fnfl-suffix-draft-test: 1M-token synthetic codebase (vocab %d, Zipf 1.07; 45%% new functions, 45%% "
           "edited re-emits, 10%% verbatim blocks)\n", vocab);
    printf("fnfl-suffix-draft-test: build %.1f ms (%.0f ns a token): %zu states (%.2f a token), %zu edges (%.2f a "
           "token), %zu edge slots\n",
           build_ms, build_ms * 1e6 / double(n), st.states, double(st.states) / double(n), st.edges,
           double(st.edges) / double(n), st.edge_slots);
    printf("fnfl-suffix-draft-test: RAM: %.1f MiB in use (arrays), %.1f MiB reserved (virtual), peak RSS growth over "
           "the build %.1f MiB; recency walk %.2f states an append, capped on %.3f%% of appends\n",
           double(st.bytes) / 1048576.0, double(st.reserved) / 1048576.0, double(hwm - rss0) / 1024.0,
           double(st.walk_steps) / double(n), 100.0 * double(st.walk_capped) / double(n));
    expect(double(st.bytes) <= 64.0 * 1048576.0, "RAM: the index in use is <= 64 MiB at 1M tokens");
    expect(hwm - rss0 <= 64 * 1024, "RAM: peak RSS growth over the build <= 64 MiB");

    // query latency: tails of 32 tokens from random places, a fifth of them with an edited token
    {
        const int32_t m = 32, qn = 100000;
        std::vector<double> lat(static_cast<size_t>(qn));
        rng q(5);
        int64_t matched = 0, sum_ml = 0;
        std::vector<int32_t> tail(static_cast<size_t>(m));
        int32_t out[16];
        for (int32_t k = 0; k < qn; ++k) {
            const size_t at = q.below(uint32_t(n - m));
            std::copy(text.begin() + std::ptrdiff_t(at), text.begin() + std::ptrdiff_t(at + m), tail.begin());
            if (q.below(5) == 0) {
                tail[q.below(uint32_t(m))] = int32_t(q.below(uint32_t(vocab)));
            }
            int32_t ml = 0;
            const double a = now_us();
            const int32_t got = d.propose(tail.data(), m, 8, out, ml);
            lat[size_t(k)] = now_us() - a;
            matched += got > 0 ? 1 : 0;
            sum_ml += ml;
        }
        std::sort(lat.begin(), lat.end());
        double mean = 0;
        for (const double x : lat) {
            mean += x;
        }
        mean /= double(qn);
        int32_t o[16], ml = 0;
        const int32_t self_reps = 100000;
        const double a = now_us();
        int64_t guard = 0;
        for (int32_t k = 0; k < self_reps; ++k) {
            guard += d.propose_self(8, o, ml);
        }
        const double self_us = (now_us() - a) / self_reps;
        printf("fnfl-suffix-draft-test: query (tail 32, d 8, %d queries): mean %.2f us, p50 %.2f us, p99 %.2f us, "
               "max %.1f us; %.1f%% matched, mean match %.1f tokens; propose_self %.3f us (%lld)\n",
               qn, mean, lat[size_t(qn / 2)], lat[size_t(qn * 99 / 100)], lat.back(), 100.0 * double(matched) / qn,
               double(sum_ml) / qn, self_us, (long long)(guard % 10));
        expect(mean < 5.0, "query: mean latency < 5 us");
    }

    // exactness on the full 1M index: brute force over the whole window
    {
        rng q(9);
        const int32_t qn = 200, m = 16;
        int32_t ok_len = 0, ok_cont = 0;
        int64_t far = 0;
        for (int32_t k = 0; k < qn; ++k) {
            int32_t tail[m];
            const size_t at = q.below(uint32_t(n - m));
            for (int32_t j = 0; j < m; ++j) {
                tail[j] = j < 3 && q.below(2) == 0 ? int32_t(q.below(uint32_t(vocab))) : text[at + size_t(j)];
            }
            int32_t best = 0;
            int64_t be = -1;
            brute(text.data(), int64_t(n), tail, m, best, be);
            int32_t out[8], ml = -1;
            const int32_t got = d.propose(tail, m, 8, out, ml);
            ok_len += ml == best ? 1 : 0;
            ok_cont += best > 0 && got > 0 && same_prefix(out, text.data() + be + 1, got) ? 1 : (best == 0 && got == 0);
            far = std::max<int64_t>(far, int64_t(n) - be);
        }
        printf("fnfl-suffix-draft-test: brute-force exactness at 1M (tail 16, %d queries): longest match %d / %d, most "
               "recent occurrence's continuation %d / %d\n", qn, ok_len, qn, ok_cont, qn);
        expect(ok_len == qn, "1M: the longest match is exact on every query");
        expect(ok_cont == qn, "1M: the continuation is the most recent occurrence's on every query");
    }

    // planted needles from 1K to ~1M tokens back: the tail is the needle's first half
    {
        int32_t hits = 0, self_hits = 0;
        for (size_t k = 0; k < needles.size(); ++k) {
            int32_t out[8], ml = 0;
            const int32_t got = d.propose(needles[k].data(), needle_q, 8, out, ml);
            const bool hit = got == 8 && ml == needle_q && same_prefix(out, needles[k].data() + needle_q, 8);
            hits += hit ? 1 : 0;
            // the streaming shape: the needle's first half is the context's new end, the drafter reads its own end
            d.append(needles[k].data(), size_t(needle_q));
            int32_t out2[8], ml2 = 0;
            const int32_t got2 = d.propose_self(8, out2, ml2);
            const bool hit2 = got2 == 8 && ml2 >= needle_q && same_prefix(out2, needles[k].data() + needle_q, 8);
            self_hits += hit2 ? 1 : 0;
            printf("fnfl-suffix-draft-test: needle %7lld tokens back: tail %s (match %d), self %s (match %d)\n",
                   (long long)dist[k], hit ? "EXACT" : "miss", ml, hit2 ? "EXACT" : "miss", ml2);
        }
        expect(hits == int32_t(needles.size()) && self_hits == int32_t(needles.size()),
               "needles: every planted continuation recalled exactly, 1K .. 999K tokens back");
        printf("fnfl-suffix-draft-test: needle recall: %d / %zu by tail, %d / %zu by self\n", hits, needles.size(),
               self_hits, needles.size());
    }

    // streaming draft acceptance: a proposal every 16 tokens while the 1M stream is indexed
    {
        suffix_draft s(size_t(1) << 20);
        const size_t every = 16;
        int64_t props = 0, any = 0, acc = 0, drafted = 0;
        double q_us = 0;
        for (size_t i = 0; i < n; i += every) {
            s.append(text.data() + i, std::min(every, n - i));
            if (i + every + 8 > n) {
                break;
            }
            int32_t out[8], ml = 0;
            const double a = now_us();
            const int32_t got = s.propose_self(8, out, ml);
            q_us += now_us() - a;
            ++props;
            drafted += got;
            int32_t k = 0;
            while (k < got && out[k] == text[i + every + size_t(k)]) {
                ++k;
            }
            acc += k;
            any += k > 0 ? 1 : 0;
        }
        printf("fnfl-suffix-draft-test: streaming (propose_self d 8 every %zu tokens, %lld proposals): %.1f%% accept "
               ">= 1, mean %.2f accepted of %.2f drafted (%.1f%% of drafted tokens), %.3f us a proposal\n",
               every, (long long)props, 100.0 * double(any) / double(props), double(acc) / double(props),
               double(drafted) / double(props), 100.0 * double(acc) / double(std::max<int64_t>(drafted, 1)),
               q_us / double(props));
        expect(props > 0 && acc > 0, "streaming: drafts accepted");
    }
}

int main() {
    unit_tests();
    bench();
    printf("fnfl-suffix-draft-test: %d pass, %d fail\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}
